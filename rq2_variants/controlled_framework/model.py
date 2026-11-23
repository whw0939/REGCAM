import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from pytorch_lightning.utilities.rank_zero import rank_zero_info


class Global_Graph_Encoder(nn.Module):
    """Whole-function AST encoder used by REGCAM.

    The encoder operates on the full function AST. Candidate regions only define
    pooling boundaries over the encoded AST states; there is no separate local
    region graph encoder in the main REGCAM implementation.
    """

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.gcn_layer = GCNConv(input_dim, hidden_dim)
        self.residual_projection = None if input_dim == hidden_dim else nn.Linear(input_dim, hidden_dim)

    def forward(self, data):
        x = data.ast_x
        rest_ast_edge_index = data.rest_ast_edge_index
        all_edges_to_remove_tensors = [e for e in data.all_edges_to_remove_tensors]

        x = self.process_graph(x, all_edges_to_remove_tensors, self.gcn_layer)
        x = self.gcn_layer(x, rest_ast_edge_index)
        x = F.relu(x)
        return x

    def process_graph(self, x, all_edges_to_remove_tensors, gcn_layer):
        initial_x = x if self.residual_projection is None else self.residual_projection(x)
        for edges in all_edges_to_remove_tensors:
            residual = x
            x = gcn_layer(x, edges)
            x = F.layer_norm(x, x.size()[1:])
            x = F.gelu(x)
            if residual.shape[-1] == x.shape[-1]:
                x = x + residual
        if x.shape == initial_x.shape:
            x = x + initial_x
        return x


class AutoMaskGenerator(nn.Module):
    def __init__(self, epsilon=1e-6):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, embeddings):
        """Return a Transformer padding mask; True marks padded positions."""
        norms = torch.norm(embeddings, p=2, dim=-1)
        mask = norms < self.epsilon
        all_padded = mask.all(dim=1)
        mask[all_padded, 0] = False
        return mask


class StructureSemanticFusion(nn.Module):
    """Fuse the global structural and global semantic region representations."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, structural_feat, semantic_feat, region_valid_mask=None):
        fused = self.fusion(torch.cat([structural_feat, semantic_feat], dim=-1))
        if region_valid_mask is not None:
            fused = fused * region_valid_mask.to(fused.dtype).unsqueeze(-1)
        return fused


class RegionAwareModel(nn.Module):
    """REGCAM regional encoder.

    REGCAM uses two whole-function encoders:
      1. a global AST structure encoder;
      2. a global code-line semantic encoder.

    Candidate regions define pooling spans over these global encodings.
    """

    def __init__(self, args):
        super().__init__()
        self.Global_Graph_Encoder = Global_Graph_Encoder(args.input_dim, args.hidden_dim)
        self.mask_gen = AutoMaskGenerator()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=args.hidden_dim,
            nhead=4,
            dim_feedforward=4 * args.hidden_dim,
            dropout=0.2,
            activation="gelu",
            layer_norm_eps=1e-5,
            batch_first=True,
        )
        self.global_semantic_encoder = nn.TransformerEncoder(encoder_layer, num_layers=3)
        self.fusion = StructureSemanticFusion(args.hidden_dim)

        self.projection = nn.Sequential(
            nn.Linear(args.hidden_dim, args.hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(args.hidden_dim // 2, 128),
        )
        self.regressor = nn.Linear(args.hidden_dim, 1)

    def encode_regions(self, graph_data):
        """Encode all candidate regions in a batch.

        Returns:
            fused_embs: [B, R, D]
            region_valid_mask: [B, R]
            structural_feats: [B, R, D]
            semantic_feats: [B, R, D]
        """
        ast_x = self.Global_Graph_Encoder(graph_data)
        region_node_indices = graph_data.node_index_lists
        B, R, M = region_node_indices.shape

        flat_node_indices = region_node_indices.reshape(B * R, M)
        structural_flat = self.region_features_extract(ast_x, flat_node_indices)
        structural_feats = structural_flat.view(B, R, -1)

        global_code_emb = graph_data.global_code_embeddings
        safe_global_mask = self.mask_gen(global_code_emb)
        global_semantic = self.global_semantic_encoder(
            global_code_emb,
            src_key_padding_mask=safe_global_mask,
        )

        line_indices = graph_data.region_line_numbers_lists
        Lr = line_indices.size(-1)
        flat_line_indices = line_indices.reshape(B * R, Lr)
        flat_batch_indices = torch.arange(B, device=line_indices.device).repeat_interleave(R)
        semantic_flat = self.extract_global_semantic_features(
            global_semantic,
            flat_line_indices,
            flat_batch_indices,
        )
        semantic_feats = semantic_flat.view(B, R, -1)

        if hasattr(graph_data, "region_semantic_emb_mask"):
            region_valid_mask = graph_data.region_semantic_emb_mask.to(structural_feats.device).bool()
        else:
            region_valid_mask = (region_node_indices != -1).any(dim=-1)

        region_valid_float = region_valid_mask.to(structural_feats.dtype).unsqueeze(-1)
        structural_feats = structural_feats * region_valid_float
        semantic_feats = semantic_feats * region_valid_float
        fused_embs = self.fusion(structural_feats, semantic_feats, region_valid_mask)
        return fused_embs, region_valid_mask, structural_feats, semantic_feats

    def forward_all_regions(self, graph_data):
        """Fast pretraining forward over all selected candidate regions."""
        fused_embs, valid_region_mask, structural_feats, semantic_feats = self.encode_regions(graph_data)
        B, R, _ = fused_embs.shape

        contrast_emb = self.projection(fused_embs.reshape(B * R, -1))
        pred_scores = torch.sigmoid(self.regressor(fused_embs).squeeze(-1)).reshape(B * R)

        valid_flat = valid_region_mask.reshape(B * R)
        if hasattr(graph_data, "region_score_sup_mask"):
            score_sup_mask = graph_data.region_score_sup_mask.bool().reshape(B * R)
        else:
            score_sup_mask = valid_flat

        return {
            "contrast_emb": contrast_emb,
            "pred_scores": pred_scores,
            "region_score": graph_data.region_score.reshape(B * R).float(),
            "valid_region_mask": valid_flat,
            "score_sup_mask": score_sup_mask,
        }

    def forward(self, sample_data, graph_data):
        """Encode selected regions for pair-based training."""
        ast_x = self.Global_Graph_Encoder(graph_data)
        structural = self.region_features_extract(ast_x, sample_data["node_indices"])

        global_code_emb = graph_data.global_code_embeddings
        safe_global_mask = self.mask_gen(global_code_emb)
        encoded = self.global_semantic_encoder(global_code_emb, src_key_padding_mask=safe_global_mask)
        semantic = self.extract_global_semantic_features(
            encoded,
            sample_data["line_indices"],
            sample_data["batch_indices"],
        )

        fused = self.fusion(structural.unsqueeze(0), semantic.unsqueeze(0)).squeeze(0)
        return {
            "contrast_emb": self.projection(fused),
            "pred_scores": torch.sigmoid(self.regressor(fused).squeeze(-1)),
        }

    def region_features_extract(self, x, region_indices):
        mask = region_indices != -1
        indices = region_indices.clone()
        indices[~mask] = 0
        region_nodes = x[indices]
        region_nodes = region_nodes * mask.unsqueeze(-1).to(region_nodes.dtype)
        valid_counts = torch.sum(mask.float(), dim=1, keepdim=True).clamp(min=1e-6)
        return torch.sum(region_nodes, dim=1) / valid_counts

    def extract_global_semantic_features(self, encoded, line_indices, batch_indices):
        max_valid_idx = encoded.shape[1] - 1
        invalid_mask = line_indices > max_valid_idx
        line_indices = torch.where(invalid_mask, torch.full_like(line_indices, -1), line_indices)
        valid_mask = line_indices != -1
        safe_line_indices = line_indices.masked_fill(~valid_mask, 0)
        region_features = encoded[batch_indices[:, None], safe_line_indices, :]
        region_features = region_features * valid_mask.unsqueeze(-1).to(region_features.dtype)
        valid_counts = torch.sum(valid_mask.float(), dim=1, keepdim=True).clamp(min=1e-6)
        return torch.sum(region_features, dim=1) / valid_counts


class VulDetectionModel(nn.Module):
    def __init__(self, pretrained_path, args, freeze_backbone=False):
        super().__init__()
        try:
            from training import ContrastiveLearner

            cl_model = ContrastiveLearner.load_from_checkpoint(
                pretrained_path,
                model_args=args,
                lr=1e-4,
                map_location="cpu",
                strict=False,
            )
            target_device = f"cuda:{args.gpus[0]}" if args.gpus else "cpu"
            cl_model = cl_model.to(target_device)
            self.pretrained_model = cl_model.encoder
            rank_zero_info(f"\nSuccessfully loaded REGCAM pretraining checkpoint from: {pretrained_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to load pretrained model: {str(e)}") from e

        if freeze_backbone:
            for param in self.pretrained_model.parameters():
                param.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Linear(args.hidden_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, graph_data):
        fused_embs, region_valid_mask, _, _ = self.pretrained_model.encode_regions(graph_data)
        region_scores = torch.sigmoid(self.pretrained_model.regressor(fused_embs))
        region_scores = region_scores * region_valid_mask.to(region_scores.dtype).unsqueeze(-1)
        score_denom = region_scores.sum(dim=1).clamp(min=1e-6)
        function_emb = torch.sum(fused_embs * region_scores, dim=1) / score_denom
        logits = self.classifier(function_emb).squeeze(-1)
        return logits
