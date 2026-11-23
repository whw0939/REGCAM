import os
import pytorch_lightning as pl
import torch.nn.functional as F
from torch.optim import AdamW
import torch
from model import RegionAwareModel, VulDetectionModel
import torch.nn as nn
from torchmetrics import Accuracy, Precision, Recall, F1Score, MetricCollection
from pytorch_lightning.utilities.rank_zero import rank_zero_info

import psutil

class HierContrastiveLoss(nn.Module):
    """REGCAM pretraining loss.

    L_pre = L_ctr + L_rel.  The contrastive term is computed only on
    the fused candidate-region representation.
    """

    def __init__(self, model_args, margin=0.3, lambda_ctr=1.0, lambda_rel=1.0):
        super().__init__()
        self.margin = float(margin)
        self.lambda_ctr = float(lambda_ctr)
        self.lambda_rel = float(lambda_rel)

    def forward(self, all_outputs, batch_data):
        raise RuntimeError(
            "Use forward_indexed for indexed region pairs."
        )

    def forward_indexed(self, batch_outputs, pair_indices, graph_data):
        device = batch_outputs["contrast_emb"].device
        contrast_terms = []

        pair_specs = {
            "intra_pos": True,
            "intra_neg": False,
            "cross_pos": True,
            "cross_neg": False,
        }

        for ptype, is_positive in pair_specs.items():
            if ptype not in pair_indices:
                continue
            src_idx, dst_idx = pair_indices[ptype]
            src_idx = src_idx.to(device).long()
            dst_idx = dst_idx.to(device).long()
            if src_idx.numel() == 0 or dst_idx.numel() == 0:
                continue
            contrast_terms.append(
                self._pair_contrast_from_indices(
                    batch_outputs,
                    src_idx,
                    dst_idx,
                    is_positive=is_positive,
                )
            )

        loss = torch.tensor(0.0, device=device)
        active_terms = 0

        if contrast_terms:
            loss = loss + self.lambda_ctr * torch.stack(contrast_terms).mean()
            active_terms += 1

        rel_loss = self._calc_relevance_loss(batch_outputs, device)
        if rel_loss is not None:
            loss = loss + self.lambda_rel * rel_loss
            active_terms += 1

        if active_terms == 0:
            return None
        return loss

    def _pair_contrast_from_indices(self, batch_outputs, src_idx, dst_idx, is_positive):
        src = F.normalize(batch_outputs["contrast_emb"][src_idx], dim=1)
        dst = F.normalize(batch_outputs["contrast_emb"][dst_idx], dim=1)
        sim = torch.sum(src * dst, dim=1)
        if is_positive:
            return (1.0 - sim).mean()
        return F.relu(sim - self.margin).mean()

    def _calc_relevance_loss(self, batch_outputs, device):
        pred_scores = batch_outputs["pred_scores"].to(device)
        target_scores = batch_outputs["region_score"].detach().to(device).float()
        score_sup_mask = batch_outputs["score_sup_mask"].to(device).bool()
        if score_sup_mask.numel() == 0 or not score_sup_mask.any():
            return None
        return F.mse_loss(pred_scores[score_sup_mask], target_scores[score_sup_mask])

class ContrastiveLearner(pl.LightningModule):
    """Contrastive Learning Pre-training Module"""

    def __init__(self, model_args, lr):
        super().__init__()
        self.save_hyperparameters()
        self.lr = lr
        self.model_args = model_args

        # Debug/runtime monitor options.
        self.debug_log_every_n_steps = getattr(model_args, "debug_log_every_n_steps", 100)
        self.enable_resource_monitor = getattr(model_args, "enable_resource_monitor", True)
        self._last_gpu_alloc_gb = None
        self._last_gpu_reserved_gb = None

        # Initialize psutil counters once; first cpu_percent call is often 0.
        try:
            self._ps_proc = psutil.Process(os.getpid())
            self._ps_proc.cpu_percent(interval=None)
            for child in self._ps_proc.children(recursive=True):
                child.cpu_percent(interval=None)
        except Exception:
            self._ps_proc = None

        # Model initialization
        self.encoder = RegionAwareModel(model_args)
        self.criterion = HierContrastiveLoss(model_args)

    def _get_gpu_memory_info(self):
        """Return GPU memory statistics for the current Lightning device."""
        if not torch.cuda.is_available():
            return None

        try:
            device = self.device
            if device is None or device.type != "cuda":
                device = torch.device(f"cuda:{torch.cuda.current_device()}")

            torch.cuda.synchronize(device)

            alloc_gb = torch.cuda.memory_allocated(device) / (1024 ** 3)
            reserved_gb = torch.cuda.memory_reserved(device) / (1024 ** 3)
            max_alloc_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(device)
                free_gb = free_bytes / (1024 ** 3)
                total_gb = total_bytes / (1024 ** 3)
            except Exception:
                free_gb = -1.0
                total_gb = -1.0

            if self._last_gpu_alloc_gb is None:
                delta_alloc_gb = 0.0
            else:
                delta_alloc_gb = alloc_gb - self._last_gpu_alloc_gb

            if self._last_gpu_reserved_gb is None:
                delta_reserved_gb = 0.0
            else:
                delta_reserved_gb = reserved_gb - self._last_gpu_reserved_gb

            self._last_gpu_alloc_gb = alloc_gb
            self._last_gpu_reserved_gb = reserved_gb

            return {
                "device": str(device),
                "allocated_gb": alloc_gb,
                "reserved_gb": reserved_gb,
                "max_allocated_gb": max_alloc_gb,
                "free_gb": free_gb,
                "total_gb": total_gb,
                "delta_allocated_gb": delta_alloc_gb,
                "delta_reserved_gb": delta_reserved_gb,
            }

        except Exception as e:
            return {"error": str(e)}

    def _get_cpu_memory_info(self):
        """Return CPU and RAM statistics for current process and child DataLoader workers."""
        try:
            proc = getattr(self, "_ps_proc", None)
            if proc is None:
                proc = psutil.Process(os.getpid())
                self._ps_proc = proc

            system_cpu_percent = psutil.cpu_percent(interval=None)
            vm = psutil.virtual_memory()

            proc_cpu_percent = proc.cpu_percent(interval=None)
            proc_rss_gb = proc.memory_info().rss / (1024 ** 3)

            children = proc.children(recursive=True)
            child_rss_gb = 0.0
            child_cpu_percent = 0.0

            for child in children:
                try:
                    child_rss_gb += child.memory_info().rss / (1024 ** 3)
                    child_cpu_percent += child.cpu_percent(interval=None)
                except Exception:
                    continue

            return {
                "system_cpu_percent": system_cpu_percent,
                "system_ram_used_gb": vm.used / (1024 ** 3),
                "system_ram_total_gb": vm.total / (1024 ** 3),
                "system_ram_percent": vm.percent,
                "proc_cpu_percent": proc_cpu_percent,
                "proc_rss_gb": proc_rss_gb,
                "child_cpu_percent": child_cpu_percent,
                "child_rss_gb": child_rss_gb,
                "num_children": len(children),
            }

        except Exception as e:
            return {"error": str(e)}

    def _format_pair_counts(self, graph_data):
        if not hasattr(graph_data, "pair_counts"):
            return "pair_counts=N/A"

        pc = graph_data.pair_counts

        return (
            "pair_counts: "
            f"graphs={pc.get('graphs', 'NA')}, "
            f"valid_regions={pc.get('valid_regions', 'NA')}, "
            f"supervised_regions={pc.get('supervised_regions', 'NA')}, "
            f"positive_regions={pc.get('positive_regions', 'NA')}, "
            f"vul_graphs={pc.get('vul_graphs', 'NA')}, "
            f"unknown_vul_graphs={pc.get('unknown_vul_graphs', 'NA')}, "
            f"cand(intra_pos={pc.get('candidate_intra_pos', 'NA')}, "
            f"intra_neg={pc.get('candidate_intra_neg', 'NA')}, "
            f"cross_pos={pc.get('candidate_cross_pos', 'NA')}, "
            f"cross_neg={pc.get('candidate_cross_neg', 'NA')}), "
            f"sel(intra_pos={pc.get('selected_intra_pos', 'NA')}, "
            f"intra_neg={pc.get('selected_intra_neg', 'NA')}, "
            f"cross_pos={pc.get('selected_cross_pos', 'NA')}, "
            f"cross_neg={pc.get('selected_cross_neg', 'NA')}), "
            f"max_pairs={pc.get('max_pairs_per_type', 'NA')}"
        )

    def _log_runtime_status(self, stage, batch_idx, graph_data=None, loss=None):
        """
        Print pair-mining statistics and resource usage.
        Only rank zero prints to avoid duplicated logs in DDP.
        """
        log_every = getattr(self, "debug_log_every_n_steps", 100)

        if log_every is None or log_every <= 0:
            return

        if batch_idx % log_every != 0:
            return

        parts = [
            f"[{stage}] epoch={self.current_epoch}, step={batch_idx}, global_step={self.global_step}"
        ]

        if loss is not None:
            try:
                parts.append(f"loss={float(loss.detach().cpu()):.6f}")
            except Exception:
                pass

        if graph_data is not None:
            parts.append(self._format_pair_counts(graph_data))

        if self.enable_resource_monitor:
            gpu_info = self._get_gpu_memory_info()
            if gpu_info is None:
                parts.append("GPU=N/A")
            elif "error" in gpu_info:
                parts.append(f"GPU_error={gpu_info['error']}")
            else:
                parts.append(
                    "GPU: "
                    f"device={gpu_info['device']}, "
                    f"alloc={gpu_info['allocated_gb']:.2f}GB "
                    f"({gpu_info['delta_allocated_gb']:+.2f}), "
                    f"reserved={gpu_info['reserved_gb']:.2f}GB "
                    f"({gpu_info['delta_reserved_gb']:+.2f}), "
                    f"max_alloc={gpu_info['max_allocated_gb']:.2f}GB, "
                    f"free={gpu_info['free_gb']:.2f}GB/"
                    f"{gpu_info['total_gb']:.2f}GB"
                )

            cpu_info = self._get_cpu_memory_info()
            if cpu_info is None:
                parts.append("CPU=N/A")
            elif "error" in cpu_info:
                parts.append(f"CPU_error={cpu_info['error']}")
            else:
                parts.append(
                    "CPU: "
                    f"sys={cpu_info['system_cpu_percent']:.1f}%, "
                    f"proc={cpu_info['proc_cpu_percent']:.1f}%, "
                    f"workers={cpu_info['child_cpu_percent']:.1f}%, "
                    f"proc_mem={cpu_info['proc_rss_gb']:.2f}GB, "
                    f"worker_mem={cpu_info['child_rss_gb']:.2f}GB, "
                    f"RAM={cpu_info['system_ram_used_gb']:.1f}/"
                    f"{cpu_info['system_ram_total_gb']:.1f}GB "
                    f"({cpu_info['system_ram_percent']:.1f}%), "
                    f"children={cpu_info['num_children']}"
                )

        rank_zero_info("\n" + " | ".join(parts))

    def forward(self, sample_data, graph_data):
        return self.encoder(sample_data, graph_data)

    def _has_any_pair(self, pair_indices):
        for src_idx, dst_idx in pair_indices.values():
            if src_idx.numel() > 0 and dst_idx.numel() > 0:
                return True
        return False

    def _dummy_loss(self):
        dummy_loss = torch.tensor(0.0, requires_grad=True, device=self.device)
        return dummy_loss * sum(p.sum() for p in self.parameters())

    def training_step(self, batch, batch_idx):
        graph_data = batch["graph_data"]
        pair_indices = batch.get("pair_indices", {})

        batch_outputs = self.encoder.forward_all_regions(graph_data)
        has_pair = self._has_any_pair(pair_indices)
        has_reg = batch_outputs["score_sup_mask"].bool().any()

        if not has_pair and not has_reg:
            dummy_loss = self._dummy_loss()
            self.log("train_skip_batch", 1.0, sync_dist=True, batch_size=graph_data.y.size(0))
            self._log_runtime_status(
                stage="contrast_train_skip",
                batch_idx=batch_idx,
                graph_data=graph_data,
                loss=dummy_loss,
            )
            return dummy_loss

        loss = self.criterion.forward_indexed(batch_outputs, pair_indices, graph_data)
        if loss is None:
            dummy_loss = self._dummy_loss()
            self.log("train_skip_batch", 1.0, sync_dist=True, batch_size=graph_data.y.size(0))
            self._log_runtime_status(
                stage="contrast_train_skip",
                batch_idx=batch_idx,
                graph_data=graph_data,
                loss=dummy_loss,
            )
            return dummy_loss

        self.log("train_loss", loss, prog_bar=True, batch_size=graph_data.y.size(0), sync_dist=True)
        self._log_runtime_status(
            stage="contrast_train_fast",
            batch_idx=batch_idx,
            graph_data=graph_data,
            loss=loss,
        )
        return loss

    def validation_step(self, batch, batch_idx):
        graph_data = batch["graph_data"]
        pair_indices = batch.get("pair_indices", {})

        batch_outputs = self.encoder.forward_all_regions(graph_data)
        has_pair = self._has_any_pair(pair_indices)
        has_reg = batch_outputs["score_sup_mask"].bool().any()

        if not has_pair and not has_reg:
            dummy_loss = self._dummy_loss()
            self.log("val_skip_batch", 1.0, sync_dist=True, batch_size=graph_data.y.size(0))
            self._log_runtime_status(
                stage="contrast_val_skip",
                batch_idx=batch_idx,
                graph_data=graph_data,
                loss=dummy_loss,
            )
            return dummy_loss

        loss = self.criterion.forward_indexed(batch_outputs, pair_indices, graph_data)
        if loss is None:
            dummy_loss = self._dummy_loss()
            self.log("val_skip_batch", 1.0, sync_dist=True, batch_size=graph_data.y.size(0))
            self._log_runtime_status(
                stage="contrast_val_skip",
                batch_idx=batch_idx,
                graph_data=graph_data,
                loss=dummy_loss,
            )
            return dummy_loss

        self.log("val_loss", loss, prog_bar=True, batch_size=graph_data.y.size(0), sync_dist=True)
        self._log_runtime_status(
            stage="contrast_val_fast",
            batch_idx=batch_idx,
            graph_data=graph_data,
            loss=loss,
        )
        return loss

    def configure_optimizers(self):
        optimizer = AdamW(self.parameters(), lr=self.lr)

        return optimizer

class VulDetectionSystem(pl.LightningModule):
    def __init__(self, pretrained_path, model_args, lr):
        super().__init__()
        self.save_hyperparameters()
        if not os.path.exists(pretrained_path):
            raise FileNotFoundError(f"Pretrained checkpoint {pretrained_path} not found")

        self.model = VulDetectionModel(pretrained_path, model_args)
        self.lr = lr

        # Binary cross entropy as described in the paper.  The model returns logits.
        self.criterion = nn.BCEWithLogitsLoss()
        self.decision_threshold = 0.5

        self.train_metrics = MetricCollection({
            "acc": Accuracy(task="binary"),
            "prec": Precision(task="binary"),
            "rec": Recall(task="binary"),
            "f1": F1Score(task="binary")
        })
        self.val_metrics = MetricCollection({
            "acc": Accuracy(task="binary"),
            "prec": Precision(task="binary"),
            "rec": Recall(task="binary"),
            "f1": F1Score(task="binary")
        })
        self.test_metrics = MetricCollection({
            "acc": Accuracy(task="binary"),
            "prec": Precision(task="binary"),
            "rec": Recall(task="binary"),
            "f1": F1Score(task="binary")
        })

    def forward(self, graph_data):
        return self.model(graph_data)

    def _log_epoch_metrics(self, metrics, prefix):
        """Dedicated to recording epoch-level indicators"""
        for name, value in metrics.items():
            self.log(f"{prefix}_{name}", value,
                    prog_bar=True,
                    sync_dist=True,
                    on_step=False,
                    on_epoch=True)

    def training_step(self, batch, batch_idx):
        labels = batch.y.float()
        outputs = self(batch)

        loss = self.criterion(outputs, labels)
        self.log('train_loss', loss, prog_bar=True, batch_size=labels.size(0), sync_dist=True)

        train_probs = torch.sigmoid(outputs)
        train_preds = (train_probs > self.decision_threshold).float()
        self.train_metrics.update(train_preds, labels)

        return loss

    def on_train_epoch_end(self):
        # Calculate and record training metrics
        metrics = self.train_metrics.compute()
        self._log_epoch_metrics(metrics, "train")
        self.train_metrics.reset()

    def validation_step(self, batch, batch_idx):
        labels = batch.y.float()
        outputs = self(batch)

        loss = self.criterion(outputs, labels)
        self.log('val_loss', loss, prog_bar=True,
                 batch_size=labels.size(0), sync_dist=True)

        val_probs = torch.sigmoid(outputs)
        val_preds = (val_probs > self.decision_threshold).float()
        self.val_metrics.update(val_preds, labels)

        return loss

    def on_validation_epoch_end(self):
        if self.trainer.sanity_checking:
            return

        metrics = self.val_metrics.compute()
        self._log_epoch_metrics(metrics, "val")
        self.val_metrics.reset()

    def test_step(self, batch, batch_idx):
        labels = batch.y.float()
        outputs = self(batch)

        loss = self.criterion(outputs, labels)
        self.log('test_loss', loss, prog_bar=True, batch_size=labels.size(0), sync_dist=True)

        test_probs = torch.sigmoid(outputs)
        test_preds = (test_probs > self.decision_threshold).float()
        self.test_metrics.update(test_preds, labels)

    def on_test_epoch_end(self):
        metrics = self.test_metrics.compute()
        self._log_epoch_metrics(metrics, "test")
        self.test_metrics.reset()

    def configure_optimizers(self):
        # Hierarchical configuration
        optimizer = torch.optim.AdamW([
            {"params": self.model.pretrained_model.parameters(), "lr": self.lr * 0.1},
            {"params": self.model.classifier.parameters(), "lr": self.lr}
        ], weight_decay=1e-4)

        scheduler = {
            "scheduler": torch.optim.lr_scheduler.CyclicLR(
                optimizer,
                base_lr=self.lr * 0.01,
                max_lr=self.lr,
                step_size_up=500,
                cycle_momentum=False
            ),
            "interval": "step"
        }

        return {"optimizer": optimizer, "lr_scheduler": scheduler}