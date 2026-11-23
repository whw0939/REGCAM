import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("torch_geometric")
from torch_geometric.data import Data

from src.regcam.data_loading import GlobalDataModule
from src.regcam.model import RegionAwareModel


ROOT = Path(__file__).resolve().parents[1]


class IdentityGraph(nn.Module):
    def forward(self, graph_data):
        return graph_data.ast_x


class IdentitySemantic(nn.Module):
    def forward(self, embeddings, src_key_padding_mask=None):
        return embeddings


def make_model(model_type=RegionAwareModel):
    model = model_type(SimpleNamespace(input_dim=4, hidden_dim=4))
    model.Global_Graph_Encoder = IdentityGraph()
    model.global_semantic_encoder = IdentitySemantic()
    return model.eval()


def make_sample(name, values, regions):
    global_emb = torch.tensor([[float(x), 0.0, 0.0, 0.0] for x in values])
    ast_x = torch.ones((3, 4))
    nodes = [torch.tensor([line - 1 for line in lines], dtype=torch.long) for lines in regions]
    code = [global_emb[idx] if idx.numel() else torch.zeros((1, 4)) for idx in nodes]
    features = [ast_x[idx] for idx in nodes]
    empty_edges = torch.empty((2, 0), dtype=torch.long)
    return Data(
        ast_x=ast_x,
        ast_edge_index=empty_edges,
        rest_ast_edge_index=empty_edges,
        all_edges_to_remove_list=[empty_edges],
        node_index_lists=nodes,
        region_line_numbers_lists=[torch.tensor(lines, dtype=torch.long) for lines in regions],
        region_features=features,
        region_edges=[empty_edges for _ in regions],
        region_code_embeddings_lists=code,
        region_semantic_emb=torch.stack([x.mean(dim=0) for x in code]),
        region_structural_emb=torch.stack([x.mean(dim=0) if x.numel() else torch.zeros(4) for x in features]),
        global_code_embedding=global_emb,
        region_score=torch.ones(len(regions)),
        score_sorted_region_indices=torch.arange(len(regions)),
        node_line_numbers=torch.tensor([1, 2, 3]),
        vul_lines=torch.tensor([1, 3]),
        y=torch.tensor([1]),
        file_name=name,
    )


def make_main_loader():
    loader = GlobalDataModule.__new__(GlobalDataModule)
    loader.emb_dim = 4
    loader.num_pretrain_regions = 5
    loader.pretrain_region_selection = "sequential"
    loader.max_pairs_per_type = 8
    loader.drop_zero_zero_pos = True
    return loader


def samples():
    return [
        make_sample("a", [11, 23, 37], [[1], [2], [3], [1, 3], []]),
        make_sample("b", [101, 205, 307], [[1], [2], [3], [1, 3]]),
    ]


def test_source_line_conversion_preserves_cache_and_padding():
    loader = make_main_loader()
    original = [torch.tensor([1, 2, 3, 0, -1, -2, 99])]
    before = original[0].clone()
    result = loader._process_regions(
        nodes=[torch.tensor([0])], lines=original, scores=torch.tensor([1.0]),
        region_features=[torch.ones((1, 4))], offset=0,
        num_regions=2, max_nodes=1, max_lines=8, d=4,
    )
    assert result["lines"].tolist() == [[0, 1, 2, -1, -1, -1, 98, -1], [-1] * 8]
    assert torch.equal(original[0], before)


def test_direct_extractor_masks_all_invalid_indices():
    model = make_model()
    encoded = torch.tensor([[[11.0], [23.0], [37.0]], [[101.0], [205.0], [307.0]]])
    indices = torch.tensor([
        [0, -1], [1, -1], [2, -1], [0, 2],
        [-1, -1], [-2, -1], [3, 99], [0, -10], [2, -1],
    ])
    batch_ids = torch.tensor([0] * 8 + [1])
    actual = model.extract_global_semantic_features(encoded, indices, batch_ids).flatten()
    assert torch.allclose(actual, torch.tensor([11., 23., 37., 24., 0., 0., 0., 11., 307.]))


def test_main_classification_and_pretraining_extract_correct_lines():
    graphs = samples()
    loader = make_main_loader()
    model = make_model()
    expected = torch.tensor([[11., 23., 37., 24., 0.], [101., 205., 307., 204., 0.]])
    batches = [
        loader._classification_collate(graphs),
        loader._contrastive_collate(graphs)["graph_data"],
    ]
    for batch in batches:
        assert batch.region_line_numbers_lists[0].tolist() == [[0, -1], [1, -1], [2, -1], [0, 2], [-1, -1]]
        assert batch.region_line_numbers_lists[1, 4].tolist() == [-1, -1]
        _, _, _, semantic = model.encode_regions(batch)
        assert torch.allclose(semantic[:, :, 0], expected)
    assert torch.equal(batches[0].region_line_numbers_lists, batches[1].region_line_numbers_lists)
    assert [x.tolist() for x in graphs[0].region_line_numbers_lists] == [[1], [2], [3], [1, 3], []]


def test_weak_scores_do_not_change_classification_prediction_input():
    graphs = samples()
    loader = make_main_loader()
    model = make_model()
    first = loader._classification_collate(graphs)
    for graph in graphs:
        graph.region_score = graph.region_score.flip(0) + 10
        graph.score_sorted_region_indices = graph.score_sorted_region_indices.flip(0)
    second = loader._classification_collate(graphs)
    assert not hasattr(first, "region_score") and not hasattr(second, "region_score")
    for name in (
        "node_index_lists", "region_line_numbers_lists", "global_code_embeddings",
        "region_code_embeddings", "region_semantic_emb", "region_structural_emb",
    ):
        assert torch.equal(getattr(first, name), getattr(second, name))
    with torch.no_grad():
        for a, b in zip(model.encode_regions(first), model.encode_regions(second)):
            assert torch.equal(a, b)


def test_rq2_function_and_line_conversions_remain_correct():
    def load_module(name, relative):
        spec = importlib.util.spec_from_file_location(name, ROOT / relative)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    rq_data = load_module("rq2_line_test_data", "rq2_variants/controlled_framework/data_loading.py")
    rq_model = load_module("rq2_line_test_model", "rq2_variants/controlled_framework/model.py")
    model = make_model(rq_model.RegionAwareModel)
    graphs = samples()
    for granularity, expected in (
        ("function", torch.tensor([[(11 + 23 + 37) / 3], [(101 + 205 + 307) / 3]])),
        ("line", torch.tensor([[11., 23., 37.], [101., 205., 307.]])),
    ):
        loader = rq_data.GlobalDataModule.__new__(rq_data.GlobalDataModule)
        loader.emb_dim = 4
        loader.granularity = granularity
        loader.num_pretrain_units = 3
        loader.pretrain_unit_selection = "sequential"
        loader.max_pairs_per_type = 8
        loader.drop_zero_zero_pos = True
        for batch in (
            loader._classification_collate(graphs),
            loader._contrastive_collate(graphs)["graph_data"],
        ):
            _, _, _, semantic = model.encode_regions(batch)
            assert torch.allclose(semantic[:, :, 0], expected)
            if granularity == "line":
                assert batch.region_line_numbers_lists[:, :, 0].tolist() == [[0, 1, 2], [0, 1, 2]]
            else:
                assert batch.region_line_numbers_lists[:, 0, :].tolist() == [[0, 1, 2], [0, 1, 2]]
