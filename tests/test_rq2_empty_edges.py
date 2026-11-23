import json

import pytest
import torch
from nltk.tokenize import RegexpTokenizer
from torch.utils.data import DataLoader

pytest.importorskip("torch_geometric")

from rq2_variants.controlled_framework.data_loading import GlobalDataModule
from rq2_variants.controlled_framework.data_preprocessing import DatasetBuilder


def make_graph(tmp_path, name, edges, empty_removed_stage=False):
    c_path = tmp_path / f"{name}.c"
    json_path = tmp_path / f"{name}_0.json"
    c_path.write_text("int sample(void) {\n    return 0;\n}\n")
    nodes = [
        {"id": i, "_label": "CALL", "lineNumber": min(i, 3), "code": "sample"}
        for i in range(1, 6)
    ]
    json_path.write_text(json.dumps({"ast_nodes": nodes, "ast_edges": edges}))
    builder = DatasetBuilder.__new__(DatasetBuilder)
    builder.tokenizer = RegexpTokenizer(r"\w+")
    builder.word_vectors = {}
    builder.embedding_size = 4
    builder.max_saved_regions = 0
    builder.region_mode = "ast"
    if empty_removed_stage:
        builder.normalized_edges = lambda nodes, edges: [[]]
    return builder.prepare_torch_graph(str(json_path), str(c_path), [], label=0)


def test_rq2_empty_ast_edges_reach_dataloader(tmp_path):
    graph = make_graph(tmp_path, "empty", [])
    for edge_index in (graph.ast_edge_index, graph.rest_ast_edge_index):
        assert edge_index.shape == (2, 0)
        assert edge_index.dtype == torch.long
    loader = GlobalDataModule.__new__(GlobalDataModule)
    loader.granularity = "function"
    loader.emb_dim = 4
    batch = next(iter(DataLoader([graph], batch_size=1, collate_fn=loader._classification_collate)))
    assert batch.ast_edge_index.shape == (2, 0)
    assert batch.ast_edge_index.dtype == torch.long


def test_rq2_nonempty_ast_and_removed_edges(tmp_path):
    graph = make_graph(tmp_path, "connected", [[1, 2], [1, 3], [4, 5]])
    assert graph.ast_edge_index.shape == (2, 1)
    assert graph.ast_edge_index.dtype == torch.long
    assert graph.rest_ast_edge_index.shape == (2, 0)
    assert graph.rest_ast_edge_index.dtype == torch.long
    assert len(graph.all_edges_to_remove_list) == 1
    assert graph.all_edges_to_remove_list[0].shape == (2, 1)
    assert graph.all_edges_to_remove_list[0].dtype == torch.long


def test_rq2_empty_removed_edge_stage(tmp_path):
    graph = make_graph(tmp_path, "empty_stage", [], empty_removed_stage=True)
    assert len(graph.all_edges_to_remove_list) == 1
    assert graph.all_edges_to_remove_list[0].shape == (2, 0)
    assert graph.all_edges_to_remove_list[0].dtype == torch.long
