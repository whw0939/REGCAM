from collections import defaultdict

import pytest

pytest.importorskip("torch_geometric")
from src.regcam.data_preprocessing import DatasetBuilder


def test_ast_partition_and_boundaries():
    nodes = [
        {"id": 1, "_label": "METHOD", "lineNumber": 1},
        {"id": 2, "_label": "BLOCK", "lineNumber": 1},
        {"id": 3, "_label": "CALL", "lineNumber": 2},
        {"id": 4, "_label": "CONTROL_STRUCTURE", "lineNumber": 3},
        {"id": 5, "_label": "BLOCK", "lineNumber": 3},
        {"id": 6, "_label": "CALL", "lineNumber": 4},
        {"id": 7, "_label": "BLOCK", "lineNumber": 5},
        {"id": 8, "_label": "CALL", "lineNumber": 6},
        {"id": 9, "_label": "CALL", "lineNumber": 7},
    ]
    edges = [(1, 2), (2, 3), (2, 4), (2, 9), (4, 5), (4, 7), (5, 6), (7, 8)]
    children = defaultdict(list)
    for a, b in edges:
        children[a].append(b)
    builder = DatasetBuilder.__new__(DatasetBuilder)
    regions = builder.build_regions_by_ast(nodes, {n["id"]: n for n in nodes}, children)
    groups = [r["nodes"] for r in regions]
    assert sorted(i for group in groups for i in group) == list(range(1, 10))
    assert not any(3 in g and 9 in g for g in groups)


def test_bounded_preservation_is_label_independent():
    builder = DatasetBuilder.__new__(DatasetBuilder)
    a = [{"nodes": [i], "score": i % 3} for i in range(20)]
    b = [{"nodes": [i], "score": 20 - i} for i in range(20)]
    assert [r["nodes"] for r in builder._select_saved_regions(a, 5)] == [r["nodes"] for r in builder._select_saved_regions(b, 5)]
    assert len(builder._select_saved_regions(a, 0)) == 20
