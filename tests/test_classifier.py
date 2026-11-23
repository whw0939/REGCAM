from pathlib import Path

import pytest
import torch

pytest.importorskip("torch_geometric")
from src.regcam.data_preprocessing import DatasetBuilder
from src.regcam.data_loading import GlobalDataModule

ROOT = Path(__file__).resolve().parents[1]


def test_classification_batch_is_independent_of_region_labels():
    sample = ROOT / "data/sample"
    source = sorted((sample / "c").glob("*.c"))[0]
    builder = DatasetBuilder(
        c_dir=str(sample / "c"),
        js_dir=str(sample / "joern_json"),
        vul_lines_path=str(sample / "vul_lines.json"),
        w2v_path=str(ROOT / "checkpoints/word2vec/sample/sample_wordvectors.kv"),
    )
    labels = builder._load_vulnerable_lines()
    graph = builder.prepare_torch_graph(
        str(sample / "joern_json" / (source.stem + ".json")),
        str(source), builder.extract_vulnerable_lines(labels, source.name),
    )
    module = GlobalDataModule.__new__(GlobalDataModule)
    module.emb_dim = 128
    module.num_pretrain_regions = 3
    first = module._classification_collate([graph])
    assert not hasattr(first, "region_score")
    assert first.node_index_lists.shape[1] == len(graph.node_index_lists)
    graph.region_score = graph.region_score.flip(0) + 1
    graph.score_sorted_region_indices = graph.score_sorted_region_indices.flip(0)
    second = module._classification_collate([graph])
    assert not hasattr(second, "region_score")
    for key in ("node_index_lists", "region_line_numbers_lists", "global_code_embeddings"):
        assert torch.equal(getattr(first, key), getattr(second, key))
