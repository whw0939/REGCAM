import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("torch_geometric")
from src.regcam.training import HierContrastiveLoss


def test_fused_contrastive_and_relevance_objective():
    objective = HierContrastiveLoss(model_args=None, margin=0.3)
    output = {
        "contrast_emb": torch.tensor([[1., 0.], [0., 1.]], requires_grad=True),
        "pred_scores": torch.tensor([0.4, 0.6], requires_grad=True),
        "region_score": torch.tensor([0.5, 0.0]),
        "score_sup_mask": torch.tensor([True, True]),
    }
    pairs = {"intra_pos": (torch.tensor([0]), torch.tensor([1]))}
    loss = objective.forward_indexed(output, pairs, None)
    expected = 1 + F.mse_loss(output["pred_scores"], output["region_score"])
    assert torch.allclose(loss, expected)
    loss.backward()
    assert output["contrast_emb"].grad is not None
