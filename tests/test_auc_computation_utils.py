from __future__ import annotations

import torch

from cpgpt.model.cpgpt_module import _prepare_binary_auc_inputs


def test_prepare_binary_auc_inputs_keeps_one_dim_for_single_sample() -> None:
    pred_logits = torch.tensor([[0.0]])
    targets = torch.tensor([[1.0]])

    pred_probs, clean_targets = _prepare_binary_auc_inputs(pred_logits, targets)

    assert pred_probs.shape == (1,)
    assert clean_targets.shape == (1,)
    assert clean_targets.dtype == torch.long
    assert torch.allclose(pred_probs, torch.tensor([0.5]))
    assert torch.equal(clean_targets, torch.tensor([1]))


def test_prepare_binary_auc_inputs_filters_non_finite_and_non_binary_targets() -> None:
    pred_logits = torch.tensor([[0.0], [1.0], [float("nan")], [2.0]])
    targets = torch.tensor([[1.0], [2.0], [0.0], [float("inf")]])

    pred_probs, clean_targets = _prepare_binary_auc_inputs(pred_logits, targets)

    # Keep only first row: finite prediction + binary target.
    assert pred_probs.shape == (1,)
    assert clean_targets.shape == (1,)
    assert torch.equal(clean_targets, torch.tensor([1]))
