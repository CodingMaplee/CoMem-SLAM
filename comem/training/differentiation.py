"""Represent genuinely constant examples as zero gradients without dropping them."""

import torch


def loss_with_expected_zero_gradient(loss, module, *, expected_constant=False):
    """Keep the scalar value and scheduled optimizer step for bypassed examples.

    A cold-start memory reader returns frozen current features unchanged. Its
    objective is constant with respect to the adapter, so its derivative is zero.
    Unexpected detached objectives still raise instead of hiding a training bug.
    """
    if loss.requires_grad:
        return loss
    if not expected_constant:
        raise RuntimeError('Unexpected detached training loss outside the cold-start bypass')
    parameters = [p for p in module.parameters() if p.requires_grad]
    if not parameters:
        raise RuntimeError('No trainable parameters for a scheduled optimizer step')
    zero = sum((p.sum()*0 for p in parameters), torch.zeros((), device=loss.device, dtype=loss.dtype))
    return loss+zero
