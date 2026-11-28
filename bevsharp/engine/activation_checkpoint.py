"""Reduce activation memory for the 0.4 m preset."""
from contextlib import contextmanager, nullcontext

import torch
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.checkpoint import checkpoint


def _checkpoint_forward(module):
    original_forward = module.forward
    norms = tuple(layer for layer in module.modules() if isinstance(layer, _BatchNorm))

    @contextmanager
    def preserve_batchnorm():
        # The first forward has already updated running statistics. Discard
        # any additional updates made during backward recomputation.
        snapshots = [(layer, name, value.detach().clone()) for layer in norms
                     for name, value in layer.named_buffers(recurse=False)
                     if name in ('running_mean', 'running_var', 'num_batches_tracked')]
        try:
            yield
        finally:
            with torch.no_grad():
                for layer, name, snapshot in snapshots:
                    getattr(layer, name).copy_(snapshot)

    def forward(x):
        if not module.training:
            return original_forward(x)
        return checkpoint(original_forward, x, use_reentrant=False,
                          context_fn=lambda: (nullcontext(), preserve_batchnorm()))

    # Keep the module tree (including parameter and checkpoint keys) intact.
    module.forward = forward


def enable_activation_checkpointing(detector):
    for module in (*detector.head.task_heads, detector.backbone.img_backbone.layer1):
        _checkpoint_forward(module)
