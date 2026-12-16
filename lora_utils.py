"""
Utilities for applying our from-scratch LoRALinear to Qwen2 attention layers.
"""

import torch.nn as nn

from lora_linear import LoRALinear


def apply_lora(model, target_modules, r, alpha):
    """Freeze the whole model, then wrap every submodule named in
    target_modules (e.g. q_proj, v_proj) with a LoRALinear adapter.

    Matches the paper's setup (Section 4.2): only certain attention
    projections get LoRA, everything else stays frozen. The classification
    head is not touched here, it gets unfrozen separately since its name
    (score) is never in target_modules.
    """
    for param in model.parameters():
        param.requires_grad = False

    for module in model.modules():
        for child_name, child in list(module.named_children()):
            if child_name in target_modules and isinstance(child, nn.Linear):
                wrapped = LoRALinear(child, r=r, alpha=alpha)
                setattr(module, child_name, wrapped)

    return model


def count_trainable_parameters(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total