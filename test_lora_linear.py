"""
Tests for LoRALinear, step 4 of the LoRA project.

Covers:
1. merged and unmerged forward passes give the same output
2. unmerging restores the original base weight
3. only A and B (per adapter) are trainable, everything else is frozen
4. trainable parameter count is reported correctly
5. a classification head sitting outside LoRALinear stays trainable
   and gets counted, since the real model always has one
6. multi-adapter switching: different adapters give different outputs,
   switching back gives the same output as before
7. merging twice without unmerging first raises an error
"""

import torch
import torch.nn as nn

from lora_linear import LoRALinear


def count_trainable_params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def make_layer(in_features=16, out_features=8, r=4, alpha=8):
    base = nn.Linear(in_features, out_features)
    return LoRALinear(base, r=r, alpha=alpha)


def test_merge_matches_unmerged_output():
    torch.manual_seed(0)
    layer = make_layer()
    # a freshly initialized B is all zeros, which would make this test
    # trivially pass even if merge() were broken, so give it real weights
    with torch.no_grad():
        layer.lora_B["default"].copy_(torch.randn_like(layer.lora_B["default"]))

    x = torch.randn(5, layer.in_features)

    unmerged_out = layer(x)
    layer.merge()
    merged_out = layer(x)

    assert torch.allclose(unmerged_out, merged_out, atol=1e-5)


def test_unmerge_restores_base_weight():
    torch.manual_seed(0)
    layer = make_layer()
    with torch.no_grad():
        layer.lora_B["default"].copy_(torch.randn_like(layer.lora_B["default"]))

    original_weight = layer.base_layer.weight.clone()

    layer.merge()
    layer.unmerge()

    # floating point round trip, not exact, so allclose not equal
    assert torch.allclose(layer.base_layer.weight, original_weight, atol=1e-6)


def test_only_lora_params_are_trainable():
    layer = make_layer()

    for name, param in layer.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            assert param.requires_grad, f"{name} should be trainable"
        else:
            assert not param.requires_grad, f"{name} should be frozen"


def test_trainable_param_count():
    in_features, out_features, r = 16, 8, 4
    layer = make_layer(in_features=in_features, out_features=out_features, r=r)

    expected = r * in_features + out_features * r  # A + B
    actual = count_trainable_params(layer)

    assert actual == expected


def test_classification_head_is_trainable_and_counted():
    # the real model always has a classification head sitting outside any
    # LoRALinear, make sure a plain nn.Linear head stays trainable and gets
    # counted, nothing about LoRALinear should accidentally freeze it
    layer = make_layer()
    head = nn.Linear(8, 3)

    model = nn.ModuleDict({"backbone": layer, "head": head})

    head_params = sum(p.numel() for p in head.parameters() if p.requires_grad)
    total_trainable = count_trainable_params(model)

    assert head_params > 0
    assert total_trainable == count_trainable_params(layer) + head_params


def test_multi_adapter_switching():
    torch.manual_seed(0)
    layer = make_layer()

    # second adapter with a different rank, to prove adapters are independent
    layer.add_adapter("task_b", r=2, alpha=4)
    with torch.no_grad():
        layer.lora_B["default"].copy_(torch.randn_like(layer.lora_B["default"]))
        layer.lora_B["task_b"].copy_(torch.randn_like(layer.lora_B["task_b"]))

    x = torch.randn(5, layer.in_features)

    out_default_unmerged = layer(x)

    layer.switch_adapter("default")
    out_default_merged = layer(x)
    assert torch.allclose(out_default_unmerged, out_default_merged, atol=1e-5)

    layer.switch_adapter("task_b")
    out_task_b_merged = layer(x)
    # different adapter, different weights, output should actually differ
    assert not torch.allclose(out_default_merged, out_task_b_merged, atol=1e-4)

    # switch back to default, should match the earlier merged output again
    layer.switch_adapter("default")
    out_default_again = layer(x)
    assert torch.allclose(out_default_merged, out_default_again, atol=1e-5)


def test_cannot_merge_twice_without_unmerging():
    layer = make_layer()
    layer.merge()
    try:
        layer.merge()
        assert False, "expected a RuntimeError when merging twice"
    except RuntimeError:
        pass


if __name__ == "__main__":
    # quick manual run in case pytest isn't installed yet
    test_functions = [obj for name, obj in list(globals().items()) if name.startswith("test_")]
    for fn in test_functions:
        fn()
        print(f"{fn.__name__}: passed")
    print("\nall tests passed")