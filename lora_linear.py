import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with one or more LoRA adapters.

    Only one adapter is active at a time, meaning its A and B matrices are
    the ones used in the forward pass when nothing is merged. An adapter
    can also be merged into the frozen weight for inference, in which case
    the forward pass is just a plain nn.Linear call with no LoRA overhead.
    Only one adapter can be merged at once, since merge is in-place
    arithmetic on the shared base weight.
    """

    def __init__(self, base_layer: nn.Linear, r: int, alpha: int, adapter_name: str = "default"):
        super().__init__()
        self.base_layer = base_layer
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features

        # one A/B pair per adapter, keyed by name
        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        self.r = {}
        self.alpha = {}

        self.active_adapter = None   # whose A/B gets used in forward, when unmerged
        self.merged_adapter = None   # whose update is currently folded into base_layer.weight

        self.add_adapter(adapter_name, r, alpha)
        self.set_adapter(adapter_name)

    def add_adapter(self, name: str, r: int, alpha: int):
        """Create a new adapter. A is small random Gaussian, B is zero, so
        a freshly added adapter contributes nothing until it is trained,
        same as the paper's initialization (Section 4.1)."""
        if name in self.lora_A:
            raise ValueError(f"adapter '{name}' already exists")

        A = nn.Parameter(torch.randn(r, self.in_features) * 0.01)
        B = nn.Parameter(torch.zeros(self.out_features, r))

        self.lora_A[name] = A
        self.lora_B[name] = B
        self.r[name] = r
        self.alpha[name] = alpha

    def set_adapter(self, name: str):
        """Switch which adapter's A/B is read in the forward pass. Cheap,
        just changes which tensors get used, nothing is copied."""
        if name not in self.lora_A:
            raise ValueError(f"adapter '{name}' does not exist, call add_adapter first")
        self.active_adapter = name

    def _delta_weight(self, name: str):
        """The B @ A update for one adapter, scaled by alpha / r, same
        shape as base_layer.weight."""
        scaling = self.alpha[name] / self.r[name]
        return self.lora_B[name] @ self.lora_A[name] * scaling

    def merge(self, name: str = None):
        """Fold one adapter's update into the frozen weight in place.
        Only one adapter can be merged at a time."""
        name = name or self.active_adapter
        if self.merged_adapter is not None:
            raise RuntimeError(f"adapter '{self.merged_adapter}' is already merged, call unmerge() first")
        with torch.no_grad():
            self.base_layer.weight += self._delta_weight(name)
        self.merged_adapter = name

    def unmerge(self):
        """Undo merge(), subtracting the merged adapter back out so
        base_layer.weight returns to the original pretrained weight."""
        if self.merged_adapter is None:
            raise RuntimeError("no adapter is currently merged")
        with torch.no_grad():
            self.base_layer.weight -= self._delta_weight(self.merged_adapter)
        self.merged_adapter = None

    def switch_adapter(self, name: str):
        """Task switching: unmerge whatever's currently merged, merge the
        requested adapter instead, and make it active. We only ever move
        these small matrices around, never the frozen weight's gradient
        or optimizer state, which is the cost saving the paper describes."""
        if self.merged_adapter is not None:
            self.unmerge()
        self.merge(name)
        self.set_adapter(name)

    def forward(self, x):
        base_out = self.base_layer(x)
        if self.merged_adapter is not None:
            # the active adapter's update is already folded into base_layer.weight
            return base_out

        A = self.lora_A[self.active_adapter]
        B = self.lora_B[self.active_adapter]
        scaling = self.alpha[self.active_adapter] / self.r[self.active_adapter]
        lora_out = (x @ A.T) @ B.T
        return base_out + lora_out * scaling