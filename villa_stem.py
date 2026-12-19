"""Opt-in FP32 adapter for villa's Reader 3 depth stem. No global patches."""
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F


class SpatialDepthFusion(nn.Module):
    """Use depth as the Conv2d batch dimension within each independent field."""

    def __init__(self, stem: nn.Module):
        super().__init__()
        self.features = stem.features
        self.attention_logits = stem.attention_logits

    @staticmethod
    def _normalize(x: torch.Tensor, norm: nn.InstanceNorm3d) -> torch.Tensor:
        # Compute instance statistics over D,H,W without transposing the volume.
        var, mean = torch.var_mean(x, dim=(0, 2, 3), unbiased=False)
        scale = norm.weight * torch.rsqrt(var + norm.eps)
        shift = norm.bias - mean * scale
        return x * scale.view(1, -1, 1, 1) + shift.view(1, -1, 1, 1)

    def _field(self, x: torch.Tensor) -> torch.Tensor:
        first, norm1, act1, second, norm2, act2 = self.features
        # The first convolution has one input channel. Group adjacent planes
        # into three channels with zero padding at the two physical edges.
        planes = F.pad(x, (0, 0, 0, 0, 1, 1)).unfold(0, 3, 1).movedim(-1, 1)
        h = F.conv2d(planes.contiguous(), first.weight[:, 0].contiguous(), padding=1)
        # Normalize over D,H,W together, just as in the original stem.
        h = act1(self._normalize(h, norm1))
        # Shift only along the depth axis. Never mix the last plane of
        # one input with the first plane of the next.
        left, mid, right = (w.contiguous() for w in second.weight.unbind(2))
        y = F.conv2d(h, mid, padding=1)
        y[1:] += F.conv2d(h[:-1], left, padding=1)
        y[:-1] += F.conv2d(h[1:], right, padding=1)
        y = act2(self._normalize(y, norm2))
        attention = self.attention_logits
        logits = F.conv2d(y, attention.weight[:, :, 0], attention.bias)
        weights = logits.float().softmax(dim=0).to(y.dtype)
        return torch.cat(((y * weights).sum(0), y.amax(0)), dim=0)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Spatial depth fusion is for inference only")
        if image.dtype != torch.float32 or torch.is_autocast_enabled(image.device.type):
            raise ValueError("Use float32 inputs with autocast off")
        if image.ndim != 5 or image.shape[1:3] != (1, 17) or not image.shape[0]:
            raise ValueError("Expected nonempty Reader 3 inputs shaped [B, 1, 17, H, W]")
        return torch.stack([self._field(sample[0]) for sample in image])


def _validate(model):
    if type(model).__name__ != "Local3DStem2DUNet" or model.input_depth != 17:
        raise ValueError("Expected the 17-plane Reader 3 network")
    stem = model.depth_fusion
    if model.training or type(stem).__name__ != "LocalDepthFusionStem" or stem.training:
        raise ValueError("Expected the original Reader 3 stem in eval mode")
    if any(p.dtype != torch.float32 for p in stem.parameters()):
        raise ValueError("Expected FP32 parameters")
    first, n1, a1, second, n2, a2 = stem.features
    for conv, shape, pad in [(first, (16, 1, 3, 3, 3), 1),
                             (second, (16, 16, 3, 3, 3), 1),
                             (stem.attention_logits, (1, 16, 1, 1, 1), 0)]:
        if (type(conv) is not nn.Conv3d or tuple(conv.weight.shape) != shape
                or conv.padding != (pad,) * 3 or conv.padding_mode != "zeros"
                or conv.stride != (1,) * 3 or conv.dilation != (1,) * 3
                or conv.groups != 1 or (pad and conv.bias is not None)):
            raise ValueError("Unexpected convolution layout")
    for norm, act in [(n1, a1), (n2, a2)]:
        if (type(norm) is not nn.InstanceNorm3d or not norm.affine
                or norm.track_running_stats or type(act) is not nn.LeakyReLU):
            raise ValueError("Unexpected normalization or activation")


@contextmanager
def spatial_depth(model):
    """Temporarily replace depth fusion on a dedicated, uncompiled eval model."""
    _validate(model)
    original = model.depth_fusion
    model.depth_fusion = SpatialDepthFusion(original).eval()
    try:
        yield model
    finally:
        model.depth_fusion = original
