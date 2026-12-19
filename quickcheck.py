"""Offline, randomly initialized depth module check. No scan or checkpoint required."""
import argparse
import json
import platform
import time
import sys

import torch
from torch import nn
from villa_stem import SpatialDepthFusion


class SampleStem(nn.Module):
    """Reader 3 depth operations on simulated inputs, with random parameters."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(1, 16, 3, padding=1, bias=False),
            nn.InstanceNorm3d(16, affine=True), nn.LeakyReLU(.01),
            nn.Conv3d(16, 16, 3, padding=1, bias=False),
            nn.InstanceNorm3d(16, affine=True), nn.LeakyReLU(.01),
        )
        self.attention_logits = nn.Conv3d(16, 1, 1)

    def forward(self, x):
        features = self.features(x)
        weights = self.attention_logits(features).softmax(2)
        return torch.cat(((weights * features).sum(2), features.amax(2)), 1)


@torch.inference_mode()
def compare(device, size):
    torch.manual_seed(151)
    direct = SampleStem().eval().to(device)
    adapter = SpatialDepthFusion(direct).eval()
    sync = {"mps": torch.mps.synchronize, "cuda": torch.cuda.synchronize,
            "cpu": lambda: None}[device]
    times = {"direct": [], "adapter": []}
    worst = 0.
    for i in range(5):
        x = torch.randn(1, 1, 17, size, size).to(device)
        paths = [("direct", direct), ("adapter", adapter)]
        outputs = {}
        for label, model in paths[::1 if i % 2 else -1]:
            sync()
            start = time.perf_counter()
            result = model(x)
            sync()
            if i:
                times[label].append(time.perf_counter() - start)
            outputs[label] = result.cpu()
        error = (outputs["direct"] - outputs["adapter"]).abs().max().item()
        if not error <= 1e-4:
            raise RuntimeError(f"Feature difference {error} exceeded 0.0001")
        worst = max(worst, error)
    return dict(test="synthetic depth module only", device=device, torch=torch.__version__,
                system=platform.system(), architecture=platform.machine(),
                python=platform.python_version(), size=size, max_abs=worst, seconds=times,
                ratio=sum(times["direct"]) / sum(times["adapter"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cpu", action="store_true", help="Small CPU correctness check")
    group.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--size", type=int, choices=[64, 128, 256, 384])
    args = parser.parse_args()
    device = "cpu" if args.cpu else args.device
    if device == "auto":
        device = ("mps" if torch.backends.mps.is_available() else
                  "cuda" if torch.cuda.is_available() else "cpu")
    if device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS unavailable")
    if device == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA unavailable")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)
    size = args.size or (64 if device == "cpu" else 384)
    print(f"Running synthetic {size} x {size} on {device}", file=sys.stderr)
    print(json.dumps(compare(device, size), indent=2))
