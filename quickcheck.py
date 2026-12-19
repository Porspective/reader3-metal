"""Offline, randomly initialized depth module check. No scan or checkpoint required."""
import argparse
import json
import platform
import time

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
    sync = torch.mps.synchronize if device == "mps" else lambda: None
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
                system=platform.system(), size=size, max_abs=worst, seconds=times,
                ratio=sum(times["direct"]) / sum(times["adapter"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="Small CPU correctness check")
    args = parser.parse_args()
    if not args.cpu and not torch.backends.mps.is_available():
        parser.error("Apple MPS unavailable. Use --cpu for a small correctness check.")
    torch.set_num_threads(2)
    print(json.dumps(compare("cpu", 64) if args.cpu else compare("mps", 384), indent=2))
