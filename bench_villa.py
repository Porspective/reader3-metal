"""Benchmark villa's depth stem in isolation on one registered 17-plane .npy field."""
import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
from field import normalize
from reader3_mps import WEIGHTS
from villa_stem import spatial_depth
import hashlib
import importlib.util


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path, help="Trusted local ScrollPrize/villa checkout")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("stack", type=Path)
    args = p.parse_args()
    path = args.checkout / "vesuvius/src/vesuvius/ink_detection/models/hybrid_3d2d.py"
    spec = importlib.util.spec_from_file_location("villa_hybrid", path)
    hybrid = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hybrid)
    with args.checkpoint.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHTS:
            raise ValueError("Expected the original Reader 3 weights")
    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS required")
    torch.set_num_threads(2)
    state = torch.load(args.checkpoint, weights_only=True, mmap=True, map_location="cpu")["model"]
    m = hybrid.Local3DStem2DUNet(torch.nn.Identity(), input_depth=17)
    m.load_state_dict({k: v for k, v in state.items() if k.startswith("depth_fusion.")}, strict=True)
    m = m.eval().to("mps")
    stack = np.load(args.stack, mmap_mode="r", allow_pickle=False)
    rows = []
    for rev in (False, True):
        x = normalize(stack[::-1] if rev else stack)[:, :, :, :384, :384].contiguous().to("mps")
        def measure():
            torch.mps.synchronize()
            start = time.perf_counter()
            y = m(x)
            torch.mps.synchronize()
            return time.perf_counter() - start, y.cpu()
        measure()
        with spatial_depth(m):
            measure()
        for reverse_order in (False, True):
            if reverse_order:
                with spatial_depth(m):
                    fast, a = measure()
                direct, b = measure()
            else:
                direct, b = measure()
                with spatial_depth(m):
                    fast, a = measure()
            error = (a - b).abs().max().item()
            if not error <= 1e-4:
                raise RuntimeError(f"Feature difference {error} exceeded 0.0001")
            rows.append(dict(reversed_depth=rev, adapter_first=reverse_order,
                             direct=direct, adapter=fast, max_abs=error))
    print(json.dumps(dict(torch=torch.__version__, macOS=platform.mac_ver()[0],
                          seconds=rows, ratio=sum(x["direct"] for x in rows) /
                          sum(x["adapter"] for x in rows)), indent=2))


if __name__ == "__main__":
    main()
