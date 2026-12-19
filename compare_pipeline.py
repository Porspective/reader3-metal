"""Paired full-process timing for a trusted local villa installation. Offline."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np


def differences(reference, candidate):
    if (reference.dtype != np.uint8 or candidate.dtype != np.uint8 or
            reference.shape != candidate.shape or not reference.size):
        raise ValueError("Expected two matching nonempty byte images")
    delta = np.abs(candidate.astype(np.int16) - reference)
    crossings = int(np.count_nonzero((candidate >= 128) != (reference >= 128)))
    return dict(pixels=int(delta.size), changed=int(np.count_nonzero(delta)),
                max_byte=int(delta.max()), crossings_at_128=crossings,
                within_limits=bool(delta.max() <= 1 and crossings <= delta.size * .001))


def compare(source, checkpoint, device):
    baseline = "original"
    from vc_reader import images
    import torch
    script = Path(__file__).with_name("run_villa.py")
    pairs = []
    with tempfile.TemporaryDirectory() as tmp:
        for order in [(baseline, "adapter"), ("adapter", baseline)]:
            seconds = {}
            for method in order:
                path = Path(tmp) / f"{len(pairs)}-{method}.tif"
                argv = [sys.executable, str(script), str(source), str(checkpoint),
                        str(path), "--device", device]
                if method == baseline:
                    argv.append("--" + baseline)
                start = perf_counter()
                subprocess.run(argv, check=True, stdout=sys.stderr)
                seconds[method] = perf_counter() - start
            checks = {}
            for suffix in [".tif", "_reverse.tif"]:
                ref, new = (images.read(Path(tmp) / f"{len(pairs)}-{m}{suffix}")
                            for m in [baseline, "adapter"])
                checks[suffix] = differences(ref, new)
            pairs.append(dict(first=order[0], seconds=seconds, checks=checks))
    totals = {m: sum(p["seconds"][m] for p in pairs) for m in order}
    return dict(device=device, torch=torch.__version__, python=platform.python_version(),
                architecture=platform.machine(), pairs=pairs,
                baseline=baseline, ratio=totals[baseline] / totals["adapter"],
                passed=all(check["within_limits"] for p in pairs for check in p["checks"].values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--device", choices=["cpu", "mps"], default="mps")
    report = compare(**vars(p.parse_args()))
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["passed"] else 1)
