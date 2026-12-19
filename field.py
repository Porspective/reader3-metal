"""Offline inference on one registered, ordered Reader 3 field."""
import argparse
from pathlib import Path
import numpy as np
import torch
from reader3_mps import Reader3MPS


def normalize(stack):
    if not isinstance(stack, np.ndarray) or stack.shape != (17, 512, 512):
        raise ValueError("Provide one registered 17 x 512 x 512 array in depth, y, x order")
    if stack.dtype != np.uint8:
        raise ValueError("Expected uint8 samples. Use Reader3MPS directly for normalized floats.")
    if stack.min() == stack.max():
        raise ValueError("Constant input. Check surface extraction and depth order.")
    # Use a histogram to compute linearly interpolated percentiles for byte data.
    counts = np.bincount(stack.ravel(), minlength=256)
    cumulative = counts.cumsum()
    def quantile(fraction):
        rank = (stack.size - 1) * fraction
        lo = int(rank)
        a, b = np.searchsorted(cumulative, [lo, lo + 1], side="right")
        return int(a) + (rank - lo) * (int(b) - int(a))
    values = np.arange(256, dtype=np.float32)
    clipped = values.clip(quantile(.01), quantile(.99)) - quantile(.5)
    order = np.abs(clipped).argsort()
    mid = np.searchsorted(counts[order].cumsum(),
                          [(stack.size - 1) // 2, stack.size // 2], side="right")
    scale = np.abs(clipped[order[mid]]).mean() * 1.4826
    if scale <= 1e-6:
        scale = max(1., stack.astype(np.float32).std())
    # NumPy 2 preserves the precision of NumPy scalars in mixed expressions.
    # Always build an FP32 table, including the standard-deviation fallback.
    image = (clipped / np.float32(scale)).astype(np.float32, copy=False)[stack]
    if image.min() == image.max():
        raise ValueError("No contrast after clipping. Check the field's valid area.")
    return torch.from_numpy(image)[None, None]


def run(reader, stack, output, reverse=False):
    if output.suffix != ".npy":
        raise ValueError("Output must end in .npy")
    if output.exists():
        raise FileExistsError("Choose a new output name")
    x = normalize(stack[::-1] if reverse else stack)
    y = reader(x).detach().float().cpu().numpy()
    if y.shape != (1, 512, 512) or not np.isfinite(y).all() or y.min() < 0 or y.max() > 1:
        raise ValueError("Invalid probability map")
    with output.open("xb") as f:
        np.save(f, y[0], allow_pickle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("stack", type=Path, help="17 x 512 x 512 uint8 .npy, depth first")
    parser.add_argument("output", type=Path, help="New local probability map (.npy)")
    parser.add_argument("--reverse", action="store_true", help="Reverse the depth axis only")
    args = parser.parse_args()
    stack = np.load(args.stack, allow_pickle=False, mmap_mode="r")
    run(Reader3MPS(args.checkpoint), stack, args.output, args.reverse)
    print("Saved a local 512 x 512 float32 probability map.")


if __name__ == "__main__":
    main()
