"""Synthetic FP32 sliced-weight check. No checkpoint, data or villa install needed."""
import json
import torch
import torch.nn.functional as F


@torch.inference_mode()
def check(device="mps"):
    torch.manual_seed(152)
    source = torch.randn(17, 16, 48, 48)
    kernels = torch.randn(16, 16, 3, 3, 3) / 20
    x = source.to(device)
    weights = kernels.to(device)
    results = []
    for i in range(3):
        expected = F.conv2d(source, kernels[:, :, i].contiguous(), padding=1)
        view = weights[:, :, i]
        packed = view.contiguous()
        assert not view.is_contiguous() and torch.equal(view.cpu(), packed.cpu())
        def error(weight):
            value = F.conv2d(x, weight, padding=1).cpu()
            return (value - expected).abs().max().item()
        results.append(dict(plane=i, view=error(view), packed=error(packed)))
    return dict(device=device, torch=torch.__version__, max_absolute_errors=results,
                packed_ok=all(r["packed"] <= 1e-4 for r in results),
                view_ok=all(r["view"] <= 1e-4 for r in results))


if __name__ == "__main__":
    torch.set_num_threads(2)
    result = check("mps" if torch.backends.mps.is_available() else "cpu")
    print(json.dumps(result, indent=2))
    if not result["packed_ok"]:
        raise SystemExit("Packed output failed the CPU comparison")
    if not result["view_ok"]:
        raise SystemExit("Sliced weights failed the CPU comparison. See PIPELINE.md.")
