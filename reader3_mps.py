"""Single-field Apple Metal inference for an authorized Reader 3 checkpoint."""
import hashlib
from pathlib import Path
import torch
from metal_stem import model_v3, prep_v3

WEIGHTS = "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a"

class Reader3MPS:
    """Call with normalized float32 or float16 [1,1,17,512,512]. Returns [1,512,512]."""
    def __init__(self, checkpoint):
        path = Path(checkpoint)
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHTS:
                raise ValueError("Wrong Reader 3 checkpoint")
        if not torch.backends.mps.is_available():
            raise RuntimeError("An MPS-capable Mac is required")
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        w = {k:v for k,v in state["model"].items() if ".all_modules." not in k}
        if sum(t.numel() for t in w.values()) != 34546498:
            raise ValueError("Unexpected parameter count")
        self.weights = {k:v.half().to("mps") for k,v in w.items()}
        self.stem = prep_v3(self.weights)

    @torch.inference_mode()
    def __call__(self, normalized_stack):
        if tuple(normalized_stack.shape) != (1,1,17,512,512):
            raise ValueError("One field with shape (1,1,17,512,512) is required")
        if normalized_stack.dtype not in (torch.float16,torch.float32):
            raise ValueError("Normalize the stack before calling this engine")
        x = normalized_stack[0,0].to(device="mps",dtype=torch.float16).contiguous()
        if not torch.isfinite(x).all().item():
            raise ValueError("Input must be finite and representable in float16")
        y = model_v3(x,self.weights,self.stem).float()
        if not torch.isfinite(y).all().item():
            raise FloatingPointError("Non-finite Reader 3 response")
        return y
