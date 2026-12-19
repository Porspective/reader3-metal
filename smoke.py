"""Use a locally supplied checkpoint. No network calls or saved outputs."""
import sys
import torch
from reader3_mps import Reader3MPS

def main():
    model=Reader3MPS(sys.argv[1])
    torch.manual_seed(140)
    x=torch.randn(1,1,17,512,512)
    try:
        model(x[0])
    except ValueError:
        pass
    else:
        raise RuntimeError("Invalid shape was accepted")
    try:
        model(x.byte())
    except ValueError:
        pass
    else:
        raise RuntimeError("Invalid type was accepted")
    for value in (float("nan"),float("inf"),1e7):
        bad=x.clone()
        bad.flatten()[0]=value
        try:
            model(bad)
        except ValueError:
            pass
        else:
            raise RuntimeError("Unsafe value accepted")
    a=model(x).cpu()
    b=model(x).cpu()
    if a.shape!=(1,512,512) or not torch.isfinite(a).all() or a.min()<0 or a.max()>1:
        raise RuntimeError("Invalid prediction")
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    print("Output shape, type guards, range and deterministic repeated prediction passed")
if __name__=="__main__":
    main()
