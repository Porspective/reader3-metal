"""Compare the two FP16 forward paths without distributing data or trained parameters."""
import json,platform,sys,time
import torch
from reader3_mps import Reader3MPS
import native

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.manual_seed(140)
    engine=Reader3MPS(sys.argv[1])
    weights={k:v.contiguous(memory_format=torch.channels_last if v.ndim==4 else
            torch.channels_last_3d if v.ndim==5 else torch.contiguous_format)
            for k,v in engine.weights.items()}
    def direct(x):
        if not torch.isfinite(x).all().item():
            raise ValueError("invalid input")
        y=native.model(x,weights).float()
        if not torch.isfinite(y).all().item():
            raise ValueError("invalid result")
        return y
    modes={"native":direct,"optimized":engine}
    def tensor():
        return torch.randn((1,1,17,512,512)).half().to("mps")
    x=tensor()
    for fn in modes.values():
        fn(x)
    times=[]
    for i in range(8):
        x=tensor()
        pred={}
        row={}
        for k in list(modes)[::(-1 if i%2 else 1)]:
            torch.mps.synchronize()
            t=time.perf_counter()
            pred[k]=modes[k](x)
            torch.mps.synchronize()
            row[k]=time.perf_counter()-t
        def pool(y):
            return torch.nn.functional.avg_pool2d(y,8).cpu()
        err=(pool(pred["native"])-pool(pred["optimized"])).abs().max().item()
        if not err<=.005:
            raise RuntimeError(f"Pooled error {err} exceeds 0.005")
        row["max_abs_8x8"]=err
        times.append(row)
    print(json.dumps(dict(torch=torch.__version__,macOS=platform.mac_ver()[0],
        seconds=times,ratio=sum(r["native"] for r in times)/sum(r["optimized"] for r in times)),indent=2))

if __name__=="__main__":
    main()
