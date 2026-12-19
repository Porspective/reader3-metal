# Reader 3 on Apple Metal

I wanted to see how much faster I could run [Domenico Russo’s Reader 3](https://github.com/DomRusso2/reader-v3) on my Mac. Most of the time went into two 3D convolutions. I rewrote those operations using 2D kernels and kept the interactions between neighboring layers.

**On an Apple M5, the optimized path ran 2.94× and 2.86× as fast as the direct 3D path** in two runs on the same eight synthetic inputs. Both paths used the same half-precision weights. The largest difference after averaging over 8 × 8 pixels was 0.00141 on a probability scale from 0 to 1.

You can run that comparison without any scroll scans. It measures inference speed and numerical agreement. It can't tell you how much ink a model will find.

[Benchmark details](BENCHMARK.md) · [First run](timings.json) · [Repeat](repeat.json) · [MIT license](LICENSE)

## Try the depth module without a checkpoint

With Python 3.12 installed, this creates a local environment in the checkout, installs PyTorch and NumPy from pip and runs a synthetic check.

```sh
git clone https://github.com/Porspective/reader3-metal.git
cd reader3-metal
sh try.sh
```

This smaller check compares two ways to run the depth module using the same randomly initialized weights and simulated inputs. It warms up both paths and alternates their order over four timed pairs. A ratio above 1 favors the adapter. It stops if the largest absolute feature difference exceeds 0.0001. If you already have PyTorch installed, run `python quickcheck.py` directly. It picks MPS, CUDA or CPU in that order. Use `--cpu` for a small CPU check or `--device cuda --size 128` to try an existing NVIDIA installation. I tested CPU and MPS on the same Mac. CUDA is still unverified. The check runs locally. [Tell me how it went](https://github.com/Porspective/reader3-metal/issues/new?template=mac-test.yml) if you’d like to share your chip, PyTorch version, ratio and maximum difference.

## Already using villa?

[Compare both paths on a local Zarr](PIPELINE.md). The optional runner uses villa’s flat inference code and writes forward and reverse TIFFs. The paired benchmark checks the images and counts startup time. It leaves your villa checkout alone. On my M5 the adapter cut inference and file I/O time by 13.2% across six jobs. Total time with a fresh process per field increased by 5.1%. Use `--also` to run several fields after one model load.

[Check sliced weights on your Mac](PIPELINE.md#check-sliced-convolution-weights) with `python check_strides.py`. I reproduced a known PyTorch issue that affected an optional convolution path. The small test uses random inputs and checks against CPU results.

## Have a registered field?

[Run one field and save a local probability map](FIELD.md) or [compare the depth module from villa](FIELD.md#compare-the-current-villa-depth-module). I measured a 2.18× speed ratio for that module on an M5 across 12 paired runs on three scrolls. The standalone synthetic benchmark above measures a different part of the pipeline.

[Report a Mac test or a problem](https://github.com/Porspective/reader3-metal/issues/new?template=mac-test.yml). I’d appreciate results from other chips, including runs that didn’t work. Please keep research files private.

## Try it on a Mac

I tested this on an Apple M5 with 16 GB of unified memory, macOS 26.5.1, Python 3.12 and PyTorch 2.7.1. You'll need an Apple Silicon Mac with PyTorch MPS available and a local copy of [reader-v3.pth from the original author](https://huggingface.co/domenicor046/reader-v3/tree/main). The scripts check the checkpoint hash and never fetch weights or scans.

```bash
git clone https://github.com/Porspective/reader3-metal.git
cd reader3-metal
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python smoke.py /path/to/reader-v3.pth
python compare.py /path/to/reader-v3.pth
```

The smoke test checks input validation, output shape, range and repeatability. The comparison prints timings in seconds and the maximum pooled difference for each pair. A ratio above 1 means the 2D implementation finished faster. If the hash check fails, verify the model version before proceeding.

## Use the inference code

```python
import torch
from reader3_mps import Reader3MPS

reader = Reader3MPS("reader-v3.pth")
# Synthetic example. Replace with one normalized stack.
stack = torch.randn(1, 1, 17, 512, 512)
probabilities = reader(stack)
print(probabilities.shape)  # torch.Size([1, 512, 512])
```

Load the model once and reuse it. Supply one finite float32 or float16 tensor in batch, channel, depth, height, width order. The output is a float32 probability map on MPS. The caller handles registration, depth order, intensity normalization, tiling and review decisions. Small numerical differences can change decisions near a cutoff.

## What changed

* [metal_stem.py](metal_stem.py) pads the depth axis and presents each plane and its neighbors as three channels. The next layer sums three spatial convolutions at adjacent depth offsets. The first and last planes use zero padding. Normalization statistics use float32 across space and depth.
* [native.py](native.py) runs the direct 3D reference. Both versions retain the trained attention, maximum reduction and 2D encoder and decoder.
* [reader3_mps.py](reader3_mps.py) loads and validates the checkpoint. [compare.py](compare.py) uses both versions side by side.

## Credit

Domenico Russo created Reader 3 and released its architecture and trained checkpoint. This is an independent Project Archive optimization by Porter Robertson. I used Claude and Codex to help develop, test and review the implementation. Thanks to the Vesuvius Challenge, EduceLab and the teams who produced the scans, surfaces and annotations.

This repository contains code and synthetic benchmark measurements. Bring your own authorized checkpoint. No scans, annotations, model weights or readings of hidden text are included. The [MIT license](LICENSE) covers the code. Check the terms of any external assets you use.
