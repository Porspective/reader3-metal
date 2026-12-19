# Try Reader 3 on one field

I built this so I could check a small part of a scroll on my Mac without having to change the rest of my setup. If you already have a registered field and Reader 3 weights, the first command below writes a probability map you can inspect locally.

## What you need

Use the [standalone environment](README.md#try-it-on-a-mac) on Apple Silicon. Keep it separate from your villa environment. Bring your own authorized copy of [Domenico Russo’s Reader 3 checkpoint](https://huggingface.co/domenicor046/reader-v3/tree/main). The expected SHA-256 is `ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a`.

Use one registered, depth-ordered array saved as a NumPy file. It must be unsigned 8-bit data shaped `(17, 512, 512)` in depth, row, column order. Choose the correct 17 planes using your surface metadata. If you already have this array in Python, save it with `np.save("field.npy", stack, allow_pickle=False)`. Don't cast a 16-bit scan directly to bytes. This tool expects prepared inputs and leaves surface extraction and registration to your pipeline.

## Write a local map

```sh
python field.py /path/to/reader-v3.pth field.npy normal.npy
python field.py /path/to/reader-v3.pth field.npy reversed.npy --reverse
```

The second call is optional. It reverses only the depth dimension. Each run refuses to overwrite a file. The output is a 512 × 512 float32 probability map between 0 and 1. The runner clips intensities at the 1st and 99th percentiles, subtracts the median and scales by 1.4826 times the median absolute deviation. If that scale collapses it uses the larger of 1 and the raw standard deviation. It scores the full field in one pass. Edge effects, missing surface pixels and depth direction matter. Apply your own valid-area mask. The two maps can differ, and apparent strokes still need review.

For repeated inference, load `Reader3MPS` once and call `field.run(reader, stack, Path("new.npy"))` for each field. To check the file handling on CPU without a checkpoint or data, run `python -m unittest -v test_field`.

## Compare the current villa depth module

If you use [ScrollPrize/villa](https://github.com/ScrollPrize/villa/tree/728f25be9a086c530cfaed82836b3da0036dc1db), the Mac already has a device selector in the upstream pipeline. I wanted to measure the change from replacing just the two 3D convolutions on the same GPU.

Use a trusted local checkout at the linked revision. These commands import the upstream model definition directly from that checkout. The benchmark does not modify it or install its dependencies.

```sh
export VILLA_ROOT=/path/to/villa
git -C "$VILLA_ROOT" rev-parse HEAD
python -m unittest -v test_villa
python bench_villa.py "$VILLA_ROOT" /path/to/reader-v3.pth field.npy
```

Each run first normalizes the 512-square field, then uses its first 384 rows and columns. It loads the original stem weights, warms both methods, and times the depth module in FP32 with a pass in each order for each depth direction. It synchronizes the GPU before and after each call. Data loading, setup, the decoder, and file writing are outside the timer. A ratio over one favors the adapter. A maximum absolute feature difference over 0.0001 fails the check.

On my Apple M5 I tested one previously used field from each of three rolls. These are my measurements with Python 3.12, PyTorch 2.7.1 and macOS 26.5.1.

| Field source | Original, seconds | Adapter, seconds | Speed ratio | Largest absolute feature difference |
|---|---:|---:|---:|---:|
| PHerc0172 | 1.764 | 0.783 | 2.25× | 0.00000525 |
| PHerc1667 | 1.770 | 0.836 | 2.12× | 0.00000978 |
| Paris 4 | 1.856 | 0.859 | 2.16× | 0.00000668 |
| All 12 pairs | 5.391 | 2.477 | 2.18× | 0.00000978 |

The adapter was faster in all 12 pairs. The ratios were 2.00× with the original first and 2.39× with the adapter first. A separate run of the same module measured 2.35× overall. For the standalone FP16 runner, the maximum absolute difference from the direct FP16 implementation after 8 × 8 averaging was 0.001641 or less across the six maps.

These results cover a single Mac. I tested the isolated upstream model definition on the standalone setup. The current villa models environment requires a newer PyTorch version. For the newer environment, see the [flat inference test](PIPELINE.md). Other chips still need testing. These measurements establish neither a change in ink accuracy nor an end-to-end speed ratio.

## Use the adapter in Python

With a dedicated, loaded FP32 Reader 3 `Local3DStem2DUNet` in evaluation mode, use a temporary replacement. Pass the base network before any wrappers or compilation. Keep autocast off. Don't share the network with concurrent callers during the replacement.

```python
import torch
from villa_stem import spatial_depth

with torch.inference_mode(), spatial_depth(model):
    result = model(normalized_batch)  # FP32, B × 1 × 17 × H × W
```

The original module is restored on exit, including if inference raises. The adapter checks the layout and assumes Reader 3 weights. It does not verify the provenance of an already loaded model. The benchmark and standalone CLI check the file hash.

## Share a result

[Report a test or a problem](https://github.com/Porspective/reader3-metal/issues/new?template=mac-test.yml). I'd appreciate the chip, PyTorch version, what you ran and where you got stuck. Please leave out private paths, scans, maps, locations, weights and unpublished findings. Nothing is uploaded by the scripts.

Credit goes to Domenico Russo for Reader 3, the ScrollPrize/villa developers, EduceLab and the teams who scanned, mapped and annotated the surfaces. I used Codex and Claude to help build and test the optimization. Each data source and model retains its own terms.
