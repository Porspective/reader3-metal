# Compare Reader 3 in villa

I wanted to know how much of the speed difference I’d still see once I opened a real surface volume, ran the whole network and wrote both images to disk.

This is an independent runner for [ScrollPrize/villa at 728f25be](https://github.com/ScrollPrize/villa/tree/728f25be9a086c530cfaed82836b3da0036dc1db). It calls villa’s flat inference functions on local, registered surface-volume Zarrs. It starts after segmentation and flattening. The output is a pair of ink probability images. A bright mark by itself doesn’t identify a letter.

## What happened on my Mac

I ran three 512 × 512 fields from three scrolls, both depth directions, then reversed the run order. Every job started a fresh process and wrote two TIFFs. Both paths used the original Reader 3 checkpoint. The table shows totals across six jobs per method.

| Timed work | Original | Adapter |
|---|---:|---:|
| Model already loaded, including reads and writes | 58.76 s | 50.99 s |
| Whole process, launch through exit | 194.67 s | 204.56 s |

With the model loaded, all six jobs finished faster with the adapter. That saved 13.2% of the time in that part of the run. With a separate launch for every field, total time went up 5.1%. The Mac was busy and startup times varied. These figures are local to this setup.

Out of 1,572,864 pixel comparisons from six distinct images, 21 differed by one gray level out of 255. None crossed 128. Both methods reproduced their own images exactly in the second order. This tells me how close the images are. It doesn’t establish an ink accuracy gain.

I also tried manually enabling villa’s general MPS convolution utility as a third control. The outputs in that configuration failed the agreement check on this Mac. The runner here leaves that utility off.

## Run a comparison

Use an environment that already runs that revision of villa, including its native `vc_reader` package. Keep it separate from the Python 3.12 quick check. I used Python 3.14.7, PyTorch 2.12.1, NumPy 2.4.6 and an M5 with 16 GB. Use a trusted local copy of [Domenico Russo’s Reader 3 checkpoint](https://huggingface.co/domenicor046/reader-v3/tree/main) and data you have permission to use.

From this checkout, with the villa environment active, run

```sh
export VILLA_ROOT=/path/to/villa
export PYTHONPATH="$VILLA_ROOT/vesuvius/src${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest -v test_runner test_field test_villa
python compare_pipeline.py /path/to/input.zarr /path/to/reader-v3.pth
```

The comparison runs original, adapter, adapter, original in separate processes. It includes Python startup, checkpoint verification and loading, preprocessing, network execution, blending, both TIFF writes and shutdown. It reads back both directions and deletes its temporary files. The ratio divides total original seconds by total adapter seconds. Above 1 favors the adapter. Timing includes process overhead even when the OS has cached files.

A comparison fails if the two images have different shapes or byte formats, any pixel changes by more than one level out of 255, or over 0.1% of pixels in either image switch sides of the 128 cutoff. This is a numerical check. To test ink recovery, you’d need independent labels and a fixed review budget.

## Keep the outputs

Pick a new output name outside your Zarr. The runner writes `ink.tif` and `ink_reverse.tif` by default.

```sh
python run_villa.py /path/to/input.zarr /path/to/reader-v3.pth ink.tif
```

For several fields, add one `--also` pair for each additional input and output. The runner checks every destination before loading the model, then reuses the same weights for the whole batch.

```sh
python run_villa.py first.zarr reader-v3.pth first.tif --also second.zarr second.tif
```

* Use `--original` for the unmodified stem. Use different file names for each run.
* Use `--direction forward` or `--direction reverse` for one image at the exact path given.
* The adapter replaces only the 17-plane depth module during inference and restores it on exit. Each run uses a dedicated model. The network, checkpoint, 384 × 384 patch size, 50% overlap, Hann blending and batch size of one are shared. Compilation is off.
* The runner checks the checkpoint hash before loading and refuses to replace existing output files. Keep your inputs local and use a different output directory for concurrent jobs.

## Mac build notes

I reproduced the OpenMP configuration error from [villa #2728](https://github.com/ScrollPrize/villa/issues/2728) in a small CMake project. With Homebrew LLVM and libomp, the same project built and ran a C++ thread and OpenMP test with ThinLTO. This only checks the toolchain. The full Volume Cartographer desktop build is still unverified.

If those packages are already installed, `bash mac-llvm.sh COMMAND [ARGS...]` sets compiler and SDK variables for that command. It passes LLVM archive and symbol tools through `CMAKE_ARGS` to Python build backends that read it. For a direct CMake invocation, pass the CMake flags explicitly. Use a fresh build directory when changing compilers. The wrapper doesn't install anything.

Thanks to Domenico Russo for Reader 3, the villa team for the inference code and general MPS utility, and the Vesuvius Challenge, EduceLab and the people who prepared the surfaces. I used Codex and Claude to help develop and test this project. Keep checkpoints, scan data, locations and prediction images private. Their original terms still apply.

## Check sliced convolution weights

There’s a known Mac issue that can change output without raising an error. [4suino reported the underlying PyTorch problem](https://github.com/pytorch/pytorch/issues/192212). I ran into it when testing the separate conv3d utility in the pinned villa revision. That utility was an extra comparison I turned on manually.

```sh
python check_strides.py
```

This checks three slices of a random FP32 kernel against a CPU reference. Each slice has the same values before and after calling `.contiguous()`. That call packs the values together in memory. The test exits with an error if either path exceeds 0.0001. On a machine without MPS it runs a CPU control.

On my M5 with PyTorch 2.7.1 and 2.12.1, the largest error across the slices was 4.38 with the view and 0.0000224 or less after packing. A failure on the view alone reproduces the issue. The adapter already packs these weights in [villa_stem.py](villa_stem.py). If the packed check fails too, stop and investigate before using the adapter.

I also tested a local copy of [villa’s split convolution](https://github.com/ScrollPrize/villa/blob/728f25be9a086c530cfaed82836b3da0036dc1db/vesuvius/src/vesuvius/models/utilities/mps_conv3d.py#L85) with a single change. I passed `conv.weight[:, :, k].contiguous()` to the 2D convolution. Comparing that optional path with the default Reader 3 output on the six distinct test images, the number of pixels crossing 128 fell from 321,949 to zero. Twenty pixels still differed by one level. I tested the change once on the M5 with PyTorch 2.12.1. I haven't tested training or other models, and this repository doesn’t modify your villa installation.
