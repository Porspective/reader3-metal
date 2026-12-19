# What the timings measure

## Reproducible test

Both paths run on GPU-resident tensors with identical FP16 weights. Each run warms both paths once, seeds PyTorch with 140 and times eight paired random stacks. The order alternates. The script synchronizes MPS before and after each timed call. The clock includes input and output validation. It excludes startup, checkpoint loading, input generation, pooling for error checks and file writes. The ratio divides total direct time by total optimized time.

| Apple M5 | Direct 3D | Optimized | Ratio | Max pooled difference |
|---|---:|---:|---:|---:|
| [Run 1](timings.json) | 4.864 s | 1.656 s | 2.94× | 0.001408 |
| [Run 2](repeat.json) | 4.763 s | 1.668 s | 2.86× | 0.001408 |

These are repeated timings of the same eight synthetic stacks on one machine. The test compares local implementations of Reader 3. Other machines, framework versions and workloads may give different timings. The direct path is a local reference using native 3D operations. Neither path runs the upstream tiled CLI.

After each pair, the test averages both probability maps in nonoverlapping 8 × 8 blocks. It stops if the largest absolute gap exceeds 0.005. Pooling can hide pixel-level differences. This tolerance is a regression check, not a guarantee of identical detections.

Checkpoint SHA-256 for [Reader 3](https://huggingface.co/domenicor046/reader-v3)
`ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a`

[Upstream software and license](https://github.com/DomRusso2/reader-v3/tree/4a9f1c633d2f30d9b522922ec1cb52c082013183)

## Separate field test

I also tested the change inside my private research pipeline. Across 30 previously evaluated fields from PHerc1667 and Paris 4, mean processing time over two run orders fell from **17.49 to 7.64 seconds**. That includes preparation from memory, inference, scoring and selection. It excludes model loading, disk reads and output writes. Both versions used the same review budget and scoring heads. The optimized version exchanged four of 7,168 selected cells and recovered 64 additional marked pixels. On a separate 15-field regression check including PHerc0172, it recovered 64 fewer.

The field test used private scoring code and authorized local inputs. Only aggregate results appear here. This repository reproduces the synthetic comparison above. I haven't established a gain in accuracy on unseen scrolls. The evaluated rolls appear in the Reader 3 training list.

## Data and attribution for the field test

The field test used the EduceLab-Scrolls dataset and Vesuvius Challenge scans, existing surface geometry and registered annotations. Credit goes to the original scanning, segmentation and labeling teams.

* [EduceLab-Scrolls, Parsons et al. (2023)](https://doi.org/10.48550/arXiv.2304.02084)
* [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data), Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker and W. Brent Seales.
* [Vincent Lemonnier’s registered label collection](https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels/tree/e5db4e3708dcc9d2377953e48ec13173981775a6) and the original contributors, including the Grand Prize team, Youssef Nader and retraced surface contributors.
* [Reader 3](https://github.com/DomRusso2/reader-v3) by Domenico Russo. Earlier private scoring work also used [Reader 4](https://github.com/DomRusso2/reader-v4) for supervision.
