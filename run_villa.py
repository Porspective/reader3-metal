"""Run local Zarr fields through villa's flat inference pipeline, in FP32."""
import argparse
from contextlib import nullcontext
from dataclasses import replace
import hashlib
import unicodedata
from pathlib import Path

import torch
from reader3_mps import WEIGHTS
from villa_stem import spatial_depth


def output_paths(source, output, both):
    if not source.is_dir():
        raise ValueError("Expected a local surface-volume Zarr directory")
    if output.suffix.lower() not in (".tif", ".tiff"):
        raise ValueError("Choose a .tif or .tiff output")
    if source.resolve() in output.resolve().parents:
        raise ValueError("Write outside the input Zarr")
    paths = [output]
    if both:
        paths.append(output.with_name(output.stem + "_reverse" + output.suffix))
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    return [path.resolve() for path in paths]


def path_key(path):
    # Conservative preflight for default case-insensitive Mac volumes.
    return Path(unicodedata.normalize("NFD", str(path.resolve())).casefold())


def validate(checkpoint, jobs, both):
    outputs = set()
    folders = set()
    inputs = {path_key(src) for src, _ in jobs}
    for source, output in jobs:
        for path in output_paths(source, output, both):
            path = path_key(path)
            if inputs.intersection(path.parents):
                raise ValueError("Write outside all input Zarrs")
            if path in outputs or path in folders or outputs.intersection(path.parents):
                raise ValueError("Choose a different file for each output")
            outputs.add(path)
            folders.update(path.parents)
    with checkpoint.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHTS:
            raise ValueError("Expected the original Reader 3 checkpoint")


def run(source, checkpoint, output, device="mps", direction="both", original=False,
        also=()):
    if device not in ("cpu", "mps") or direction not in ("both", "forward", "reverse"):
        raise ValueError("Unexpected device or depth direction")
    jobs = [(source, output), *also]
    validate(checkpoint, jobs, direction == "both")
    from vesuvius.ink_detection.inference import infer

    args = infer.normalize_inference_paths(infer.parse_args([
        str(source), str(checkpoint), str(output), "--direction", direction,
        "--device", device, "--no-compile", "--batch-size", "1", "--num-workers", "0",
        "--overlap", "0.5", "--blend-mode", "hann",
    ]))
    torch.set_float32_matmul_precision("high")
    config = infer.configure_model(args)
    model, actual = infer.prepare_model_for_inference(
        config.model, gpu_ids=args.gpu_ids, device_type=args.device,
        compile_model=False, compile_mode=args.compile_mode)
    if actual.type != device or (config.input_depth, config.patch_size) != (17, 384):
        raise ValueError("Unexpected Reader 3 runtime or geometry")
    config = replace(config, model=model)
    with nullcontext() if original else spatial_depth(model.model):
        for src, dest in jobs:
            args.input_zarr, args.output_tiff = src, dest
            for side in infer.resolve_run_directions(args.direction):
                target = infer.resolve_single_output_path(
                    args.output_tiff, direction=side, requested_direction=args.direction)
                infer.infer_single_zarr(
                    args=args, input_zarr=args.input_zarr, configured_model=config,
                    device=actual, output_tiff=target, layer_direction=side)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=["mps", "cpu"], default="mps")
    p.add_argument("--direction", choices=["forward", "reverse", "both"], default="both")
    p.add_argument("--also", type=Path, nargs=2, action="append", default=[],
                   metavar=("ZARR", "TIFF"), help="Run another field with the loaded model")
    p.add_argument("--original", action="store_true", help="Use villa's original 3D stem")
    torch.set_num_threads(4)
    run(**vars(p.parse_args()))
