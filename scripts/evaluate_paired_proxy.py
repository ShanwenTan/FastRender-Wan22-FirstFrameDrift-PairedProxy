"""Summarize saved EMA validations with latent RMS and original-resolution RGB L1."""

import argparse
from contextlib import ExitStack
import csv
import json
import math
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

import av
import numpy as np


def load_manifests(run_dir, requested_steps):
    folders = run_dir / "validation"
    records = {}
    for path in sorted(folders.glob("step-*/cases.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        step = manifest["optimizer_step"]
        if requested_steps and step not in requested_steps:
            continue
        if path.parent.name != f"step-{step:06d}" or step in records:
            raise ValueError(f"Invalid checkpoint identity in {path}")
        if manifest["weights"] != "ema" or manifest["denoiser_steps"] != 1:
            raise ValueError(f"Expected a single-step EMA validation in {path}")
        cases = {case["id"]: case for case in manifest["cases"]}
        if not cases or len(cases) != len(manifest["cases"]):
            raise ValueError(f"Empty or duplicate validation cases in {path}")
        records[step] = (path.parent, manifest, cases)
    if not records:
        raise FileNotFoundError(f"No matching validation manifests in {folders}")
    if requested_steps and set(requested_steps) != set(records):
        raise ValueError(f"Missing validation checkpoints: {sorted(set(requested_steps) - records.keys())}")
    return records


def decoder(source, width, height, fps, stack):
    media = stack.enter_context(av.open(str(source)))
    video, = media.streams.video
    video.codec_context.thread_count = 1
    if (video.width, video.height) != (width, height):
        raise ValueError(f"Expected {width}x{height} in {source}")
    if not video.average_rate or abs(float(video.average_rate) - fps) > 0.05:
        raise ValueError(f"Expected {fps} FPS in {source}")
    return media.decode(video)


def score_case(sources, width, height, frame_count, fps):
    totals = [0] * (len(sources) - 1)
    count = 0
    with ExitStack() as stack:
        videos = [decoder(source, width, height, fps, stack) for source in sources]
        for index, frames in enumerate(zip(*videos, strict=True)):
            count += 1
            timestamps = [frame.time for frame in frames]
            if None in timestamps:
                raise ValueError(f"Frame timestamps missing for {sources[0]}")
            if index == 0:
                origins = timestamps
                continue
            relative = [time - start for time, start in zip(timestamps, origins, strict=True)]
            if max(relative) - min(relative) > 0.5 / fps:
                raise ValueError(f"Frame {index} is misaligned for {sources[0]}")
            rgb_truth = frames[0].to_ndarray(format="rgb24")
            for out_index, frame in enumerate(frames[1:]):
                rgb_prediction = frame.to_ndarray(format="rgb24")
                error = np.subtract(rgb_prediction, rgb_truth, dtype=np.int16)
                np.abs(error, out=error)
                totals[out_index] += int(error.sum(dtype=np.int64))
    if count != frame_count:
        raise ValueError(f"Expected {frame_count} decoded frames for {sources[0]}, got {count}")
    normalizer = (count - 1) * width * height * 3 * 255
    return [total / normalizer for total in totals]


def evaluate(records, target_root):
    geometry = {
        (manifest['width'], manifest['height'], manifest['frames'], manifest['fps'])
        for _, manifest, _ in records.values()
    }
    if len(geometry) != 1:
        raise ValueError("Validation video formats differ between checkpoints")
    width, height, frame_count, fps = geometry.pop()
    if frame_count < 2:
        raise ValueError("Validation clips must have at least two frames")

    first_cases = next(iter(records.values()))[2]
    if any(set(cases) != set(first_cases) for _, _, cases in records.values()):
        raise ValueError("Validation case IDs changed between checkpoints")
    rows = {step: [] for step in records}
    for case_id in first_cases:
        cases = [cases[case_id] for _, _, cases in records.values()]
        seeds = {case["metrics"]["noise_seed"] for case in cases}
        references = {case["rgb_target"] for case in cases}
        if len(seeds) != 1 or len(references) != 1:
            raise ValueError(f"Validation references or seed changed for {case_id}")
        latent = [case["metrics"]["paired_latent_rms"] for case in cases]
        if not all(math.isfinite(value) and value >= 0 for value in latent):
            raise ValueError(f"Invalid latent distance for {case_id}")
        case_path = Path(case_id)
        if case_path.is_absolute() or ".." in case_path.parts:
            raise ValueError(f"Invalid validation case ID: {case_id}")
        target = target_root / case_path / "render.mp4" if target_root else Path(references.pop())
        sources = [target]
        for (folder, _, _), case in zip(records.values(), cases, strict=True):
            filename = case["generated"]
            if filename != Path(filename).name:
                raise ValueError(f"Invalid generated filename: {filename}")
            sources.append(folder / filename)
        pixels = score_case(sources, width, height, frame_count, fps)
        for step, latent_rms, pixel_l1 in zip(records, latent, pixels, strict=True):
            rows[step].append({"step": step, "case_id": case_id, "latent_rms": latent_rms, "pixel_l1": pixel_l1})
    return rows


def write_scores(output, scores):
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=output.parent,
                               delete=False) as stream:
            temporary_path = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=("step", "case_id", "latent_rms", "pixel_l1"))
            writer.writeheader()
            for step, cases in scores.items():
                latent = mean(case["latent_rms"] for case in cases)
                pixels = mean(case["pixel_l1"] for case in cases)
                writer.writerows(cases)
                writer.writerow({"step": step, "case_id": "mean", "latent_rms": latent, "pixel_l1": pixels})
                print(f"Step {step}: latent RMS {latent:.6f} · RGB L1 {pixels:.6f} · {len(cases)} clips")
        temporary_path.replace(output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Stage output directory")
    parser.add_argument("--output", type=Path, required=True, help="CSV destination")
    parser.add_argument("--steps", type=int, nargs="+", help="Only evaluate these saved checks")
    parser.add_argument("--target-root", type=Path, help="Validation data location if moved to another host")
    args = parser.parse_args()
    scores = evaluate(load_manifests(args.run_dir, args.steps), args.target_root)
    write_scores(args.output, scores)


if __name__ == "__main__":
    main()
