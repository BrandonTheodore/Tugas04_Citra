"""Pengujian tambahan dengan video terkendali dari citra uji resmi."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from .data import DATA_ROOT, MODEL_ROOT, TASKS, Dataset, pixel_box, read_image, write_image
from .video import open_capture
from .yolo import YoloDetector, draw_detections

SIZE = (640, 480)
FPS = 20
FRAMES_PER_OBJECT = 16
SCENARIOS = ("normal", "redup", "miring", "jauh", "latar", "gerak")
LABELS = {
    "rock-paper-scissors": ("paper", "rock", "scissors"),
    "playing-cards": ("10C", "8S", "AH", "KD"),
}


def letterbox(image, box):
    height, width = image.shape[:2]
    ratio = min(SIZE[0] / width, SIZE[1] / height)
    resized = cv2.resize(image, (round(width * ratio), round(height * ratio)))
    pad_x = (SIZE[0] - resized.shape[1]) // 2
    pad_y = (SIZE[1] - resized.shape[0]) // 2
    boxed = np.full((SIZE[1], SIZE[0], 3), 32, dtype=np.uint8)
    boxed[pad_y:pad_y + resized.shape[0], pad_x:pad_x + resized.shape[1]] = resized
    left, top, right, bottom = box
    object_box = (round(left * ratio) + pad_x, round(top * ratio) + pad_y,
                  round(right * ratio) + pad_x, round(bottom * ratio) + pad_y)
    return boxed, object_box


def transform(frame, object_box, texture, scenario, step):
    center = (SIZE[0] / 2, SIZE[1] / 2)
    if scenario == "redup":
        return cv2.convertScaleAbs(frame, alpha=0.55 - 0.35 * step)
    if scenario == "miring":
        angle = 15 + 38 * step
        return cv2.warpAffine(frame, cv2.getRotationMatrix2D(center, angle, 1), SIZE,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(32, 32, 32))
    if scenario == "jauh":
        scale = 0.78 - 0.47 * step
        return cv2.warpAffine(frame, cv2.getRotationMatrix2D(center, 0, scale), SIZE,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(32, 32, 32))
    if scenario == "latar":
        x1, y1, x2, y2 = object_box
        mask = np.zeros(frame.shape[:2], dtype=np.float32)
        mask[max(0, y1 - 8):y2 + 9, max(0, x1 - 8):x2 + 9] = 1
        mask = cv2.GaussianBlur(mask, (11, 11), 0)[:, :, None]
        return np.uint8(frame * mask + texture * (1 - mask))
    if scenario == "gerak":
        displacement = round(120 * (step - 0.5))
        shifted = cv2.warpAffine(frame, np.float32([[1, 0, displacement], [0, 1, 0]]), SIZE,
                                borderMode=cv2.BORDER_REPLICATE)
        return cv2.blur(shifted, (7 + 2 * round(14 * step), 1))
    return frame


def writer_for(path):
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
    if not video.isOpened():
        video.release()
        raise OSError(f"MP4 tidak dapat dibuat: {path}")
    return video


def create_clip(dataset, path):
    samples = dataset.split("test")
    items = []
    for label in LABELS[dataset.task]:
        sample = next(item for item in samples if item.label == label)
        image = read_image(sample.path)
        frame, box = letterbox(image, pixel_box(sample.box, image))
        items.append((sample.path.name, label, frame, box))
    rng = np.random.default_rng(4073)
    patches = rng.integers(40, 182, (24, 32, 3), dtype=np.uint8)
    texture = cv2.resize(patches, SIZE, interpolation=cv2.INTER_LINEAR)
    metadata = []
    writer = writer_for(path)
    try:
        for scenario in SCENARIOS:
            for source, label, frame, box in items:
                for index in range(FRAMES_PER_OBJECT):
                    step = index / (FRAMES_PER_OBJECT - 1)
                    writer.write(transform(frame, box, texture, scenario, step))
                    metadata.append(dict(frame=len(metadata) + 1, condition=scenario, source=source, actual=label))
    finally:
        writer.release()
    return metadata


def evaluate_clip(task, root, model_root, device, metadata):
    detector = YoloDetector(task, model_root, device=device)
    totals = defaultdict(lambda: dict(frames=0, correct=0, wrong=0, missed=0, total_ms=0.0))
    saved = set()
    writer = writer_for(root / "hasil.mp4")
    try:
        with open_capture(root / "masukan.mp4") as (capture, frame):
            detector.predict(frame)
            for index, row in enumerate(metadata):
                if index:
                    ok, frame = capture.read()
                    if not ok:
                        raise OSError(f"Video berhenti sebelum frame {index + 1}.")
                start = perf_counter_ns()
                detections = detector.predict(frame)
                elapsed = (perf_counter_ns() - start) / 1e6
                top = detections[0] if detections else None
                outcome = "missed" if top is None else "correct" if top.label == row["actual"] else "wrong"
                row.update(prediction=top.label if top else "Gagal", confidence=top.confidence if top else "",
                           outcome=outcome, time_ms=round(elapsed, 3))
                condition = row["condition"]
                totals[condition]["frames"] += 1
                totals[condition][outcome] += 1
                totals[condition]["total_ms"] += elapsed
                overlay = draw_detections(frame, detections)
                cv2.rectangle(overlay, (0, SIZE[1] - 28), (SIZE[0], SIZE[1]), (25, 35, 35), -1)
                text = f"{condition.upper()}   aktual {row['actual']}   prediksi {row['prediction']}"
                cv2.putText(overlay, text, (10, SIZE[1] - 9), cv2.FONT_HERSHEY_SIMPLEX,
                            0.53, (255, 255, 255), 1, cv2.LINE_AA)
                writer.write(overlay)
                key = (condition, outcome)
                if key not in saved:
                    saved.add(key)
                    write_image(root / "contoh" / f"{condition}-{outcome}.jpg", overlay)
    finally:
        writer.release()
    with (root / "prediksi.csv").open("w", encoding="utf-8", newline="") as output:
        table = csv.DictWriter(output, fieldnames=metadata[0].keys())
        table.writeheader()
        table.writerows(metadata)
    for values in totals.values():
        values["mean_ms"] = values.pop("total_ms") / values["frames"]
    summary = dict(device=device, source_fps=FPS, frame_size=list(SIZE), conditions=totals)
    (root / "ringkasan.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Uji tambahan video untuk kedua model YOLO.")
    parser.add_argument("--data", type=Path, default=DATA_ROOT)
    parser.add_argument("--models", type=Path, default=MODEL_ROOT)
    parser.add_argument("--output", type=Path, default=Path("hasil/webcam"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    for task in TASKS:
        output = args.output / task
        output.mkdir(parents=True, exist_ok=True)
        metadata = create_clip(Dataset(args.data, task), output / "masukan.mp4")
        evaluate_clip(task, output, args.models, args.device, metadata)
        print(f"{task}: {len(metadata)} frame, {output}", flush=True)


if __name__ == "__main__":
    main()
