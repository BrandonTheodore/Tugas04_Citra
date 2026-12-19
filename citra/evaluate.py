"""Evaluasi satu label per citra dan mAP deteksi standar."""

import csv
import json
import os
import platform
from importlib.metadata import version
from itertools import islice
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from .classic import NO_PREDICTION, ClassicClassifier, draw_classic, iou, scale_to
from .data import pixel_box, read_image, write_image
from .yolo import YoloDetector, draw_detections

CONFIDENCES = (0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.65, 0.80)


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def calibrate_yolo(dataset, model_root, device, batch):
    detector = YoloDetector(dataset.task, model_root, device)
    samples = iter(dataset.split("valid"))
    truth, predictions = [], []
    while group := list(islice(samples, batch)):
        images = [read_image(sample.path) for sample in group]
        results = detector.model.predict(
            images, device=device, imgsz=detector.config["imgsz"],
            conf=CONFIDENCES[0], iou=detector.config["nms_iou"], verbose=False, rect=False,
        )
        for sample, result in zip(group, results, strict=True):
            truth.append(sample.label)
            if len(result.boxes):
                box = result.boxes.data[result.boxes.conf.argmax()].cpu().tolist()
                predictions.append((result.names[int(box[-1])], box[-2]))
            else:
                predictions.append((NO_PREDICTION, 0.0))

    ranking = []
    for threshold in CONFIDENCES:
        labels = [label if score > threshold else NO_PREDICTION for label, score in predictions]
        ranking.append({
            "confidence": threshold,
            "accuracy": accuracy_score(truth, labels),
            "macro_f1": f1_score(truth, labels, labels=dataset.names, average="macro", zero_division=0),
            "misses": labels.count(NO_PREDICTION),
        })
    best = max(ranking, key=lambda row: (row["accuracy"], row["macro_f1"], -abs(row["confidence"] - 0.25)))
    detector.config.update(confidence=best["confidence"], validation=ranking)
    save_json(Path(model_root) / dataset.task / "yolo.json", detector.config)
    print(f"{dataset.task}: ambang confidence {best['confidence']:.2f}, "
          f"accuracy validasi {best['accuracy']:.4f}", flush=True)


def write_matrix(folder, names, matrix):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm

    with (folder / "confusion.csv").open("w", encoding="utf-8", newline="") as output:
        csv.writer(output).writerows([["aktual/prediksi", *names, NO_PREDICTION],
                                      *([label, *row] for label, row in zip(names, matrix, strict=True))])
    small = len(names) < 10
    fig, ax = plt.subplots(figsize=(5.2, 4.2) if small else (10.3, 9.6), layout="constrained")
    im = ax.imshow(matrix, cmap="Blues", norm=PowerNorm(0.64, vmin=0, vmax=max(1, matrix.max())))
    ax.set_xticks(range(len(names) + 1), (*names, NO_PREDICTION),
                  rotation=0 if small else 90, fontsize=9 if small else 7)
    ax.set_yticks(range(len(names)), names, fontsize=9 if small else 7)
    ax.set(xlabel="Prediksi", ylabel="Kelas aktual")
    for row, col in np.argwhere(matrix > 0):
        value = matrix[row, col]
        ax.text(col, row, str(value), ha="center", va="center", fontsize=9 if small else 5.2,
                color="white" if value > 0.42 * matrix.max() else "#142d39")
    fig.colorbar(im, ax=ax, label="Jumlah citra", shrink=0.8)
    fig.savefig(folder / "confusion.png", dpi=240, facecolor="white")
    plt.close(fig)


def example_group(row):
    if row["prediction"] == NO_PREDICTION:
        return "gagal"
    return "benar" if row["actual"] == row["prediction"] else "salah"


def evaluate_method(dataset, samples, model_root, folder, method, device):
    if method == "classic":
        detector = ClassicClassifier(dataset.task, model_root)
    else:
        detector = YoloDetector(dataset.task, model_root, device)
    image = read_image(samples[0].path)
    for _ in range(3):
        detector.predict(image)

    rows = []
    picked = {"benar": set(), "salah": set(), "gagal": set()}
    for sample in samples:
        image = read_image(sample.path)
        start = perf_counter_ns()
        result = detector.predict(image)
        latency = (perf_counter_ns() - start) / 1e6
        if method == "classic":
            label = result.label
            score = None
            box = result.box
        else:
            top = result[0] if result else None
            label = top.label if top else None
            score = top.confidence if top else None
            box = top.box if top else None
        actual_box = pixel_box(sample.box, image)
        row = dict(image=sample.path.name, actual=sample.label, prediction=label or NO_PREDICTION,
                   confidence=score, time_ms=round(latency, 5),
                   iou=iou(box, actual_box) if box is not None else None, example="")
        rows.append(row)
        group = example_group(row)
        if len(picked[group]) < 4 and sample.label not in picked[group]:
            picked[group].add(sample.label)
            identity = f"{group}-{len(picked[group])}"
            actual = image.copy()
            cv2.rectangle(actual, actual_box[:2], actual_box[2:], (75, 145, 42),
                          max(2, max(actual.shape[:2]) // 260))
            rendered = draw_classic(image, result) if method == "classic" else draw_detections(image, result)
            write_image(folder / "examples" / f"{identity}-actual.jpg", scale_to(actual, 800))
            write_image(folder / "examples" / f"{identity}-prediction.jpg", scale_to(rendered, 800))
            if method == "classic":
                write_image(folder / "examples" / f"{identity}-intermediate.jpg", scale_to(result.preview, 560))
            row["example"] = identity

    expected = [row["actual"] for row in rows]
    predicted = [row["prediction"] for row in rows]
    elapsed = np.array([row["time_ms"] for row in rows])
    metrics = {
        "accuracy": accuracy_score(expected, predicted),
        "macro_f1": f1_score(expected, predicted, labels=dataset.names, average="macro", zero_division=0),
        "correct": sum(a == b for a, b in zip(expected, predicted)),
        "wrong_class": sum(p != NO_PREDICTION and p != a for a, p in zip(expected, predicted)),
        "no_prediction": predicted.count(NO_PREDICTION),
        "image_count": len(rows),
        "mean_ms": float(np.mean(elapsed)),
        "median_ms": float(np.median(elapsed)),
        "p95_ms": float(np.percentile(elapsed, 95)),
        "device": device if method == "yolo" else "cpu",
    }
    if method == "classic":
        metrics["validation"] = detector.model["validation_candidates"]
        metrics["parameters"] = {key: value for key, value in detector.model.items() if key in (
            "context_weight", "variant", "corner_weight", "c", "training_localized", "validation_localized")}
    else:
        metrics["confidence"] = detector.confidence
        metrics["nms_iou"] = detector.config["nms_iou"]
        metrics["imgsz"] = detector.config["imgsz"]
    with (folder / "predictions.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    matrix = confusion_matrix(expected, predicted, labels=(*dataset.names, NO_PREDICTION))[:-1]
    write_matrix(folder, dataset.names, matrix)
    return metrics


def evaluate_task(dataset, model_root, output, device, batch, method):
    cv2.setNumThreads(2)
    methods = ("classic", "yolo") if method == "all" else (method,)
    if "yolo" in methods:
        import torch

        torch.set_num_threads(2)
    samples = dataset.split("test")
    for method in methods:
        folder = output / dataset.task / method
        folder.mkdir(parents=True, exist_ok=True)
        with threadpool_limits(limits=2):
            metrics = evaluate_method(dataset, samples, model_root, folder, method, device)
        if method == "yolo":
            detector = YoloDetector(dataset.task, model_root, device)
            results = detector.model.val(
                data=str(dataset.yolo_config()), split="test", device=device, batch=batch, workers=0,
                imgsz=detector.config["imgsz"], conf=0.001, iou=detector.config["nms_iou"], max_det=300,
                plots=False, project=str(Path("runs/val").resolve()), name=dataset.task, exist_ok=True,
            )
            metrics.update(map50=float(results.box.map50), map50_95=float(results.box.map))
        metrics["host"] = {"os": platform.platform(), "cpu": os.environ.get("PROCESSOR_IDENTIFIER", ""),
                           "python": platform.python_version(), "opencv": cv2.__version__,
                           "scikit_learn": version("scikit-learn"), "torch": version("torch"),
                           "ultralytics": version("ultralytics"), "threads": 2}
        save_json(folder / "metrics.json", metrics)
        print(f"{dataset.task}/{method}: accuracy {metrics['accuracy']:.4f}, "
              f"macro F1 {metrics['macro_f1']:.4f}, {metrics['mean_ms']:.2f} ms/citra", flush=True)
