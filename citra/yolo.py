"""Fine-tuning YOLO11n dan inferensi dari piksel BGR."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil

import cv2
import numpy as np
import yaml

from .data import MODEL_ROOT

NMS_IOU = 0.70
IMAGE_SIZES = {"rock-paper-scissors": 416, "playing-cards": 512}


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[int, int, int, int]


def load_yolo(path):
    if "YOLO_CONFIG_DIR" not in os.environ:
        settings = Path(".ultralytics").resolve()
        settings.mkdir(exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(settings)
    from ultralytics import YOLO

    return YOLO(path, task="detect")


class YoloDetector:
    def __init__(self, task, model_root=MODEL_ROOT, device="cpu", confidence=None):
        path = Path(model_root) / task / "yolo.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Bobot YOLO belum tersedia: {path}")
        self.model = load_yolo(path)
        self.config = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        self.confidence = self.config["confidence"] if confidence is None else confidence
        self.device = device

    def predict(self, image):
        result = self.model.predict(
            image, device=self.device, imgsz=self.config["imgsz"], verbose=False,
            conf=self.confidence, iou=self.config["nms_iou"], max_det=300, rect=False,
        )[0]
        rows = result.boxes.data.cpu().numpy()
        return sorted(
            (Detection(result.names[int(cls)], float(conf), tuple(np.rint(box).astype(int)))
             for *box, conf, cls in rows),
            key=lambda detection: detection.confidence,
            reverse=True,
        )


def draw_detections(image, detections):
    canvas = image.copy()
    scale = max(0.45, max(canvas.shape[:2]) / 900)
    thickness = max(1, round(scale * 2))
    color = (115, 100, 10)
    for detection in reversed(detections):
        x1, y1, x2, y2 = detection.box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness + 1)
        text = f"{detection.label}  {detection.confidence:.1%}"
        (w, h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        y = max(y1, h + baseline + 5)
        cv2.rectangle(canvas, (x1, y - h - baseline - 5), (x1 + w + 8, y), color, -1)
        cv2.putText(canvas, text, (x1 + 4, y - baseline - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return canvas


def train_yolo(dataset, epochs, device, batch, workers, pretrained, cache, model_root=MODEL_ROOT,
               run_name=None, resume=None, lr0=0.002, amp=None):
    dataset.split("train")
    dataset.split("valid")
    task = dataset.task
    name = run_name or task
    params = {
        "imgsz": IMAGE_SIZES[task], "epochs": epochs, "batch": batch,
        "optimizer": "AdamW", "lr0": lr0, "patience": 12, "seed": 4073,
        "workers": workers, "degrees": 8.0, "translate": 0.10, "scale": 0.25,
        "fliplr": 0.5 if task == "rock-paper-scissors" else 0.0, "mosaic": 0.4,
        "close_mosaic": min(5, epochs), "amp": str(device) != "cpu" if amp is None else amp,
    }
    model = load_yolo(resume or pretrained)
    model.train(
        data=str(dataset.yolo_config()), project=str(Path("runs/yolo").resolve()),
        name=name, device=device, cache=cache, exist_ok=True, plots=True,
        resume=bool(resume), **params,
    )
    path = Path(model_root) / task / "yolo.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model.trainer.best, path)
    save_dir = Path(model.trainer.save_dir)
    arguments = yaml.safe_load((save_dir / "args.yaml").read_text(encoding="utf-8"))
    for key in ("data", "project", "save_dir"):
        value = Path(arguments[key])
        if value.is_absolute() and value.is_relative_to(Path.cwd()):
            arguments[key] = value.relative_to(Path.cwd()).as_posix()
    (path.parent / "yolo-args.yaml").write_text(yaml.safe_dump(arguments, sort_keys=False), encoding="utf-8")
    shutil.copy2(save_dir / "results.csv", path.parent / "yolo-results.csv")
    config = dict(imgsz=params["imgsz"], nms_iou=NMS_IOU, confidence=0.25,
                  pretrained=Path(pretrained).name, train=params, device=device)
    path.with_suffix(".json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
