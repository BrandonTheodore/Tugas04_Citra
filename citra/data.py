"""Akses arsip resmi dan split tanpa memindahkan keanggotaan citra."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import yaml

DATA_ROOT = Path("data/IF4073-Tugas4-Dataset")
MODEL_ROOT = Path("models")
TASKS = ("rock-paper-scissors", "playing-cards")
SPLITS = ("train", "valid", "test")
EXPECTED = {
    "rock-paper-scissors": (3, (161, 46, 23)),
    "playing-cards": (52, (70, 20, 10)),
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class Sample:
    path: Path
    label: str
    box: tuple[float, float, float, float]


class Dataset:
    def __init__(self, root: Path, task: str):
        self.root = (root / task).resolve()
        self.task = task
        self.config = yaml.safe_load((self.root / "data.yaml").read_text(encoding="utf-8"))
        names = self.config["names"]
        self.names = tuple(names[index] for index in range(len(names)))
        expected_classes, _ = EXPECTED[task]
        if len(self.names) != expected_classes or len(set(self.names)) != expected_classes:
            raise ValueError(f"Pemetaan kelas tidak sesuai untuk {task}.")

    def split(self, split: str) -> list[Sample]:
        folder = self.root / split
        samples = []
        counts = Counter()
        for path in sorted((folder / "images").iterdir()):
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            line = (folder / "labels" / f"{path.stem}.txt").read_text().split()
            if len(line) != 5:
                raise ValueError(f"Diperlukan satu anotasi YOLO per citra: {path}")
            class_id = int(line[0])
            if not 0 <= class_id < len(self.names):
                raise ValueError(f"ID kelas di luar pemetaan: {path}")
            label = self.names[class_id]
            box = tuple(float(value) for value in line[1:])
            if not all(0 <= value <= 1 for value in box) or min(box[2:]) == 0:
                raise ValueError(f"Anotasi tidak valid: {path}")
            samples.append(Sample(path, label, box))
            counts[label] += 1
        per_class = EXPECTED[self.task][1][SPLITS.index(split)]
        if any(counts[label] != per_class for label in self.names):
            raise ValueError(f"Jumlah citra per kelas pada {self.task}/{split} tidak sesuai: {counts}")
        return samples

    def yolo_config(self) -> Path:
        # Pertahankan pemetaan dan metadata data.yaml resmi. Gunakan jalur absolut
        # agar YOLO tidak menafsirkan ../train relatif ke working directory lain.
        config = dict(self.config, path=self.root.as_posix())
        config.update({key: f"{split}/images" for key, split in zip(("train", "val", "test"), SPLITS)})
        destination = Path("runs") / f"{self.task}.yaml"
        destination.parent.mkdir(exist_ok=True)
        destination.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        return destination.resolve()


def unpack_dataset(archive: Path, root: Path, tasks=TASKS):
    with ZipFile(archive) as source:
        for entry in source.infolist():
            path = Path(entry.filename)
            if len(path.parts) < 2 or path.parts[1] not in tasks:
                continue
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Jalur arsip tidak valid: {entry.filename}")
            target = root.joinpath(*path.parts[1:])
            if entry.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.exists() and target.stat().st_size == entry.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read(entry))


def read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Citra tidak dapat dibaca: {path}")
    return image


def write_image(path: Path, image: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"Citra tidak dapat disimpan: {path}")
    data.tofile(path)


def pixel_box(box, image):
    height, width = image.shape[:2]
    x, y, w, h = box
    return (
        max(0, round((x - w / 2) * width)), max(0, round((y - h / 2) * height)),
        min(width - 1, round((x + w / 2) * width)), min(height - 1, round((y + h / 2) * height)),
    )
