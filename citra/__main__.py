"""Antarmuka baris perintah untuk menjalankan eksperimen dan GUI."""

import argparse
import os
from pathlib import Path


def main():
    os.environ.setdefault("MPLCONFIGDIR", str(Path("tmp/matplotlib").resolve()))
    from .data import DATA_ROOT, MODEL_ROOT, TASKS, Dataset, unpack_dataset

    parser = argparse.ArgumentParser(description="Pengenalan objek IF4073")
    parser.add_argument("--data", type=Path, default=DATA_ROOT, help="Folder yang memuat kedua dataset.")
    parser.add_argument("--models", type=Path, default=MODEL_ROOT, help="Folder artefak model.")
    commands = parser.add_subparsers(dest="command", required=True)
    gui = commands.add_parser("gui", help="Buka aplikasi citra, video, dan webcam.")
    gui.add_argument("--device", default="cpu", help="Perangkat inferensi YOLO (cpu atau indeks GPU).")
    prepare = commands.add_parser("prepare", help="Ekstrak dataset resmi.")
    prepare.add_argument("archive", type=Path)
    classic = commands.add_parser("train-classic", help="Latih dan pilih parameter SVM.")
    yolo = commands.add_parser("train-yolo", help="Fine-tune YOLO11n.")
    yolo.add_argument("--pretrained", default="yolo11n.pt")
    yolo.add_argument("--epochs", type=int, required=True)
    yolo.add_argument("--device", default="cpu")
    yolo.add_argument("--batch", type=int, default=16)
    yolo.add_argument("--workers", type=int, default=0)
    yolo.add_argument("--cache", choices=("ram", "disk"))
    yolo.add_argument("--lr0", type=float, default=0.002)
    yolo.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    yolo.add_argument("--name")
    yolo.add_argument("--resume", type=Path, help="Lanjutkan dari konfigurasi checkpoint Ultralytics.")
    evaluate = commands.add_parser("evaluate", help="Evaluasi kedua metode pada split test.")
    evaluate.add_argument("--device", default="cpu", help="Perangkat inferensi YOLO.")
    evaluate.add_argument("--batch", type=int, default=8)
    evaluate.add_argument("--output", type=Path, default=Path("hasil"))
    evaluate.add_argument("--method", choices=("classic", "yolo", "all"), default="all")
    calibrate = commands.add_parser("calibrate", help="Pilih ambang YOLO menggunakan split valid.")
    calibrate.add_argument("--device", default="cpu")
    calibrate.add_argument("--batch", type=int, default=8)
    for command in (prepare, classic, yolo, evaluate, calibrate):
        command.add_argument("--task", choices=(*TASKS, "all"), default="all")
    args = parser.parse_args()

    if args.command == "gui":
        from .gui import launch

        launch(args.models, args.device)
        return
    tasks = TASKS if args.task == "all" else (args.task,)
    if args.command == "prepare":
        unpack_dataset(args.archive, args.data, tasks)
    for task in tasks:
        dataset = Dataset(args.data, task)
        if args.command == "prepare":
            for split in ("train", "valid", "test"):
                print(f"{task}/{split}: {len(dataset.split(split))} citra")
        elif args.command == "train-classic":
            from .classic import fit_classifier

            fit_classifier(dataset, args.models)
        elif args.command == "train-yolo":
            from .yolo import train_yolo

            train_yolo(dataset, args.epochs, args.device, args.batch, args.workers,
                       args.pretrained, args.cache or False, model_root=args.models, run_name=args.name,
                       resume=args.resume, lr0=args.lr0, amp=args.amp)
        elif args.command == "evaluate":
            from .evaluate import evaluate_task

            evaluate_task(dataset, args.models, args.output, args.device, args.batch, args.method)
        elif args.command == "calibrate":
            from .evaluate import calibrate_yolo

            calibrate_yolo(dataset, args.models, args.device, args.batch)


if __name__ == "__main__":
    main()
