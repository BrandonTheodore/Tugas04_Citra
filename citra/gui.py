"""GUI pengenalan citra, video, dan webcam."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter, perf_counter_ns
import tkinter as tk
from tkinter import filedialog, ttk

import cv2
from PIL import Image, ImageOps, ImageTk

from .data import MODEL_ROOT, read_image
from .video import VideoStream

TASK_LABELS = {"Batu, gunting, kertas": "rock-paper-scissors", "Kartu remi": "playing-cards"}
GESTURE_LABELS = {"rock": "Batu", "paper": "Kertas", "scissors": "Gunting"}
CLASSIC_METHOD = "Klasik · HOG–SVM"
YOLO_METHOD = "Deep learning · YOLO11n"
BACKGROUND = "#eff4f3"
PANEL = "#ffffff"
CANVAS = "#e8eeee"
INK = "#122826"
MUTED = "#4c6260"
TEAL = "#14665e"


class Preview(tk.Canvas):
    def __init__(self, parent, placeholder):
        super().__init__(parent, bg=CANVAS, borderwidth=0, highlightthickness=0, width=350, height=300)
        self.placeholder = placeholder
        self.content = None
        self.photo = None
        self.bind("<Configure>", self.redraw)

    def show(self, image=None):
        if image is None:
            self.content = None
        else:
            layout = cv2.COLOR_GRAY2RGB if image.ndim == 2 else cv2.COLOR_BGR2RGB
            self.content = Image.fromarray(cv2.cvtColor(image, layout))
        self.redraw()

    def redraw(self, event=None):
        self.delete("all")
        width, height = self.winfo_width(), self.winfo_height()
        if self.content is None:
            self.create_text(width / 2, height / 2, text=self.placeholder, fill=MUTED,
                             font=("Segoe UI", 11), width=max(40, width - 30))
        else:
            image = ImageOps.contain(self.content, (max(1, width - 24), max(1, height - 24)))
            self.photo = ImageTk.PhotoImage(image)
            self.create_image(width / 2, height / 2, image=self.photo)


class App:
    def __init__(self, root, model_root, device="cpu"):
        self.root = root
        self.model_root = model_root
        self.device = device
        self.image = None
        self.future = None
        self.stream = None
        self.video_frame = None
        self.display_times = deque(maxlen=24)
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.detectors = {}
        self.task = tk.StringVar(value=next(iter(TASK_LABELS)))
        self.method = tk.StringVar(value=CLASSIC_METHOD)
        self.camera = tk.StringVar(value="0")
        self.fps = tk.StringVar(value="— fps")
        self.filename = tk.StringVar(value="Belum ada citra")
        self.status = tk.StringVar(value="Pilih citra untuk menjalankan pengenalan.")
        self.label = tk.StringVar(value="—")
        self.confidence = tk.StringVar(value="—")
        self.latency = tk.StringVar(value="—")
        self.preview_title = tk.StringVar(value="Hasil pemrosesan")

        root.title("Pengenalan Objek · IF4073")
        root.geometry("1080x720")
        root.minsize(780, 600)
        root.configure(bg=BACKGROUND)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Control-o>", lambda event: self.open_image())
        root.bind("<Return>", lambda event: self.run())
        self.build()

    def build(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TCombobox", padding=7, font=("Segoe UI", 10), fieldbackground=PANEL)
        style.configure("TButton", padding=(12, 7), font=("Segoe UI", 10, "bold"))
        style.configure("Accent.TButton", background=TEAL, foreground="white")
        style.map("Accent.TButton", background=[("active", "#1b756c"), ("disabled", "#d2dedc")],
                  foreground=[("disabled", MUTED)])

        header = tk.Frame(self.root, bg=INK, padx=28, pady=16)
        header.pack(fill="x")
        tk.Label(header, text="IF4073  /  PEMROSESAN CITRA DIGITAL", bg=INK, fg="#91c5ba",
                 font=("Segoe UI", 9, "bold")).pack(anchor="w")
        tk.Label(header, text="Pengenalan objek", bg=INK, fg="white",
                 font=("Segoe UI", 24, "bold")).pack(anchor="w")

        body = tk.Frame(self.root, bg=BACKGROUND, padx=26, pady=16)
        body.pack(fill="both", expand=True)
        controls = tk.Frame(body, bg=BACKGROUND)
        controls.pack(fill="x", pady=(0, 12))
        for column, (title, state, options) in enumerate((
            ("Permasalahan", self.task, tuple(TASK_LABELS)),
            ("Metode", self.method, (CLASSIC_METHOD, YOLO_METHOD)),
        )):
            tk.Label(controls, text=title, bg=BACKGROUND, fg=INK,
                     font=("Segoe UI", 10, "bold")).grid(row=0, column=column, sticky="w", pady=(0, 4))
            combo = ttk.Combobox(controls, textvariable=state, values=options, state="readonly", width=24)
            combo.grid(row=1, column=column, sticky="ew", padx=(0, 12))
            combo.bind("<<ComboboxSelected>>", self.change_option)
            controls.columnconfigure(column, weight=1)
            if column == 0:
                self.task_menu = combo
            else:
                self.method_menu = combo
        self.open_button = ttk.Button(controls, text="Buka citra", command=self.open_image)
        self.open_button.grid(row=1, column=2, padx=(0, 8))
        self.run_button = ttk.Button(controls, text="Kenali", command=self.run, style="Accent.TButton")
        self.run_button.grid(row=1, column=3)
        self.run_button.state(["disabled"])

        video_controls = tk.Frame(body, bg=PANEL, padx=10, pady=7)
        video_controls.pack(fill="x", pady=(0, 12))
        tk.Label(video_controls, text="Kamera", bg=PANEL, fg=INK,
                 font=("Segoe UI", 10, "bold")).pack(side="left", padx=(0, 6))
        self.camera_number = ttk.Spinbox(video_controls, from_=0, to=99, width=4, textvariable=self.camera)
        self.camera_number.pack(side="left", padx=(0, 8))
        self.camera_start = ttk.Button(video_controls, text="Mulai webcam", command=self.start_camera)
        self.camera_start.pack(side="left", padx=(0, 7))
        self.video_open = ttk.Button(video_controls, text="Buka video", command=self.open_video)
        self.video_open.pack(side="left", padx=(0, 7))
        self.video_stop = ttk.Button(video_controls, text="Hentikan", command=self.stop_video)
        self.video_stop.pack(side="left")
        self.video_stop.state(["disabled"])
        tk.Label(video_controls, textvariable=self.fps, bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 10, "bold")).pack(side="right", padx=4)

        previews = tk.Frame(body, bg=BACKGROUND)
        previews.pack(fill="both", expand=True)
        previews.columnconfigure(0, weight=1, uniform="preview")
        previews.columnconfigure(1, weight=1, uniform="preview")
        previews.rowconfigure(0, weight=1)
        self.original = self.preview_panel(previews, 0, "Citra masukan", "Buka citra untuk melihat pratinjau")
        self.processed = self.preview_panel(previews, 1, self.preview_title, "Hasil akan tampil setelah pengenalan")

        results = tk.Frame(body, bg=PANEL, padx=15, pady=10)
        results.pack(fill="x", pady=(12, 0))
        for column, (title, variable) in enumerate((
            ("Prediksi", self.label), ("Confidence YOLO", self.confidence), ("Waktu pemrosesan", self.latency),
        )):
            results.columnconfigure(column, weight=1, uniform="result")
            tk.Label(results, text=title, fg=MUTED, bg=PANEL, font=("Segoe UI", 10)).grid(
                row=0, column=column, sticky="w", padx=8)
            tk.Label(results, textvariable=variable, fg=INK, bg=PANEL, font=("Segoe UI", 16, "bold")).grid(
                row=1, column=column, sticky="w", padx=8)
        tk.Label(body, textvariable=self.status, bg=BACKGROUND, fg=MUTED,
                 font=("Segoe UI", 10), wraplength=730, justify="left").pack(anchor="w", pady=(7, 0))

    def preview_panel(self, parent, column, title, placeholder):
        panel = tk.Frame(parent, bg=PANEL, padx=12, pady=10)
        panel.grid(row=0, column=column, sticky="nsew",
                   padx=(0, 6) if column == 0 else (6, 0))
        title_options = {"textvariable": title} if isinstance(title, tk.StringVar) else {"text": title}
        tk.Label(panel, **title_options, bg=PANEL, fg=INK,
                 font=("Segoe UI", 12, "bold")).pack(anchor="w")
        tk.Label(panel, textvariable=self.filename if column == 0 else None, text="" if column == 0 else " ",
                 bg=PANEL, fg=MUTED, font=("Segoe UI", 9), wraplength=320, justify="left").pack(anchor="w")
        canvas = Preview(panel, placeholder)
        canvas.pack(fill="both", expand=True, pady=(5, 0))
        return canvas

    def open_image(self):
        if self.future is not None or self.stream is not None:
            return
        path = filedialog.askopenfilename(title="Pilih citra", filetypes=[
            ("Citra", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Semua berkas", "*.*"),
        ])
        if path:
            try:
                self.load_image(Path(path))
            except (OSError, ValueError, cv2.error) as error:
                self.status.set(str(error))

    def load_image(self, path):
        self.image = read_image(path)
        self.filename.set(path.name)
        self.original.show(self.image)
        self.run_button.state(["!disabled"])
        self.change_option()

    def change_option(self, event=None):
        for variable in (self.label, self.confidence, self.latency):
            variable.set("—")
        self.preview_title.set("Hasil pemrosesan")
        self.processed.show()
        if self.image is not None:
            self.status.set("Citra siap. Pilih Kenali untuk menjalankan metode.")

    def run(self):
        if self.image is None or self.future is not None or self.stream is not None:
            return
        self.set_busy(True)
        self.status.set("Memproses citra…")
        task = TASK_LABELS[self.task.get()]
        method = "classic" if self.method.get() == CLASSIC_METHOD else "yolo"
        self.future = self.executor.submit(self.recognize, task, method, self.image)
        self.root.after(50, self.finish)

    def recognize(self, task, method, image):
        key = (task, method)
        if method == "classic":
            from threadpoolctl import threadpool_limits

            from .classic import ClassicClassifier

            with threadpool_limits(limits=2):
                if key not in self.detectors:
                    self.detectors[key] = ClassicClassifier(task, self.model_root)
                start = perf_counter_ns()
                result = self.detectors[key].predict(image)
                elapsed = (perf_counter_ns() - start) / 1e6
                return result.label, None, elapsed, result.title, result.preview

        from .yolo import YoloDetector, draw_detections

        if key not in self.detectors:
            import torch

            torch.set_num_threads(2)
            detector = YoloDetector(task, self.model_root, device=self.device)
            detector.predict(image)
            self.detectors[key] = detector
        start = perf_counter_ns()
        detections = self.detectors[key].predict(image)
        elapsed = (perf_counter_ns() - start) / 1e6
        top = detections[0] if detections else None
        return (top.label if top else None, top.confidence if top else None, elapsed,
                "Hasil deteksi YOLO", draw_detections(image, detections))

    def finish(self):
        if not self.future.done():
            self.root.after(50, self.finish)
            return
        try:
            result = self.future.result()
            self.show_result(result)
            self.status.set("Pengenalan selesai." if result[0] else "Objek belum berhasil dikenali.")
        except Exception as error:
            self.status.set(f"Pengenalan gagal dijalankan. {error}")
        finally:
            self.future = None
            self.set_busy(False)

    def show_result(self, result):
        label, confidence, elapsed, title, preview = result
        self.preview_title.set(title)
        self.processed.show(preview)
        self.label.set(GESTURE_LABELS.get(label, label) if label else "Gagal mengenali")
        self.confidence.set(f"{confidence:.1%}" if confidence is not None else "—")
        self.latency.set(f"{elapsed:.1f} ms")

    def start_camera(self):
        try:
            source = int(self.camera.get())
            if source < 0:
                raise ValueError
        except ValueError:
            self.status.set("Masukkan nomor kamera 0 atau lebih.")
            return
        self.start_video(source)

    def open_video(self):
        if self.future is not None or self.stream is not None:
            return
        path = filedialog.askopenfilename(title="Pilih video", filetypes=[
            ("Video", "*.mp4 *.avi *.mkv *.mov *.wmv"), ("Semua berkas", "*.*"),
        ])
        if path:
            self.start_video(Path(path))

    def start_video(self, source):
        if self.future is not None or self.stream is not None:
            return
        self.image = None
        self.method.set(YOLO_METHOD)
        self.filename.set(f"Webcam {source}" if isinstance(source, int) else source.name)
        self.original.show()
        self.change_option()
        self.display_times.clear()
        self.fps.set("— fps")
        self.stream = VideoStream(source)
        self.set_busy(True)
        self.status.set("Membuka webcam…" if self.stream.is_camera else "Membuka video…")
        self.root.after(10, self.poll_video)

    def poll_video(self):
        stream = self.stream
        ended = stream.finished.is_set()
        if self.future is not None and self.future.done():
            try:
                result = self.future.result()
                if not stream.stop_requested.is_set():
                    self.original.show(self.video_frame)
                    self.show_result(result)
                    stream.play()
                    self.display_times.append(perf_counter())
                    if len(self.display_times) > 1:
                        fps = (len(self.display_times) - 1) / (self.display_times[-1] - self.display_times[0])
                        self.fps.set(f"{fps:.1f} fps")
                    self.status.set("Webcam aktif." if stream.is_camera else "Memutar video.")
            except Exception as error:
                self.status.set(f"Deteksi video gagal dijalankan. {error}")
                stream.stop()
            finally:
                self.future = None
                self.video_frame = None

        if self.future is None and not stream.stop_requested.is_set():
            frame = stream.take()
            if frame is not None:
                self.video_frame = frame
                task = TASK_LABELS[self.task.get()]
                self.future = self.executor.submit(self.recognize, task, "yolo", frame)

        if self.future is None and ended:
            self.stream = None
            self.set_busy(False)
            if stream.error:
                self.status.set(stream.error)
            elif self.status.get() == "Menghentikan…":
                self.status.set("Webcam dihentikan." if stream.is_camera else "Video dihentikan.")
            elif not stream.stop_requested.is_set():
                self.status.set("Video selesai.")
            return
        self.root.after(10, self.poll_video)

    def stop_video(self):
        if self.stream is not None:
            self.stream.stop()
            self.video_stop.state(["disabled"])
            self.status.set("Menghentikan…")

    def set_busy(self, busy):
        self.task_menu.configure(state="disabled" if busy else "readonly")
        self.method_menu.configure(state="disabled" if busy else "readonly")
        state = ["disabled"] if busy else ["!disabled"]
        for button in (self.open_button, self.camera_start, self.video_open, self.camera_number):
            button.state(state)
        self.run_button.state(["disabled"] if busy or self.image is None else ["!disabled"])
        self.video_stop.state(["!disabled"] if self.stream is not None else ["disabled"])

    def close(self):
        if self.stream is not None:
            self.stream.stop()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def launch(model_root=MODEL_ROOT, device="cpu"):
    cv2.setNumThreads(2)
    root = tk.Tk()
    App(root, model_root, device)
    root.mainloop()
