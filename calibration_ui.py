"""Desktop launcher and interactive calibration UI for posture assessment."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
from threading import Event, Thread
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from uuid import uuid4

import cv2
import torch
from ultralytics import YOLO

from calibration import CalibrationCollector, CalibrationError
from output_paths import create_dated_output_paths
from process_video_yolov8 import assess_side_view_posture, get_keypoints_conf, process_video_yolov8


WINDOW_NAME = "Posture calibration"
VIDEO_TYPES = [("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")]
WEBCAM_FRAME_SIZE = (1920, 1080)


def first_person_assessment(result):
    if result.keypoints is None or result.keypoints.xy is None:
        return None

    keypoints_xy = result.keypoints.xy.cpu().numpy()
    if len(keypoints_xy) == 0:
        return None

    keypoints_conf = get_keypoints_conf(result, len(keypoints_xy))
    person_conf = keypoints_conf[0] if keypoints_conf is not None else None
    return assess_side_view_posture(keypoints_xy[0], person_conf)


def draw_panel(frame, lines, color=(255, 255, 255)):
    overlay = frame.copy()
    panel_height = 54 + 32 * len(lines)
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], panel_height), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    for index, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (24, 42 + index * 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            color,
            2,
            cv2.LINE_AA,
        )


def draw_button(frame, label, rect, enabled=True):
    x1, y1, x2, y2 = rect
    fill = (50, 135, 60) if enabled else (90, 90, 90)
    cv2.rectangle(frame, (x1, y1), (x2, y2), fill, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (240, 240, 240), 2)
    text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)[0]
    text_x = x1 + max(8, (x2 - x1 - text_size[0]) // 2)
    text_y = y1 + (y2 - y1 + text_size[1]) // 2
    cv2.putText(frame, label, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)


def draw_countdown(frame, seconds_left, recording=False):
    """Show the start time prominently over the frozen video preview."""
    height, width = frame.shape[:2]
    cv2.addWeighted(frame, 0.27, frame, 0, 0, frame)
    color = (255, 255, 255)
    for label, relative_y, size, text_color in (
        ("REC | Calibration starts in" if recording else "Calibration starts in", 0.28, 0.85, color),
        (str(seconds_left), 0.58, 3.5, (90, 220, 255)),
        ("Hold your reference posture", 0.75, 0.7, color),
        ("Esc: cancel", 0.89, 0.5, color),
    ):
        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = max(1, round(size))
        (text_width, text_height), _ = cv2.getTextSize(label, font, size, thickness)
        scale = size * min(1.0, width * 0.9 / text_width, height * 0.18 / text_height)
        (text_width, text_height), _ = cv2.getTextSize(label, font, scale, thickness)
        origin = ((width - text_width) // 2, round(height * relative_y + text_height / 2))
        cv2.putText(frame, label, origin, font, scale, text_color, thickness, cv2.LINE_AA)


def point_in_rect(x, y, rect):
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2


def fit_for_display(frame, max_width=1280, max_height=800):
    height, width = frame.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)
    if scale == 1.0:
        return frame
    return cv2.resize(frame, (int(width * scale), int(height * scale)))


def keep_window_on_top():
    try:
        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)
    except cv2.error:
        pass  # Some HighGUI backends do not support topmost windows.


def open_webcam(camera_index):
    """Request native Full HD frames from the webcam."""
    if os.name == "nt":
        cap = cv2.VideoCapture(camera_index, cv2.CAP_MSMF)
    else:
        cap = cv2.VideoCapture(camera_index)
    if cap.isOpened():
        width, height = WEBCAM_FRAME_SIZE
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        except cv2.error:
            cap.release()
            raise
    return cap


def require_webcam_frame_size(frame, camera_index):
    """Check the actual frame because drivers can ignore capture settings."""
    height, width = frame.shape[:2]
    if (width, height) != WEBCAM_FRAME_SIZE:
        expected_width, expected_height = WEBCAM_FRAME_SIZE
        raise ValueError(
            f"Webcam {camera_index} returned {width}x{height}. "
            f"Select a camera that supports {expected_width}x{expected_height}."
        )


def run_calibration_session(
    video_path,
    model_name,
    duration_seconds=5.0,
    countdown_seconds=3.0,
    person_conf=0.8,
    auto_start=False,
):
    """Interactively select and measure a good-posture interval."""
    model = YOLO(model_name)
    device = 0 if torch.cuda.is_available() else "cpu"
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    calibration_frames = max(1, int(round(duration_seconds * fps)))
    state = {"name": "preview", "action": None, "buttons": {}}
    collector = CalibrationCollector()
    baseline = None
    error_message = ""
    frames_left = calibration_frames
    countdown_deadline = None
    last_annotated = None
    last_detection_ok = False
    window_shown = False

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for action, rect in state["buttons"].items():
            if point_in_rect(x, y, rect):
                state["action"] = action
                return

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    try:
        while True:
            if state["name"] in {"preview", "calibrating"}:
                ret, frame = cap.read()
                if not ret:
                    if state["name"] == "calibrating":
                        error_message = "The video ended before calibration was completed."
                        state["name"] = "failed"
                    else:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue

                results = model(frame, imgsz=480, device=device, conf=person_conf, verbose=False)
                result = results[0]
                assessment = first_person_assessment(result)
                last_detection_ok = bool(
                    assessment
                    and assessment["head_forward_ratio"] is not None
                    and assessment["trunk_angle"] is not None
                )
                last_annotated = result.plot()

                if state["name"] == "calibrating":
                    if assessment is None:
                        collector.total_frames += 1
                    else:
                        collector.add(assessment)
                    frames_left -= 1
                    if frames_left <= 0:
                        try:
                            baseline = collector.finish(
                                min_valid_frames=max(10, int(calibration_frames * 0.25)),
                                min_valid_ratio=0.5,
                            )
                            state["name"] = "review"
                        except CalibrationError as exc:
                            error_message = str(exc)
                            state["name"] = "failed"

            if last_annotated is None:
                continue

            display = fit_for_display(last_annotated.copy())
            height, width = display.shape[:2]
            state["buttons"] = {}

            if state["name"] == "preview":
                detection_text = "Pose detection: OK" if last_detection_ok else "Pose detection: NOT READY"
                detection_color = (90, 230, 90) if last_detection_ok else (80, 80, 255)
                start_hint = (
                    "Countdown starts when pose is detected.  Esc: cancel"
                    if auto_start else "Click START when ready.  Space: start / Esc: cancel"
                )
                draw_panel(
                    display,
                    [
                        "Sit in your good posture and make sure ear, shoulder, and hip are visible.",
                        detection_text,
                        start_hint,
                    ],
                    detection_color,
                )
                button = (max(20, width - 300), height - 82, width - 20, height - 20)
                draw_button(display, "START CALIBRATION", button, last_detection_ok)
                if last_detection_ok:
                    state["buttons"]["start"] = button

            elif state["name"] == "countdown":
                remaining = countdown_deadline - time.monotonic()
                if remaining <= 0:
                    state["name"] = "calibrating"
                    continue
                draw_countdown(display, math.ceil(remaining))

            elif state["name"] == "calibrating":
                completed = calibration_frames - frames_left
                progress = min(100.0, 100.0 * completed / calibration_frames)
                draw_panel(
                    display,
                    [
                        "CALIBRATING - keep your posture still",
                        f"Progress: {progress:5.1f}%",
                        f"Valid frames: {collector.valid_frames}/{collector.total_frames}",
                    ],
                    (80, 220, 255),
                )

            elif state["name"] == "review":
                draw_panel(
                    display,
                    [
                        "Calibration complete",
                        f"Head baseline: {baseline.head_forward_ratio:.4f}  (MAD {baseline.head_mad:.4f})",
                        f"Trunk baseline: {baseline.trunk_angle:.2f} deg  (MAD {baseline.trunk_mad:.2f})",
                        f"Valid frames: {baseline.valid_frames}/{baseline.total_frames}",
                    ],
                    (90, 230, 90),
                )
                retry = (20, height - 82, 220, height - 20)
                accept = (max(240, width - 300), height - 82, width - 20, height - 20)
                draw_button(display, "RETRY", retry)
                draw_button(display, "ACCEPT", accept)
                state["buttons"] = {"retry": retry, "accept": accept}

            elif state["name"] == "failed":
                draw_panel(
                    display,
                    [
                        "Calibration failed",
                        error_message,
                        "Adjust your position and try again.",
                    ],
                    (80, 80, 255),
                )
                retry = (20, height - 82, 220, height - 20)
                draw_button(display, "RETRY", retry)
                state["buttons"] = {"retry": retry}

            cv2.imshow(WINDOW_NAME, display)
            if not window_shown:
                keep_window_on_top()
                window_shown = True
            key = cv2.waitKey(1) & 0xFF
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                return None, model
            action = state.pop("action", None)
            state["action"] = None

            if key == 27:
                return None, model
            if state["name"] == "preview" and last_detection_ok and (
                auto_start or key == ord(" ") or action == "start"
            ):
                auto_start = False
                frames_left = calibration_frames
                if countdown_seconds > 0:
                    countdown_deadline = time.monotonic() + countdown_seconds
                    state["name"] = "countdown"
                else:
                    state["name"] = "calibrating"
            elif (key in (10, 13) or action == "accept") and state["name"] == "review":
                return baseline, model
            elif (key in (ord("r"), ord("R")) or action == "retry") and state["name"] in {"review", "failed"}:
                baseline = None
                error_message = ""
                collector = CalibrationCollector()
                state["name"] = "preview"
    finally:
        cap.release()
        try:
            cv2.destroyWindow(WINDOW_NAME)
        except cv2.error:
            pass


def record_webcam_session(
    camera_index, recording_path, model_name, duration_seconds, countdown_seconds,
    person_conf, calibration_enabled, auto_start,
):
    """Record raw camera frames while a worker estimates the calibration baseline."""
    model = YOLO(model_name)
    device = 0 if torch.cuda.is_available() else "cpu"

    def assess(frame):
        result = model(frame, imgsz=480, device=device, conf=person_conf, verbose=False)[0]
        return first_person_assessment(result)

    cap = open_webcam(camera_index)
    writer = None
    window_shown = False
    worker = ThreadPoolExecutor(max_workers=1) if calibration_enabled else None
    pending = None
    baseline = None
    collector = CalibrationCollector()
    phase = "preview" if calibration_enabled else "recording"
    pose_ready = False
    error_message = ""
    deadline = None
    stop_button = None
    stop_clicked = False

    def on_mouse(event, x, y, flags, param):
        nonlocal stop_clicked
        if event == cv2.EVENT_LBUTTONDOWN and stop_button and point_in_rect(x, y, stop_button):
            stop_clicked = True

    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open webcam {camera_index}.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0
        while True:
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Could not read a frame from webcam {camera_index}.")
            require_webcam_frame_size(frame, camera_index)
            now = time.monotonic()
            if writer is None:
                writer = cv2.VideoWriter(
                    str(recording_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, WEBCAM_FRAME_SIZE,
                )
                if not writer.isOpened():
                    raise ValueError(f"Could not create recording: {recording_path}")
            writer.write(frame)

            if pending is not None and pending.done():
                assessment = pending.result()
                pending = None
                if phase in {"calibrating", "finishing"}:
                    collector.add(assessment or {})
                elif phase == "preview":
                    pose_ready = bool(
                        assessment and assessment["head_forward_ratio"] is not None
                        and assessment["trunk_angle"] is not None
                    )

            if phase == "countdown" and now >= deadline:
                phase = "calibrating"
                deadline = now + duration_seconds
            if phase == "calibrating" and now >= deadline:
                phase = "finishing"
            if phase == "finishing" and pending is None:
                try:
                    baseline = collector.finish()
                    phase = "recording"
                except CalibrationError as exc:
                    error_message = str(exc)
                    phase = "failed"

            display = fit_for_display(frame.copy())
            stop_button = None
            if phase == "countdown":
                draw_countdown(display, math.ceil(deadline - now), recording=True)
            elif phase == "preview":
                draw_panel(display, [
                    "REC | Sit in your reference posture",
                    "Pose detected" if pose_ready else "Waiting for ear, shoulder and hip",
                    "Countdown starts when pose is detected" if auto_start else "Space: start when ready",
                    "Esc: stop and keep raw video",
                ])
            elif phase in {"calibrating", "finishing"}:
                seconds_left = max(0, math.ceil(deadline - now))
                draw_panel(display, [
                    f"REC | CALIBRATING - hold still ({seconds_left}s)",
                    f"Valid frames: {collector.valid_frames}/{collector.total_frames}",
                    "Esc: stop and keep raw video",
                ])
            elif phase == "failed":
                draw_panel(display, ["REC | Calibration failed", error_message, "R: retry / Esc: keep raw video"])
            else:
                status = "Calibration complete" if baseline is not None else "Calibration disabled"
                draw_panel(display, [f"REC | {status}", "Enter: stop and analyze / Esc: keep raw video"])
                height, width = display.shape[:2]
                if width >= 260 and height >= 220:
                    stop_button = (width - 250, height - 66, width - 16, height - 16)
                    draw_button(display, "STOP & ANALYZE", stop_button)

            cv2.imshow(WINDOW_NAME, display)
            if not window_shown:
                window_shown = True
                cv2.setMouseCallback(WINDOW_NAME, on_mouse)
                keep_window_on_top()
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                return False, None, model
            if phase == "recording" and (key in (10, 13) or stop_clicked):
                return True, baseline, model
            if phase == "failed" and key in (ord("r"), ord("R")):
                collector = CalibrationCollector()
                pose_ready = False
                phase = "preview"
                auto_start = True
            if phase == "preview" and pose_ready and (auto_start or key == ord(" ")):
                if pending is None:
                    phase = "countdown" if countdown_seconds > 0 else "calibrating"
                    deadline = now + (countdown_seconds if countdown_seconds > 0 else duration_seconds)
                else:
                    auto_start = True  # Honor Space once the in-flight preview sample returns.
            if pending is None and phase in {"preview", "calibrating"}:
                pending = worker.submit(assess, frame.copy())
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if window_shown:
            try:
                cv2.destroyWindow(WINDOW_NAME)
            except cv2.error:
                pass
        if worker is not None:
            worker.shutdown(wait=True)


class CameraPreview:
    """Hold one camera connection and publish only the latest preview image."""

    def __init__(self, camera_index):
        self.camera_index = camera_index
        self.latest = deque(maxlen=1)
        self.stop = Event()
        self.thread = Thread(target=self._capture, daemon=True)
        self.thread.start()

    def _capture(self):
        cap = None
        try:
            cap = open_webcam(self.camera_index)
            if not cap.isOpened():
                self.latest.append(f"Could not open camera {self.camera_index}.")
                return

            next_image = 0.0
            while not self.stop.is_set():
                if not cap.grab():
                    self.latest.append(f"Could not read camera {self.camera_index}.")
                    return
                now = time.monotonic()
                if now < next_image:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    self.latest.append(f"Could not read camera {self.camera_index}.")
                    return
                require_webcam_frame_size(frame, self.camera_index)
                rgb = cv2.cvtColor(fit_for_display(frame, 480, 270), cv2.COLOR_BGR2RGB)
                height, width = rgb.shape[:2]
                self.latest.append(f"P6\n{width} {height}\n255\n".encode("ascii") + rgb.tobytes())
                next_image = now + 0.2
        except ValueError as exc:
            self.latest.append(str(exc))
        except cv2.error:
            self.latest.append(f"Camera {self.camera_index} is unavailable.")
        finally:
            if cap is not None:
                cap.release()


class CalibrationLauncher:
    def __init__(self, root):
        self.root = root
        root.title("Posture assessment")
        root.resizable(False, False)

        project_dir = Path(__file__).resolve().parent.parent
        self.video_var = tk.StringVar()
        self.output_var = tk.StringVar(value=str(project_dir / "output_yolov8"))
        self.model_var = tk.StringVar(value=str(project_dir / "yolov8x-pose.pt"))
        self.duration_var = tk.StringVar(value="5.0")
        self.countdown_var = tk.StringVar(value="3.0")
        self.conf_var = tk.StringVar(value="0.8")
        self.use_calibration_var = tk.BooleanVar(value=True)
        self.auto_start_var = tk.BooleanVar(value=True)
        self.webcam_var = tk.BooleanVar(value=False)
        self.camera_index_var = tk.StringVar(value="0")
        self.status_var = tk.StringVar(value="Select a video to begin.")
        self.preview = None
        self.preview_target = None
        self.preview_photo = None
        self.busy = False

        self._build()
        root.protocol("WM_DELETE_WINDOW", self._close)
        root.after(100, self._update_preview)

    def _build(self):
        frame = ttk.Frame(self.root, padding=18)
        frame.grid(sticky="nsew")

        ttk.Label(frame, text="Posture assessment", font=("Segoe UI", 16, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 14)
        )
        self.video_entry, self.video_button = self._path_row(frame, 1, "Input video", self.video_var, self.choose_video)
        self._path_row(frame, 2, "Output folder", self.output_var, self.choose_output)
        self._path_row(frame, 3, "YOLO model", self.model_var, self.choose_model)

        ttk.Label(frame, text="Calibration duration (sec)").grid(row=4, column=0, sticky="w", pady=5)
        ttk.Entry(frame, textvariable=self.duration_var, width=12).grid(row=4, column=1, sticky="w", pady=5)
        ttk.Label(frame, text="Countdown (sec)").grid(row=5, column=0, sticky="w", pady=5)
        ttk.Entry(frame, textvariable=self.countdown_var, width=12).grid(row=5, column=1, sticky="w", pady=5)
        ttk.Label(frame, text="Person confidence").grid(row=6, column=0, sticky="w", pady=5)
        ttk.Entry(frame, textvariable=self.conf_var, width=12).grid(row=6, column=1, sticky="w", pady=5)

        ttk.Checkbutton(
            frame,
            text="Use personal calibration",
            variable=self.use_calibration_var,
        ).grid(row=7, column=0, columnspan=3, sticky="w", pady=(10, 5))

        ttk.Checkbutton(frame, text="Start countdown when pose is detected", variable=self.auto_start_var).grid(
            row=8, column=0, columnspan=3, sticky="w",
        )
        webcam_row = ttk.Frame(frame)
        webcam_row.grid(row=9, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Checkbutton(webcam_row, text="Record from webcam", variable=self.webcam_var, command=self._input_mode_changed).pack(side="left")
        ttk.Label(webcam_row, text="Camera index").pack(side="left", padx=(12, 4))
        self.camera_entry = ttk.Entry(webcam_row, textvariable=self.camera_index_var, width=6, state="disabled")
        self.camera_entry.pack(side="left")
        self.reload_camera_button = ttk.Button(
            webcam_row, text="Reload camera", command=self._reload_camera, state="disabled",
        )
        self.reload_camera_button.pack(side="left", padx=(8, 0))
        self.preview_label = ttk.Label(frame, anchor="center")
        self.preview_label.grid(row=10, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        self.preview_label.grid_remove()
        ttk.Separator(frame).grid(row=11, column=0, columnspan=3, sticky="ew", pady=10)
        ttk.Label(frame, textvariable=self.status_var, wraplength=560).grid(
            row=12, column=0, columnspan=3, sticky="w", pady=(0, 10)
        )
        self.start_button = ttk.Button(frame, text="Start", command=self.start)
        self.start_button.grid(row=13, column=0, columnspan=3, sticky="ew")

    def _path_row(self, parent, row, label, variable, command):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=5)
        entry = ttk.Entry(parent, textvariable=variable, width=58)
        entry.grid(row=row, column=1, sticky="ew", padx=8, pady=5)
        button = ttk.Button(parent, text="Browse", command=command)
        button.grid(row=row, column=2, pady=5)
        return entry, button

    def _input_mode_changed(self):
        use_webcam = self.webcam_var.get()
        self.video_entry.configure(state="disabled" if use_webcam else "normal")
        self.video_button.configure(state="disabled" if use_webcam else "normal")
        self.camera_entry.configure(state="normal" if use_webcam else "disabled")
        self.reload_camera_button.configure(state="normal" if use_webcam else "disabled")
        self.status_var.set("Check the framing, then select Start to record." if use_webcam else "Select a video to begin.")
        if use_webcam:
            self.preview_label.grid()
        else:
            self.preview_label.grid_remove()
        self._refresh_preview()

    def _reload_camera(self):
        if self.busy:
            return
        if self.preview is not None:
            self.preview.stop.set()
        self.preview_target = None
        self._refresh_preview()

    def _show_preview_text(self, text):
        self.preview_label.configure(image="", text=text)
        self.preview_photo = None

    def _update_preview(self):
        self._refresh_preview()
        self.root.after(100, self._update_preview)

    def _refresh_preview(self):
        enabled = self.webcam_var.get() and not self.busy
        desired = None
        if enabled:
            try:
                index = int(self.camera_index_var.get())
                if index >= 0:
                    desired = index
            except ValueError:
                pass

        if desired != self.preview_target:
            if self.preview is not None:
                self.preview.stop.set()
            self.preview_target = desired
            self._show_preview_text(f"Opening camera {desired}..." if desired is not None else "")
        if enabled and desired is None:
            self._show_preview_text("Enter a camera index of 0 or greater.")

        if self.preview is not None and self.preview.stop.is_set():
            if self.preview.thread.is_alive():
                return
            self.preview = None

        if desired is None:
            return
        if self.preview is None:
            self.preview = CameraPreview(desired)
        if self.preview.latest:
            image = self.preview.latest.pop()
            if isinstance(image, str):
                self._show_preview_text(image)
            else:
                self.preview_photo = tk.PhotoImage(master=self.root, data=image, format="PPM")
                self.preview_label.configure(image=self.preview_photo, text="")

    def _close(self):
        if self.preview is not None:
            self.preview.stop.set()
        self.root.destroy()

    def _after_preview_released(self, callback):
        if self.preview is not None and self.preview.thread.is_alive():
            self.root.after(50, self._after_preview_released, callback)
        else:
            callback()

    def choose_video(self):
        path = filedialog.askopenfilename(filetypes=VIDEO_TYPES)
        if not path:
            return
        self.video_var.set(path)

    def choose_output(self):
        path = filedialog.askdirectory(initialdir=self.output_var.get() or None)
        if path:
            self.output_var.set(path)

    def choose_model(self):
        path = filedialog.askopenfilename(filetypes=[("PyTorch weights", "*.pt"), ("All files", "*.*")])
        if path:
            self.model_var.set(path)

    def start(self):
        if self.busy:
            return
        use_webcam = self.webcam_var.get()
        camera_index = None
        try:
            if use_webcam:
                camera_index = int(self.camera_index_var.get())
                if camera_index < 0:
                    raise ValueError("Camera index must be zero or greater.")
                video_path = Path(f"webcam_{uuid4().hex[:8]}.mp4")
            else:
                video_path = Path(self.video_var.get())
                if not video_path.is_file():
                    raise ValueError("Select an existing input video.")
            output_root_text = self.output_var.get().strip()
            model_path = Path(self.model_var.get())
            duration = float(self.duration_var.get())
            countdown = float(self.countdown_var.get())
            person_conf = float(self.conf_var.get())
            if not model_path.is_file():
                raise ValueError("Select an existing YOLO model file.")
            if not output_root_text:
                raise ValueError("Select an output folder.")
            output_root = Path(output_root_text)
            if not (math.isfinite(duration) and math.isfinite(countdown)) or duration <= 0 or countdown < 0:
                raise ValueError("Duration must be positive and countdown must not be negative.")
            if not 0 < person_conf <= 1:
                raise ValueError("Person confidence must be between 0 and 1.")
        except ValueError as exc:
            messagebox.showerror("Invalid settings", str(exc))
            return

        self.busy = True
        self.start_button.state(["disabled"])
        self._refresh_preview()
        self._after_preview_released(lambda: self._process(
            camera_index, video_path, output_root, model_path, duration, countdown, person_conf,
        ))

    def _process(self, camera_index, video_path, output_root, model_path, duration, countdown, person_conf):
        use_webcam = camera_index is not None
        calibration_enabled = self.use_calibration_var.get()
        output_mode = "calibrated" if calibration_enabled else "uncalibrated"
        recording_path = None

        try:
            output_path, csv_path = create_dated_output_paths(video_path, output_root, mode=output_mode)
            baseline = None
            loaded_model = None
            if use_webcam:
                recording_path = output_path.parent / f"{output_path.stem.removesuffix('_yolov8')}_raw.mp4"
                video_path = recording_path
                self.status_var.set("Opening the webcam and loading the model...")
                self.root.update_idletasks()
                self.root.withdraw()
                analyze, baseline, loaded_model = record_webcam_session(
                    camera_index, video_path, str(model_path), duration, countdown,
                    person_conf, calibration_enabled, self.auto_start_var.get(),
                )
                self.root.deiconify()
                if not analyze:
                    self.status_var.set(f"Raw recording saved: {video_path}")
                    return
            elif calibration_enabled:
                self.status_var.set("Loading the model and opening calibration preview...")
                self.root.update_idletasks()
                self.root.withdraw()
                baseline, loaded_model = run_calibration_session(
                    str(video_path),
                    str(model_path),
                    duration_seconds=duration,
                    countdown_seconds=countdown,
                    person_conf=person_conf,
                    auto_start=self.auto_start_var.get(),
                )
                self.root.deiconify()
                if baseline is None:
                    self.status_var.set("Calibration was cancelled.")
                    return

            self.status_var.set("Processing the video. Progress is shown in the terminal.")
            self.root.update_idletasks()
            process_video_yolov8(
                str(video_path),
                output_path=str(output_path),
                csv_path=str(csv_path),
                model_name=str(model_path),
                person_conf=person_conf,
                calibration_baseline=baseline,
                model=loaded_model,
            )
            if use_webcam and not output_path.is_file():
                raise ValueError("The recording could not be analyzed.")
            self.status_var.set(f"Completed: {output_path}")
            messagebox.showinfo("Completed", f"Processing completed.\n\n{output_path}")
        except Exception as exc:
            self.root.deiconify()
            self.status_var.set("Processing failed.")
            error = str(exc)
            if recording_path is not None and recording_path.is_file():
                error += f"\n\nRaw recording: {recording_path}"
            messagebox.showerror("Error", error)
        finally:
            self.busy = False
            self.start_button.state(["!disabled"])
            self._refresh_preview()


def main():
    parser = argparse.ArgumentParser(description="Launch the posture calibration UI.")
    parser.add_argument("video", nargs="?", type=Path, help="Start with this input video.")
    parser.add_argument("--countdown", type=float, default=3.0, help="Seconds before calibration.")
    args = parser.parse_args()
    if args.video is not None:
        args.video = args.video.resolve()
    os.chdir(Path(__file__).resolve().parent)
    root = tk.Tk()
    launcher = CalibrationLauncher(root)
    launcher.countdown_var.set(str(args.countdown))
    if args.video is not None:
        launcher.video_var.set(str(args.video))
        root.after_idle(launcher.start)
    root.mainloop()


if __name__ == "__main__":
    main()
