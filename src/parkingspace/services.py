"""Playback design: why the video stays smooth.

Three things run at the same time and never wait for each other:

1. FrameReader thread   - decodes the video, keeps real-time speed (drops frames
                          instead of slowing down) and shrinks frames once to the
                          size of the preview window.
2. DetectionWorker      - runs YOLO + parking analysis every few seconds and builds
                          a small overlay image (boxes, labels, counter).
3. Main thread          - only does: take newest frame -> paste overlay -> imshow.
"""

import os
import time
import threading
from typing import Tuple, Optional
from dataclasses import dataclass

import cv2
import torch
import numpy as np
from ultralytics import YOLO

from .config import Config, resolve_path
from .pipeline import process_frame, get_reference_size
from .regions import load_regions_from_file, get_thresholds
from .logger import get_logger
from .performance import get_performance_monitor
from .exceptions import ModelLoadError, RegionLoadError, ProcessingError


@dataclass
class DetectionResult:
    vehicle_mask: np.ndarray
    detection_time: float
    vehicle_count: int


@dataclass
class FrameProcessingResult:
    result_image: np.ndarray
    empty_spaces: int
    parking_space_boxes: np.ndarray
    processing_time: float


@dataclass
class OverlayResult:
    image: np.ndarray        # BGR pixels to paste (display size)
    mask: np.ndarray         # uint8, non-zero where `image` must be pasted
    empty_spaces: int
    vehicle_count: int
    detection_seconds: float
    analysis_seconds: float


def _precision_kwargs(device: str) -> dict:
    """FP16 on CUDA only; works with old (`half`) and new (`quantize`) ultralytics.

    Passing `half=False` on CPU makes new ultralytics versions print a
    deprecation warning on every single call, so nothing is passed on CPU.
    """
    if "cuda" not in str(device):
        return {}
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
        if "quantize" in DEFAULT_CFG_DICT:
            return {"quantize": 16}
    except Exception:
        pass
    return {"half": True}


class ModelService:

    def __init__(self, config: Config):
        self.config = config
        self.logger = get_logger(__name__)
        self.model: Optional[YOLO] = None
        self._warmup_done = False

    def load_model(self) -> None:
        load_start = time.time()

        try:
            self.logger.info(f"Loading YOLO model: {self.config.model_path}")

            self.model = YOLO(self.config.model_path)
            self.model.to(self.config.device)

            self._apply_model_optimizations()
            self._synthetic_prewarm()

            load_time = time.time() - load_start
            self.logger.info(f"YOLO model ready in {load_time:.2f}s")

        except Exception as e:
            raise ModelLoadError(
                f"Failed to load YOLO model '{self.config.model_path}': {e}. "
                "If this is the first run, an internet connection is needed once "
                "to download the weights (or place yolo11n-seg.pt in the project folder)."
            )

    def load_model_fast(self, pre_loaded_model=None) -> None:
        if pre_loaded_model:
            self.logger.info("Using pre-loaded model")
            self.model = pre_loaded_model
            self._apply_model_optimizations()
            self._warmup_done = True
            return

        self.load_model()

    def preload_model_async(self):
        def load_async():
            try:
                self.load_model()
            except Exception as e:
                self.logger.warning(f"Background model loading failed: {e}")

        thread = threading.Thread(target=load_async, daemon=True)
        thread.start()
        return thread

    def _apply_model_optimizations(self):
        if self.config.device == 'cuda' and self.config.performance.enable_cuda_benchmark:
            torch.backends.cudnn.benchmark = True
            self.logger.info("CUDA benchmarking enabled")

        if hasattr(self.model.model, 'eval'):
            self.model.model.eval()

    def _predict(self, frame: np.ndarray):
        return self.model.predict(
            source=frame,
            conf=self.config.detection.confidence_threshold,
            iou=self.config.detection.iou_threshold,
            classes=self.config.detection.classes,
            imgsz=self.config.detection.image_size,
            max_det=self.config.detection.max_detections,
            device=self.config.device,
            retina_masks=False,
            verbose=False,
            **_precision_kwargs(self.config.device),
        )

    def _synthetic_prewarm(self):
        if self._warmup_done:
            return

        try:
            self.logger.info("Warming up model...")
            warmup_start = time.time()

            h, w = self.config.detection.image_size
            synthetic_frame = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)

            with torch.no_grad():
                self._predict(synthetic_frame)

            if self.config.device == 'cuda':
                torch.cuda.empty_cache()

            self.logger.info(f"Warm-up done in {time.time() - warmup_start:.2f}s")
            self._warmup_done = True

        except Exception as e:
            self.logger.warning(f"Model warm-up failed (continuing): {e}")

    def detect_vehicles(self, frame: np.ndarray) -> DetectionResult:
        if self.model is None:
            raise ModelLoadError("Model not loaded. Call load_model() first.")

        detection_start = time.time()
        result = self._predict(frame)
        detection_time = time.time() - detection_start

        r = result[0]
        frame_h, frame_w = frame.shape[:2]
        vehicle_mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
        vehicle_count = 0

        if r.masks is not None and r.boxes is not None and len(r.boxes) > 0:
            # masks.xy = outline of each vehicle already scaled to the ORIGINAL
            # frame (letterbox padding handled). Filling polygons is much cheaper
            # than moving every mask GPU->CPU and resizing it to full HD, and it
            # does not shift masks the way a plain resize of the padded mask did.
            allowed = set(self.config.detection.classes)
            for polygon, cls in zip(r.masks.xy, r.boxes.cls.tolist()):
                if int(cls) not in allowed or len(polygon) < 3:
                    continue
                cv2.fillPoly(vehicle_mask, [np.round(polygon).astype(np.int32)], 1)
                vehicle_count += 1

        return DetectionResult(
            vehicle_mask=vehicle_mask,
            detection_time=detection_time,
            vehicle_count=vehicle_count
        )


class RegionService:

    def __init__(self, config: Config):
        self.config = config
        self.logger = get_logger(__name__)
        self.regions_loaded = False
        self.regions = None
        self.thresholds = None

    def load_regions(self) -> None:
        try:
            self.regions = load_regions_from_file(resolve_path(self.config.regions_file))
            self.thresholds = get_thresholds()
            self.regions_loaded = True
            self.logger.info("Regions and thresholds loaded successfully")

        except FileNotFoundError:
            raise RegionLoadError(f"Regions file not found: {self.config.regions_file}")
        except Exception as e:
            raise RegionLoadError(f"Failed to load regions: {str(e)}")

    def get_regions(self) -> Tuple:
        if not self.regions_loaded:
            raise RegionLoadError("Regions not loaded. Call load_regions() first.")
        return self.regions

    def get_thresholds(self) -> dict:
        if not self.regions_loaded:
            raise RegionLoadError("Regions not loaded. Call load_regions() first.")
        return self.thresholds


class ProcessingService:

    def __init__(self, config: Config, region_service: RegionService):
        self.config = config
        self.region_service = region_service
        self.logger = get_logger(__name__)

    def reference_size(self) -> Tuple[int, int]:
        try:
            return get_reference_size(self.config.video.probability_map)
        except FileNotFoundError as e:
            raise ProcessingError(str(e))

    def process_frame(self, frame: np.ndarray, vehicle_mask: np.ndarray) -> FrameProcessingResult:
        processing_start = time.time()

        try:
            regions = self.region_service.get_regions()
            thresholds = self.region_service.get_thresholds()

            parking_space_boxes, number_of_empty_spaces = process_frame(
                frame,
                vehicle_mask,
                self.config.video.probability_map,
                thresholds,
                *regions
            )

            result_image = cv2.addWeighted(frame, 0.7, parking_space_boxes, 0.3, 0)

            cv2.putText(
                result_image,
                f"Empty Parking Spaces: {number_of_empty_spaces}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            processing_time = time.time() - processing_start

            return FrameProcessingResult(
                result_image=result_image,
                empty_spaces=number_of_empty_spaces,
                parking_space_boxes=parking_space_boxes,
                processing_time=processing_time
            )

        except Exception as e:
            raise ProcessingError(f"Error processing frame: {str(e)}")


class VideoService:

    def __init__(self, config: Config):
        self.config = config
        self.logger = get_logger(__name__)
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_live = False
        self._window_shown = False

    def open_video(self, video_path: Optional[str] = None) -> None:
        video_file = resolve_path(str(video_path or self.config.video.input_file))
        source = int(video_file) if video_file.isdigit() else video_file
        # Camera / RTSP streams are real-time by themselves: do not pace them.
        self.is_live = isinstance(source, int) or not os.path.isfile(video_file)

        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise ProcessingError(
                f"Cannot open video file: {video_file} "
                "(check the path, e.g. python run_optimized.py Demo/exp1.mp4)"
            )

        self.logger.info(f"Video opened: {video_file}")

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self.cap is None:
            raise ProcessingError("Video not opened. Call open_video() first.")

        return self.cap.read()

    def get_fps(self) -> float:
        if self.cap is None:
            return 25.0
        fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        return fps if 1.0 <= fps <= 120.0 else 25.0

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

    def display_size(self, width: int, height: int) -> Tuple[int, int]:
        scale = min(
            1.0,
            self.config.video.display_max_width / max(1, width),
            self.config.video.display_max_height / max(1, height),
        )
        return max(1, int(round(width * scale))), max(1, int(round(height * scale)))

    def _check_quit(self, key: int, window_name: str) -> bool:
        key &= 0xFF
        if key == 27 or key == ord(self.config.video.quit_key):
            return True
        # Detect when the user closes the window using its X button.
        if self._window_shown:
            try:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    return True
            except cv2.error:
                return True
        return False

    def show_frame(
        self, frame: np.ndarray, window_name: str = "Parking Spaces", wait_ms: int = 1
    ) -> bool:
        if not self.config.video.show_display:
            return False

        height, width = frame.shape[:2]
        target_w, target_h = self.display_size(width, height)
        if (target_w, target_h) != (width, height):
            frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

        try:
            cv2.imshow(window_name, frame)
        except cv2.error as exc:
            raise ProcessingError(
                "OpenCV has no window support (opencv-python-headless is installed?). "
                "Fix: pip uninstall -y opencv-python-headless opencv-contrib-python-headless "
                "&& pip install --force-reinstall opencv-python"
            ) from exc
        self._window_shown = True
        return self._check_quit(cv2.waitKey(max(1, int(wait_ms))), window_name)

    def poll_events(self, window_name: str = "Parking Spaces", wait_ms: int = 1) -> bool:
        if not self.config.video.show_display or not self._window_shown:
            return False
        return self._check_quit(cv2.waitKey(max(1, int(wait_ms))), window_name)


class FrameReader(threading.Thread):
    """Decode frames in the background at real-time speed.

    * File videos are paced by a clock. If the computer is too slow, frames are
      skipped (``grab()``) so the video keeps its natural speed instead of
      playing in slow motion.
    * Only the NEWEST frame is kept. The main thread never works through a
      backlog, so latency cannot build up.
    * Each frame is shrunk to the preview size here, not on the main thread.
    """

    def __init__(self, video_service: VideoService, fps: float):
        super().__init__(name="parking-reader", daemon=True)
        self._video = video_service
        self._fps = fps
        self._paced = not video_service.is_live
        self._cv = threading.Condition()
        self._latest = None          # (frame_no, display_frame, full_frame)
        self._stopping = threading.Event()
        self.finished = False
        self.error: Optional[BaseException] = None
        self.frames_decoded = 0
        self.frames_skipped = 0

    def stop(self) -> None:
        self._stopping.set()
        with self._cv:
            self._cv.notify_all()

    def run(self) -> None:
        cap = self._video.cap
        fps = self._fps
        index = 0
        start = time.perf_counter()
        try:
            while not self._stopping.is_set():
                if self._paced:
                    # More than one frame behind the clock? Skip decoded-but-
                    # unshown frames cheaply (no colour conversion).
                    late = int((time.perf_counter() - start) * fps) - index
                    while late > 1 and not self._stopping.is_set():
                        if not cap.grab():
                            return
                        index += 1
                        late -= 1
                        self.frames_skipped += 1

                ok, frame = cap.read()
                if not ok or frame is None:
                    return

                if self._paced:
                    wait = start + index / fps - time.perf_counter()
                    while wait > 0 and not self._stopping.is_set():
                        time.sleep(min(wait, 0.05))
                        wait = start + index / fps - time.perf_counter()
                index += 1
                self.frames_decoded += 1

                height, width = frame.shape[:2]
                size = self._video.display_size(width, height)
                if size != (width, height):
                    small = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
                else:
                    small = frame
                with self._cv:
                    self._latest = (index, small, frame)
                    self._cv.notify_all()
        except BaseException as exc:
            self.error = exc
        finally:
            with self._cv:
                self.finished = True
                self._cv.notify_all()

    def wait_next(self, last_no: int, timeout: float):
        with self._cv:
            if self._latest is None or self._latest[0] <= last_no:
                if self.finished:
                    return None
                self._cv.wait(timeout)
            if self._latest is not None and self._latest[0] > last_no:
                return self._latest
            return None


class DetectionWorker(threading.Thread):

    def __init__(self, analyze):
        super().__init__(name="parking-yolo", daemon=True)
        self._analyze = analyze
        self._cv = threading.Condition()
        self._job = None
        self._result = None
        self._busy = False
        self._stopping = False
        self.last_finished = float("-inf")
        self.start()

    @property
    def busy(self) -> bool:
        return self._busy

    def submit(self, frame: np.ndarray) -> bool:
        with self._cv:
            if self._busy:
                return False
            self._job = frame
            self._busy = True
            self._cv.notify()
            return True

    def poll(self):
        with self._cv:
            result, self._result = self._result, None
            return result

    def stop(self) -> None:
        with self._cv:
            self._stopping = True
            self._cv.notify()

    def run(self) -> None:
        while True:
            with self._cv:
                while self._job is None and not self._stopping:
                    self._cv.wait()
                if self._stopping:
                    return
                job, self._job = self._job, None
            try:
                outcome = ("ok", self._analyze(job))
            except Exception as exc:
                outcome = ("error", exc)
            with self._cv:
                self._result = outcome
                self._busy = False
                self.last_finished = time.perf_counter()


class ParkingSpaceService:

    def __init__(self, config: Config):
        self.config = config
        self.logger = get_logger(__name__)
        self.performance_monitor = get_performance_monitor()

        self.model_service = ModelService(config)
        self.region_service = RegionService(config)
        self.processing_service = ProcessingService(config, self.region_service)
        self.video_service = VideoService(config)

        self.frame_count = 0
        self.stats = {}

    def initialize(self) -> None:
        self.logger.info("Initializing ParkingSpace Detection System")
        self.region_service.load_regions()
        self.processing_service.reference_size()
        self.model_service.load_model()
        self.logger.info("System initialization complete")

    def _detection_interval(self) -> float:
        interval = self.config.processing.detection_interval_seconds
        if interval is None:
            interval = 0.5 if self.config.device == "cuda" else 3.0
        return max(0.0, float(interval))

    def process_video(self, video_path: Optional[str] = None) -> None:
        vs = self.video_service
        vs.open_video(video_path)
        fps = vs.get_fps()
        interval = self._detection_interval()
        quit_note = f"press '{self.config.video.quit_key}' or Esc to quit"
        self.logger.info(
            "Playback | device=%s | model=%s | detect every >=%.1fs | video fps=%.1f | %s",
            self.config.device, self.config.model_path, interval, fps, quit_note,
        )

        reader = FrameReader(vs, fps)
        worker = DetectionWorker(self._analyze_frame_for_overlay)
        overlay: Optional[OverlayResult] = None
        last_no = 0
        shown = 0
        user_quit = False
        fps_window_start = time.perf_counter()
        fps_window_frames = 0
        display_fps = 0.0
        t_begin = time.perf_counter()
        reader.start()

        try:
            while True:
                item = reader.wait_next(last_no, timeout=0.05)
                if item is None:
                    if reader.finished:
                        item = reader.wait_next(last_no, timeout=0)
                        if item is None:
                            break
                    else:
                        if vs.poll_events():
                            user_quit = True
                            break
                        continue

                last_no, small, full = item
                self.frame_count = last_no

                outcome = worker.poll()
                if outcome is not None:
                    kind, value = outcome
                    if kind == "ok":
                        overlay = value
                        self.logger.info(
                            "Detection updated | YOLO %.2fs | parking analysis %.2fs | "
                            "empty spaces=%s | vehicles=%s",
                            value.detection_seconds, value.analysis_seconds,
                            value.empty_spaces, value.vehicle_count,
                        )
                    else:
                        self.logger.error("Background detection failed: %s", value)

                if (not worker.busy
                        and time.perf_counter() - worker.last_finished >= interval):
                    worker.submit(full.copy())

                if overlay is not None and overlay.image.shape == small.shape:
                    cv2.copyTo(overlay.image, overlay.mask, small)

                fps_window_frames += 1
                now = time.perf_counter()
                if now - fps_window_start >= 1.0:
                    display_fps = fps_window_frames / (now - fps_window_start)
                    fps_window_start, fps_window_frames = now, 0
                if self.config.video.show_fps:
                    cv2.putText(
                        small, f"{display_fps:.0f} FPS", (10, small.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
                    )

                shown += 1
                if vs.show_frame(small, wait_ms=1):
                    self.logger.info("User requested quit or closed the video window")
                    user_quit = True
                    break

            if reader.error is not None:
                raise ProcessingError(f"Video reading failed: {reader.error}")
            if not user_quit:
                self.logger.info("End of video reached")

        finally:
            elapsed = max(1e-6, time.perf_counter() - t_begin)
            reader.stop()
            worker.stop()
            reader.join(timeout=2.0)
            vs.release()
            self.stats = {
                "displayed_frames": shown,
                "decoded_frames": reader.frames_decoded,
                "skipped_to_stay_realtime": reader.frames_skipped,
                "not_shown_display_busy": max(0, reader.frames_decoded - shown),
                "seconds": elapsed,
                "average_display_fps": shown / elapsed,
            }
            self._log_final_report()

    def _analyze_frame_for_overlay(self, frame: np.ndarray) -> OverlayResult:
        display_size = self.video_service.display_size(frame.shape[1], frame.shape[0])

        # regions.json / thresholds are defined for the probability-map size
        # (1920x1080). Other video sizes (e.g. the 720p demo) are scaled to it.
        ref_w, ref_h = self.processing_service.reference_size()
        if frame.shape[1] != ref_w or frame.shape[0] != ref_h:
            analysis_frame = cv2.resize(frame, (ref_w, ref_h), interpolation=cv2.INTER_LINEAR)
        else:
            analysis_frame = frame

        detection_start = time.perf_counter()
        detection_result = self.model_service.detect_vehicles(analysis_frame)
        detection_seconds = time.perf_counter() - detection_start

        analysis_start = time.perf_counter()
        processing_result = self.processing_service.process_frame(
            analysis_frame, detection_result.vehicle_mask
        )

        # Pixels that differ from the plain frame are the drawn annotations.
        changed = (processing_result.result_image != analysis_frame).any(axis=2)
        mask_full = changed.astype(np.uint8) * 255
        overlay_image = cv2.resize(
            processing_result.result_image, display_size, interpolation=cv2.INTER_AREA
        )
        overlay_mask = cv2.resize(mask_full, display_size, interpolation=cv2.INTER_AREA)
        analysis_seconds = time.perf_counter() - analysis_start

        return OverlayResult(
            image=overlay_image,
            mask=overlay_mask,
            empty_spaces=processing_result.empty_spaces,
            vehicle_count=detection_result.vehicle_count,
            detection_seconds=detection_seconds,
            analysis_seconds=analysis_seconds,
        )

    def _log_final_report(self) -> None:
        s = self.stats
        if not s:
            return
        self.logger.info(
            "Playback report: shown %d frames in %.1fs (avg %.1f FPS) | "
            "skipped to stay real-time: %d | not shown (display busy): %d",
            s["displayed_frames"], s["seconds"], s["average_display_fps"],
            s["skipped_to_stay_realtime"], s["not_shown_display_busy"],
        )
