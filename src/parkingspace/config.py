import os
import logging
import json
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, field

# Folder that contains regions.json, Demo/ and the YOLO weights.
# (config.py lives in <project>/src/parkingspace/)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path: str) -> str:
    """Return a usable path for a project file.

    Relative paths are tried against the current folder first and then against
    the project folder, so the app also works when it is started from another
    working directory (IDE, double-click, ``python path/to/run_optimized.py``).
    """
    if not path:
        return path
    text = str(path)
    # Camera index, RTSP/HTTP stream, etc. are not files - leave untouched.
    if text.isdigit() or "://" in text:
        return text
    candidate = Path(text)
    if candidate.is_absolute() or candidate.exists():
        return text
    project_candidate = PROJECT_ROOT / candidate
    if project_candidate.exists():
        return str(project_candidate)
    return text


@dataclass
class DetectionConfig:
    # 0.5 missed many parked cars, which then counted as empty spaces; 0.2 was the best value on hand-counted test frames.
    confidence_threshold: float = 0.2
    iou_threshold: float = 0.7
    max_detections: int = 100
    classes: list = field(default_factory=lambda: [2, 3, 5, 7])  # car, motorcycle, bus, truck
    image_size: tuple = (800, 1440)


@dataclass
class ProcessingConfig:
    interval_seconds: float = 3.0
    # Deprecated: detection is now scheduled by time (see below), not by frame
    # count, so dropped frames can no longer change how often YOLO runs.
    detection_frame_stride: int = 30
    # Minimum pause (seconds) between the END of one YOLO run and the START of
    # the next. None = automatic (3 s on CPU, 0.5 s on CUDA).
    detection_interval_seconds: Optional[float] = None
    blur_kernel_size: tuple = (5, 5)
    morphology_kernel_size: tuple = (3, 3)
    contour_min_area: int = 100
    binary_threshold: int = 50
    morph_kernel_size: int = 5


@dataclass
class VideoConfig:
    input_file: str = "Demo/exp3.mp4"
    probability_map: str = "Demo/probability_map.png"
    show_display: bool = True
    quit_key: str = 'q'
    display_max_width: int = 1280
    display_max_height: int = 720
    show_fps: bool = False


@dataclass
class PerformanceConfig:
    log_interval: int = 10
    enable_cuda_benchmark: bool = True


class Config:

    def __init__(self, config_file: Optional[str] = None):
        self.device = 'cuda' if self._is_cuda_available() else 'cpu'
        self.model_path = self._get_model_path()
        self.regions_file = 'regions.json'
        self.log_level = logging.INFO

        self.detection = DetectionConfig()
        self.processing = ProcessingConfig()
        self.video = VideoConfig()
        self.performance = PerformanceConfig()

        if config_file and os.path.exists(config_file):
            self._load_from_file(config_file)

        self._load_from_env()

        self.resolve_paths()

    def resolve_paths(self) -> None:
        self.regions_file = resolve_path(self.regions_file)
        self.model_path = resolve_path(self.model_path)
        self.video.input_file = resolve_path(self.video.input_file)
        self.video.probability_map = resolve_path(self.video.probability_map)

    def _is_cuda_available(self) -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False

    def _get_model_path(self) -> str:
        # This project needs segmentation masks, so use a segmentation checkpoint.
        # Prefer Nano/Small models for laptops; never fall back to a detection-only
        # checkpoint such as yolo12n.pt because it does not provide segmentation masks.
        possible_paths = [
            'yolo11n-seg.pt',
            'yolo11s-seg.pt',
            'yolo11m-seg.pt',
        ]
        for model_path in possible_paths:
            if os.path.exists(model_path):
                return model_path
            if (PROJECT_ROOT / model_path).exists():
                return str(PROJECT_ROOT / model_path)
        # Ultralytics downloads this checkpoint automatically on first run.
        return 'yolo11n-seg.pt'

    def _load_from_file(self, config_file: str) -> None:
        try:
            with open(config_file, 'r') as f:
                config_data = json.load(f)

            for section in ('detection', 'processing', 'video', 'performance'):
                if section in config_data:
                    target = getattr(self, section)
                    for key, value in config_data[section].items():
                        if hasattr(target, key):
                            if key == 'image_size' and isinstance(value, list):
                                value = tuple(value)
                            setattr(target, key, value)

            for key in ['model_path', 'regions_file', 'device']:
                if key in config_data:
                    setattr(self, key, config_data[key])

        except Exception as e:
            logging.warning(f"Failed to load config from {config_file}: {e}")

    def _load_from_env(self) -> None:
        if os.getenv('PARKINGSPACE_DEVICE'):
            self.device = os.getenv('PARKINGSPACE_DEVICE')

        if os.getenv('PARKINGSPACE_MODEL_PATH'):
            self.model_path = os.getenv('PARKINGSPACE_MODEL_PATH')

        if os.getenv('PARKINGSPACE_VIDEO_FILE'):
            self.video.input_file = os.getenv('PARKINGSPACE_VIDEO_FILE')

        if os.getenv('PARKINGSPACE_CONFIDENCE'):
            try:
                self.detection.confidence_threshold = float(os.getenv('PARKINGSPACE_CONFIDENCE'))
            except ValueError:
                pass

    def save_to_file(self, config_file: str) -> None:
        config_data = {
            'device': self.device,
            'model_path': self.model_path,
            'regions_file': self.regions_file,
            'detection': {
                'confidence_threshold': self.detection.confidence_threshold,
                'iou_threshold': self.detection.iou_threshold,
                'max_detections': self.detection.max_detections,
                'classes': self.detection.classes,
                'image_size': self.detection.image_size
            },
            'processing': {
                'interval_seconds': self.processing.interval_seconds,
                'detection_frame_stride': self.processing.detection_frame_stride,
                'detection_interval_seconds': self.processing.detection_interval_seconds,
                'blur_kernel_size': self.processing.blur_kernel_size,
                'morphology_kernel_size': self.processing.morphology_kernel_size,
                'contour_min_area': self.processing.contour_min_area,
                'binary_threshold': self.processing.binary_threshold,
                'morph_kernel_size': self.processing.morph_kernel_size
            },
            'video': {
                'input_file': self.video.input_file,
                'probability_map': self.video.probability_map,
                'show_display': self.video.show_display,
                'quit_key': self.video.quit_key,
                'display_max_width': self.video.display_max_width,
                'display_max_height': self.video.display_max_height,
                'show_fps': self.video.show_fps
            },
            'performance': {
                'log_interval': self.performance.log_interval,
                'enable_cuda_benchmark': self.performance.enable_cuda_benchmark
            }
        }

        with open(config_file, 'w') as f:
            json.dump(config_data, f, indent=2)

    def get_detection_config(self) -> Dict[str, Any]:
        return {
            'confidence_threshold': self.detection.confidence_threshold,
            'iou_threshold': self.detection.iou_threshold,
            'max_detections': self.detection.max_detections,
            'classes': self.detection.classes
        }

    def get_processing_config(self) -> Dict[str, Any]:
        return {
            'blur_kernel_size': self.processing.blur_kernel_size,
            'morphology_kernel_size': self.processing.morphology_kernel_size,
            'contour_min_area': self.processing.contour_min_area
        }


_config_instance: Optional[Config] = None


def get_config(config_file: Optional[str] = None) -> Config:
    global _config_instance
    if _config_instance is None:
        _config_instance = Config(config_file)
    return _config_instance


def reset_config() -> None:
    global _config_instance
    _config_instance = None
