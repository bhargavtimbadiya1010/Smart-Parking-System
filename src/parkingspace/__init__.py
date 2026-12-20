import os as _os

# Must be set BEFORE torch is imported (it is imported by the lines below).
# Stops PyTorch's OpenMP worker threads from busy-spinning after each YOLO run,
# which otherwise steals CPU from the video thread on laptops.
_os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
_os.environ.setdefault("KMP_BLOCKTIME", "0")

from .main import main
from .pipeline import process_frame
from .regions import load_regions_from_file, save_regions_to_file, get_thresholds
from .utils import get_contour_center
from .config import get_config, Config
from .logger import setup_logging, get_logger
from .performance import get_performance_monitor
from .capabilities import (
    get_capability_detector,
    get_startup_optimizer,
    SystemCapabilities,
    OptimizationProfile,
    CapabilityDetector,
    StartupOptimizer
)
from .services import (
    ParkingSpaceService,
    ModelService,
    RegionService,
    ProcessingService,
    VideoService,
    DetectionResult,
    FrameProcessingResult
)
from .exceptions import (
    ParkingSpaceError,
    ModelLoadError,
    RegionLoadError,
    ProcessingError,
    ConfigurationError
)

__version__ = "1.0.0"
__author__ = "ParkingSpace Team"

__all__ = [
    "main",
    
    "process_frame",
    "get_contour_center",
    
    "get_config",
    "Config",
    
    "setup_logging",
    "get_logger", 
    "get_performance_monitor",
    
    "load_regions_from_file",
    "save_regions_to_file",
    "get_thresholds",
    
    "get_capability_detector",
    "get_startup_optimizer",
    "SystemCapabilities",
    "OptimizationProfile",
    "CapabilityDetector", 
    "StartupOptimizer",
    
    "ParkingSpaceService",
    "ModelService",
    "RegionService", 
    "ProcessingService",
    "VideoService",
    "DetectionResult",
    "FrameProcessingResult",
    "ParkingSpaceError",
    "ModelLoadError",
    "RegionLoadError", 
    "ProcessingError",
    "ConfigurationError",
]
