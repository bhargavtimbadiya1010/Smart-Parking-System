import time

from .config import get_config, DetectionConfig
from .logger import setup_logging
from .services import ParkingSpaceService
from .exceptions import ParkingSpaceError
from .capabilities import get_capability_detector, get_startup_optimizer


def main(
    config_file=None,
    video_file=None,
    show_display=None,
    device=None,
    image_size=None,
    detection_interval=None,
    show_fps=None,
):
    """Start the parking-space detector.

    Args:
        config_file: Optional JSON configuration file.
        video_file: Optional video path (file, camera index or stream URL).
        show_display: False = run without a preview window.
        device: "cpu" or "cuda" (default: automatic).
        image_size: YOLO input size as (height, width). Smaller = faster.
        detection_interval: Minimum seconds between two YOLO runs.
        show_fps: Draw the live display FPS on the video.
    """
    startup_start = time.time()
    logger = setup_logging()
    logger.info("Starting ParkingSpace Detection System")

    try:
        config = get_config(config_file)
        if video_file:
            config.video.input_file = video_file

        capabilities = get_capability_detector().detect_system_capabilities()
        _apply_capability_optimizations(config, capabilities)

        # Explicit options always win over automatic hardware settings.
        if device:
            config.device = device
        if image_size:
            config.detection.image_size = tuple(image_size)
        if detection_interval is not None:
            config.processing.detection_interval_seconds = detection_interval
        if show_display is not None:
            config.video.show_display = show_display
        if show_fps is not None:
            config.video.show_fps = show_fps
        config.resolve_paths()

        logger.info("Performance level: %s", capabilities.estimated_performance_level.upper())
        logger.info("Device: %s", config.device)
        logger.info("YOLO model: %s", config.model_path)
        logger.info("Inference image size: %s", config.detection.image_size)

        _limit_cpu_threads(config, capabilities, logger)

        parking_service = ParkingSpaceService(config)
        parking_service.initialize()

        logger.info("System ready in %.2f seconds", time.time() - startup_start)
        logger.info("Starting video: %s", config.video.input_file)
        parking_service.process_video()
        logger.info("ParkingSpace Detection System finished")

    except KeyboardInterrupt:
        logger.info("Application interrupted by user")
    except ParkingSpaceError as exc:
        logger.error("ParkingSpace error: %s", exc)
        raise
    except Exception as exc:
        logger.exception("Unexpected application error: %s", exc)
        raise


def _apply_capability_optimizations(config, capabilities):
    """Pick safe defaults for the detected hardware.

    Values that the user changed (config file) are left alone: a setting is only
    replaced while it still has its built-in default value.
    """
    if capabilities is None:
        return

    defaults = DetectionConfig()
    if capabilities.has_cuda:
        config.device = "cuda"
        if config.detection.image_size == defaults.image_size:
            config.detection.image_size = (960, 1696)
    else:
        config.device = "cpu"

    config.performance.enable_cuda_benchmark = bool(capabilities.has_cuda)


def _limit_cpu_threads(config, capabilities, logger):
    if config.device == "cuda":
        get_startup_optimizer().optimize_torch_settings(capabilities)
        return

    import cv2
    import torch

    cores = capabilities.cpu_count or 1
    # ~half of the physical cores for YOLO, at most 4.
    threads = max(1, min(4, cores // 2))
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch may already have initialized its inter-op pool.
        pass
    cv2.setNumThreads(max(1, min(4, cores // 2)))
    logger.info("CPU mode: YOLO uses %d thread(s) so video playback stays smooth", threads)


def _parse_size(text):
    try:
        height, width = text.lower().split("x")
        return int(height), int(width)
    except ValueError:
        raise SystemExit(f"Invalid --imgsz '{text}'. Use HEIGHTxWIDTH, e.g. 480x864")


def parse_args(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="ParkingSpace Detection System")
    parser.add_argument("video", nargs="?", help="Optional video path, e.g. Demo/exp1.mp4")
    parser.add_argument("--config", dest="config_file", help="Optional JSON config path")
    parser.add_argument("--device", choices=["cpu", "cuda"], help="Force CPU or GPU")
    parser.add_argument("--imgsz", type=_parse_size, metavar="HxW",
                        help="YOLO input size, e.g. 384x672 (smaller = faster)")
    parser.add_argument("--interval", type=float, dest="detection_interval",
                        help="Seconds between YOLO runs (larger = smoother on slow PCs)")
    parser.add_argument("--no-display", action="store_true", help="Run without a window")
    parser.add_argument("--show-fps", action="store_true", help="Show live FPS on the video")
    return parser.parse_args(argv)


def cli(argv=None):
    args = parse_args(argv)
    main(
        config_file=args.config_file,
        video_file=args.video,
        show_display=False if args.no_display else None,
        device=args.device,
        image_size=args.imgsz,
        detection_interval=args.detection_interval,
        show_fps=True if args.show_fps else None,
    )


if __name__ == "__main__":
    cli()
