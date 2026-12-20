import os
import time

import cv2
import numpy as np
import pytest

from src.parkingspace.config import Config, PROJECT_ROOT, resolve_path
from src.parkingspace.regions import load_regions_from_file
from src.parkingspace.pipeline import process_frame, get_reference_size
from src.parkingspace.regions import get_thresholds
from src.parkingspace.services import (
    DetectionWorker,
    FrameReader,
    VideoService,
    _precision_kwargs,
)


def _make_video(path, frames=50, fps=25, size=(320, 240)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    assert writer.isOpened()
    for i in range(frames):
        img = np.full((size[1], size[0], 3), i * 4 % 255, np.uint8)
        writer.write(img)
    writer.release()
    return str(path)


def test_resolve_path_works_from_other_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    resolved = resolve_path("regions.json")
    assert os.path.isfile(resolved)
    assert os.path.samefile(resolved, PROJECT_ROOT / "regions.json")
    assert resolve_path("0") == "0"
    assert resolve_path("rtsp://host/stream") == "rtsp://host/stream"


def test_config_defaults_resolve_to_existing_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = Config()
    assert os.path.isfile(cfg.regions_file)
    assert os.path.isfile(cfg.video.probability_map)
    assert os.path.isfile(cfg.video.input_file)


def test_regions_are_int32_and_usable_by_opencv():
    regions = load_regions_from_file(str(PROJECT_ROOT / "regions.json"))
    polygons = list(regions[:-1]) + list(regions[-1])
    for poly in polygons:
        assert poly.dtype == np.int32
        cv2.pointPolygonTest(poly, (10, 10), False)


def test_process_frame_with_no_vehicles_runs():
    pmap = str(PROJECT_ROOT / "Demo" / "probability_map.png")
    width, height = get_reference_size(pmap)
    frame = np.zeros((height, width, 3), np.uint8)
    regions = load_regions_from_file(str(PROJECT_ROOT / "regions.json"))
    image, spaces = process_frame(
        frame, np.zeros((height, width), np.uint8), pmap, get_thresholds(), *regions
    )
    assert image.shape == frame.shape
    assert isinstance(spaces, int) and spaces >= 0


def test_display_size_keeps_aspect_and_never_upscales():
    vs = VideoService(Config())
    assert vs.display_size(1920, 1080) == (1280, 720)
    assert vs.display_size(640, 360) == (640, 360)
    w, h = vs.display_size(1000, 2000)
    assert h == 720 and abs(w / h - 0.5) < 0.01


def test_precision_kwargs_empty_on_cpu():
    assert _precision_kwargs("cpu") == {}


def test_frame_reader_plays_in_real_time(tmp_path):
    path = _make_video(tmp_path / "t.avi", frames=50, fps=25)
    cfg = Config()
    vs = VideoService(cfg)
    vs.open_video(path)
    reader = FrameReader(vs, fps=25)
    start = time.perf_counter()
    reader.start()
    last_no, seen = 0, 0
    while True:
        item = reader.wait_next(last_no, 0.2)
        if item is None:
            if reader.finished:
                break
            continue
        assert item[0] > last_no
        last_no = item[0]
        seen += 1
    elapsed = time.perf_counter() - start
    vs.release()
    # 50 frames @ 25 fps = 2 s of video; must not play much faster or slower.
    assert 1.6 < elapsed < 3.0
    assert last_no == 50
    assert reader.frames_skipped == 0
    assert seen >= 45


def test_frame_reader_skips_instead_of_slow_motion(tmp_path):
    path = _make_video(tmp_path / "t.avi", frames=50, fps=25)
    vs = VideoService(Config())
    vs.open_video(path)
    reader = FrameReader(vs, fps=25)
    reader.start()
    time.sleep(0.5)
    start = time.perf_counter()
    last_no = 0
    while True:
        item = reader.wait_next(last_no, 0.2)
        if item is None:
            if reader.finished:
                break
            continue
        last_no = item[0]
        time.sleep(0.12)
    vs.release()
    assert last_no == 50
    assert time.perf_counter() - start < 2.5


def test_detection_worker_returns_result_and_errors():
    calls = []

    def analyze(frame):
        calls.append(1)
        if frame.sum() == 1:
            raise RuntimeError("boom")
        return "done"

    worker = DetectionWorker(analyze)
    try:
        assert worker.submit(np.zeros((2, 2), np.uint8))
        for _ in range(100):
            res = worker.poll()
            if res:
                break
            time.sleep(0.02)
        assert res == ("ok", "done")
        assert not worker.busy

        bad = np.zeros((2, 2), np.uint8)
        bad[0, 0] = 1
        assert worker.submit(bad)
        for _ in range(100):
            res = worker.poll()
            if res:
                break
            time.sleep(0.02)
        assert res[0] == "error" and "boom" in str(res[1])
    finally:
        worker.stop()
