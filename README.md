# AI-Based Smart Parking Space Detection System

An AI-powered parking-space monitoring project built with **Python, YOLO11 Segmentation, PyTorch, and OpenCV**. The system detects vehicles in a video stream and combines the vehicle masks with a parking-lot probability map and predefined regions to estimate and display available parking spaces.

<p align="center">
  <img src="Demo/probability_map.png" alt="Parking-lot probability map used by the detection pipeline" width="850" />
</p>

<p align="center">
  <em>Parking-lot probability map used by the image-processing pipeline.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white" alt="Python 3.8 or newer" />
  <img src="https://img.shields.io/badge/YOLO11-Segmentation-purple" alt="YOLO11 segmentation" />
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv&logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/License-Apache%202.0-lightgrey.svg" alt="Apache 2.0 license" />
</p>

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Running the Project](#running-the-project)
- [Command-Line Options](#command-line-options)
- [Configuration](#configuration)
- [Important: Adapting to Another Parking Lot](#important-adapting-to-another-parking-lot)
- [Troubleshooting](#troubleshooting)
- [Tests](#tests)
- [License and Attribution](#license-and-attribution)

## Overview

Finding an available parking space can be difficult in busy parking areas. This project explores a computer-vision approach to parking-space monitoring using vehicle segmentation and image processing.

The application reads a video source, segments vehicles with a YOLO11 segmentation model, and analyses the remaining parking-lot regions using a probability map. It then draws parking-space candidates, IDs, scores, and an estimated empty-space count on the video preview.

The project includes sample parking videos in the `Demo/` directory, so you can run the application without connecting a camera.

## Key Features

- **Vehicle segmentation:** Uses a YOLO11 segmentation checkpoint to identify vehicle masks.
- **Multiple vehicle classes:** Configured for cars, motorcycles, buses, and trucks.
- **Parking-area analysis:** Combines vehicle masks with a grayscale probability map to locate potential empty-space regions.
- **Region-based filtering:** Uses polygon regions and geometry thresholds stored in `regions.json`.
- **Visual output:** Displays detected parking-space candidates with bounding boxes, IDs, scores, and an empty-space estimate.
- **Multiple video sources:** Supports local video files, camera indexes, and stream URLs supported by OpenCV.
- **CPU/GPU selection:** Detects CUDA availability and selects CPU or CUDA automatically; the device can also be selected manually.
- **Optimized playback:** Uses separate frame-reading and detection workers so slow inference does not create a growing queue of old frames.
- **Performance options:** Allows the detection interval and YOLO input size to be adjusted, and can display live FPS.

## How It Works

The main processing pipeline follows these steps:

1. **Read video:** Open a sample video, webcam, or supported network stream.
2. **Detect and segment vehicles:** Run the YOLO11 segmentation model on selected frames and create a vehicle mask.
3. **Combine image data:** Invert the vehicle mask and combine it with the parking-lot probability map.
4. **Process candidate areas:** Apply thresholding, erosion, and contour detection to identify potential parking-space regions.
5. **Validate regions:** Filter candidates using the configured parking-lot polygons and geometry thresholds such as area, width, height, aspect ratio, and solidity.
6. **Draw the result:** Display candidate boxes, IDs, scores, and the estimated number of empty spaces.

```text
Video Source
     |
     v
YOLO11 Segmentation
     |
     v
Vehicle Mask
     |
     +-------------------------+
     |                         |
     v                         v
Invert Vehicle Mask      Parking Probability Map
     |                         |
     +------------+------------+
                  |
                  v
        Image Processing
   (Thresholding, Erosion, Contours)
                  |
                  v
       Region & Geometry Filtering
                  |
                  v
      Parking-Space Estimation
                  |
                  v
       Annotated Video Preview
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLO11 Segmentation (Ultralytics) | Vehicle detection and segmentation masks |
| PyTorch | Deep-learning inference and CUDA support |
| OpenCV | Video handling and image processing |
| NumPy | Array and mask operations |
| psutil | System capability and resource information |
| pytest | Unit and playback tests |

## Project Structure

```text
AI-Based-Smart-Parking-Space-Detection/
│
├── Demo/
│   ├── exp1.mp4
│   ├── exp2.mp4
│   ├── exp3.mp4
│   └── probability_map.png
│
├── scripts/
│   └── PSinit.py
│
├── src/
│   └── parkingspace/
│       ├── __init__.py
│       ├── main.py
│       ├── config.py
│       ├── services.py
│       ├── pipeline.py
│       ├── regions.py
│       ├── capabilities.py
│       ├── performance.py
│       ├── logger.py
│       ├── exceptions.py
│       └── utils.py
│
├── tests/
│   ├── test_main.py
│   ├── test_regions.py
│   └── test_playback.py
│
├── regions.json
├── requirements.txt
├── pyproject.toml
├── run_optimized.py
├── .gitignore
└── LICENSE
```

> **Model weights:** The `.gitignore` file excludes `yolo*.pt` model files. The application is configured to use `yolo11n-seg.pt` and Ultralytics can download that checkpoint automatically on the first run if it is not present locally.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
cd YOUR-REPOSITORY
```

Replace the URL and folder name with your actual GitHub repository details.

### 2. Create a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

Upgrade pip and install the project requirements:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The requirements include OpenCV with window support. Do not replace it with `opencv-python-headless` when you want to view the video window.

### 4. GPU setup (optional)

The project can run on CPU. For NVIDIA GPU acceleration, install a CUDA-compatible build of PyTorch that matches your system by following the official [PyTorch installation guide](https://pytorch.org/get-started/locally/) **before** installing `requirements.txt`. The application checks CUDA availability and can select the GPU automatically.

## Running the Project

Run the default demo video:

```bash
python run_optimized.py
```

Run a specific sample video:

```bash
python run_optimized.py Demo/exp1.mp4
```

Other included demo videos:

```bash
python run_optimized.py Demo/exp2.mp4
python run_optimized.py Demo/exp3.mp4
```

Use the default webcam (camera index `0`):

```bash
python run_optimized.py 0
```

You can also pass a camera or network-stream URL supported by OpenCV:

```bash
python run_optimized.py "rtsp://YOUR-CAMERA-STREAM"
```

Keep stream credentials private; do not commit passwords or private camera URLs to a public repository.

When the preview window is open, press **Q** or **Esc** to quit.

## Command-Line Options

| Option | Description | Example |
|---|---|---|
| `--device` | Force CPU or CUDA inference | `--device cpu` |
| `--imgsz` | Set YOLO input size as `HEIGHTxWIDTH` | `--imgsz 480x864` |
| `--interval` | Set the minimum interval between detection runs, in seconds | `--interval 5` |
| `--show-fps` | Display live preview FPS | `--show-fps` |
| `--no-display` | Run without opening a preview window | `--no-display` |
| `--config` | Load settings from a JSON configuration file | `--config config.json` |

Examples:

```bash
# Force CPU mode
python run_optimized.py --device cpu

# Use a smaller input size to reduce inference cost
python run_optimized.py --imgsz 480x864

# Run detection less frequently (may make playback smoother on slower PCs)
python run_optimized.py --interval 5

# Show FPS on the video preview
python run_optimized.py --show-fps

# Run without a display window
python run_optimized.py --no-display

# Combine options
python run_optimized.py Demo/exp1.mp4 --device cpu --interval 5 --show-fps
```

A smaller YOLO input size or a longer detection interval may improve responsiveness, but can reduce detection detail or make the displayed parking estimate update less frequently.

## Configuration

The default settings are defined in `src/parkingspace/config.py`. The main configuration includes:

- **Model:** `yolo11n-seg.pt` by default.
- **Vehicle classes:** car, motorcycle, bus, and truck.
- **Confidence threshold:** `0.2` by default.
- **IoU threshold:** `0.7` by default.
- **Input video:** `Demo/exp3.mp4` by default.
- **Probability map:** `Demo/probability_map.png`.
- **Parking regions:** `regions.json`.
- **Device:** CUDA when available; otherwise CPU, unless overridden.

You can provide a JSON configuration file with `--config`. The application also reads these environment variables when set:

| Environment variable | Purpose |
|---|---|
| `PARKINGSPACE_DEVICE` | Select `cpu` or `cuda` |
| `PARKINGSPACE_MODEL_PATH` | Set the model checkpoint path |
| `PARKINGSPACE_VIDEO_FILE` | Set the input video source |
| `PARKINGSPACE_CONFIDENCE` | Set the detection confidence threshold |

## Important: Adapting to Another Parking Lot

The supplied `regions.json` polygons and `Demo/probability_map.png` are configured for the parking-lot camera view used by the included sample data. They are **not universal parking-space coordinates**.

For another parking lot or camera angle, the probability map and region polygons need to be prepared for that camera view. Differences in camera position, perspective, resolution, and parking layout can affect the estimated spaces. Validate the output on representative videos before relying on the count.

## Troubleshooting

| Problem | What to try |
|---|---|
| The video file cannot be opened | Check the file path and confirm that the video can be opened by OpenCV. |
| The preview window does not appear | Make sure `opencv-python` is installed and remove headless OpenCV packages if they conflict. |
| CUDA is not being used | Check your NVIDIA driver and install a compatible CUDA-enabled PyTorch build, or run with `--device cpu`. |
| Processing is too slow | Try `--interval 5` or a smaller input size such as `--imgsz 480x864`. |
| The YOLO model file is missing | Keep an internet connection for the first run so Ultralytics can download the configured checkpoint, or provide a valid local model path. |
| Parking-space estimates look incorrect | Check that the probability map and `regions.json` match the camera view and that the input perspective is consistent with the configuration. |

## Tests

Install the dependencies, activate the virtual environment, and run:

```bash
pytest
```

The tests cover utility functions, region-file loading and saving, frame processing, path resolution, and video playback behavior.

## License and Attribution

This repository includes an `Apache-2.0` license. Review the `LICENSE` file before modifying or redistributing the project. The current `pyproject.toml` package metadata identifies **Daniel Bobritski** as the package author; preserve applicable upstream attribution and license notices when publishing a fork or modified version.

---

<p align="center">
  Built with Python, YOLO11 Segmentation, PyTorch, and OpenCV.
</p>
