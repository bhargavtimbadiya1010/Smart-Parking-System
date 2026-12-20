#!/usr/bin/env python3
"""Start the ParkingSpace detector.

Examples
--------
    python run_optimized.py                      # default demo video (Demo/exp3.mp4)
    python run_optimized.py Demo/exp1.mp4        # another video
    python run_optimized.py --show-fps           # draw live FPS on the video
    python run_optimized.py --interval 5         # YOLO every 5 s (smoother on slow PCs)
    python run_optimized.py --imgsz 480x864      # smaller YOLO input = faster, less accurate
    python run_optimized.py --no-display         # no window (benchmarks, servers)

Press 'q' or Esc in the video window to quit.
"""

import os
import sys

# Make the 'src' folder importable and work from any current directory.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))


def run_optimized():
    from parkingspace.main import cli
    cli()


if __name__ == "__main__":
    try:
        run_optimized()
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
