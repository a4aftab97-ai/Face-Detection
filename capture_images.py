"""
capture_images.py
==================
Captures face images from a webcam or RTSP/CCTV stream and saves them
into the correct directory structure for generate_embeddings.py.

Output structure:
    images/
    ├── Aftab/
    │   ├── Aftab_001.jpg
    │   └── ...
    └── Alice/
        └── ...

Usage:
    python capture_images.py --name "Aftab" --webcam
    python capture_images.py --name "Aftab" --webcam --shots 10 --auto
    python capture_images.py --name "Aftab" --rtsp "rtsp://admin:issm@543@192.168.100.132:554/stream"

Controls:
    SPACE  →  save current frame
    A      →  toggle auto-capture (every 1.5 s)
    Q      →  quit early
"""

import cv2
import os
import time
import logging
import argparse
import warnings
import numpy as np
from pathlib import Path

# Suppress CUDA/ONNX provider warnings — we run CPU only here
os.environ["INSIGHTFACE_LOG_LEVEL"] = "ERROR"
warnings.filterwarnings("ignore")

from insightface.app import FaceAnalysis

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

# Silence onnxruntime CUDA complaints
logging.getLogger("onnxruntime").setLevel(logging.ERROR)

IMAGE_SIZE     = (640, 640)
AUTO_INTERVAL  = 1.5
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ──────────────────────────────────────────────
# InsightFace — CPU only, detection only
# ──────────────────────────────────────────────
def load_detector() -> FaceAnalysis:
    log.info("Loading InsightFace detector (CPU) ...")
    app = FaceAnalysis(
        name="buffalo_l",
        allowed_modules=["detection"],   # skip recognition, gender, landmarks
        providers=["CPUExecutionProvider"],
    )
    # ctx_id=-1 forces CPU, avoids all CUDA errors
    app.prepare(ctx_id=-1, det_size=IMAGE_SIZE)
    log.info("Detector ready.")
    return app


# ──────────────────────────────────────────────
# Stream helpers
# ──────────────────────────────────────────────
def open_source(source) -> cv2.VideoCapture:
    if isinstance(source, str) and source.lower().startswith("rtsp"):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        log.info(f"Connecting to RTSP: {source}")
        cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    else:
        log.info(f"Opening webcam index={source}")
        cap = cv2.VideoCapture(source)
        # Set a reasonable resolution — prevents tiny/blank window
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def is_rtsp(source) -> bool:
    return isinstance(source, str) and source.lower().startswith("rtsp")


# ──────────────────────────────────────────────
# Face detection helpers
# ──────────────────────────────────────────────
def detect_faces(app: FaceAnalysis, frame: np.ndarray) -> list:
    img = cv2.resize(frame, IMAGE_SIZE)
    return app.get(img)


def draw_face_boxes(frame: np.ndarray, app: FaceAnalysis):
    """Draw face boxes scaled back to original frame size."""
    h, w = frame.shape[:2]
    sx, sy = w / IMAGE_SIZE[0], h / IMAGE_SIZE[1]
    faces = detect_faces(app, frame)
    out = frame.copy()
    for face in faces:
        x1, y1, x2, y2 = face.bbox.astype(int)
        x1, x2 = int(x1 * sx), int(x2 * sx)
        y1, y2 = int(y1 * sy), int(y2 * sy)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(out, f"{face.det_score:.2f}",
                    (x1 + 4, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return out, faces


# ──────────────────────────────────────────────
# Save helper
# ──────────────────────────────────────────────
def try_save(frame: np.ndarray, app: FaceAnalysis,
             save_dir: Path, name: str,
             count: int, total: int) -> bool:
    faces = detect_faces(app, frame)
    if not faces:
        log.warning("  No face detected — reposition and try again.")
        return False
    if len(faces) > 1:
        log.warning(f"  {len(faces)} faces detected — keep only ONE person in frame.")
        return False
    path = save_dir / f"{name}_{count + 1:03d}.jpg"
    cv2.imwrite(str(path), frame)
    log.info(f"  Saved [{count + 1}/{total}] → {path.name}")
    return True


# ──────────────────────────────────────────────
# Main capture loop
# ──────────────────────────────────────────────
def capture(name: str, source, shots: int,
            auto_start: bool, images_dir: str) -> None:

    save_dir = Path(images_dir) / name
    save_dir.mkdir(parents=True, exist_ok=True)

    existing = len([p for p in save_dir.glob("*")
                    if p.suffix.lower() in SUPPORTED_EXTS])
    if existing:
        log.info(f"  {existing} existing image(s) found — appending from {existing + 1}.")

    app = load_detector()

    cap = open_source(source)
    if not cap.isOpened():
        log.error("Cannot open stream. Check camera index or RTSP URL.")
        return

    # Verify we actually get frames
    ret, test_frame = cap.read()
    if not ret or test_frame is None:
        log.error("Camera opened but cannot read frames. "
                  "Try a different --camera-id (e.g. --camera-id 1)")
        cap.release()
        return

    src_label  = "RTSP" if is_rtsp(source) else "Webcam"
    captured   = 0
    auto_mode  = auto_start
    last_auto  = 0.0

    log.info(f"[{src_label}] Ready — capturing {shots} image(s) for '{name}'.")
    log.info("SPACE=save  A=toggle auto  Q=quit")

    # Create window explicitly so it shows at correct size
    win_name = f"Capture — {name} [{src_label}]"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 960, 540)

    while captured < shots:
        ret, frame = cap.read()
        if not ret or frame is None:
            if is_rtsp(source):
                log.warning("Stream dropped. Reconnecting in 3s ...")
                cap.release()
                time.sleep(3)
                cap = open_source(source)
                continue
            else:
                log.error("Failed to grab frame.")
                break

        # ── Auto-capture ──────────────────────────────────────────────
        now = time.time()
        if auto_mode and (now - last_auto) >= AUTO_INTERVAL:
            if try_save(frame, app, save_dir, name,
                        existing + captured, existing + shots):
                captured += 1
                last_auto = now

        # ── Annotate preview ─────────────────────────────────────────
        preview, _ = draw_face_boxes(frame, app)

        mode_txt = "AUTO" if auto_mode else "MANUAL"

        # Semi-transparent top bar
        overlay = preview.copy()
        cv2.rectangle(overlay, (0, 0), (preview.shape[1], 80), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.6, preview, 0.4, 0, preview)

        cv2.putText(preview,
                    f"Person: {name}   [{captured}/{shots}]   [{mode_txt}]",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
        cv2.putText(preview,
                    "SPACE = save    A = auto    Q = quit",
                    (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        # Progress bar
        bar_w = preview.shape[1] - 24
        filled = int(bar_w * captured / shots)
        cv2.rectangle(preview, (12, 70), (12 + bar_w, 78), (60, 60, 60), -1)
        cv2.rectangle(preview, (12, 70), (12 + filled, 78), (0, 210, 100), -1)

        cv2.imshow(win_name, preview)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(" "):
            if try_save(frame, app, save_dir, name,
                        existing + captured, existing + shots):
                captured += 1
        elif key == ord("a"):
            auto_mode = not auto_mode
            log.info(f"Auto-capture {'ON' if auto_mode else 'OFF'}")
        elif key == ord("q"):
            log.info("Stopped early by user.")
            break

    cap.release()
    cv2.destroyAllWindows()

    log.info("=" * 50)
    log.info(f"Done. {captured} new image(s) saved for '{name}'.")
    log.info(f"Saved to: {save_dir}")
    log.info("Next → run:  python generate_embeddings.py")


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Capture registration images for InsightFace.",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
Examples:
  python capture_images.py --name "Aftab" --webcam
  python capture_images.py --name "Aftab" --webcam --shots 10 --auto
  python capture_images.py --name "Aftab" --webcam --camera-id 1
  python capture_images.py --name "Aftab" --rtsp "rtsp://admin:pass@192.168.1.100:554/stream1"
        """
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--webcam", action="store_true", help="Use local webcam")
    src.add_argument("--rtsp",   type=str, metavar="URL", help="RTSP stream URL")

    parser.add_argument("--name",       type=str, required=True,
                        help="Person's name (used as folder name)")
    parser.add_argument("--camera-id",  type=int, default=0,
                        help="Webcam device index (default: 0). Try 1, 2 if 0 is blank.")
    parser.add_argument("--shots",      type=int, default=8,
                        help="Number of images to capture (default: 8)")
    parser.add_argument("--auto",       action="store_true",
                        help="Start in auto-capture mode immediately")
    parser.add_argument("--images-dir", type=str, default="images",
                        help="Root images directory (default: images/)")
    return parser.parse_args()


def main():
    args   = parse_args()
    source = args.camera_id if args.webcam else args.rtsp
    capture(
        name       = args.name,
        source     = source,
        shots      = args.shots,
        auto_start = args.auto,
        images_dir = args.images_dir,
    )


if __name__ == "__main__":
    main()