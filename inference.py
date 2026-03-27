"""
inference.py
=============
Real-time face recognition using InsightFace (ArcFace) embeddings.

Loads pre-generated embeddings.pkl, then runs live inference on:
  - A local webcam
  - An RTSP/CCTV stream

For each detected face:
  - Computes cosine similarity against all stored embeddings
  - Displays the person's name if similarity >= threshold
  - Displays "INTRUDER" and saves a snapshot if unknown

Usage:
    python inference.py --webcam
    python inference.py --webcam --camera-id 1
    python inference.py --rtsp "rtsp://admin:pass@192.168.1.100:554/stream1"
    python inference.py --rtsp "rtsp://..." --threshold 0.45 --no-display
"""

import cv2
import os
import json
import time
import pickle
import logging
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime

import os, warnings
os.environ["INSIGHTFACE_LOG_LEVEL"] = "ERROR"
warnings.filterwarnings("ignore")
import insightface
from insightface.app import FaceAnalysis

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("inference.log"),
        logging.StreamHandler(),
    ]
)
log = logging.getLogger(__name__)

IMAGE_SIZE  = (640, 640)
ALERT_DIR   = Path("alerts")
ACCESS_LOG  = Path("access_log.json")


# ──────────────────────────────────────────────
# Embedding Store
# ──────────────────────────────────────────────
class EmbeddingStore:
    """
    Loads embeddings.pkl and identifies faces via cosine similarity.

    embeddings.pkl format:
        { "PersonName": [emb_array_1, emb_array_2, ...], ... }
    """

    def __init__(self, embeddings_file: str):
        self.embeddings_file = Path(embeddings_file)
        # Flattened parallel lists for fast vectorised search
        self._names: list[str] = []
        self._matrix: np.ndarray | None = None   # shape: (N, 512)

    def load(self) -> None:
        if not self.embeddings_file.exists():
            raise FileNotFoundError(
                f"Embeddings file not found: {self.embeddings_file}\n"
                "Run generate_embeddings.py first."
            )

        with open(self.embeddings_file, "rb") as f:
            db: dict[str, list[np.ndarray]] = pickle.load(f)

        embeddings_list: list[np.ndarray] = []
        for name, embs in db.items():
            for emb in embs:
                self._names.append(name)
                embeddings_list.append(emb)

        self._matrix = np.stack(embeddings_list, axis=0)   # (N, 512)
        persons = sorted(set(self._names))
        log.info(f"Loaded {len(self._names)} embedding(s) for "
                 f"{len(persons)} person(s): {', '.join(persons)}")

    def identify(self, embedding: np.ndarray, threshold: float) -> tuple[str, float]:
        """
        Returns (name, similarity).
        name = 'UNKNOWN' if best similarity < threshold.
        """
        if self._matrix is None or len(self._names) == 0:
            return "UNKNOWN", 0.0

        # Cosine similarity: both embedding and stored vectors are L2-normalised
        # so dot product == cosine similarity
        sims = self._matrix @ embedding           # shape (N,)
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])

        if best_sim >= threshold:
            return self._names[best_idx], best_sim
        return "UNKNOWN", best_sim


# ──────────────────────────────────────────────
# Alert Manager
# ──────────────────────────────────────────────
class AlertManager:

    def __init__(self, cooldown_sec: int = 30):
        ALERT_DIR.mkdir(exist_ok=True)
        self.cooldown_sec = cooldown_sec
        self._last: dict[str, float] = {}

    def _in_cooldown(self, key: str) -> bool:
        return (time.time() - self._last.get(key, 0)) < self.cooldown_sec

    def intruder(self, frame: np.ndarray, similarity: float) -> None:
        if self._in_cooldown("INTRUDER"):
            return
        self._last["INTRUDER"] = time.time()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        snap = ALERT_DIR / f"intruder_{ts}.jpg"
        cv2.imwrite(str(snap), frame)
        self._log({"timestamp": datetime.now().isoformat(),
                   "event": "INTRUDER_ALERT",
                   "best_similarity": round(similarity, 4),
                   "snapshot": str(snap)})
        log.warning(f"INTRUDER ALERT  sim={similarity:.3f}  snapshot={snap}")

    def known(self, name: str, similarity: float) -> None:
        if self._in_cooldown(name):
            return
        self._last[name] = time.time()
        self._log({"timestamp": datetime.now().isoformat(),
                   "event": "ENTRY",
                   "person": name,
                   "similarity": round(similarity, 4)})
        log.info(f"Identified: {name}  (sim={similarity:.3f})")

    @staticmethod
    def _log(entry: dict) -> None:
        records = []
        if ACCESS_LOG.exists():
            try:
                with open(ACCESS_LOG) as f:
                    records = json.load(f)
            except json.JSONDecodeError:
                pass
        records.append(entry)
        with open(ACCESS_LOG, "w") as f:
            json.dump(records, f, indent=2)


# ──────────────────────────────────────────────
# Inference Engine
# ──────────────────────────────────────────────
class InferenceEngine:

    def __init__(self, store: EmbeddingStore, alerts: AlertManager,
                 source, threshold: float, display: bool,
                 frame_skip: int, ctx_id: int):
        self.store      = store
        self.alerts     = alerts
        self.source     = source          # int (webcam) or str (RTSP)
        self.threshold  = threshold
        self.display    = display
        self.frame_skip = frame_skip
        self._frame_n   = 0
        self._cached: list[tuple] = []   # last processed face results

        # Load InsightFace
        log.info("Loading InsightFace model ...")
        self.app = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection", "recognition"],
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],  # GPU first, CPU fallback
        )
        self.app.prepare(ctx_id=0, det_size=IMAGE_SIZE)  # 0 = first GPU
        log.info("Model ready.")

    def _is_rtsp(self) -> bool:
        return isinstance(self.source, str) and self.source.lower().startswith("rtsp")

    def _open(self) -> cv2.VideoCapture:
        if self._is_rtsp():
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
            log.info(f"Connecting to RTSP: {self.source}")
            cap = cv2.VideoCapture(self.source)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            log.info(f"Opening webcam index={self.source}")
            cap = cv2.VideoCapture(self.source)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return cap

    def run(self) -> None:
        cap = self._open()
        if not cap.isOpened():
            log.error("Could not open stream. Check source / URL / camera index.")
            return

        src_label = "RTSP" if self._is_rtsp() else "Webcam"
        log.info(f"[{src_label}] Running — press Q to quit.")

        win_name = f"InsightFace — Office ID [{src_label}]  Q=quit"
        if self.display:
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win_name, 960, 540)

        try:
            while True:
                ret, frame = cap.read()

                if not ret:
                    if self._is_rtsp():
                        log.warning("Stream dropped. Reconnecting in 5s ...")
                        cap.release()
                        time.sleep(5)
                        cap = self._open()
                        continue
                    else:
                        log.error("Failed to grab frame.")
                        break

                self._frame_n += 1

                # Only run inference every Nth frame
                if self._frame_n % self.frame_skip == 0:
                    self._cached = self._process(frame)

                if self.display:
                    out = self._annotate(frame, self._cached, src_label)
                    cv2.imshow(win_name, out)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

        finally:
            cap.release()
            cv2.destroyAllWindows()
            log.info("Stopped.")

    def _process(self, frame: np.ndarray) -> list[tuple]:
        """
        Detect faces → extract embeddings → identify → return results list.
        Each result: (bbox, name, similarity, color)
        """
        img = cv2.resize(frame, IMAGE_SIZE)
        faces = self.app.get(img)

        # Scale factors to map 640x640 boxes back to original frame
        h, w = frame.shape[:2]
        sx, sy = w / IMAGE_SIZE[0], h / IMAGE_SIZE[1]

        results = []
        for face in faces:
            x1, y1, x2, y2 = face.bbox.astype(int)
            # Scale back to original resolution
            x1 = int(x1 * sx); x2 = int(x2 * sx)
            y1 = int(y1 * sy); y2 = int(y2 * sy)

            emb  = face.normed_embedding
            name, sim = self.store.identify(emb, self.threshold)

            if name == "UNKNOWN":
                color = (0, 0, 255)          # red
                self.alerts.intruder(frame, sim)
            else:
                color = (0, 255, 0)          # green
                self.alerts.known(name, sim)

            results.append(((x1, y1, x2, y2), name, sim, color))

        return results

    @staticmethod
    def _annotate(frame: np.ndarray, results: list, src_label: str) -> np.ndarray:
        out = frame.copy()

        # Source badge
        cv2.putText(out, f"[{src_label}]",
                    (out.shape[1] - 130, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

        for (x1, y1, x2, y2), name, sim, color in results:
            # Bounding box
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

            # Label background + text
            label = f"{name}  {sim:.2f}" if name != "UNKNOWN" else f"INTRUDER  {sim:.2f}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.65, 1)
            cv2.rectangle(out, (x1, y2 - lh - 12), (x1 + lw + 8, y2), color, cv2.FILLED)
            cv2.putText(out, label, (x1 + 4, y2 - 6),
                        cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 1)

        return out


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="InsightFace real-time face recognition — webcam or RTSP",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
Examples:
  python inference.py --webcam
  python inference.py --webcam --camera-id 1 --threshold 0.45
  python inference.py --rtsp "rtsp://admin:pass@192.168.1.100:554/stream1"
  python inference.py --rtsp "rtsp://..." --no-display --threshold 0.40
        """
    )

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--webcam", action="store_true", help="Use local webcam")
    src.add_argument("--rtsp", type=str, metavar="URL", help="RTSP stream URL")

    parser.add_argument("--camera-id",   type=int,   default=0,             help="Webcam device index (default: 0)")
    parser.add_argument("--embeddings",  type=str,   default="embeddings.pkl", help="Path to embeddings file (default: embeddings.pkl)")
    parser.add_argument("--threshold",   type=float, default=0.40,           help="Cosine similarity threshold 0–1 (default: 0.40)")
    parser.add_argument("--skip",        type=int,   default=None,           help="Run inference every Nth frame (default: 2 webcam / 3 RTSP)")
    parser.add_argument("--no-display",  action="store_true",                help="Headless — no video window")
    parser.add_argument("--cpu",         action="store_true",                help="Force CPU (default: GPU/CUDA)")
    parser.add_argument("--cooldown",    type=int,   default=30,             help="Seconds between repeated alerts per person (default: 30)")

    return parser.parse_args()


def main():
    args = parse_args()

    source     = args.camera_id if args.webcam else args.rtsp
    is_rtsp    = args.rtsp is not None
    frame_skip = args.skip or (3 if is_rtsp else 2)
    ctx_id     = 0  # GPU; set to -1 to force CPU

    log.info("=== InsightFace Office Identification System ===")
    log.info(f"  Source     : {'RTSP — ' + args.rtsp if is_rtsp else f'Webcam (id={args.camera_id})'}")
    log.info(f"  Embeddings : {args.embeddings}")
    log.info(f"  Threshold  : {args.threshold}")
    log.info(f"  Frame skip : every {frame_skip} frame(s)")
    log.info(f"  Device     : GPU (CUDA) with CPU fallback")
    log.info(f"  Display    : {'no (headless)' if args.no_display else 'yes'}")

    store = EmbeddingStore(args.embeddings)
    store.load()

    alerts = AlertManager(cooldown_sec=args.cooldown)

    engine = InferenceEngine(
        store=store,
        alerts=alerts,
        source=source,
        threshold=args.threshold,
        display=not args.no_display,
        frame_skip=frame_skip,
        ctx_id=ctx_id,
    )
    engine.run()


if __name__ == "__main__":
    main()