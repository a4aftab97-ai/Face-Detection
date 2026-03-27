"""
generate_embeddings.py
=======================
Scans the `images/` directory, generates 512-d face embeddings using
InsightFace (ArcFace / buffalo_l model), and saves them to `embeddings.pkl`.

Directory structure expected:
    images/
    ├── Aftab/
    │   ├── img1.jpg
    │   └── img2.jpg
    ├── Alice/
    │   └── photo.png
    └── ...

Output:
    embeddings.pkl  ──  {name: [embedding_array, ...], ...}

Usage:
    python generate_embeddings.py
    python generate_embeddings.py --images-dir /path/to/images
    python generate_embeddings.py --output embeddings.pkl
"""

import cv2
import pickle
import logging
import argparse
import numpy as np
from pathlib import Path

import os
import warnings
os.environ["INSIGHTFACE_LOG_LEVEL"] = "ERROR"
warnings.filterwarnings("ignore")
import insightface
from insightface.app import FaceAnalysis

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGE_SIZE = (640, 640)   # InsightFace input size


def build_app() -> FaceAnalysis:
    """Load InsightFace FaceAnalysis with ArcFace (buffalo_l) backbone."""
    log.info("Loading InsightFace model (buffalo_l — ArcFace) ...")
    app = FaceAnalysis(
        name="buffalo_l",
        allowed_modules=["detection", "recognition"],
        providers=["CPUExecutionProvider"],
    )
    # ctx_id=0  → GPU (CUDA), ctx_id=-1 → CPU
    app.prepare(ctx_id=-1, det_size=IMAGE_SIZE)
    log.info("Model loaded.")
    return app


def generate_embeddings(images_dir: str, output_file: str) -> None:
    images_path = Path(images_dir)
    if not images_path.exists():
        log.error(f"Images directory not found: {images_path}")
        return

    app = build_app()

    # embeddings_db: { person_name: [emb1, emb2, ...] }
    embeddings_db: dict[str, list[np.ndarray]] = {}

    person_dirs = sorted([d for d in images_path.iterdir() if d.is_dir()])
    if not person_dirs:
        log.error(f"No sub-directories found in {images_path}. "
                  "Create one folder per person containing their images.")
        return

    log.info(f"Found {len(person_dirs)} person(s): "
             f"{[d.name for d in person_dirs]}")
    log.info("=" * 55)

    total_embeddings = 0

    for person_dir in person_dirs:
        name = person_dir.name
        person_embeddings: list[np.ndarray] = []

        img_paths = sorted([
            p for p in person_dir.glob("*")
            if p.suffix.lower() in SUPPORTED_EXTS
        ])

        if not img_paths:
            log.warning(f"  [{name}] No images found — skipping.")
            continue

        log.info(f"  [{name}] Processing {len(img_paths)} image(s) ...")

        for img_path in img_paths:
            img = cv2.imread(str(img_path))
            if img is None:
                log.warning(f"    Cannot read {img_path.name} — skipping.")
                continue

            # InsightFace expects BGR (same as OpenCV) at 640x640
            img_resized = cv2.resize(img, IMAGE_SIZE)

            faces = app.get(img_resized)

            if not faces:
                log.warning(f"    No face detected in {img_path.name} — skipping.")
                continue

            if len(faces) > 1:
                log.warning(f"    {len(faces)} faces in {img_path.name} — "
                             "using the largest/most confident face.")
                # Pick face with largest bounding box area
                faces = sorted(
                    faces,
                    key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                    reverse=True
                )

            embedding = faces[0].normed_embedding   # 512-d L2-normalised vector
            person_embeddings.append(embedding)
            log.info(f"    ✓ {img_path.name}  →  embedding shape {embedding.shape}")

        if person_embeddings:
            embeddings_db[name] = person_embeddings
            total_embeddings += len(person_embeddings)
            log.info(f"  [{name}] {len(person_embeddings)} embedding(s) saved.")
        else:
            log.warning(f"  [{name}] No valid embeddings generated.")

    log.info("=" * 55)

    if not embeddings_db:
        log.error("No embeddings generated. Check your images directory.")
        return

    # Save to disk
    output_path = Path(output_file)
    with open(output_path, "wb") as f:
        pickle.dump(embeddings_db, f)

    persons = list(embeddings_db.keys())
    log.info(f"Embeddings saved → {output_path}")
    log.info(f"Total: {total_embeddings} embedding(s) for "
             f"{len(persons)} person(s): {', '.join(persons)}")


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate InsightFace embeddings from a structured images/ directory.",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
Directory structure:
  images/
  ├── PersonA/  ← sub-folder name becomes the identity label
  │   ├── img1.jpg
  │   └── img2.jpg
  └── PersonB/
      └── photo.png

Output: embeddings.pkl
        """
    )
    parser.add_argument("--images-dir", type=str, default="images",
                        help="Root directory containing per-person sub-folders (default: images/)")
    parser.add_argument("--output", type=str, default="embeddings.pkl",
                        help="Output pickle file path (default: embeddings.pkl)")
    parser.add_argument("--cpu", action="store_true",
                        help="Force CPU inference (default: GPU if available)")
    args = parser.parse_args()

    generate_embeddings(args.images_dir, args.output)