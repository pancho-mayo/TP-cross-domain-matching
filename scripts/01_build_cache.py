import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import HOGConfig, extract_hog_batch, list_images


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precalcula y cachea descriptores HOG para negativos y galería."
    )
    parser.add_argument(
        "--negatives-dir",
        type=Path,
        default=ROOT_DIR / "data" / "negatives",
        help="Directorio con imágenes negativas.",
    )
    parser.add_argument(
        "--gallery-dir",
        type=Path,
        default=ROOT_DIR / "data" / "gallery",
        help="Directorio con imágenes de la galería.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=ROOT_DIR / "data" / "cache",
        help="Directorio donde guardar los archivos .npy y .json.",
    )
    """
    cambiar image-size si queremos que las imagenes a las que hacemos Hog no sean cuadradas.
    """
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--orientations", type=int, default=9)
    parser.add_argument("--pixels-per-cell", type=int, default=16)
    parser.add_argument("--cells-per-block", type=int, default=2)
    parser.add_argument(
        "--skip-negatives",
        action="store_true",
        help="No recalcula negativos (útil si ya están cacheados).",
    )
    parser.add_argument(
        "--skip-gallery",
        action="store_true",
        help="No recalcula galería (útil si todavía no descargaste la galería).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    config = HOGConfig(
        image_size=(args.image_size, args.image_size),
        orientations=args.orientations,
        pixels_per_cell=(args.pixels_per_cell, args.pixels_per_cell),
        cells_per_block=(args.cells_per_block, args.cells_per_block),
    )

    if not args.skip_negatives:
        t0 = time.perf_counter()
        neg_files = list_images(args.negatives_dir, recursive=True)
        print(f"Extrayendo HOG de {len(neg_files)} imágenes negativas...")
        neg_feats, neg_paths = extract_hog_batch(neg_files, config=config)
        np.save(args.cache_dir / "neg_hog.npy", neg_feats)
        (args.cache_dir / "neg_paths.json").write_text(
            json.dumps(neg_paths, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        elapsed = time.perf_counter() - t0
        print(
            f"Guardado neg_hog.npy con forma {neg_feats.shape} en {elapsed:.1f}s."
        )

    if not args.skip_gallery:
        t0 = time.perf_counter()
        gallery_files = list_images(args.gallery_dir, recursive=True)
        print(f"Extrayendo HOG de {len(gallery_files)} imágenes de galería...")
        gallery_feats, gallery_paths = extract_hog_batch(gallery_files, config=config)
        np.save(args.cache_dir / "gallery_hog.npy", gallery_feats)
        (args.cache_dir / "gallery_paths.json").write_text(
            json.dumps(gallery_paths, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        elapsed = time.perf_counter() - t0
        print(
            f"Guardado gallery_hog.npy con forma {gallery_feats.shape} en {elapsed:.1f}s."
        )


if __name__ == "__main__":
    main()