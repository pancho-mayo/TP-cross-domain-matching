import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.exemplar_svm import ExemplarSVMConfig, rank_gallery, train_exemplar_svm
from src.features import HOGConfig, extract_hog_from_path
from src.hog_pyramid import parse_pyramid_scales, rank_gallery_pyramid
from src.metrics import summarize_query_ranking
from src.visualization import display_query_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Busca imágenes similares a una consulta usando HOG + Exemplar-SVM."
    )
    parser.add_argument(
        "--query",
        type=Path,
        required=True,
        help="Ruta a la imagen consulta (pintura, boceto, grabado o foto).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=ROOT_DIR / "data" / "cache",
        help=(
            "Directorio con neg_hog.npy y gallery_paths.json; "
            "gallery_hog.npy también se usa en modo clásico."
        ),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Cantidad de resultados principales a mostrar.",
    )
    parser.add_argument(
        "--expected-prefix",
        type=str,
        default=None,
        help=(
            "Prefijo opcional en el nombre de archivo de la galería para ubicar "
            "coincidencias esperadas (ej: 'paris_triomphe_')."
        ),
    )
    # Parámetros HOG (deben coincidir con los usados al construir la caché)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--orientations", type=int, default=9)
    parser.add_argument("--pixels-per-cell", type=int, default=16)
    parser.add_argument("--cells-per-block", type=int, default=2)
    parser.add_argument(
        "--pyramid-scales",
        type=parse_pyramid_scales,
        default=None,
        metavar="SCALES",
        help=(
            "Activa la búsqueda HoG con ventanas deslizantes y NMS. "
            "Escalas de imagen separadas por coma, por ejemplo 1,0.5,0.25."
        ),
    )
    parser.add_argument(
        "--nms-iou",
        type=float,
        default=0.5,
        help="Umbral IoU de supresión de ventanas redundantes (0 a 1).",
    )

    # Parámetros del Exemplar-SVM y hard negative mining
    parser.add_argument("--c", type=float, default=0.01)
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--n-initial-negatives", type=int, default=1000)
    parser.add_argument("--n-mining-rounds", type=int, default=3)
    parser.add_argument("--hard-per-round", type=int, default=200)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error("--top-k debe ser un entero positivo.")
    return args


def main() -> None:
    args = parse_args()

    if not args.query.exists():
        raise FileNotFoundError(f"No existe la imagen consulta: {args.query}")

    neg_path = args.cache_dir / "neg_hog.npy"
    gallery_features_path = args.cache_dir / "gallery_hog.npy"
    paths_json = args.cache_dir / "gallery_paths.json"

    required_files = [neg_path, paths_json]
    if args.pyramid_scales is None:
        required_files.append(gallery_features_path)
    for required in required_files:
        if not required.exists():
            raise FileNotFoundError(
                f"Falta archivo de caché: {required}. Corré primero 01_build_cache.py."
            )

    t0 = time.perf_counter()
    neg_hog = np.load(neg_path)
    gallery_paths: list[str] = json.loads(paths_json.read_text(encoding="utf-8"))

    hog_config = HOGConfig(
        image_size=(args.image_size, args.image_size),
        orientations=args.orientations,
        pixels_per_cell=(args.pixels_per_cell, args.pixels_per_cell),
        cells_per_block=(args.cells_per_block, args.cells_per_block),
    )
    query_feat = extract_hog_from_path(args.query, config=hog_config)

    svm_config = ExemplarSVMConfig(
        c=args.c,
        max_iter=args.max_iter,
        n_initial_negatives=args.n_initial_negatives,
        n_mining_rounds=args.n_mining_rounds,
        hard_per_round=args.hard_per_round,
        random_state=args.random_state,
    )

    t_train = time.perf_counter()
    model = train_exemplar_svm(query_feat, neg_hog, config=svm_config)
    train_sec = time.perf_counter() - t_train

    t_rank = time.perf_counter()
    if args.pyramid_scales is None:
        gallery_hog = np.load(gallery_features_path)
        if len(gallery_paths) != gallery_hog.shape[0]:
            raise RuntimeError(
                f"Desalineación entre gallery_paths ({len(gallery_paths)}) "
                f"y gallery_hog ({gallery_hog.shape[0]})."
            )
        full_ranking = rank_gallery(
            model, gallery_hog, gallery_paths=gallery_paths
        )
    else:
        full_ranking = rank_gallery_pyramid(
            model,
            gallery_paths,
            hog_config,
            args.pyramid_scales,
            nms_iou=args.nms_iou,
        )
    rank_sec = time.perf_counter() - t_rank
    total_sec = time.perf_counter() - t0

    print(f"Consulta: {args.query.name}")
    print(
        f"Negativos activos finales: {len(model.active_neg_indices)} / {neg_hog.shape[0]} | "
        f"Entrenamiento: {train_sec:.2f}s | Búsqueda galería ({len(gallery_paths)} imgs): {rank_sec:.2f}s | "
        f"Total: {total_sec:.2f}s"
    )
    print(f"\nTop {min(args.top_k, len(full_ranking))} resultados:")
    for item in full_ranking[: args.top_k]:
        fname = Path(item["path"]).name
        print(f"  #{item['rank']:2d} | score={item['score']:+.4f} | {fname}")
        for detection in item.get("detections", []):
            print(
                f"       ventana=({detection['x']}, {detection['y']}, "
                f"{detection['width']}, {detection['height']}) "
                f"escala={detection['scale']:.3f}"
            )

    if args.expected_prefix:
        summary = summarize_query_ranking(
            full_ranking,
            expected_prefix=args.expected_prefix,
            k_values=(1, 5, 10, 20, 50),
            total_gallery=len(gallery_paths),
        )
        print(f"\nResumen para prefijo '{args.expected_prefix}':")
        print(f"  Relevantes en galería: {summary['num_relevant_in_gallery']}")
        print(f"  Mejor puesto: {summary['best_rank']}")
        print(f"  AP: {summary['ap']:.4f}")
        for k in (1, 5, 10, 20, 50):
            print(
                f"  Top-{k:2d} -> Recall@{k}: {summary['recall_at_k'][k]:.2f} | "
                f"Precision@{k}: {summary['precision_at_k'][k]:.3f}"
            )

    display_query_results(args.query, full_ranking[: args.top_k])


if __name__ == "__main__":
    main()