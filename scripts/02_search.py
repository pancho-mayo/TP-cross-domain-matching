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
from src.metrics import summarize_query_ranking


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
        help="Directorio con neg_hog.npy, gallery_hog.npy y gallery_paths.json.",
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

    # Parámetros del Exemplar-SVM y hard negative mining
    parser.add_argument("--c", type=float, default=0.01)
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--n-initial-negatives", type=int, default=1000)
    parser.add_argument("--n-mining-rounds", type=int, default=3)
    parser.add_argument("--hard-per-round", type=int, default=200)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.query.exists():
        raise FileNotFoundError(f"No existe la imagen consulta: {args.query}")

    neg_path = args.cache_dir / "neg_hog.npy"
    gallery_path = args.cache_dir / "gallery_hog.npy"
    paths_json = args.cache_dir / "gallery_paths.json"

    for required in (neg_path, gallery_path, paths_json):
        if not required.exists():
            raise FileNotFoundError(
                f"Falta archivo de caché: {required}. Corré primero 01_build_cache.py."
            )

    t0 = time.perf_counter()
    neg_hog = np.load(neg_path)
    gallery_hog = np.load(gallery_path)
    gallery_paths: list[str] = json.loads(paths_json.read_text(encoding="utf-8"))

    if len(gallery_paths) != gallery_hog.shape[0]:
        raise RuntimeError(
            f"Desalineación entre gallery_paths ({len(gallery_paths)}) "
            f"y gallery_hog ({gallery_hog.shape[0]})."
        )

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
    full_ranking = rank_gallery(model, gallery_hog, gallery_paths=gallery_paths)
    rank_sec = time.perf_counter() - t_rank
    total_sec = time.perf_counter() - t0

    print(f"Consulta: {args.query.name}")
    print(
        f"Negativos activos finales: {len(model.active_neg_indices)} / {neg_hog.shape[0]} | "
        f"Entrenamiento: {train_sec:.2f}s | Búsqueda galería ({gallery_hog.shape[0]} imgs): {rank_sec*1000:.1f} ms | "
        f"Total: {total_sec:.2f}s"
    )
    print(f"\nTop {min(args.top_k, len(full_ranking))} resultados:")
    for item in full_ranking[: args.top_k]:
        fname = Path(item["path"]).name
        print(f"  #{item['rank']:2d} | score={item['score']:+.4f} | {fname}")

    if args.expected_prefix:
        summary = summarize_query_ranking(
            full_ranking,
            expected_prefix=args.expected_prefix,
            k_values=(1, 5, 10, 20, 50),
            total_gallery=gallery_hog.shape[0],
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

if __name__ == "__main__":
    main()