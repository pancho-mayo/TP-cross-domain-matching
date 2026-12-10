import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.exemplar_svm import ExemplarSVMConfig, rank_gallery, train_exemplar_svm
from src.features import HOGConfig, extract_hog_from_path, list_images
from src.hog_pyramid import parse_pyramid_scales, rank_gallery_pyramid
from src.metrics import summarize_query_ranking


def infer_expected_prefix(query_path: Path) -> str:
    location = query_path.stem.lower().split("_painting", 1)[0]
    aliases = {
        "eiffel_tower": "eiffel",
        "moulin_rouge": "moulinrouge",
        "mouling_rouge": "moulinrouge",
        "sacre_coeur": "sacrecoeur",
        "triomphe_arc": "triomphe",
    }
    return f"paris_{aliases.get(location, location)}_"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evalúa todas las imágenes de consulta en lote y exporta resultados."
    )
    parser.add_argument(
        "--queries-dir",
        type=Path,
        default=ROOT_DIR / "data" / "queries",
        help="Directorio con las imágenes consulta.",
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
        "--out-dir",
        type=Path,
        default=ROOT_DIR / "outputs",
        help="Directorio donde guardar el JSON y CSV de resultados.",
    )
    parser.add_argument("--top-k", type=int, default=10)
    # Parámetros HOG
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
    parser.add_argument("--nms-iou", type=float, default=0.5)
    # Parámetros Exemplar-SVM
    parser.add_argument("--c", type=float, default=0.01)
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--n-initial-negatives", type=int, default=1000)
    parser.add_argument("--n-mining-rounds", type=int, default=3)
    parser.add_argument("--hard-per-round", type=int, default=200)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    query_files = list_images(args.queries_dir, recursive=False)
    neg_hog = np.load(args.cache_dir / "neg_hog.npy")
    gallery_paths: list[str] = json.loads(
        (args.cache_dir / "gallery_paths.json").read_text(encoding="utf-8")
    )
    gallery_hog = None
    if args.pyramid_scales is None:
        gallery_hog = np.load(args.cache_dir / "gallery_hog.npy")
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
    svm_config = ExemplarSVMConfig(
        c=args.c,
        max_iter=args.max_iter,
        n_initial_negatives=args.n_initial_negatives,
        n_mining_rounds=args.n_mining_rounds,
        hard_per_round=args.hard_per_round,
        random_state=args.random_state,
    )

    all_records: list[dict] = []

    for q_path in query_files:
        t0 = time.perf_counter()
        expected_prefix = infer_expected_prefix(q_path)
        q_feat = extract_hog_from_path(q_path, config=hog_config)
        model = train_exemplar_svm(q_feat, neg_hog, config=svm_config)
        if args.pyramid_scales is None:
            if gallery_hog is None:
                raise RuntimeError("No se cargaron los descriptores HOG de la galería.")
            ranking = rank_gallery(
                model, gallery_hog, gallery_paths=gallery_paths
            )
        else:
            ranking = rank_gallery_pyramid(
                model,
                gallery_paths,
                hog_config,
                args.pyramid_scales,
                nms_iou=args.nms_iou,
            )
        elapsed = time.perf_counter() - t0

        summary = summarize_query_ranking(
            ranking,
            expected_prefix=expected_prefix,
            k_values=(1, 5, 10, 20, 50),
            total_gallery=len(gallery_paths),
        )

        record = {
            "query": q_path.name,
            "expected_prefix": expected_prefix,
            "active_negatives": int(len(model.active_neg_indices)),
            "elapsed_sec": round(elapsed, 2),
            "pyramid_scales": (
                list(args.pyramid_scales) if args.pyramid_scales is not None else None
            ),
            "nms_iou": args.nms_iou if args.pyramid_scales is not None else None,
            "best_rank": summary["best_rank"],
            "ap": round(float(summary["ap"]), 4),
            "recall@1": summary["recall_at_k"][1],
            "recall@5": summary["recall_at_k"][5],
            "recall@10": summary["recall_at_k"][10],
            "recall@20": summary["recall_at_k"][20],
            "recall@50": summary["recall_at_k"][50],
            "top_k": [
                {
                    "rank": item["rank"],
                    "score": round(float(item["score"]), 4),
                    "file": Path(item["path"]).name,
                    "detections": [
                        {
                            **detection,
                            "score": round(float(detection["score"]), 4),
                        }
                        for detection in item.get("detections", [])
                    ],
                }
                for item in ranking[: args.top_k]
            ],
        }
        all_records.append(record)

        print(
            f"{q_path.name:28s} | best=#{str(summary['best_rank']):>4s} | "
            f"AP={summary['ap']:.4f} | R@10={summary['recall_at_k'][10]:.0f} | "
            f"R@50={summary['recall_at_k'][50]:.0f} | {elapsed:.2f}s"
        )

    json_out = args.out_dir / "eval_results.json"
    json_out.write_text(
        json.dumps(all_records, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    csv_out = args.out_dir / "eval_results.csv"
    csv_fields = [
        "query",
        "expected_prefix",
        "active_negatives",
        "elapsed_sec",
        "best_rank",
        "ap",
        "recall@1",
        "recall@5",
        "recall@10",
        "recall@20",
        "recall@50",
    ]
    with csv_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for rec in all_records:
            writer.writerow({k: rec[k] for k in csv_fields})

    mean_ap = float(np.mean([r["ap"] for r in all_records])) if all_records else 0.0
    mean_r10 = (
        float(np.mean([r["recall@10"] for r in all_records])) if all_records else 0.0
    )
    print(f"\nPromedio general ({len(all_records)} consultas): mAP={mean_ap:.4f} | Recall@10={mean_r10:.2f}")
    print(f"Guardados: {json_out} y {csv_out}")


if __name__ == "__main__":
    main()