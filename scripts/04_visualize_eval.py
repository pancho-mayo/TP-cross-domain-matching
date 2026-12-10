import argparse
import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.visualization import display_query_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualiza los mejores resultados guardados para una consulta."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Directorio con eval_results.json generado por 03_eval_queries.py.",
    )
    parser.add_argument(
        "--query",
        type=Path,
        required=True,
        help="Ruta a la imagen consulta que se quiere visualizar.",
    )
    parser.add_argument(
        "--gallery-dir",
        type=Path,
        default=ROOT_DIR / "data" / "gallery" / "datasets" / "rparis6k" / "jpg",
        help="Directorio de imágenes de la galería.",
    )
    return parser.parse_args()


def load_query_record(results_path: Path, query_path: Path) -> dict:
    if not results_path.is_file():
        raise FileNotFoundError(
            f"No se encontró {results_path}. Ejecutá primero 03_eval_queries.py."
        )

    records = json.loads(results_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"El archivo no contiene una lista de resultados: {results_path}")

    query_name = query_path.name.casefold()
    for record in records:
        if isinstance(record, dict) and str(record.get("query", "")).casefold() == query_name:
            return record

    raise ValueError(
        f"No hay resultados guardados para '{query_path.name}' en {results_path}. "
        "Incluí esta consulta al ejecutar 03_eval_queries.py."
    )


def display_results(query_path: Path, record: dict, gallery_dir: Path) -> None:
    top_k = record.get("top_k")
    if not isinstance(top_k, list) or not top_k:
        raise ValueError(f"No hay coincidencias guardadas para '{query_path.name}'.")

    if any(not isinstance(item, dict) or "file" not in item for item in top_k):
        raise ValueError("El campo top_k contiene resultados sin nombre de archivo.")
    display_query_results(query_path, top_k, gallery_dir=gallery_dir)


def main() -> None:
    args = parse_args()
    if not args.query.is_file():
        raise FileNotFoundError(f"No existe la imagen consulta: {args.query}")

    record = load_query_record(args.out_dir / "eval_results.json", args.query)
    display_results(args.query, record, args.gallery_dir)


if __name__ == "__main__":
    main()
