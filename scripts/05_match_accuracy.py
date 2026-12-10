import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


QUERY_LOCATION_ALIASES = {
    "eiffeltower": "eiffel",
    "moulingrouge": "moulinrouge",
    "triomphearc": "triomphe",
}

LOCATION_LABELS = {
    "eiffel": "Eiffel Tower",
    "invalides": "Les Invalides",
    "louvre": "Louvre",
    "moulinrouge": "Moulin Rouge",
    "notredame": "Notre Dame",
    "pantheon": "Pantheon",
    "sacrecoeur": "Sacre-Coeur",
    "triomphe": "Arc de Triomphe",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calcula el porcentaje de coincidencias correctas por consulta."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Directorio con eval_results.json generado por 03_eval_queries.py.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Evalúa solo los primeros K resultados guardados (por defecto, todos).",
    )
    parser.add_argument(
        "--group-by-location",
        action="store_true",
        help="Incluye el porcentaje agregado para cada ubicación.",
    )
    parser.add_argument(
        "--global",
        dest="include_global",
        action="store_true",
        help="Incluye el porcentaje agregado global.",
    )
    args = parser.parse_args()
    if args.top_k is not None and args.top_k <= 0:
        parser.error("--top-k debe ser un entero positivo.")
    return args


def get_location(query_name: str) -> tuple[str, str]:
    stem = Path(query_name).stem.casefold()
    location = re.sub(r"_painting\d*$", "", stem)
    if not location or location == stem:
        raise ValueError(
            f"No se pudo extraer la ubicación de '{query_name}'; "
            "se esperaba un nombre terminado en '_painting'."
        )

    location_key = re.sub(r"[^a-z0-9]", "", location)
    location_key = QUERY_LOCATION_ALIASES.get(location_key, location_key)
    if not location_key:
        raise ValueError(f"El nombre de consulta no contiene ubicación: {query_name}")
    return location_key, LOCATION_LABELS.get(location_key, location.replace("_", " ").title())


def load_records(results_path: Path) -> list[dict]:
    if not results_path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de resultados: {results_path}")

    records = json.loads(results_path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError(f"No hay resultados de evaluación válidos en {results_path}.")
    if any(not isinstance(record, dict) for record in records):
        raise ValueError(f"El archivo contiene registros de evaluación inválidos: {results_path}")
    return records


def evaluate_record(record: dict, top_k: int | None) -> tuple[int, int, str, str]:
    query_name = str(record.get("query", ""))
    if not query_name:
        raise ValueError("Un registro de evaluación no tiene nombre de consulta.")

    location_key, location_label = get_location(query_name)
    expected_prefix = f"paris_{location_key}_".casefold()
    matches = record.get("top_k")
    if not isinstance(matches, list) or not matches:
        raise ValueError(f"No hay coincidencias guardadas para '{query_name}'.")
    selected_matches = matches[:top_k] if top_k is not None else matches

    correct = 0
    for match in selected_matches:
        if not isinstance(match, dict) or not isinstance(match.get("file"), str):
            raise ValueError(f"Resultado inválido para la consulta '{query_name}'.")
        if Path(match["file"]).name.casefold().startswith(expected_prefix):
            correct += 1
    return correct, len(selected_matches), location_key, location_label


def format_percentage(correct: int, total: int) -> str:
    return f"{correct / total * 100:.2f}%" if total else "n/a"


def main() -> None:
    args = parse_args()
    records = load_records(args.out_dir / "eval_results.json")
    by_location: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    total_correct = 0
    total_matches = 0
    location_labels: dict[str, str] = {}

    print("Consulta                         Correctas     Porcentaje")
    print("-" * 59)
    for record in records:
        correct, total, location_key, location_label = evaluate_record(
            record, args.top_k
        )
        query_name = str(record["query"])
        print(f"{query_name:32} {correct:>3}/{total:<8} {format_percentage(correct, total):>10}")

        group = by_location[location_key]
        group[0] += correct
        group[1] += total
        group[2] += 1
        location_labels[location_key] = location_label
        total_correct += correct
        total_matches += total

    if args.group_by_location:
        print("\nPor ubicación (porcentaje sobre todas las coincidencias evaluadas)")
        print("-" * 72)
        for location_key, (correct, total, query_count) in sorted(by_location.items()):
            label = location_labels[location_key]
            print(
                f"{label:24} {correct:>4}/{total:<8} "
                f"{format_percentage(correct, total):>10} ({query_count} consultas)"
            )

    if args.include_global:
        print("\nGlobal (porcentaje sobre todas las coincidencias evaluadas)")
        print(f"{total_correct}/{total_matches}: {format_percentage(total_correct, total_matches)}")


if __name__ == "__main__":
    main()
