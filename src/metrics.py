from pathlib import Path
from typing import Iterable


def is_relevant_path(path_str: str, expected_prefix: str) -> bool:
    """
    Determina si un archivo de la galería coincide con el prefijo esperado
    (comparación insensible a mayúsculas/minúsculas sobre el nombre de archivo).
    """
    if not expected_prefix:
        return False
    fname = Path(path_str).name.lower()
    return fname.startswith(expected_prefix.lower())


def relevant_ranks_from_ranking(
    ranking: list[dict],
    expected_prefix: str,
) -> list[int]:
    """
    Devuelve la lista ordenada de rangos (1-based) de las imágenes relevantes
    dentro de un ranking ya ordenado de mayor a menor score.
    """
    ranks: list[int] = []
    for entry in ranking:
        path = entry.get("path", "")
        if is_relevant_path(path, expected_prefix):
            ranks.append(int(entry["rank"]))
    return sorted(ranks)


def recall_at_k(relevant_ranks: Iterable[int], k: int) -> float:
    """
    Recall@K a nivel de consulta: devuelve 1.0 si al menos un ítem relevante
    aparece en los primeros K puestos, o 0.0 en caso contrario.
    """
    if k <= 0:
        raise ValueError("k debe ser un entero positivo.")
    return 1.0 if any(r <= k for r in relevant_ranks) else 0.0


def precision_at_k(
    relevant_ranks: Iterable[int],
    k: int,
    total_gallery: int | None = None,
) -> float:
    """
    Precision@K: proporción de los primeros K puestos ocupados por ítems relevantes.
    """
    if k <= 0:
        raise ValueError("k debe ser un entero positivo.")
    if total_gallery is not None and total_gallery <= 0:
        raise ValueError("total_gallery debe ser positivo.")
    effective_k = min(k, total_gallery) if total_gallery is not None else k
    hits = sum(1 for r in relevant_ranks if r <= effective_k)
    return hits / float(effective_k)


def average_precision(relevant_ranks: Iterable[int]) -> float:
    """
    Calcula Average Precision (AP) a partir de los rangos (1-based) ordenados
    de los ítems relevantes recuperados.
    """
    sorted_ranks = sorted(int(r) for r in relevant_ranks if r > 0)
    if not sorted_ranks:
        return 0.0

    precisions_at_hits: list[float] = []
    for hit_idx, rank_pos in enumerate(sorted_ranks, start=1):
        precisions_at_hits.append(hit_idx / float(rank_pos))

    return sum(precisions_at_hits) / float(len(sorted_ranks))


def mean_average_precision(aps: Iterable[float]) -> float:
    """Calcula el promedio de AP (mAP) sobre un conjunto de consultas."""
    ap_list = [float(ap) for ap in aps]
    if not ap_list:
        return 0.0
    return sum(ap_list) / float(len(ap_list))


def summarize_query_ranking(
    ranking: list[dict],
    expected_prefix: str,
    k_values: Iterable[int] = (1, 5, 10, 20, 50),
    total_gallery: int | None = None,
) -> dict:
    """
    Genera un resumen completo de métricas para una consulta dado su ranking.
    """
    rel_ranks = relevant_ranks_from_ranking(ranking, expected_prefix)
    ks = sorted(set(int(k) for k in k_values))

    recalls = {k: recall_at_k(rel_ranks, k) for k in ks}
    precisions = {
        k: precision_at_k(rel_ranks, k, total_gallery=total_gallery) for k in ks
    }

    return {
        "expected_prefix": expected_prefix,
        "num_relevant_in_gallery": len(rel_ranks),
        "best_rank": rel_ranks[0] if rel_ranks else None,
        "top_relevant_ranks": rel_ranks[:10],
        "recall_at_k": recalls,
        "precision_at_k": precisions,
        "ap": average_precision(rel_ranks),
    }