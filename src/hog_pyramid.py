from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image
from scipy.signal import correlate2d

from src.features import HOGConfig, extract_hog_feature_map


class LinearHOGModel(Protocol):
    weights: np.ndarray
    bias: float


def parse_pyramid_scales(value: str) -> tuple[float, ...]:
    try:
        scales = tuple(float(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise ValueError("Las escalas deben ser números separados por comas.") from exc

    if not scales or any(
        not np.isfinite(scale) or scale <= 0 or scale > 1 for scale in scales
    ):
        raise ValueError("Cada escala debe ser un número mayor que 0 y menor o igual a 1.")
    if len(set(scales)) != len(scales):
        raise ValueError("Las escalas de la pirámide no pueden estar repetidas.")
    return tuple(sorted(scales, reverse=True))


def score_hog_feature_map(
    feature_map: np.ndarray,
    model: LinearHOGModel,
    config: HOGConfig,
) -> np.ndarray:
    """Correlaciona el clasificador con todas las ventanas HoG válidas."""
    image_height, image_width = config.image_size[1], config.image_size[0]
    cell_height, cell_width = config.pixels_per_cell
    block_height, block_width = config.cells_per_block

    if image_height % cell_height or image_width % cell_width:
        raise ValueError("image_size debe ser divisible por pixels_per_cell.")

    window_blocks_y = image_height // cell_height - block_height + 1
    window_blocks_x = image_width // cell_width - block_width + 1
    if window_blocks_y <= 0 or window_blocks_x <= 0:
        raise ValueError("image_size debe ser mayor que el bloque HoG.")
    expected_shape = (
        window_blocks_y,
        window_blocks_x,
        block_height,
        block_width,
        config.orientations,
    )
    weights = np.asarray(model.weights, dtype=np.float32)
    if weights.size != int(np.prod(expected_shape)):
        raise ValueError(
            f"El clasificador tiene {weights.size} pesos; la ventana HoG requiere "
            f"{int(np.prod(expected_shape))}."
        )
    if feature_map.ndim != 5 or feature_map.shape[2:] != expected_shape[2:]:
        raise ValueError(f"Mapa HoG incompatible: shape={feature_map.shape}.")
    if feature_map.shape[0] < window_blocks_y or feature_map.shape[1] < window_blocks_x:
        return np.empty((0, 0), dtype=np.float32)

    weight_grid = weights.reshape(expected_shape)
    score_map = np.zeros(
        (
            feature_map.shape[0] - window_blocks_y + 1,
            feature_map.shape[1] - window_blocks_x + 1,
        ),
        dtype=np.float32,
    )
    for cell_y in range(block_height):
        for cell_x in range(block_width):
            for orientation in range(config.orientations):
                score_map += correlate2d(
                    feature_map[:, :, cell_y, cell_x, orientation],
                    weight_grid[:, :, cell_y, cell_x, orientation],
                    mode="valid",
                ).astype(np.float32, copy=False)

    score_map += float(model.bias)
    return score_map


def box_iou(box_a: dict, box_b: dict) -> float:
    left = max(box_a["x"], box_b["x"])
    top = max(box_a["y"], box_b["y"])
    right = min(box_a["x"] + box_a["width"], box_b["x"] + box_b["width"])
    bottom = min(box_a["y"] + box_a["height"], box_b["y"] + box_b["height"])
    intersection = max(0, right - left) * max(0, bottom - top)
    area_a = box_a["width"] * box_a["height"]
    area_b = box_b["width"] * box_b["height"]
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def non_max_suppression(
    detections: list[dict],
    iou_threshold: float,
    max_detections: int | None = None,
) -> list[dict]:
    if not 0 <= iou_threshold <= 1:
        raise ValueError("nms_iou debe estar entre 0 y 1.")
    if max_detections is not None and max_detections <= 0:
        raise ValueError("max_detections debe ser positivo.")

    selected: list[dict] = []
    for candidate in sorted(detections, key=lambda item: item["score"], reverse=True):
        if all(box_iou(candidate, kept) <= iou_threshold for kept in selected):
            selected.append(candidate)
            if max_detections is not None and len(selected) >= max_detections:
                break
    return selected


def detect_hog_pyramid(
    image_path: str | Path,
    model: LinearHOGModel,
    config: HOGConfig,
    scales: tuple[float, ...],
    nms_iou: float = 0.5,
    max_detections: int = 5,
    candidates_per_scale: int = 1000,
) -> list[dict]:
    if not scales:
        raise ValueError("Se requiere al menos una escala de pirámide.")
    if any(
        not np.isfinite(scale) or scale <= 0 or scale > 1 for scale in scales
    ):
        raise ValueError("Cada escala debe ser un número mayor que 0 y menor o igual a 1.")
    if max_detections <= 0 or candidates_per_scale <= 0:
        raise ValueError("Los límites de detecciones y candidatos deben ser positivos.")
    if not 0 <= nms_iou <= 1:
        raise ValueError("nms_iou debe estar entre 0 y 1.")

    detections: list[dict] = []
    with Image.open(image_path) as source:
        rgb = source.convert("RGB")
        original_width, original_height = rgb.size
        window_width, window_height = config.image_size
        cell_height, cell_width = config.pixels_per_cell

        for scale in scales:
            level_size = (
                max(1, round(original_width * scale)),
                max(1, round(original_height * scale)),
            )
            if level_size[0] < window_width or level_size[1] < window_height:
                continue

            level = rgb.resize(level_size, Image.Resampling.BILINEAR)
            feature_map = extract_hog_feature_map(level, config=config)
            score_map = score_hog_feature_map(feature_map, model, config)
            if score_map.size == 0:
                continue

            n_candidates = min(candidates_per_scale, score_map.size)
            flat_scores = score_map.ravel()
            candidate_indices = np.argpartition(flat_scores, -n_candidates)[
                -n_candidates:
            ]
            candidate_indices = candidate_indices[
                np.argsort(flat_scores[candidate_indices])[::-1]
            ]
            actual_scale_x = level_size[0] / original_width
            actual_scale_y = level_size[1] / original_height

            for flat_index in candidate_indices:
                row, column = np.unravel_index(int(flat_index), score_map.shape)
                x = round(column * cell_width / actual_scale_x)
                y = round(row * cell_height / actual_scale_y)
                x2 = min(
                    original_width,
                    round((column * cell_width + window_width) / actual_scale_x),
                )
                y2 = min(
                    original_height,
                    round((row * cell_height + window_height) / actual_scale_y),
                )
                detections.append(
                    {
                        "x": x,
                        "y": y,
                        "width": max(0, x2 - x),
                        "height": max(0, y2 - y),
                        "scale": float(scale),
                        "score": float(flat_scores[flat_index]),
                    }
                )

    return non_max_suppression(
        detections,
        nms_iou,
        max_detections=max_detections,
    )


def rank_gallery_pyramid(
    model: LinearHOGModel,
    gallery_paths: list[str],
    config: HOGConfig,
    scales: tuple[float, ...],
    nms_iou: float = 0.5,
    detections_per_image: int = 5,
) -> list[dict]:
    ranking: list[dict] = []
    for index, image_path in enumerate(gallery_paths):
        detections = detect_hog_pyramid(
            image_path,
            model,
            config,
            scales,
            nms_iou=nms_iou,
            max_detections=detections_per_image,
        )
        ranking.append(
            {
                "index": index,
                "path": image_path,
                "score": (
                    detections[0]["score"]
                    if detections
                    else float(np.finfo(np.float32).min)
                ),
                "detections": detections,
            }
        )

    ranking.sort(key=lambda item: item["score"], reverse=True)
    for rank, item in enumerate(ranking, start=1):
        item["rank"] = rank
    return ranking
