from dataclasses import dataclass
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.features import HOGConfig, extract_hog_feature_map
from src.hog_pyramid import (
    detect_hog_pyramid,
    non_max_suppression,
    parse_pyramid_scales,
    score_hog_feature_map,
)


@dataclass
class DummyModel:
    weights: np.ndarray
    bias: float


class HogPyramidTests(unittest.TestCase):
    def test_score_map_matches_feature_window_dot_product(self) -> None:
        rng = np.random.default_rng(42)
        image = Image.fromarray(rng.integers(0, 256, (320, 336, 3), dtype=np.uint8))
        config = HOGConfig(image_size=(256, 256))
        feature_map = extract_hog_feature_map(image, config)
        weights = rng.normal(size=8100).astype(np.float32)
        model = DummyModel(weights=weights, bias=0.25)

        score_map = score_hog_feature_map(feature_map, model, config)
        row, column = 2, 3
        window_blocks = 256 // 16 - 2 + 1
        feature_window = feature_map[
            row : row + window_blocks,
            column : column + window_blocks,
        ]
        expected = float(feature_window.ravel() @ weights + model.bias)
        self.assertAlmostEqual(float(score_map[row, column]), expected, places=3)

    def test_non_max_suppression_removes_overlapping_windows(self) -> None:
        detections = [
            {"x": 0, "y": 0, "width": 100, "height": 100, "score": 3.0},
            {"x": 5, "y": 5, "width": 100, "height": 100, "score": 2.0},
            {"x": 200, "y": 200, "width": 100, "height": 100, "score": 1.0},
        ]

        selected = non_max_suppression(detections, iou_threshold=0.5)

        self.assertEqual([item["score"] for item in selected], [3.0, 1.0])

    def test_pyramid_scales_are_validated_and_sorted(self) -> None:
        self.assertEqual(parse_pyramid_scales("0.25,1,0.5"), (1.0, 0.5, 0.25))
        with self.assertRaises(ValueError):
            parse_pyramid_scales("1,0,0.5")

    def test_pyramid_detection_returns_bounded_image_coordinates(self) -> None:
        config = HOGConfig(
            image_size=(64, 64),
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
        )
        weights = np.zeros(7 * 7 * 2 * 2 * config.orientations, dtype=np.float32)
        model = DummyModel(weights=weights, bias=1.0)
        image = Image.fromarray(
            np.full((96, 96, 3), 127, dtype=np.uint8)
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "gallery.jpg"
            image.save(image_path)
            detections = detect_hog_pyramid(
                image_path,
                model,
                config,
                scales=(1.0,),
                max_detections=2,
            )

        self.assertEqual(len(detections), 2)
        self.assertTrue(all(item["score"] == 1.0 for item in detections))
        self.assertTrue(
            all(
                item["x"] >= 0
                and item["y"] >= 0
                and item["x"] + item["width"] <= 96
                and item["y"] + item["height"] <= 96
                for item in detections
            )
        )


if __name__ == "__main__":
    unittest.main()
