import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
from PIL import Image

from src.visualization import display_query_results


class VisualizationTests(unittest.TestCase):
    def test_displays_search_results_with_paths_and_detection_boxes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            query_path = root / "query.png"
            match_path = root / "match.png"
            Image.new("RGB", (32, 32), "white").save(query_path)
            Image.new("RGB", (32, 32), "gray").save(match_path)
            results = [
                {
                    "rank": 1,
                    "score": 0.75,
                    "path": str(match_path),
                    "detections": [
                        {"x": 2, "y": 3, "width": 10, "height": 12}
                    ],
                }
            ]

            try:
                with patch("src.visualization.plt.show") as show:
                    display_query_results(query_path, results)
                    show.assert_called_once()
                    figure = plt.gcf()
                    self.assertEqual(len(figure.axes[1].patches), 1)
            finally:
                plt.close("all")

    def test_displays_saved_results_resolved_by_filename(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            query_path = root / "query.png"
            gallery_dir = root / "gallery"
            gallery_dir.mkdir()
            Image.new("RGB", (32, 32), "white").save(query_path)
            Image.new("RGB", (32, 32), "gray").save(gallery_dir / "match.png")

            try:
                with patch("src.visualization.plt.show") as show:
                    display_query_results(
                        query_path,
                        [{"rank": 1, "score": 0.75, "file": "match.png"}],
                        gallery_dir=gallery_dir,
                    )
                    show.assert_called_once()
            finally:
                plt.close("all")


if __name__ == "__main__":
    unittest.main()
