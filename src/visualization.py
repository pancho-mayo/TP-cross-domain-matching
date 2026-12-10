from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image


def find_gallery_images(gallery_dir: Path, filenames: set[str]) -> dict[str, Path]:
    if not gallery_dir.is_dir():
        raise NotADirectoryError(f"No existe el directorio de galería: {gallery_dir}")

    matches: dict[str, list[Path]] = {filename: [] for filename in filenames}
    for path in gallery_dir.rglob("*"):
        if path.is_file() and path.name in matches:
            matches[path.name].append(path)

    resolved: dict[str, Path] = {}
    for filename, paths in matches.items():
        if not paths:
            raise FileNotFoundError(
                f"No se encontró la imagen de galería '{filename}' en {gallery_dir}."
            )
        if len(paths) > 1:
            raise RuntimeError(
                f"Hay varias imágenes llamadas '{filename}' en {gallery_dir}; "
                "especificá un directorio de galería sin nombres duplicados."
            )
        resolved[filename] = paths[0]
    return resolved


def display_query_results(
    query_path: Path,
    results: list[dict],
    gallery_dir: Path | None = None,
) -> None:
    if not results:
        raise ValueError(f"No hay coincidencias para visualizar: {query_path.name}.")

    filenames = {
        str(result["file"])
        for result in results
        if "path" not in result and isinstance(result.get("file"), str)
    }
    if any("path" not in result and "file" not in result for result in results):
        raise ValueError("Cada coincidencia debe incluir 'path' o 'file'.")

    if filenames:
        if gallery_dir is None:
            raise ValueError("Se necesita gallery_dir para resolver nombres de archivo.")
        gallery_images = find_gallery_images(gallery_dir, filenames)
    else:
        gallery_images = {}

    ncols = 3
    nrows = (len(results) + 1 + ncols - 1) // ncols
    figure, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5 * ncols, 4 * nrows),
        squeeze=False,
    )
    flat_axes = axes.ravel()

    with Image.open(query_path) as image:
        flat_axes[0].imshow(image.convert("RGB"))
    flat_axes[0].set_title(f"Consulta\n{query_path.name}")
    flat_axes[0].axis("off")

    for index, result in enumerate(results, start=1):
        image_path = (
            Path(result["path"])
            if "path" in result
            else gallery_images[str(result["file"])]
        )
        if not image_path.is_file():
            raise FileNotFoundError(f"No se encontró la imagen de galería: {image_path}")
        filename = str(result.get("file", image_path.name))
        with Image.open(image_path) as image:
            flat_axes[index].imshow(image.convert("RGB"))
        for detection in result.get("detections", []):
            flat_axes[index].add_patch(
                Rectangle(
                    (detection["x"], detection["y"]),
                    detection["width"],
                    detection["height"],
                    fill=False,
                    edgecolor="red",
                    linewidth=2,
                )
            )
        flat_axes[index].set_title(
            f"#{result.get('rank', index)} | score={float(result['score']):+.4f}\n{filename}"
        )
        flat_axes[index].axis("off")

    for axis in flat_axes[len(results) + 1 :]:
        axis.axis("off")

    figure.suptitle(f"Mejores coincidencias para {query_path.name}")
    figure.tight_layout()
    plt.show()
