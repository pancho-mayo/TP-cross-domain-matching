from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile
from skimage.color import rgb2gray
from skimage.feature import hog

ImageFile.LOAD_TRUNCATED_IMAGES = True


"""
por ahora:
negativos: .jpg
"""
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}



"""
configuracion de HOG normal?? revisar esto con diapos de clase.
Podemos fijarnos lo de normalizacion que en diapos de clase esta bien hacerlo pero en 
repo de paper prueba sin normalizar.
Tambien pueden cambiar las dimensiones de la imagen.
"""
@dataclass(frozen=True)
class HOGConfig:
    image_size: tuple[int, int] = (256, 256)
    orientations: int = 9
    pixels_per_cell: tuple[int, int] = (16, 16)
    cells_per_block: tuple[int, int] = (2, 2)
    block_norm: str = "L2-Hys"


def list_images(directory: str | Path, recursive: bool = True) -> list[Path]:
    """Devuelve rutas ordenadas de imágenes válidas dentro de un directorio."""
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"No existe el directorio: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"La ruta no es un directorio: {root}")

    iterator = root.rglob("*") if recursive else root.iterdir()
    paths = [
        p.resolve()
        for p in iterator
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    ]
    return sorted(paths)

"""
hace el resize de una imagen rgb, esto puede ser costoso para el analisis si pensamos que
estamos pasando de una imagen 1024x768 a 256x256 
En terminos generales como Hog se concentra mas en formas y geometria no deberia afectar tanto
(igual repensarlo)
"""
def load_rgb_resized(
    image_path: str | Path,
    image_size: tuple[int, int] = (256, 256),
) -> np.ndarray:
    """Carga una imagen en RGB y la redimensiona a (width, height) = image_size."""
    with open(image_path, "rb") as f:
        with Image.open(f) as img:
            rgb = img.convert("RGB").resize(image_size, Image.Resampling.BILINEAR)
    return np.asarray(rgb, dtype=np.float64)


"""
calcula HOG de la imagen dado un path hacia ella
para esto hace:
el resize de la imagen a 256x256
pasa a escala de gris (esto tambien se puede cambiar respecto a la forma de hacer hog
y pasarle directamente la imagen a color)
hace hog con la configuracion dada
se le puede agregar visualize que devuelve una imagen con visualizacion de gradiente(puede servir para test).
"""
def extract_hog_from_path(
    image_path: str | Path,
    config: HOGConfig = HOGConfig(),
) -> np.ndarray:
    """Extrae el vector HOG 1D (float32) de tamaño fijo para una imagen."""
    rgb = load_rgb_resized(image_path, image_size=config.image_size)
    gray = rgb2gray(rgb)
    feat = hog(
        gray,
        orientations=config.orientations,
        pixels_per_cell=config.pixels_per_cell,
        cells_per_block=config.cells_per_block,
        block_norm=config.block_norm,
        feature_vector=True,
    )
    return np.asarray(feat, dtype=np.float32)


def extract_hog_feature_map(
    image: Image.Image,
    config: HOGConfig = HOGConfig(),
) -> np.ndarray:
    """Calcula HoG por bloque, conservando las dimensiones espaciales."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float64)
    gray = rgb2gray(rgb)
    return np.asarray(
        hog(
            gray,
            orientations=config.orientations,
            pixels_per_cell=config.pixels_per_cell,
            cells_per_block=config.cells_per_block,
            block_norm=config.block_norm,
            feature_vector=False,
        ),
        dtype=np.float32,
    )


def extract_hog_batch(
    image_paths: list[Path],
    config: HOGConfig = HOGConfig(),
    log_every: int = 500,
) -> tuple[np.ndarray, list[str]]:
    """
    Calcula la matriz (N, D) de descriptores HOG para una lista de rutas.
    Saltea archivos corruptos que no se puedan decodificar y devuelve también
    la lista de nombres/rutas válidas alineada fila a fila con la matriz.
    """
    if not image_paths:
        raise ValueError("La lista de rutas de imágenes está vacía.")

    features: list[np.ndarray] = []
    valid_paths: list[str] = []

    for idx, path in enumerate(image_paths, start=1):
        try:
            feat = extract_hog_from_path(path, config=config)
            features.append(feat)
            valid_paths.append(str(path))
        except Exception as exc:
            print(f"[AVISO] Se omitió '{path.name}' por error al leer: {exc}")

        if log_every > 0 and idx % log_every == 0:
            print(f"  Procesadas {idx}/{len(image_paths)} imágenes...")

    if not features:
        raise RuntimeError("No se pudo extraer HOG de ninguna imagen válida.")

    return np.vstack(features), valid_paths