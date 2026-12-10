## Visualizar resultados de evaluación

Después de ejecutar `scripts/03_eval_queries.py`, podés abrir una ventana con una
consulta y las coincidencias mejor clasificadas que quedaron guardadas:

```powershell
python scripts\04_visualize_eval.py --out-dir outputs --query data\queries\eiffel_painting.jpeg
```

El visualizador busca `eval_results.json` dentro de `--out-dir` y carga las imágenes
de la galería desde `data\gallery\datasets\rparis6k\jpg`. Si usás otra galería,
indicá su directorio con `--gallery-dir`.

## Porcentaje de coincidencias correctas

Calculá el porcentaje de resultados correctos por consulta, comparando el prefijo
de la ubicación en cada nombre de archivo:

```powershell
python scripts\05_match_accuracy.py --out-dir outputs
```

Por defecto usa todos los resultados guardados en `top_k`. Podés limitar el cálculo
a los primeros resultados y pedir los agregados por ubicación o global:

```powershell
python scripts\05_match_accuracy.py --out-dir outputs --top-k 10 --group-by-location --global
```

Los porcentajes agrupados y globales se calculan sobre el total de coincidencias
evaluadas, no como promedio de porcentajes por consulta.

## Búsqueda con pirámide HoG

La búsqueda original compara descriptores de imágenes completas. Para activar la
búsqueda deslizante a varias escalas, pasá factores de escala de la imagen; el
clasificador sigue usando una ventana HoG fija de `--image-size` (256 px por
defecto). Los resultados por imagen se puntúan por su mejor ventana y se aplica
supresión de no-máximos (NMS):

```powershell
python scripts\02_search.py --query data\queries\eiffel_painting.jpeg --pyramid-scales 1,0.5,0.25
python scripts\03_eval_queries.py --pyramid-scales 1,0.5,0.25 --nms-iou 0.5
```

Al finalizar, `02_search.py` abre automáticamente una ventana con la consulta y
sus mejores coincidencias.

Los factores representan el tamaño de cada nivel respecto de la imagen original.
Por ejemplo, una ventana de 256 px corresponde aproximadamente a regiones de
256, 512 y 1024 px en la imagen original con esos tres factores. Se omiten los
niveles en los que la ventana no cabe. Las coordenadas de las detecciones NMS se
guardan en `top_k` dentro de `eval_results.json`; el visualizador de consultas
también las dibuja. El modo pirámide necesita `neg_hog.npy` y
`gallery_paths.json`, pero no `gallery_hog.npy`. Sin `--pyramid-scales`, se
mantiene la búsqueda existente por imagen completa. El modo pirámide procesa
cada imagen de galería en cada escala y, por tanto, puede tardar más.
