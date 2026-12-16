# Laboratorio 3 · Células sanguíneas con visión por computador, PCA y Streamlit

Clasificación y análisis de imágenes de **BloodMNIST** (8 tipos de células sanguíneas) mediante
características clásicas de visión por computador, **PCA** y una aplicación interactiva en Streamlit.
La aplicación es la documentación del proyecto: contiene introducción, metodología, diseño de software,
resultados, discusión, conclusiones y referencias.

> **Nota sobre el entorno de ejecución.** La experimentación no se ejecutó en el servidor UCN: el grupo
> no logró conectarse a él a tiempo. Se ejecutó en un equipo local del grupo; `run_log.txt` y la aplicación registran
> el nombre real del equipo, el sistema operativo, la versión de Python, la fecha y el tiempo total.
> El flujo no depende del equipo: los mismos comandos funcionan en el servidor (ver más abajo).

## Estructura

```
src/                         lógica reutilizable (no importa Streamlit)
  config.py                  parámetros: semilla, tamaños, k, tolerancias, umbrales
  data.py                    descarga y muestreo balanceado de BloodMNIST
  preprocessing.py           normalización, suavizado, CLAHE, gris/verde/HSV
  features.py                color, HSV circular, Sobel/Canny, LBP, HOG, forma; análisis por clase con Pandas
  pca_pipeline.py            PCAReducer (compatible con Pipeline de scikit-learn)
  evaluator.py               evaluación, IC por bootstrap, selección con desempate, validación cruzada
  anomaly.py                 evaluación de la alerta de imagen atípica con alteraciones controladas
  artifacts.py               guarda y carga bundle + tablas CSV
  service.py                 InferenceService: todo lo que la app necesita, sin reentrenar
  viz.py                     figuras Plotly
experiments/run_experiments.py   experimentación completa (un solo comando)
tools/make_diagrams.py           genera assets/pipeline.png y assets/uml.png desde el código y los resultados
tests/test_pipeline.py           pruebas con datos sintéticos (no descargan nada)
app.py                           aplicación Streamlit
models_outputs/                  bundle, CSV y run_log.txt (los crea la experimentación)
```

## Ejecución en Windows (equipo local)

Desde `cmd`, en la carpeta del proyecto:

```bat
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q
.venv\Scripts\python experiments\run_experiments.py
.venv\Scripts\python tools\make_diagrams.py
.venv\Scripts\python -m streamlit run app.py
```

La primera corrida descarga `bloodmnist_64.npz` (Zenodo, record 10519652) a `data/`, por lo que necesita internet.

## Ejecución en Linux o en el servidor UCN

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
python3 experiments/run_experiments.py
python3 tools/make_diagrams.py
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

Si el servidor no tiene acceso a internet, se descarga el archivo desde https://medmnist.com/ en otro equipo
y se copia a `data/` con `scp`.

### Opciones de `run_experiments.py`

| Opción | Efecto |
|--------|--------|
| (ninguna) | subconjunto balanceado de 2 400 / 800 / 800 imágenes (train / val / test) |
| `--full` | todas las imágenes de BloodMNIST en la partición oficial (más lento) |
| `--quick` | corrida reducida para depurar |
| `--synthetic` | datos sintéticos, sin descarga (solo para probar el código) |
| `--size 28\|64\|128\|224` | resolución de las imágenes |

## Experimentos

| Exp. | Pregunta | Salida |
|------|----------|--------|
| 1 | ¿Qué preprocesamiento rinde más? (base, suavizado, CLAHE, ambos) | `prep_comparison.csv` |
| 2 | ¿Qué grupos de características aportan? (solo uno / todos menos uno) | `feature_ablation.csv` |
| 3 | Clasificador × número de componentes, con y sin PCA | `classifier_pca_sweep.csv` |
| 4 | Línea base: PCA directo sobre píxeles | `pixel_baseline.csv`, `reconstruction_curve.csv` |
| 5 | Validación cruzada (5 particiones) del modelo final, con y sin PCA | `cv_final.csv` |
| 6 | ¿La alerta de imagen atípica detecta imágenes alteradas? | `anomaly_eval.csv` |
| — | Análisis por clase (Pandas) y confusiones más frecuentes | `class_feature_stats.csv`, `feature_separability.csv`, `top_confusions.csv`, `class_report.csv` |

**Criterios.** Todas las decisiones se toman con el conjunto de validación; el de prueba solo se reporta al final.
Cada F1 macro va con un intervalo de confianza del 95 % por *bootstrap* (1 000 remuestreos). Si dos opciones
difieren en menos de 0,01 de F1, se elige la más simple (menos operaciones, menos variables o menos componentes).
La configuración final con PCA se compara contra el mejor resultado global, incluidas las opciones sin PCA.

## Reproducibilidad

- Semilla fija en `src/config.py`; mismos datos y mismos comandos producen los mismos resultados.
- `run_log.txt` registra equipo, sistema, versiones, parámetros, resultados y tiempos de cada etapa.
- Para congelar las versiones exactas: `pip freeze > requirements.lock.txt`.

Prototipo académico; no es una herramienta de diagnóstico clínico.
