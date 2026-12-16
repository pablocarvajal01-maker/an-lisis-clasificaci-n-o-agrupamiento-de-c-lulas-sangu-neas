from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "models_outputs"
ASSETS_DIR = ROOT / "assets"

SEED = 42
IMG_SIZE = 64
SAMPLES = {"train": 2400, "val": 800, "test": 800}
K_LIST = [2, 3, 5, 8, 10, 15, 20, 30, 50]
N_IMG_COMPONENTS = 64
ANOMALY_K = 20
POOL_SIZE = 800
N_BOOTSTRAP = 1000      # remuestreos para los intervalos de confianza del F1
CV_FOLDS = 5            # validación cruzada del modelo final (con y sin PCA)
TOLERANCE = 0.01        # diferencia de F1 que se considera empate al seleccionar
ANOMALY_PERCENTILE = 99 # umbral de alerta: percentil del error de reconstrucción en entrenamiento

CLASS_NAMES = [
    "Basófilo",
    "Eosinófilo",
    "Eritroblasto",
    "Granulocito inmaduro",
    "Linfocito",
    "Monocito",
    "Neutrófilo",
    "Plaquetas",
]

# Dónde se ejecutó la experimentación (se muestra en la app y en run_log.txt).
# La experimentación no se ejecutó en el servidor UCN: el grupo no logró conectarse a él a tiempo.
# Se declara con transparencia en run_log.txt y en la aplicación.
ENTORNO_EXPERIMENTOS = ("Equipo local del grupo; no se usó el servidor UCN porque el grupo "
                        "no logró conectarse a él a tiempo")
