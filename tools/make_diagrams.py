import ast
import inspect
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

from src.anomaly import AnomalyEvaluator
from src.artifacts import ArtifactStore
from src.data import DatasetLoader
from src.evaluator import ExperimentEvaluator
from src.features import FeatureExtractor
from src.pca_pipeline import PCAReducer
from src.preprocessing import ImagePreprocessor
from src.service import InferenceService

ASSETS = ROOT / "assets"
BLUE, GREEN, ORANGE, GRAY = "#2F5597", "#2E7D5B", "#C46A1A", "#555555"


# ---------------- pipeline ----------------
def make_pipeline(bundle):
    W, H = 200, 118
    fig = plt.figure(figsize=(20, 11.8))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    def box(x, y, w, h, title, ec=BLUE, fc="#F3F6FC"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.5", fc=fc, ec=ec, lw=1.8))
        ax.text(x + w / 2, y + h - 1.2, title, ha="center", va="top", fontsize=11.5, fontweight="bold", color=ec)

    def txt(x, y, s, size=8.5, ha="left", **kw):
        ax.text(x, y, s, fontsize=size, ha=ha, va="top", **kw)

    def arrow(x1, y1, x2, y2, color=GRAY):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=2.2, color=color))

    def pic(a, x, y, w, h, cmap=None, cap=None):
        ax.imshow(a, extent=(x, x + w, y, y + h), cmap=cmap, aspect="auto", interpolation="nearest", zorder=3)
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="#333", lw=.8, zorder=4))
        if cap:
            txt(x + w / 2, y - .3, cap, size=7, ha="center")

    def inset(x, y, w, h):
        a = fig.add_axes([x / W, y / H, w / W, h / H], zorder=5)
        a.tick_params(labelsize=6, length=2)
        return a

    imgs, labs = bundle["test_images"], bundle["test_labels"]
    svc = InferenceService(bundle)
    sample_i = [int(np.flatnonzero(labs == c)[0]) for c in (0, 2, 4, 6)]
    prep = svc.preprocessor.transform(imgs[sample_i[3]][None])
    names = bundle["label_names"]
    k = bundle["final"]["k"]

    ax.text(W / 2, H - 1, "Pipeline de procesamiento: clasificación de células sanguíneas con PCA",
            ha="center", va="top", fontsize=16, fontweight="bold")
    X0, Y0, BW, BH, GAP = 3, 58, 34, 52, 6
    xs = [X0 + i * (BW + GAP) for i in range(5)]
    titles = ["1 · Entrada", "2 · Preprocesamiento", "3 · Características", "4 · Estandarizar + PCA", "5 · Clasificación y salida"]
    for x, t in zip(xs, titles):
        box(x, Y0, BW, BH, t)
    for i in range(4):
        arrow(xs[i] + BW + .3, Y0 + BH / 2, xs[i + 1] - .3, Y0 + BH / 2)

    # 1 entrada
    for j, i in enumerate(sample_i):
        pic(imgs[i], xs[0] + 4 + (j % 2) * 15, Y0 + 31 - (j // 2) * 14.5, 12, 12, cap=names[labs[i]][:11])
    txt(xs[0] + 2, Y0 + 12.5, f"BloodMNIST {bundle['img_size']}×{bundle['img_size']}×3, uint8\n8 clases, subconjunto\nbalanceado (train/val/test)\nImagen ∈ ℝ^(H×W×3)", 8)

    # 2 preprocesamiento
    x = xs[1]
    pic(imgs[sample_i[3]], x + 2, Y0 + 30, 14, 14, cap="RGB [0,1]")
    for j, (key, cm, cap) in enumerate([("gray", "gray", "Gris"), ("green", "Greens", "Verde"), ("hsv", None, "Saturación")]):
        a = prep[key][0] if key != "hsv" else prep["hsv"][0][..., 1]
        pic(a, x + 19 + (j % 2) * 7.5 * 0 + 0, Y0 + 40 - j * 9.5, 8, 8, cmap=cm or "magma", cap=None)
        txt(x + 28, Y0 + 46 - j * 9.5, cap, 7.5)
    arrow(x + 16.5, Y0 + 37, x + 18.5, Y0 + 37)
    txt(x + 2, Y0 + 20, "• normalización a [0,1]\n• suavizado gaussiano (σ)\n• CLAHE (ecualización)\n• RGB → gris / verde / HSV\n(se comparan en Exp. 1)", 8)
    pp = bundle["prep_params"]
    chosen = " + ".join([f"suavizado σ={pp['smooth_sigma']:g}"] * (pp["smooth_sigma"] > 0) + ["CLAHE"] * bool(pp["equalize"])) or "sin filtros"
    txt(x + 2, Y0 + 6.5, f"Elegido: {chosen}", 8, fontweight="bold", color=BLUE)

    # 3 caracteristicas
    x = xs[2]
    F = bundle["test_features"].iloc[:14].to_numpy()
    F = (F - F.mean(0)) / (F.std(0) + 1e-6)
    pic(F[:, :min(60, F.shape[1])], x + 3, Y0 + 24, 28, 18, cmap="RdBu_r")
    txt(x + 17, Y0 + 22.5, f"X ∈ ℝ^(N×{len(bundle['feature_cols'])})   (DataFrame de Pandas)", 7, ha="center")
    from src.features import GROUPS
    dropped = [g for g in GROUPS if g not in bundle["groups"]]
    txt(x + 2, Y0 + 18, "Grupos usados (Exp. 2):\n" + "\n".join(f"• {g}" for g in bundle["groups"])
        + (f"\nDescartado: {', '.join(dropped)}" if dropped else ""), 7.5)
    ax.text(x + 18, Y0 + 3, "Candidatos: color/HSV · Sobel/Canny · LBP · HOG · forma (Otsu)", fontsize=6.5, ha="center", va="bottom", color=GRAY)

    # 4 PCA
    x = xs[3]
    red = svc.reducer(k)
    Z = svc.project(bundle["test_features"], k)
    a = inset(x + 5, Y0 + 23, 25, 14.5)
    a.scatter(Z[:, 0], Z[:, 1], c=labs, cmap="tab10", s=4, alpha=.7)
    a.set_title("PC1 vs PC2", fontsize=7, pad=2)
    b = inset(x + 5, Y0 + 5, 25, 12)
    cum = np.cumsum(svc.reducer(max(svc.ks)).explained_variance_ratio)
    b.plot(range(1, len(cum) + 1), cum, lw=1.5); b.set_ylim(0, 1.02)
    b.set_title("Varianza acumulada", fontsize=7, pad=2)
    txt(x + 2, Y0 + 44.5, f"Z = (X − μ)/σ · W_k    k = {k}", 8.5, fontweight="bold")
    txt(x + 2, Y0 + 42, f"{len(bundle['feature_cols'])} → {k} dimensiones · {bundle['final']['varianza_acum']:.1%} de la varianza", 7.5, color=BLUE)

    # 5 clasificacion
    x = xs[4]
    proba = svc.predict(svc.features(imgs[sample_i[3]][None])[0], k)[1]
    c = inset(x + 19, Y0 + 20, 13, 20)
    c.barh(range(len(proba)), proba, color=ORANGE); c.set_yticks(range(len(proba)))
    c.set_yticklabels([n[:8] for n in names], fontsize=5.5); c.set_xlim(0, 1)
    c.set_title("P(clase | x)", fontsize=7, pad=2)
    txt(x + 2, Y0 + 44.5, f"{bundle['final']['clf']}", 8.5, fontweight="bold")
    ic = bundle["final"].get("test_f1_ic")
    txt(x + 2, Y0 + 42, f"F1 test {bundle['final']['test_f1']:.3f}" + (f"  [{ic[0]:.2f}, {ic[1]:.2f}]" if ic else ""), 7.5, color=BLUE)
    txt(x + 2, Y0 + 16, "Salidas: clase predicha,\nprobabilidades, posición en\nel espacio PCA, vecinos\nmás parecidos", 8)
    pic(imgs[sample_i[3]], x + 2, Y0 + 26, 10, 10, cap='muestra')

    # rama B: pca sobre pixeles
    y2 = 14
    box(3, y2, 100, 36, "Rama B · PCA directo sobre píxeles (eigencélulas, reconstrucción, anomalías)", ec=GREEN, fc="#F2FAF5")
    gimg = prep["gray"][0]
    pic(gimg, 7, y2 + 14, 12, 12, cmap="gray", cap="gris")
    arrow(19.5, y2 + 20, 24, y2 + 20, GREEN)
    txt(25, y2 + 26, "vector\n4096", 8); txt(25, y2 + 19, "R^4096", 7.5)
    arrow(36, y2 + 20, 41, y2 + 20, GREEN)
    comps = bundle["img_pca"].pca_.components_
    for j in range(3):
        lim = np.abs(comps[j]).max()
        pic(comps[j].reshape(gimg.shape), 43 + j * 10, y2 + 14, 9, 9, cmap="RdBu", cap=f"PC{j+1}")
    txt(43, y2 + 27, "eigencélulas", 8)
    arrow(74, y2 + 20, 78, y2 + 20, GREEN)
    for j, kk in enumerate((5, 20)):
        rec, _ = svc.reconstruct(prep, kk)
        pic(rec, 80 + j * 11, y2 + 14, 9, 9, cmap="gray", cap=f"k={kk}")
    txt(80, y2 + 27, "reconstrucción", 8)
    txt(7, y2 + 8, "Error de reconstrucción ‖x − x̂_k‖² → percentil frente a entrenamiento → alerta de imagen atípica", 8, color=GREEN)
    fa = bundle.get("false_alarm")
    if fa is not None:
        txt(7, y2 + 4.5, f"Umbral: percentil {bundle.get('anomaly_percentile', 99)} · falsas alarmas {fa:.1%} · evaluada con 5 alteraciones (Exp. 6)", 7.5, color=GREEN)
    # la rama B parte de la imagen en gris del preprocesamiento
    arrow(xs[1] + BW / 2, Y0 - .3, xs[1] + BW / 2, y2 + 36.3, GREEN)
    ax.text(xs[1] + BW / 2 + 1, (Y0 + y2 + 36) / 2, "imagen en gris", fontsize=7.5, color=GREEN, va="center")

    # experimentacion
    box(108, y2, 89, 36, "Experimentación reproducible (run_experiments.py)", ec=ORANGE, fc="#FFF7EE")
    steps = ["Exp.1\npreproc.", "Exp.2\ngrupos de\ncaract.", "Exp.3\nclasif. × k\n(con/sin\nPCA)", "Exp.4\nPCA sobre\npíxeles\n(base)",
             "Exp.5\nvalidación\ncruzada", "Exp.6\nalerta de\natípicos"]
    bw, gap = 12.2, 2.3
    for j, st in enumerate(steps):
        bx = 110.5 + j * (bw + gap)
        ax.add_patch(FancyBboxPatch((bx, y2 + 12), bw, 15, boxstyle="round,pad=0.2,rounding_size=1", fc="white", ec=ORANGE, lw=1.4))
        ax.text(bx + bw / 2, y2 + 19.5, st, ha="center", va="center", fontsize=8.2)
        if j < len(steps) - 1:
            arrow(bx + bw + .2, y2 + 19.5, bx + bw + gap - .2, y2 + 19.5, ORANGE)
    sel = bundle.get("selection", {})
    txt(110.5, y2 + 9.5, f"Selección con validación (IC 95 % por bootstrap; empate < 0,01 → opción más simple).\n"
        f"Final: {bundle['final']['clf']} + PCA k={k}; mejor global: {sel.get('mejor_global', '—')}.", 7.4, color=ORANGE)
    txt(110.5, y2 + 3.8, "Guarda bundle_app.joblib + tablas CSV + run_log.txt", 7.4, color=ORANGE)

    # app
    ax.add_patch(FancyBboxPatch((3, 1.5), 194, 8, boxstyle="round,pad=0.2,rounding_size=1.2", fc="#EDEDED", ec="#444", lw=1.6))
    ax.text(100, 5.5, "Aplicación Streamlit: carga los artefactos guardados (sin reentrenar) · Explorador · PCA · Experimentación · Documentación",
            ha="center", va="center", fontsize=10.5, fontweight="bold")
    arrow(150, y2 - .3, 150, 9.8, "#444")
    arrow(60, y2 - .3, 60, 9.8, "#444")
    fig.savefig(ASSETS / "pipeline.png", dpi=150)
    plt.close(fig)


# ---------------- uml ----------------
def class_info(cls):
    src = inspect.getsource(cls)
    attrs = sorted(set(re.findall(r"self\.(\w+)\s*=(?!=)", src)))
    meths = []
    for n, f in vars(cls).items():
        f = f.__func__ if isinstance(f, staticmethod) else f
        if n.startswith("_") or not inspect.isfunction(f):
            continue
        params = [p for p in inspect.signature(f).parameters if p != "self"]
        meths.append(f"{n}({', '.join(params)})")
    return attrs, meths


def module_funcs(path, prefixes=("main", "render_", "show_", "load_", "projected")):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    out = []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and not n.name.startswith("_"):
            if path.name != "app.py" or n.name.startswith(prefixes):
                out.append(f"{n.name}({', '.join(a.arg for a in n.args.args)})")
    return out


def make_uml():
    items = {}
    for cls, extra in [(DatasetLoader, ""), (ImagePreprocessor, ""), (FeatureExtractor, ""),
                       (PCAReducer, "BaseEstimator, TransformerMixin"), (ExperimentEvaluator, ""),
                       (AnomalyEvaluator, ""), (InferenceService, ""), (ArtifactStore, "")]:
        a, m = class_info(cls)
        items[cls.__name__] = dict(title=cls.__name__, stereo=extra, attrs=a, meths=m, color="#E8EEF9")
    items["app.py"] = dict(title="StreamlitApp", stereo="«module» app.py", attrs=[], meths=module_funcs(ROOT / "app.py"), color="#FDEFD9")
    items["viz"] = dict(title="viz", stereo="«module» src/viz.py", attrs=[], meths=module_funcs(ROOT / "src/viz.py"), color="#FDEFD9")
    items["run"] = dict(title="run_experiments", stereo="«script» experiments/", attrs=[], meths=["main()"], color="#E3F4EA")

    fs, lh, cw = 7.5, 1.45, .66
    for it in items.values():
        lines = [it["title"]] + ([it["stereo"]] if it["stereo"] else []) + it["attrs"] + it["meths"]
        it["w"] = max(len(l) for l in lines) * cw + 3
        it["h"] = (len(it["attrs"]) + len(it["meths"]) + (2 if it["stereo"] else 1) + 2) * lh + 1.5

    cols = {  # nombre: (x, y_top)
        "app.py": (4, 96), "viz": (4, 58),
        "InferenceService": (60, 96), "ArtifactStore": (60, 56),
        "DatasetLoader": (118, 98), "ImagePreprocessor": (118, 76),
        "FeatureExtractor": (118, 60), "PCAReducer": (118, 34),
        "run": (188, 52), "ExperimentEvaluator": (208.5, 80), "AnomalyEvaluator": (208.5, 50),
    }
    W, H = 245, 116
    fig = plt.figure(figsize=(24.5, 11.6))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    for x, w, label in [(1, 52, "Presentación"), (57, 53, "Lógica de aplicación"), (114, 66, "Procesamiento (src/)"), (186, 55, "Experimentación")]:
        ax.add_patch(Rectangle((x, 3), w, H - 15, fc="#FAFAFA", ec="#CCCCCC", ls="--", lw=1))
        ax.text(x + w / 2, H - 14, label, ha="center", fontsize=13, fontweight="bold", color="#777")
    for name, (x, yt) in cols.items():
        it = items[name]; it["x"], it["y"] = x, yt - it["h"]
        ax.add_patch(Rectangle((it["x"], it["y"]), it["w"], it["h"], fc=it["color"], ec="#222", lw=1.5, zorder=2))
        cy = yt - lh - .5
        ax.text(x + it["w"] / 2, cy, it["title"], ha="center", va="center", fontsize=9.5, fontweight="bold", zorder=3)
        if it["stereo"]:
            cy -= lh
            ax.text(x + it["w"] / 2, cy, it["stereo"], ha="center", va="center", fontsize=7, style="italic", zorder=3)
        sep1 = cy - lh * .7
        ax.plot([x, x + it["w"]], [sep1, sep1], c="#222", lw=1, zorder=3)
        yy = sep1 - lh * .8
        for a in it["attrs"]:
            ax.text(x + 1, yy, "- " + a, fontsize=fs, family="monospace", va="center", zorder=3); yy -= lh
        sep2 = yy + lh * .3
        ax.plot([x, x + it["w"]], [sep2, sep2], c="#222", lw=1, zorder=3)
        yy = sep2 - lh * .8
        for m in it["meths"]:
            ax.text(x + 1, yy, "+ " + m, fontsize=fs, family="monospace", va="center", zorder=3); yy -= lh

    def edge(a, b):  # puntos de anclaje en los bordes mas cercanos
        A, B = items[a], items[b]
        ac, bc = (A["x"] + A["w"] / 2, A["y"] + A["h"] / 2), (B["x"] + B["w"] / 2, B["y"] + B["h"] / 2)
        if bc[0] > A["x"] + A["w"]:
            return (A["x"] + A["w"], ac[1]), (B["x"], bc[1])
        if bc[0] < A["x"]:
            return (A["x"], ac[1]), (B["x"] + B["w"], bc[1])
        return ((ac[0], A["y"]) if bc[1] < ac[1] else (ac[0], A["y"] + A["h"])), ((bc[0], B["y"] + B["h"]) if bc[1] < ac[1] else (bc[0], B["y"]))

    def rel(a, b, label="usa", style="--", rad=0.0, diamond=False):
        p, q = edge(a, b)
        ax.annotate("", xy=q, xytext=p, zorder=6, arrowprops=dict(
            arrowstyle="-|>" if not diamond else "-|>", lw=1.5, ls=style, color="#333",
            connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))
        mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        ax.text(mx, my + 1, label, fontsize=7.5, ha="center", color="#333", zorder=7,
                bbox=dict(fc="white", ec="none", pad=.5, alpha=.85))
        if diamond:
            ax.plot(*p, marker="D", ms=8, mfc="#222", mec="#222", zorder=8)  # rombo relleno = composición

    rel("app.py", "InferenceService"); rel("app.py", "ArtifactStore", rad=.1); rel("app.py", "viz")
    rel("InferenceService", "ImagePreprocessor", "tiene", "-", diamond=True)
    rel("InferenceService", "FeatureExtractor", "tiene", "-", diamond=True)
    rel("InferenceService", "PCAReducer", "usa", rad=.1)
    rel("ExperimentEvaluator", "PCAReducer", rad=-.08)
    rel("run", "ExperimentEvaluator"); rel("run", "AnomalyEvaluator")
    rel("run", "DatasetLoader", rad=-.05); rel("run", "ImagePreprocessor", rad=-.03)
    rel("run", "FeatureExtractor", rad=.03)
    # run_experiments guarda los artefactos: ruta por debajo de todo para no cruzar otras clases
    R_, A_ = items["run"], items["ArtifactStore"]
    xr, xa, yb = R_["x"] + R_["w"] / 2, A_["x"] + A_["w"] / 2, 6.0
    ax.plot([xr, xr, xa], [R_["y"], yb, yb], ls="--", lw=1.4, color="#666", zorder=1)
    ax.annotate("", xy=(xa, A_["y"]), xytext=(xa, yb), zorder=1,
                arrowprops=dict(arrowstyle="-|>", lw=1.4, ls="--", color="#666", shrinkA=0, shrinkB=0))
    ax.text((xr + xa) / 2, yb + .6, "guarda (bundle_app.joblib + CSV)", fontsize=7.5, color="#555", ha="center", va="bottom",
            bbox=dict(fc="#FAFAFA", ec="none", pad=.3))
    ax.text(W / 2, 1.0, "Flechas punteadas: dependencia (usa) · Línea con rombo negro: composición · PCAReducer extiende BaseEstimator/TransformerMixin "
            "(compatible con Pipeline de scikit-learn) · Generado automáticamente desde el código fuente",
            ha="center", fontsize=9, color="#555")
    ax.text(W / 2, H - 1.5, "Diagrama UML de la solución", ha="center", va="top", fontsize=17, fontweight="bold")
    fig.savefig(ASSETS / "uml.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    store = ArtifactStore()
    if not store.exists():
        sys.exit("Primero corre experiments/run_experiments.py (el pipeline usa imagenes reales del bundle)")
    make_pipeline(store.load_bundle())
    make_uml()
    print("Listo: assets/pipeline.png y assets/uml.png")
