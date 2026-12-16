import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image

PALETTE = px.colors.qualitative.Plotly


def to_display(arr, size=240):
    a = np.asarray(arr)
    if a.dtype != np.uint8:
        a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(a).resize((size, size), Image.BICUBIC)


def variance_fig(evr, thresholds=(0.85, 0.95)):
    x = np.arange(1, len(evr) + 1)
    fig = go.Figure()
    fig.add_bar(x=x, y=evr, name="Individual")
    fig.add_scatter(x=x, y=np.cumsum(evr), name="Acumulada", mode="lines+markers")
    for t in thresholds:
        fig.add_hline(y=t, line_dash="dot", annotation_text=f"{t:.0%}")
    fig.update_layout(xaxis_title="Componente principal", yaxis_title="Varianza explicada",
                      yaxis_tickformat=".0%", margin=dict(t=30))
    return fig


def scatter_fig(Z, labels, names, point=None, dims=2):
    cols = [f"PC{i + 1}" for i in range(dims)]
    df = pd.DataFrame(Z[:, :dims], columns=cols)
    df["Clase"] = [names[int(l)] for l in labels]
    if dims == 3:
        fig = px.scatter_3d(df, x=cols[0], y=cols[1], z=cols[2], color="Clase", opacity=0.6)
        fig.update_traces(marker_size=3)
    else:
        fig = px.scatter(df, x=cols[0], y=cols[1], color="Clase", opacity=0.55)
    if point is not None:
        kw = dict(x=[point[0]], y=[point[1]], name="Muestra actual",
                  marker=dict(color="black", size=14, symbol="x"))
        if dims == 3:
            fig.add_trace(go.Scatter3d(z=[point[2]], mode="markers", **kw))
        else:
            fig.add_trace(go.Scatter(mode="markers", **kw))
    fig.update_layout(margin=dict(t=30))
    return fig


def confusion_fig(cm, names, normalize=True):
    cm = np.asarray(cm, dtype=float)
    shown = cm / cm.sum(axis=1, keepdims=True).clip(min=1) if normalize else cm
    fig = px.imshow(shown, x=names, y=names, text_auto=".2f" if normalize else "d",
                    color_continuous_scale="Blues", labels=dict(x="Predicha", y="Real", color=""))
    fig.update_layout(margin=dict(t=30))
    return fig


def sweep_fig(df, metric="val_f1"):
    """F1 (o accuracy) según k para cada clasificador. Si existen columnas de intervalo de
    confianza (bootstrap), se dibujan como barras de error; la línea punteada es sin PCA."""
    fig = go.Figure()
    lo, hi = f"{metric}_ic_inf", f"{metric}_ic_sup"
    for i, clf in enumerate(df["clasificador"].unique()):
        sub = df[df["clasificador"] == clf]
        pca, base = sub[sub["k"].notna()], sub[sub["k"].isna()]
        color = PALETTE[i % len(PALETTE)]
        err = None
        if lo in pca and hi in pca:
            err = dict(type="data", symmetric=False, array=pca[hi] - pca[metric],
                       arrayminus=pca[metric] - pca[lo], thickness=1, width=3)
        fig.add_scatter(x=pca["k"], y=pca[metric], name=clf, mode="lines+markers",
                        line=dict(color=color), legendgroup=clf, error_y=err)
        if len(base):
            fig.add_scatter(x=[pca["k"].min(), pca["k"].max()], y=[base[metric].iloc[0]] * 2,
                            name=f"{clf} sin PCA", mode="lines", legendgroup=clf,
                            line=dict(color=color, dash="dash"), showlegend=False)
    fig.update_layout(xaxis_title="Componentes principales (k)", yaxis_title=metric,
                      xaxis_type="log", margin=dict(t=30))
    return fig


def cv_fig(df):
    """F1 de cada partición de la validación cruzada, con y sin PCA."""
    parts = [c for c in df.columns if c.startswith("particion_")]
    long = df.melt(id_vars="configuracion", value_vars=parts, var_name="partición", value_name="F1 macro")
    fig = px.strip(long, x="configuracion", y="F1 macro", color="configuracion")
    for _, r in df.iterrows():
        fig.add_scatter(x=[r["configuracion"]], y=[r["f1_medio"]], mode="markers", showlegend=False,
                        marker=dict(symbol="line-ew-open", size=40, color="black"),
                        error_y=dict(type="data", array=[r["f1_desv"]], color="black"))
    fig.update_layout(margin=dict(t=30), showlegend=False, xaxis_title="")
    return fig


def class_stat_fig(stats, feature):
    """Media ± desviación de una característica por tipo de célula (tabla hecha con Pandas)."""
    sub = stats[stats["característica"] == feature]
    fig = px.bar(sub, x="clase", y="media", error_y="desv", text_auto=".3f")
    fig.update_layout(margin=dict(t=30), xaxis_title="", yaxis_title=feature)
    return fig


def anomaly_fig(df, false_alarm):
    fig = px.bar(df, x="alteración", y="AUC", text_auto=".2f", range_y=[0, 1.05])
    fig.add_hline(y=0.5, line_dash="dot", annotation_text="azar (0,5)")
    fig.update_layout(margin=dict(t=30), xaxis_title="",
                      title=dict(text=f"Falsas alarmas en imágenes normales: {false_alarm:.1%}", font=dict(size=13)))
    return fig


def bar_fig(df, x, y, color=None):
    fig = px.bar(df, x=x, y=y, color=color, text_auto=".3f")
    fig.update_layout(margin=dict(t=30), showlegend=False)
    return fig


def proba_fig(proba, names):
    df = pd.DataFrame({"Clase": names, "Probabilidad": proba}).sort_values("Probabilidad")
    fig = px.bar(df, x="Probabilidad", y="Clase", orientation="h", text_auto=".1%")
    fig.update_layout(xaxis_tickformat=".0%", margin=dict(t=30))
    return fig


def curve_fig(df, x, y, log_y=False):
    fig = px.line(df, x=x, y=y, markers=True, log_y=log_y)
    fig.update_layout(margin=dict(t=30))
    return fig


def eigen_fig(components, size, n=8):
    fig, axes = plt.subplots(2, n // 2, figsize=(7, 3.6))
    for ax, comp in zip(axes.ravel(), components[:n]):
        lim = np.abs(comp).max() or 1
        ax.imshow(comp.reshape(size, size), cmap="RdBu", vmin=-lim, vmax=lim)
        ax.axis("off")
    fig.tight_layout()
    return fig
