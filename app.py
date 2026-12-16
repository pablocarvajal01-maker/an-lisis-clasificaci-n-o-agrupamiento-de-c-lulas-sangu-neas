import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src import viz
from src.artifacts import ArtifactStore
from src.config import ASSETS_DIR, N_IMG_COMPONENTS
from src.service import InferenceService

st.set_page_config(page_title="Células sanguíneas · PCA", page_icon="🩸", layout="wide")

TABLES = ["prep_comparison", "feature_ablation", "classifier_pca_sweep", "pixel_baseline",
          "reconstruction_curve", "data_summary", "class_report", "cv_final", "top_confusions",
          "class_feature_stats", "feature_separability", "anomaly_eval"]


@st.cache_resource
def load_all():
    store = ArtifactStore()
    bundle = store.load_bundle()
    tables = {}
    for n in TABLES:
        try:
            tables[n] = store.load_table(n)
        except (FileNotFoundError, pd.errors.EmptyDataError):
            tables[n] = pd.DataFrame()
    return InferenceService(bundle), bundle, tables


@st.cache_data
def projected_test(_svc, k):
    return _svc.project(_svc.bundle["test_features"], k)


_PLOT_N = [0]


def show_plot(fig):
    # key unico por grafico, streamlit se queja si dos figuras son iguales
    _PLOT_N[0] += 1
    key = f"plot_{_PLOT_N[0]}"
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def show_image(path, caption):
    if path.exists():
        st.image(str(path), caption=caption)
    else:
        st.warning(f"Falta {path.name}; genéralo con `python tools/make_diagrams.py`")


def render_explorer(svc, bundle, k):
    names = svc.class_names
    labels = bundle["test_labels"]
    mode = st.radio("Origen de la imagen", ["Muestra del conjunto de prueba", "Subir imagen"], horizontal=True)
    true_label = None
    if mode == "Subir imagen":
        up = st.file_uploader("PNG o JPG con una célula", type=["png", "jpg", "jpeg"])
        if up is None:
            st.info("Sube una imagen; se redimensiona y se procesa igual que el conjunto de entrenamiento.")
            return
        img = svc.prepare_upload(Image.open(up))
    else:
        cls = st.selectbox("Filtrar por clase real", ["Todas"] + names)
        idxs = np.arange(len(labels)) if cls == "Todas" else np.flatnonzero(labels == names.index(cls))
        pos = st.slider("Muestra", 0, len(idxs) - 1, 0)
        i = idxs[pos]
        img, true_label = bundle["test_images"][i], int(labels[i])

    feats, prep = svc.features(img[None])
    pred, proba = svc.predict(feats, k)

    cols = st.columns(4)
    shots = [("Original", img), ("Gris (preprocesada)", prep["gray"][0]),
             ("Canal verde", prep["green"][0]), ("Saturación (HSV)", prep["hsv"][0][..., 1])]
    for col, (cap, arr) in zip(cols, shots):
        col.image(viz.to_display(arr, 200), caption=cap)

    m1, m2, m3 = st.columns(3)
    m1.metric("Clase predicha", names[pred])
    m2.metric("Confianza", f"{proba[pred]:.1%}")
    if true_label is not None:
        m3.metric("Clase real", names[true_label], "✅ acierto" if pred == true_label else "❌ error")

    left, right = st.columns(2)
    with left:
        st.markdown("**Probabilidades por clase**")
        show_plot(viz.proba_fig(proba, names))
    with right:
        st.markdown(f"**Posición en el espacio PCA (k={k})**")
        dims = 3 if k >= 3 and st.toggle("Vista 3D", value=False) else 2
        z = svc.project(feats, k)[0]
        show_plot(viz.scatter_fig(projected_test(svc, k), labels, names, point=z, dims=dims))

    st.markdown("**Células más parecidas en el espacio PCA** (conjunto de entrenamiento)")
    idx, dist = svc.neighbors(feats, k, 5)
    for col, j, d in zip(st.columns(5), idx, dist):
        col.image(viz.to_display(bundle["pool_images"][j], 140),
                  caption=f"{names[int(bundle['pool_labels'][j])]} · d={d:.1f}")

    st.markdown("**Reconstrucción con PCA sobre píxeles y detección de rareza**")
    kk = st.slider("Componentes usadas en la reconstrucción", 1, N_IMG_COMPONENTS, 20)
    rec, err = svc.reconstruct(prep, kk)
    err_a, pct, alert = svc.anomaly(prep)
    c1, c2, c3 = st.columns(3)
    c1.image(viz.to_display(prep["gray"][0], 200), caption="Gris")
    c2.image(viz.to_display(rec, 200), caption=f"Reconstruida (k={kk}, MSE={err:.5f})")
    c3.metric("Error vs. entrenamiento", f"percentil {pct:.0%}")
    if alert:
        c3.warning(f"Supera el umbral de alerta (percentil {bundle.get('anomaly_percentile', 99)} del entrenamiento): "
                   "la imagen se aleja de lo visto y la predicción puede no ser confiable.")
    else:
        c3.success("Dentro de lo esperado para imágenes de entrenamiento.")
    with st.expander("Vector de características de esta imagen"):
        st.dataframe(feats.T.rename(columns={0: "valor"}))


def render_pca(svc, bundle, k):
    names = svc.class_names
    big = svc.reducer(max(svc.ks))
    st.subheader("Varianza explicada del vector de características")
    thr = st.select_slider("Umbral de varianza", options=[0.80, 0.85, 0.90, 0.95, 0.99], value=0.90)
    st.caption(f"Para explicar {thr:.0%} de la varianza se necesitan "
               f"**{big.components_for_variance(thr)}** componentes de {len(bundle['feature_cols'])} características "
               f"(calculado con las {max(svc.ks)} primeras).")
    show_plot(viz.variance_fig(big.explained_variance_ratio, (thr,)))

    st.subheader(f"Qué significa cada componente (k={k})")
    pc = st.selectbox("Componente", list(range(1, k + 1)), format_func=lambda i: f"PC{i}") - 1
    st.dataframe(svc.reducer(k).top_loadings(bundle["feature_cols"], pc, 12), hide_index=True)

    st.subheader("Proyección del conjunto de prueba")
    dims = 3 if k >= 3 and st.toggle("Ver en 3D", key="pca3d") else 2
    show_plot(viz.scatter_fig(projected_test(svc, k), bundle["test_labels"], names, dims=dims))

    st.subheader("PCA directo sobre píxeles: eigencélulas y reconstrucción")
    img_pca = bundle["img_pca"]
    st.pyplot(viz.eigen_fig(img_pca.pca_.components_, bundle["img_size"]))


def render_experiments(svc, bundle, tables, k):
    names = svc.class_names
    st.subheader("1 · Comparación de preprocesamiento")
    show_plot(viz.bar_fig(tables["prep_comparison"], "preprocesamiento", "val_f1"))
    st.dataframe(tables["prep_comparison"], hide_index=True)

    st.subheader("2 · Grupos de características")
    show_plot(viz.bar_fig(tables["feature_ablation"], "conjunto", "val_f1"))
    st.dataframe(tables["feature_ablation"], hide_index=True)

    st.subheader("3 · Clasificador × número de componentes")
    sweep = tables["classifier_pca_sweep"]
    metric = st.selectbox("Métrica", ["val_f1", "test_f1", "val_acc", "test_acc"])
    chosen = st.multiselect("Clasificadores", list(sweep["clasificador"].unique()),
                            default=list(sweep["clasificador"].unique()))
    show_plot(viz.sweep_fig(sweep[sweep["clasificador"].isin(chosen)], metric))
    st.caption("Línea punteada: mismo clasificador sin PCA. La selección usa validación; test solo se reporta.")
    st.dataframe(sweep, hide_index=True)

    cv = tables["cv_final"]
    if len(cv):
        st.subheader("Validación cruzada del modelo final (con y sin PCA)")
        st.caption("Cinco particiones estratificadas de entrenamiento + validación. Comprueba que la diferencia "
                   "entre usar o no PCA no depende de una sola partición.")
        left, right = st.columns([3, 2])
        with left:
            show_plot(viz.cv_fig(cv))
        with right:
            st.dataframe(cv[["configuracion", "f1_medio", "f1_desv"]], hide_index=True)

    st.subheader("4 · Baseline: PCA directo sobre píxeles")
    st.dataframe(tables["pixel_baseline"], hide_index=True)
    show_plot(viz.curve_fig(tables["reconstruction_curve"], "k", "mse_test", log_y=True))

    st.subheader(f"Modelo final · {bundle['final']['clf']} (k={k})")
    norm = st.checkbox("Normalizar por fila", value=True)
    show_plot(viz.confusion_fig(bundle["by_k"][k]["cm"], names, norm))
    st.dataframe(tables["class_report"], hide_index=True)

    conf = tables["top_confusions"]
    if len(conf):
        st.markdown("**Confusiones más frecuentes** (porcentaje de la clase real)")
        st.dataframe(conf.style.format({"porcentaje": "{:.1%}"}), hide_index=True)

    stats, sep = tables["class_feature_stats"], tables["feature_separability"]
    if len(stats):
        st.subheader("5 · ¿Qué distingue a cada tipo de célula? (análisis con Pandas)")
        st.caption("Media ± desviación por clase, calculadas con groupby sobre el conjunto de entrenamiento. "
                   "La separabilidad compara la variación entre clases con la variación dentro de cada clase.")
        left, right = st.columns([2, 3])
        with left:
            st.dataframe(sep.head(12).style.format({"separabilidad": "{:.2f}"}), hide_index=True)
        with right:
            opts = list(sep["característica"])
            feat = st.selectbox("Característica", opts, index=0)
            show_plot(viz.class_stat_fig(stats, feat))

    anom = tables["anomaly_eval"]
    if len(anom):
        st.subheader("6 · Evaluación de la alerta de imagen atípica")
        st.caption("Se alteraron las imágenes de prueba (ruido, desenfoque, inversión de color, sobreexposición y "
                   "oclusión) y se midió si el error de reconstrucción del PCA las separa de las normales (AUC) y qué "
                   f"fracción supera el umbral (percentil {bundle.get('anomaly_percentile', 99)} del entrenamiento).")
        left, right = st.columns([3, 2])
        with left:
            show_plot(viz.anomaly_fig(anom, bundle.get("false_alarm", float("nan"))))
        with right:
            st.dataframe(anom.style.format({"AUC": "{:.3f}", "detección": "{:.1%}", "error_medio": "{:.5f}"}),
                         hide_index=True)

    st.markdown("**Casos en que el modelo se equivoca**")
    pred, true = bundle["by_k"][k]["test_pred"], bundle["test_labels"]
    wrong = np.flatnonzero(pred != true)
    if len(wrong) == 0:
        st.success("Sin errores en el conjunto de prueba con este k.")
        return
    start = st.slider("Desde el error n°", 0, max(len(wrong) - 6, 0), 0)
    for col, j in zip(st.columns(6), wrong[start:start + 6]):
        col.image(viz.to_display(bundle["test_images"][j], 140),
                  caption=f"Real: {names[true[j]]} | Pred: {names[pred[j]]}")


def _fmt_ic(ic):
    return f"IC 95 % [{ic[0]:.3f}, {ic[1]:.3f}]" if ic is not None else ""


def render_docs(svc, bundle, tables, k):
    fin, names = bundle["final"], svc.class_names
    sweep = tables["classifier_pca_sweep"]
    base = sweep[(sweep["clasificador"] == fin["clf"]) & sweep["k"].isna()].iloc[0]
    d = len(bundle["feature_cols"])
    rep = tables["class_report"].sort_values("f1")
    gain = fin["val_f1"] - base["val_f1"]
    sel = bundle.get("selection", {})
    info = bundle["run_info"]
    cv, conf, sep, anom = (tables[n] for n in ("cv_final", "top_confusions", "feature_separability", "anomaly_eval"))
    tabs = st.tabs(["Introducción", "Metodología", "Diseño de software",
                    "Resultados y discusión", "Conclusiones", "Referencias"])

    with tabs[0]:
        st.markdown(
            "### Problema\n"
            "Los glóbulos blancos y las plaquetas tienen formas, tamaños y tinciones distintas. Distinguirlos "
            "en imágenes de microscopio es una tarea repetitiva que se puede apoyar con técnicas computacionales.\n\n"
            "### Motivación y objetivos\n"
            "Construir un flujo reproducible que (1) preprocese imágenes, (2) extraiga características visuales, "
            "(3) use PCA para reducir dimensionalidad y entender la estructura de los datos y "
            "(4) clasifique el tipo celular, todo explorable en esta aplicación. Como objetivo secundario, "
            "(5) usar la reconstrucción PCA para avisar cuando una imagen no se parece a las de entrenamiento.\n\n"
            "### Datos\n"
            "**BloodMNIST** (MedMNIST v2/v3): imágenes de células sanguíneas normales de individuos sanos, "
            "8 clases, partición oficial 7:1:2 y versiones reescaladas. Proviene del conjunto de Acevedo et al. (2020). "
            f"Aquí se usa la versión de {bundle['img_size']}×{bundle['img_size']} px con estas cantidades por partición:")
        st.dataframe(tables["data_summary"], hide_index=True)
        if bundle["synthetic"]:
            st.warning("Estos resultados provienen de datos sintéticos de prueba, no de BloodMNIST.")
        st.info(f"**Entorno de ejecución.** {info.get('entorno', '')}. Los experimentos se corrieron en "
                f"**{info['host']}** ({info.get('sistema', '')}, {info['cpus']} CPUs, Python {info.get('python', '')}) "
                f"el {info['fecha']}. Todo el flujo es reproducible con un solo comando (ver README).")
        st.caption("Prototipo académico; no es una herramienta de diagnóstico clínico.")

    with tabs[1]:
        pp = bundle["prep_params"]
        prep_txt = " + ".join([f"suavizado gaussiano σ={pp['smooth_sigma']:g}"] * (pp["smooth_sigma"] > 0)
                              + ["CLAHE"] * bool(pp["equalize"])) or "sin filtros (solo normalización)"
        if sel.get("dentro_tolerancia", True):
            pca_just = (f"es la de **menor k** cuyo F1 de validación queda a menos de {sel.get('tolerancia', 0.01):.2f} "
                        f"del mejor resultado de todo el barrido (**{sel.get('mejor_global', '—')}**, "
                        f"F1 {sel.get('mejor_global_val_f1', float('nan')):.3f}), incluidas las opciones sin PCA. "
                        "Así PCA se usa porque rinde igual con muchas menos dimensiones, no por obligación.")
        else:
            fin_row = sweep[(sweep["clasificador"] == fin["clf"]) & (sweep["k"] == fin["k"])]
            in_ci = (len(fin_row) and "val_f1_ic_sup" in fin_row
                     and fin_row["val_f1_ic_inf"].iloc[0] <= sel.get("mejor_global_val_f1", 9) <= fin_row["val_f1_ic_sup"].iloc[0])
            pca_just = (f"es la mejor opción con PCA, pero queda a más de {sel.get('tolerancia', 0.01):.2f} del mejor "
                        f"resultado global (**{sel.get('mejor_global', '—')}**, F1 {sel.get('mejor_global_val_f1', float('nan')):.3f})"
                        + (", aunque ese valor cae dentro de su intervalo de confianza del 95 % en validación; la validación "
                           "cruzada de Resultados precisa esta comparación" if in_ci else "")
                        + ". Se mantiene PCA porque reduce las dimensiones, permite visualizar e interpretar el espacio "
                        "de características y es parte del objetivo del laboratorio; la diferencia se discute en Resultados.")
        st.markdown(
            "### Técnicas\n"
            "- **Preprocesamiento:** normalización a [0,1], conversión RGB→gris/HSV, suavizado gaussiano y "
            "ecualización adaptativa (CLAHE), comparados experimentalmente.\n"
            "- **Características** (NumPy + Pandas): estadísticos de color, HSV (el tono se resume con estadística "
            "circular, porque es un ángulo), bordes (Sobel, Canny), textura (LBP), gradientes (HOG) y forma por "
            "segmentación con Otsu + morfología (área, excentricidad, solidez, circularidad, razón núcleo/célula).\n"
            "- **PCA, dos usos:** (a) sobre el vector de características estandarizado, para clasificar en un espacio "
            "de k dimensiones; (b) directo sobre píxeles, para eigencélulas, reconstrucción y detección de imágenes "
            "atípicas por error de reconstrucción.\n"
            "- **Clasificadores:** regresión logística, KNN, SVM-RBF y Random Forest.\n\n"
            "### Diseño experimental\n"
            "1. Comparación de preprocesamientos (regresión logística sin PCA).\n"
            "2. Ablación de grupos de características (todas, solo un grupo, todas menos uno).\n"
            "3. Barrido clasificador × número de componentes, con y sin PCA.\n"
            "4. Línea base: PCA directo sobre píxeles.\n"
            "5. Validación cruzada de 5 particiones del modelo final, con y sin PCA.\n"
            "6. Evaluación de la alerta de imagen atípica con cinco alteraciones controladas.\n\n"
            "**Incertidumbre:** cada F1 macro va con un intervalo de confianza del 95 % por *bootstrap* "
            "(1 000 remuestreos del conjunto evaluado). **Empates:** si dos opciones difieren en menos de 0,01 de F1 "
            "se elige la más simple (menos operaciones de preprocesamiento, menos variables o menos componentes).\n\n"
            "### Decisiones y justificación\n"
            f"- Preprocesamiento elegido: **{prep_txt}**.\n"
            f"- Grupos de características: **{', '.join(bundle['groups'])}** ({d} variables).\n"
            f"- Configuración final: **{fin['clf']} + PCA k={fin['k']}**; {pca_just}\n"
            "- Todas las decisiones se toman con validación; el conjunto de prueba solo se usa al final.\n\n"
            "### Pipeline")
        show_image(ASSETS_DIR / "pipeline.png", "Pipeline de procesamiento")

    with tabs[2]:
        st.markdown(
            "La lógica está separada de la interfaz: `src/` no importa Streamlit. `InferenceService` concentra "
            "lo que la app necesita; `ArtifactStore` guarda los resultados de la experimentación para que la app "
            "no tenga que reentrenar; `ExperimentEvaluator` y `AnomalyEvaluator` encapsulan la evaluación; "
            "`viz.py` solo construye figuras. Las pruebas de `tests/` verifican cada módulo por separado.")
        show_image(ASSETS_DIR / "uml.png", "Diagrama UML (generado desde el código)")

    with tabs[3]:
        trend = ("mejora" if gain > 0.005 else "no cambia sustancialmente" if gain > -0.005 else "reduce levemente")
        md = ("### Aporte de PCA\n"
              f"Con **{fin['clf']}** sin PCA ({d} variables) el F1 macro de validación fue **{base['val_f1']:.3f}**; "
              f"con PCA k={fin['k']} ({fin['varianza_acum']:.1%} de la varianza) fue **{fin['val_f1']:.3f}**. "
              f"Es decir, PCA {trend} la métrica ({gain:+.3f}) usando {fin['k']} dimensiones en lugar de {d} "
              f"({1 - fin['k'] / d:.0%} menos). "
              f"En test, el modelo final obtiene accuracy **{fin['test_acc']:.3f}** y F1 macro **{fin['test_f1']:.3f}** "
              f"({_fmt_ic(fin.get('test_f1_ic'))}).")
        if len(cv) == 2:
            a, b = cv.iloc[0], cv.iloc[1]
            parts = [c for c in cv.columns if c.startswith("particion_")]
            wins = int((b[parts].astype(float).values > a[parts].astype(float).values).sum())
            n = len(parts)
            if wins in (0, n):
                better = b["configuracion"] if wins == n else a["configuracion"]
                verdict = (f"{better} es mejor en las {n} particiones (mismas particiones para ambas), así que la "
                           "diferencia es pequeña pero consistente")
            else:
                verdict = f"{b['configuracion']} gana en {wins} de {n} particiones, así que la diferencia no es concluyente"
            md += (f" En validación cruzada: {a['configuracion']} {a['f1_medio']:.3f} ± {a['f1_desv']:.3f} frente a "
                   f"{b['configuracion']} {b['f1_medio']:.3f} ± {b['f1_desv']:.3f}; {verdict}.")
        abl = tables["feature_ablation"]
        if len(abl) and "Todas" in set(abl["conjunto"]):
            allf = abl[abl["conjunto"] == "Todas"].iloc[0]
            chosen = abl[abl["n_características"] == d]
            if len(chosen) and chosen.iloc[0]["conjunto"] != "Todas":
                ch = chosen.iloc[0]
                md += (f"\n\n### Hallazgo de la ablación\nUsar todas las características ({int(allf['n_características'])}) "
                       f"da F1 {allf['val_f1']:.3f}, pero **{ch['conjunto'].lower()}** ({d}) sube a **{ch['val_f1']:.3f}**. "
                       "Más variables no siempre ayudan: un grupo muy grande y poco informativo domina el vector, "
                       "agrega ruido y favorece el sobreajuste con pocas imágenes de entrenamiento.")
        md += ("\n\n### Dónde falla\n"
               f"La clase más difícil es **{rep.iloc[0]['clase']}** (F1={rep.iloc[0]['f1']:.2f}) y la más fácil "
               f"**{rep.iloc[-1]['clase']}** (F1={rep.iloc[-1]['f1']:.2f}).")
        if len(conf):
            c0 = conf.iloc[0]
            md += (f" La confusión más frecuente es **{c0['real']} → {c0['predicha']}** "
                   f"({c0['porcentaje']:.0%} de las imágenes de prueba de esa clase)")
            if len(conf) > 1:
                c1 = conf.iloc[1]
                md += f", seguida de {c1['real']} → {c1['predicha']} ({c1['porcentaje']:.0%})"
            md += ". Son tipos con morfología parecida: el modelo se equivoca entre vecinos plausibles, no al azar."
        if len(sep):
            top = ", ".join(f"`{f}`" for f in sep["característica"].head(3))
            meaning = {"color": "la intensidad y variación de la tinción (canales RGB)",
                       "hsv": "la saturación y el tono de la tinción",
                       "shape": "el tamaño y la forma de la célula y del núcleo"}
            groups = list(dict.fromkeys(f.split("__")[0] for f in sep["característica"].head(6)))
            desc = "; ".join(meaning[g] for g in groups if g in meaning)
            md += (f"\n\n### Qué separa a las clases\nSegún el análisis por clase hecho con Pandas, las "
                   f"variables más discriminativas son {top}. Entre las seis primeras aparecen: {desc}. "
                   "Es coherente con cómo se distinguen estas células al microscopio: por cuánto y cómo se tiñen "
                   "el núcleo y el citoplasma, y por su tamaño.")
        if len(anom):
            good = anom[anom["AUC"] >= 0.9]["alteración"].tolist()
            bad = anom[anom["AUC"] < 0.7]["alteración"].tolist()
            md += ("\n\n### Alerta de imagen atípica\n"
                   f"Con el umbral en el percentil {bundle.get('anomaly_percentile', 99)} del error de entrenamiento, "
                   f"las falsas alarmas en imágenes normales son **{bundle.get('false_alarm', float('nan')):.1%}**. ")
            if good:
                md += f"La alerta detecta bien: {', '.join(good).lower()}. "
            if good:
                det = anom[anom["AUC"] >= 0.9]["detección"]
                md += (f"Aun así, con este umbral conservador solo se marca entre {det.min():.0%} y {det.max():.0%} "
                       "de esas imágenes: el AUC indica que el error las separa bien, pero el umbral prioriza "
                       "pocas falsas alarmas. ")
            if bad:
                md += (f"No detecta: {', '.join(bad).lower()}. Estas alteraciones quitan detalle fino o contraste, "
                       "y una imagen más suave se reconstruye *mejor* con pocas componentes, así que el error baja "
                       "en vez de subir. Es una limitación conocida de detectar anomalías solo con el error de reconstrucción.")
        md += ("\n\n### Limitaciones\n"
               "- Resolución baja y un solo conjunto de datos.\n"
               "- Características diseñadas a mano: los modelos profundos suelen rendir más.\n"
               "- PCA es lineal y no usa las etiquetas; las direcciones de mayor varianza no siempre son las más discriminativas.\n"
               "- La alerta de atípicos se evaluó con alteraciones artificiales, no con imágenes reales de otro microscopio.\n"
               "- Herramienta educativa, sin validación clínica.")
        st.markdown(md)
        show_plot(viz.sweep_fig(sweep, "val_f1"))

    with tabs[4]:
        st.markdown(
            f"- Se construyó un flujo completo de visión por computador y PCA que alcanza F1 macro de "
            f"**{fin['test_f1']:.3f}** en test ({_fmt_ic(fin.get('test_f1_ic'))}) con {fin['k']} componentes "
            f"en lugar de {d} variables.\n"
            "- Se cumplen los objetivos: preprocesar, extraer características, aplicar PCA, clasificar, "
            "evaluar con incertidumbre y explorar todo en una app.\n"
            "- PCA sobre píxeles sirve además como alerta de imágenes fuera de lo común, con límites que quedaron medidos.\n"
            "- **Trabajo futuro:** mayor resolución, segmentación más fina del núcleo, kernel PCA o LDA (que sí usa "
            "las etiquetas), una CNN pequeña como comparación y validar la alerta con imágenes de otros laboratorios.")

    with tabs[5]:
        st.markdown(
            "- Yang, J. et al. (2023). MedMNIST v2: a large-scale lightweight benchmark for 2D and 3D biomedical image "
            "classification. *Scientific Data*, 10, 41.\n"
            "- Acevedo, A. et al. (2020). A dataset of microscopic peripheral blood cell images for development of "
            "automatic recognition systems. *Data in Brief*, 30, 105474.\n"
            "- Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. *JMLR*, 12, 2825–2830.\n"
            "- van der Walt, S. et al. (2014). scikit-image: image processing in Python. *PeerJ*, 2, e453.\n"
            "- Harris, C. R. et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362.\n"
            "- McKinney, W. (2010). Data structures for statistical computing in Python. *SciPy Proceedings*.\n"
            "- Jolliffe, I. T. (2002). *Principal Component Analysis* (2.ª ed.). Springer.\n"
            "- Dalal, N. y Triggs, B. (2005). Histograms of oriented gradients for human detection. *CVPR*.\n"
            "- Ojala, T. et al. (2002). Multiresolution gray-scale and rotation invariant texture classification "
            "with local binary patterns. *IEEE TPAMI*, 24(7).\n"
            "- Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Trans. SMC*, 9(1).\n"
            "- Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. *Graphics Gems IV*.\n"
            "- Fisher, N. I. (1993). *Statistical Analysis of Circular Data*. Cambridge University Press.\n"
            "- Efron, B. y Tibshirani, R. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.\n"
            "- Hendrycks, D. y Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions "
            "and perturbations. *ICLR*.\n"
            "- Documentación de Streamlit y Plotly.")
        st.caption(f"Experimentos ejecutados en **{info['host']}** ({info['cpus']} CPUs) el {info['fecha']}. "
                   f"{info.get('entorno', '')}.")


def main():
    _PLOT_N[0] = 0
    st.title("🩸 Análisis de células sanguíneas con visión por computador y PCA")
    st.caption("Laboratorio 3 · Programación Científica · UCN — prototipo académico, no diagnóstico clínico")
    if not ArtifactStore().exists():
        st.error("Faltan los resultados. Ejecuta primero `python3 experiments/run_experiments.py`.")
        st.stop()
    svc, bundle, tables = load_all()
    st.sidebar.header("Modelo")
    st.sidebar.caption(f"Final: {bundle['final']['clf']} con k={bundle['final']['k']}")
    k = st.sidebar.select_slider("Componentes PCA (k)", options=svc.ks, value=bundle["final"]["k"])
    st.sidebar.metric("F1 macro (test)", f"{bundle['by_k'][k]['test_f1']:.3f}")
    st.sidebar.metric("Varianza explicada", f"{bundle['by_k'][k]['varianza_acum']:.0%}")

    t1, t2, t3, t4 = st.tabs(["🔬 Explorador y predicción", "📉 PCA", "🧪 Experimentación", "📖 Documentación"])
    with t1:
        render_explorer(svc, bundle, k)
    with t2:
        render_pca(svc, bundle, k)
    with t3:
        render_experiments(svc, bundle, tables, k)
    with t4:
        render_docs(svc, bundle, tables, k)


main()
