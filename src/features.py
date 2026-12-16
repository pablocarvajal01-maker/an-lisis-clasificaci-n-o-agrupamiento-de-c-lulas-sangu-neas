import numpy as np
import pandas as pd
from scipy import ndimage
from skimage import feature, filters, measure

GROUPS = ("color", "hsv", "edges", "lbp", "hog", "shape")


def _otsu(x):
    return x.min() if x.max() == x.min() else filters.threshold_otsu(x)


class FeatureExtractor:
    # un vector por imagen; cada columna se llama grupo__nombre
    def __init__(self, groups=GROUPS, lbp_points=8, lbp_radius=1.0, hog_orientations=9):
        self.groups = tuple(groups)
        self.lbp_points = lbp_points
        self.lbp_radius = lbp_radius
        self.hog_orientations = hog_orientations

    def _color(self, p):
        rgb, green = p["rgb"], p["green"]
        names, vals = [], []
        for c, ch in enumerate("rgb"):
            names += [f"{ch}_mean", f"{ch}_std"]
            vals += [rgb[..., c].mean(), rgb[..., c].std()]
        for q in (10, 25, 50, 75, 90):
            names.append(f"green_p{q}")
            vals.append(np.percentile(green, q))
        return names, vals

    def _hsv(self, p):
        # el tono (H) es un ángulo: 0 y 1 son el mismo color (rojo). Su media aritmética no
        # tiene sentido, así que se resume con estadística circular (media de cos y sen, y
        # dispersión circular). Saturación y valor sí se promedian normalmente.
        hsv = p["hsv"]
        ang = 2 * np.pi * hsv[..., 0]
        c, s = np.cos(ang).mean(), np.sin(ang).mean()
        r = np.clip(np.hypot(c, s), 1e-9, 1.0)
        names = ["h_cos_mean", "h_sin_mean", "h_circ_std"]
        vals = [c, s, np.sqrt(-2 * np.log(r))]
        for i, ch in ((1, "s"), (2, "v")):
            names += [f"{ch}_mean", f"{ch}_std"]
            vals += [hsv[..., i].mean(), hsv[..., i].std()]
        return names, vals

    def _edges(self, p):
        gray = p["gray"]
        sob = filters.sobel(gray)
        names = ["sobel_mean", "sobel_std", "sobel_p90", "canny_density"]
        vals = [sob.mean(), sob.std(), np.percentile(sob, 90), feature.canny(gray, sigma=1.0).mean()]
        return names, vals

    def _lbp(self, p):
        g8 = (np.clip(p["gray"], 0, 1) * 255).astype(np.uint8)
        lbp = feature.local_binary_pattern(g8, self.lbp_points, self.lbp_radius, method="uniform")
        nb = self.lbp_points + 2
        hist = np.histogram(lbp, bins=nb, range=(0, nb), density=True)[0]
        return [f"bin{i}" for i in range(nb)], list(hist)

    def _hog(self, p):
        gray = p["gray"]
        ppc = max(gray.shape[0] // 4, 4)
        vec = feature.hog(
            gray, orientations=self.hog_orientations, pixels_per_cell=(ppc, ppc),
            cells_per_block=(2, 2), feature_vector=True,
        )
        return [f"v{i}" for i in range(len(vec))], list(vec)

    def _shape(self, p):
        # segmenta la celula por saturacion con otsu y mide la region mas grande
        names = ["area_frac", "largest_frac", "eccentricity", "solidity", "circularity",
                 "n_regions", "extent", "nucleus_ratio"]
        sat, green = p["hsv"][..., 1], p["green"]
        mask = sat > _otsu(sat)
        mask = ndimage.binary_fill_holes(ndimage.binary_opening(mask))
        lab = measure.label(mask)
        if lab.max() == 0:
            return names, [0.0] * len(names)
        big = max(measure.regionprops(lab), key=lambda r: r.area)
        circ = 4 * np.pi * big.area / (big.perimeter ** 2 + 1e-6)
        nuc = (green < _otsu(green)) & mask
        vals = [mask.mean(), big.area / mask.size, big.eccentricity, big.solidity,
                min(circ, 1.5), lab.max(), big.extent, nuc.sum() / max(mask.sum(), 1)]
        return names, vals

    def extract_one(self, p):
        names, vals = [], []
        for g in self.groups:
            n, v = getattr(self, f"_{g}")(p)
            names += [f"{g}__{x}" for x in n]
            vals += [float(x) for x in v]
        return names, np.array(vals, dtype=np.float32)

    def transform(self, prep):
        rows, names = [], None
        for i in range(len(prep["gray"])):
            names, vec = self.extract_one({k: v[i] for k, v in prep.items()})
            rows.append(vec)
        return pd.DataFrame(np.vstack(rows), columns=names)

    @staticmethod
    def group_of(col):
        return col.split("__")[0]

    @staticmethod
    def columns_for(columns, groups):
        return [c for c in columns if FeatureExtractor.group_of(c) in groups]


def class_feature_stats(features, labels, class_names, groups=("shape", "color", "hsv")):
    """Resumen por tipo de célula con Pandas: media y desviación de las características
    interpretables (forma y color) agrupadas por clase. Sirve para explicar qué distingue
    a cada célula y por qué algunas se confunden."""
    cols = [c for c in features.columns if FeatureExtractor.group_of(c) in groups]
    df = features[cols].copy()
    df["clase"] = pd.Categorical([class_names[int(l)] for l in labels], categories=class_names)
    long = df.melt(id_vars="clase", var_name="característica", value_name="valor")
    stats = (long.groupby(["característica", "clase"], observed=True)["valor"]
             .agg(media="mean", desv="std", mediana="median").reset_index())
    # razón de separación (varianza entre clases / varianza dentro de clases) por característica
    sep = (df.groupby("clase", observed=True)[cols].mean().var()
           / df.groupby("clase", observed=True)[cols].var().mean()).rename("separabilidad")
    return stats, sep.sort_values(ascending=False).reset_index().rename(columns={"index": "característica"})

