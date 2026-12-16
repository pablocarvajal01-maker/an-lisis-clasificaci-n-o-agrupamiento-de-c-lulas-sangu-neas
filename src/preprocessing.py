import numpy as np
from skimage import color, exposure, filters


class ImagePreprocessor:
    # convierte imagenes uint8 a float y deriva los canales que usa el resto del pipeline
    def __init__(self, smooth_sigma=0.0, equalize=False):
        self.smooth_sigma = smooth_sigma
        self.equalize = equalize

    def get_params(self):
        return {"smooth_sigma": self.smooth_sigma, "equalize": self.equalize}

    def transform(self, images):
        out = {"rgb": [], "gray": [], "green": [], "hsv": []}
        for img in images:
            rgb = img.astype(np.float32) / 255.0
            if self.smooth_sigma > 0:
                rgb = filters.gaussian(rgb, sigma=self.smooth_sigma, channel_axis=-1)
                rgb = rgb.astype(np.float32)
            gray = color.rgb2gray(rgb).astype(np.float32)
            if self.equalize:
                gray = exposure.equalize_adapthist(gray, clip_limit=0.02).astype(np.float32)
            out["rgb"].append(rgb)
            out["gray"].append(gray)
            out["green"].append(rgb[..., 1])
            out["hsv"].append(color.rgb2hsv(rgb).astype(np.float32))
        return {k: np.stack(v) for k, v in out.items()}
