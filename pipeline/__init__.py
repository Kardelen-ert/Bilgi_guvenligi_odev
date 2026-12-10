import os
import numpy as np
import yaml

from .umap_step import UMAPReducer
from .vae import VAEFeatureSelector
from .feif import FEIFDetector


def _load_default_cfg():
    cfg_path = os.path.join("configs", "default.yaml")
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


class ACIDSPipeline:
    """UMAP -> VAE (top-k) -> FEIF anomali tespit hatti (yalnizca train'de fit edilir)."""

    def __init__(self, seed=0):
        self.seed = seed
        cfg = _load_default_cfg()
        u_cfg = cfg.get("umap", {})
        v_cfg = cfg.get("vae", {})
        f_cfg = cfg.get("feif", {})

        self.umap = UMAPReducer(
            n_components=u_cfg.get("n_components", 64),
            n_neighbors=u_cfg.get("n_neighbors", 15),
            min_dist=u_cfg.get("min_dist", 0.1),
            metric=u_cfg.get("metric", "euclidean"),
            seed=seed,
        )
        self.vae = VAEFeatureSelector(
            latent_dim=v_cfg.get("latent_dim", 32),
            hidden_dim=v_cfg.get("hidden_dim", 128),
            top_k=v_cfg.get("top_k", 16),
            epochs=v_cfg.get("epochs", 50),
            batch_size=v_cfg.get("batch_size", 128),
            lr=v_cfg.get("lr", 1e-3),
            seed=seed,
        )
        self.feif = FEIFDetector(
            n_trees=f_cfg.get("n_trees", 100),
            max_depth=f_cfg.get("max_depth", 10),
            epsilon=f_cfg.get("epsilon", 0.05),
            threshold_sigma=f_cfg.get("threshold_sigma", 2.0),
            seed=seed,
        )
        self.threshold = None

    def fit(self, X_train: np.ndarray):
        X_u = self.umap.fit_transform(X_train)
        X_v = self.vae.fit_transform(X_u)
        self.feif.fit(X_v)
        self.threshold = self.feif.threshold
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        X_u = self.umap.transform(X)
        X_v = self.vae.transform(X_u)
        return self.feif.score(X_v)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.score(X) > self.threshold).astype(int)
