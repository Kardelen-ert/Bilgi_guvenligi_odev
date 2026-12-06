import numpy as np
import umap


class UMAPReducer:
    """Yalnizca train verisi uzerinde fit edilen UMAP boyut indirgeyici."""

    def __init__(self, n_components=64, n_neighbors=15, min_dist=0.1, metric="euclidean", seed=0):
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.metric = metric
        self.seed = seed
        self.model = None

    def fit(self, X_train: np.ndarray):
        n_samples, n_features = X_train.shape
        # Ornek veya ozellik sayisi n_components'ten kucukse guvenli sinira cek
        k_comp = min(self.n_components, max(2, n_samples - 2), n_features)
        self.model = umap.UMAP(
            n_components=k_comp,
            n_neighbors=min(self.n_neighbors, max(2, n_samples - 1)),
            min_dist=self.min_dist,
            metric=self.metric,
            random_state=self.seed,
            low_memory=True,
        )
        self.model.fit(X_train)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("UMAPReducer henuz fit edilmedi.")
        return self.model.transform(X).astype(np.float32)

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train).transform(X_train)
