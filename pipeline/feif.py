import numpy as np
from isotree import IsolationForest


class FEIFDetector:
    """isotree tabanli Fine-grained Extended Isolation Forest (FEIF) dedektoru."""

    def __init__(self, n_trees=100, max_depth=10, epsilon=0.05, threshold_sigma=2.0, seed=0):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.epsilon = epsilon
        self.threshold_sigma = threshold_sigma
        self.seed = seed
        self.model = None
        self.threshold = None

    def fit(self, X_train: np.ndarray):
        n_features = X_train.shape[1]
        ndim = min(3, n_features) if n_features > 1 else 1
        self.model = IsolationForest(
            ntrees=self.n_trees,
            sample_size=min(256, len(X_train)),
            max_depth=self.max_depth,
            ndim=ndim,
            prob_pick_pooled_gain=self.epsilon,
            penalize_range=True,
            random_seed=self.seed,
            nthreads=-1,
        )
        self.model.fit(X_train)
        train_scores = self.score(X_train)
        mu = float(np.mean(train_scores))
        sigma = float(np.std(train_scores))
        self.threshold = mu + self.threshold_sigma * sigma
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("FEIFDetector henuz fit edilmedi.")
        # isotree predict(..., output="score") yuksek deger = daha anormal dondurur
        return np.asarray(self.model.predict(X, output="score"), dtype=np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.threshold is None:
            raise RuntimeError("FEIFDetector esigi hesaplanmadi.")
        return (self.score(X) > self.threshold).astype(int)
