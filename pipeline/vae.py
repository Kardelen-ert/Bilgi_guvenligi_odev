import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class _VAEModel(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim // 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim // 2, latent_dim)
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, in_dim),
        )

    def encode(self, x):
        h = self.enc(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.dec(z)
        return recon, mu, logvar


class VAEFeatureSelector:
    """Yalnizca train'de egitilen VAE + varyansa dayali top-k latent ozellik secici."""

    def __init__(self, latent_dim=32, hidden_dim=128, top_k=16, epochs=50, batch_size=128, lr=1e-3, seed=0):
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.top_k = top_k
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.top_indices = None

    def fit(self, X_train: np.ndarray):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        in_dim = X_train.shape[1]
        self.model = _VAEModel(in_dim, self.hidden_dim, self.latent_dim).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        ds = TensorDataset(torch.from_numpy(X_train.astype(np.float32)))
        dl = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        self.model.train()
        for _ in range(self.epochs):
            for (bx,) in dl:
                bx = bx.to(self.device)
                opt.zero_grad()
                recon, mu, logvar = self.model(bx)
                recon_loss = nn.functional.mse_loss(recon, bx, reduction="mean")
                kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
                loss = recon_loss + 0.1 * kl_loss
                loss.backward()
                opt.step()

        # Top-k secimi yalnizca train latent temsilleri uzerinden yapilir
        Z_train = self._encode_all(X_train)
        variances = np.var(Z_train, axis=0)
        k = min(self.top_k, self.latent_dim)
        self.top_indices = np.argsort(variances)[::-1][:k]
        return self

    @torch.no_grad()
    def _encode_all(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        out = []
        for s in range(0, len(X), 1024):
            bx = torch.from_numpy(X[s:s + 1024].astype(np.float32)).to(self.device)
            mu, _ = self.model.encode(bx)
            out.append(mu.cpu().numpy())
        return np.concatenate(out, axis=0)

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.model is None or self.top_indices is None:
            raise RuntimeError("VAEFeatureSelector henuz fit edilmedi.")
        Z = self._encode_all(X)
        return Z[:, self.top_indices].astype(np.float32)

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train).transform(X_train)
