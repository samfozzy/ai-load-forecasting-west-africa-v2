import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from autodiff import Tensor, randn, zeros
from lstm_model import Adam

class Autoencoder:
    """Simple feedforward autoencoder: input -> latent (bottleneck) -> reconstruction.
    Reconstruction error serves as an unsupervised anomaly/disruption score
    (Module 3 - Sentinel)."""

    def __init__(self, input_dim, latent_dim=2, hidden=6, seed=0):
        self.W1 = randn((input_dim, hidden), scale=0.4, seed=seed+1); self.b1 = zeros((1,hidden))
        self.W2 = randn((hidden, latent_dim), scale=0.4, seed=seed+2); self.b2 = zeros((1,latent_dim))
        self.W3 = randn((latent_dim, hidden), scale=0.4, seed=seed+3); self.b3 = zeros((1,hidden))
        self.W4 = randn((hidden, input_dim), scale=0.4, seed=seed+4); self.b4 = zeros((1,input_dim))
        self.params = [self.W1,self.b1,self.W2,self.b2,self.W3,self.b3,self.W4,self.b4]

    def forward(self, X):
        x = Tensor(X, requires_grad=False)
        h1 = (x.matmul(self.W1)+self.b1).tanh()
        z  = (h1.matmul(self.W2)+self.b2).tanh()          # latent bottleneck
        h2 = (z.matmul(self.W3)+self.b3).tanh()
        out = h2.matmul(self.W4)+self.b4                   # reconstruction
        return out, z

    def fit(self, X, epochs=400, lr=0.02, verbose=False):
        opt = Adam(self.params, lr=lr)
        x_t = Tensor(X, requires_grad=False)
        for ep in range(epochs):
            opt.zero_grad()
            out, _ = self.forward(X)
            loss = (out - x_t).square().mean()
            loss.backward()
            opt.step()
            if verbose and ep % 100 == 0:
                print(f"epoch {ep} recon_loss={loss.data:.5f}")
        return self

    def reconstruction_error(self, X):
        out, _ = self.forward(X)
        return np.mean((out.data - X)**2, axis=1)
