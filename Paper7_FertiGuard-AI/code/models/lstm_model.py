import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from autodiff import Tensor, randn, zeros

class Adam:
    def __init__(self, params, lr=0.01, b1=0.9, b2=0.999, eps=1e-8):
        self.params = params
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.grad = np.zeros_like(p.data)

    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            self.m[i] = self.b1*self.m[i] + (1-self.b1)*p.grad
            self.v[i] = self.b2*self.v[i] + (1-self.b2)*(p.grad**2)
            mhat = self.m[i] / (1-self.b1**self.t)
            vhat = self.v[i] / (1-self.b2**self.t)
            p.data -= self.lr * mhat / (np.sqrt(vhat)+self.eps)


class LSTMForecaster:
    """Pooled-panel LSTM: 3-step univariate lag sequence -> hidden state,
    concatenated with static exogenous features -> dense output.
    Genuine backprop-through-time via the custom autodiff engine."""

    def __init__(self, static_dim, hidden=16, seed=0):
        self.hidden = hidden
        H, D = hidden, static_dim
        self.Wf = randn((1+H, H), scale=0.15, seed=seed+1)
        self.Wi = randn((1+H, H), scale=0.15, seed=seed+2)
        self.Wo = randn((1+H, H), scale=0.15, seed=seed+3)
        self.Wg = randn((1+H, H), scale=0.15, seed=seed+4)
        self.bf = zeros((1, H)); self.bi = zeros((1, H))
        self.bo = zeros((1, H)); self.bg = zeros((1, H))
        self.Wout = randn((H+D, 1), scale=0.15, seed=seed+5)
        self.bout = zeros((1, 1))
        self.params = [self.Wf,self.Wi,self.Wo,self.Wg,self.bf,self.bi,self.bo,self.bg,self.Wout,self.bout]

    def forward(self, X_seq, X_static):
        """X_seq: (N,3) numpy array (timesteps of the univariate lag sequence, oldest->newest)
           X_static: (N,D) numpy array"""
        N = X_seq.shape[0]
        h = zeros((N, self.hidden)); c = zeros((N, self.hidden))
        for t in range(X_seq.shape[1]):
            xt = Tensor(X_seq[:, t:t+1], requires_grad=False)
            xh = xt.concat_cols(h)
            f = (xh.matmul(self.Wf) + self.bf).sigmoid()
            i = (xh.matmul(self.Wi) + self.bi).sigmoid()
            o = (xh.matmul(self.Wo) + self.bo).sigmoid()
            g = (xh.matmul(self.Wg) + self.bg).tanh()
            c = f*c + i*g
            h = o * c.tanh()
        static_t = Tensor(X_static, requires_grad=False)
        combo = h.concat_cols(static_t)
        out = combo.matmul(self.Wout) + self.bout
        return out, h

    def fit(self, X_seq, X_static, y, X_seq_val=None, X_static_val=None, y_val=None,
            epochs=400, lr=0.01, patience=40, verbose=False):
        opt = Adam(self.params, lr=lr)
        y_t = Tensor(y.reshape(-1,1), requires_grad=False)
        best_val, best_state, wait = np.inf, None, 0
        for ep in range(epochs):
            opt.zero_grad()
            pred, _ = self.forward(X_seq, X_static)
            loss = (pred - y_t).square().mean()
            loss.backward()
            opt.step()
            if X_seq_val is not None:
                pred_val, _ = self.forward(X_seq_val, X_static_val)
                vloss = float(np.mean((pred_val.data.flatten() - y_val)**2))
                if vloss < best_val - 1e-6:
                    best_val = vloss; wait = 0
                    best_state = [p.data.copy() for p in self.params]
                else:
                    wait += 1
                    if wait >= patience:
                        if verbose: print(f"early stop at epoch {ep}, best_val={best_val:.5f}")
                        break
            if verbose and ep % 50 == 0:
                msg = f"epoch {ep} train_loss={loss.data:.5f}"
                if X_seq_val is not None: msg += f" val_loss={vloss:.5f}"
                print(msg)
        if best_state is not None:
            for p, s in zip(self.params, best_state):
                p.data = s
        return self

    def predict(self, X_seq, X_static):
        pred, h = self.forward(X_seq, X_static)
        return pred.data.flatten(), h.data
