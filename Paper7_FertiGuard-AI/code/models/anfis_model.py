import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from autodiff import Tensor, randn, zeros
from lstm_model import Adam

class ANFIS:
    """2-input Takagi-Sugeno ANFIS with M Gaussian membership functions per input
    (M^2 fuzzy rules), product t-norm firing strength, normalized rule weights,
    linear consequents. Premise + consequent parameters trained jointly by
    gradient descent via the autodiff engine (a standard simplification of the
    classical hybrid least-squares/gradient ANFIS learning rule)."""

    def __init__(self, n_mf=3, seed=0):
        self.M = n_mf
        rng = np.random.default_rng(seed)
        # premise params: centers spread to cover the standardized input range (heavy-tailed
        # panel data can reach ~[-4,+2] after z-scoring), generous initial sigma for overlap
        self.c1 = Tensor(np.linspace(-3.0, 2.5, n_mf).reshape(1, -1))
        self.c2 = Tensor(np.linspace(-3.0, 2.5, n_mf).reshape(1, -1))
        self.log_s1 = Tensor(np.full((1, n_mf), np.log(1.8)))   # sigma = exp(log_s) keeps sigma>0
        self.log_s2 = Tensor(np.full((1, n_mf), np.log(1.8)))
        # consequent params: one (p,q,r) per rule (M*M rules)
        self.P = randn((n_mf*n_mf, 1), scale=0.1, seed=seed+1)
        self.Q = randn((n_mf*n_mf, 1), scale=0.1, seed=seed+2)
        self.R = zeros((n_mf*n_mf, 1))
        self.params = [self.c1, self.c2, self.log_s1, self.log_s2, self.P, self.Q, self.R]

    def _membership(self, x, c, log_s):
        """x: (N,1) Tensor: returns (N,M) Gaussian membership degrees."""
        sigma = log_s.exp()                         # (1,M) > 0
        diff = x + (c * -1.0)                        # broadcast (N,1)-(1,M) -> (N,M)
        num = diff.square()
        denom = (sigma.square()) * 2.0
        return (num / denom * -1.0).exp()             # exp(-(x-c)^2 / (2 sigma^2))

    def forward(self, X):
        """X: (N,2) numpy array (standardized). Returns (N,1) Tensor prediction."""
        N = X.shape[0]
        x1 = Tensor(X[:, 0:1], requires_grad=False)
        x2 = Tensor(X[:, 1:2], requires_grad=False)
        mu1 = self._membership(x1, self.c1, self.log_s1)   # (N,M)
        mu2 = self._membership(x2, self.c2, self.log_s2)   # (N,M)

        # rule firing strengths w_ij = mu1_i * mu2_j  (M*M rules), product t-norm
        w_list = []
        for i in range(self.M):
            mu1_i = self._slice_col(mu1, i)
            for j in range(self.M):
                mu2_j = self._slice_col(mu2, j)
                w_list.append(mu1_i * mu2_j)             # (N,1)
        W = w_list[0]
        for w in w_list[1:]:
            W = W.concat_cols(w)                          # (N, M*M)
        W_sum = Tensor(W.data.sum(axis=1, keepdims=True), (W,))
        def _wsum_backward():
            W.grad += np.ones_like(W.data) * W_sum.grad
        W_sum._backward = _wsum_backward
        W_sum_eps = W_sum + Tensor(np.full_like(W_sum.data, 1e-6), requires_grad=False)
        W_norm = W / W_sum_eps                              # (N, M*M) normalized firing strengths, eps-stabilized

        # consequents: f_r = p_r*x1 + q_r*x2 + r_r  for each rule r -> (N, M*M)
        f_cols = []
        for r in range(self.M*self.M):
            p_r = Tensor(self.P.data[r:r+1, :], (self.P,))
            def mk_pback(p_r=p_r, r=r):
                def back():
                    self.P.grad[r:r+1, :] += p_r.grad
                return back
            p_r._backward = mk_pback()
            q_r = Tensor(self.Q.data[r:r+1, :], (self.Q,))
            def mk_qback(q_r=q_r, r=r):
                def back():
                    self.Q.grad[r:r+1, :] += q_r.grad
                return back
            q_r._backward = mk_qback()
            r_r = Tensor(self.R.data[r:r+1, :], (self.R,))
            def mk_rback(r_r=r_r, r=r):
                def back():
                    self.R.grad[r:r+1, :] += r_r.grad
                return back
            r_r._backward = mk_rback()
            f_r = x1*p_r + x2*q_r + r_r                    # (N,1)
            f_cols.append(f_r)
        F = f_cols[0]
        for fc in f_cols[1:]:
            F = F.concat_cols(fc)                           # (N, M*M)

        out_terms = W_norm * F                               # (N, M*M)
        out = Tensor(out_terms.data.sum(axis=1, keepdims=True), (out_terms,))
        def _out_backward():
            out_terms.grad += np.ones_like(out_terms.data) * out.grad
        out._backward = _out_backward
        return out

    @staticmethod
    def _slice_col(T, idx):
        out = Tensor(T.data[:, idx:idx+1], (T,))
        def _backward():
            T.grad[:, idx:idx+1] += out.grad
        out._backward = _backward
        return out

    def fit(self, X, y, X_val, y_val, epochs=300, lr=0.03, patience=40, verbose=False):
        opt = Adam(self.params, lr=lr)
        y_t = Tensor(y.reshape(-1,1), requires_grad=False)
        best_val, best_state, wait = np.inf, None, 0
        for ep in range(epochs):
            opt.zero_grad()
            pred = self.forward(X)
            loss = (pred - y_t).square().mean()
            loss.backward()
            opt.step()
            pv = self.forward(X_val)
            vloss = float(np.mean((pv.data.flatten()-y_val)**2))
            if vloss < best_val - 1e-6:
                best_val=vloss; wait=0; best_state=[p.data.copy() for p in self.params]
            else:
                wait+=1
                if wait>=patience:
                    if verbose: print(f"early stop @ {ep} best_val={best_val:.5f}")
                    break
            if verbose and ep%50==0:
                print(f"epoch {ep} train_loss={loss.data:.5f} val_loss={vloss:.5f}")
        if best_state is not None:
            for p,s in zip(self.params, best_state): p.data = s
        return self

    def predict(self, X):
        return self.forward(X).data.flatten()
