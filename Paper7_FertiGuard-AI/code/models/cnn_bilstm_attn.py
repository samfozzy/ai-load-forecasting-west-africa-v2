import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from autodiff import Tensor, randn, zeros
from lstm_model import Adam

class CNNBiLSTMAttention:
    """Conv1D feature extractor -> BiLSTM temporal encoder -> attention pooling
    -> dense head fused with static exogenous features.
    Input: 3-step univariate lag sequence (oldest->newest) + static feature vector."""

    def __init__(self, static_dim, conv_channels=8, hidden=12, seed=0):
        self.Cc, self.H = conv_channels, hidden
        # Conv1D: kernel_size=2 over the 3-step sequence -> 2 output positions
        self.Wconv = randn((2, conv_channels), scale=0.3, seed=seed+1)   # (kernel_size, channels)
        self.bconv = zeros((1, conv_channels))
        # Forward / backward LSTM cells (input_dim = conv_channels)
        def lstm_weights(tag_offset):
            gate_offset = {'f':11,'i':22,'o':33,'g':44}
            return {k: randn((conv_channels+hidden, hidden), scale=0.15, seed=seed+tag_offset+gate_offset[k])
                    for k in ['f','i','o','g']}
        self.fwd = lstm_weights(100); self.bwd = lstm_weights(200)
        self.bf_f = zeros((1,hidden)); self.bi_f = zeros((1,hidden)); self.bo_f = zeros((1,hidden)); self.bg_f = zeros((1,hidden))
        self.bf_b = zeros((1,hidden)); self.bi_b = zeros((1,hidden)); self.bo_b = zeros((1,hidden)); self.bg_b = zeros((1,hidden))
        # attention vector over concatenated bi-directional states (2*hidden)
        self.Wattn = randn((2*hidden, 1), scale=0.2, seed=seed+7)
        self.Wout = randn((2*hidden+static_dim, 1), scale=0.15, seed=seed+8)
        self.bout = zeros((1,1))
        self.params = ([self.Wconv, self.bconv, self.Wattn, self.Wout, self.bout] +
                        list(self.fwd.values()) + list(self.bwd.values()) +
                        [self.bf_f,self.bi_f,self.bo_f,self.bg_f,self.bf_b,self.bi_b,self.bo_b,self.bg_b])

    def _lstm_step(self, xt, h, c, W, bf, bi, bo, bg):
        xh = xt.concat_cols(h)
        f = (xh.matmul(W['f']) + bf).sigmoid()
        i = (xh.matmul(W['i']) + bi).sigmoid()
        o = (xh.matmul(W['o']) + bo).sigmoid()
        g = (xh.matmul(W['g']) + bg).tanh()
        c = f*c + i*g
        h = o * c.tanh()
        return h, c

    def forward(self, X_seq, X_static):
        N, T = X_seq.shape[0], X_seq.shape[1]  # T=3
        # --- Conv1D, kernel=2, stride=1 -> 2 positions, ReLU ---
        conv_out = []
        for pos in range(T-1):
            window = Tensor(X_seq[:, pos:pos+2], requires_grad=False)   # (N,2)
            z = window.matmul(self.Wconv) + self.bconv                  # (N, Cc)
            conv_out.append(z.relu())
        # --- forward LSTM over conv_out[0], conv_out[1] ---
        h = zeros((N, self.H)); c = zeros((N, self.H)); fwd_states = []
        for t in range(len(conv_out)):
            h, c = self._lstm_step(conv_out[t], h, c, self.fwd, self.bf_f,self.bi_f,self.bo_f,self.bg_f)
            fwd_states.append(h)
        # --- backward LSTM (reverse order) ---
        h = zeros((N, self.H)); c = zeros((N, self.H)); bwd_states = []
        for t in reversed(range(len(conv_out))):
            h, c = self._lstm_step(conv_out[t], h, c, self.bwd, self.bf_b,self.bi_b,self.bo_b,self.bg_b)
            bwd_states.insert(0, h)
        # --- concat bi-directional states at each position, then attention-pool ---
        bi_states = [fwd_states[t].concat_cols(bwd_states[t]) for t in range(len(conv_out))]  # each (N, 2H)
        scores = [bs.matmul(self.Wattn) for bs in bi_states]        # each (N,1)
        score_mat = scores[0]
        for s in scores[1:]:
            score_mat = score_mat.concat_cols(s)                     # (N, T-1)
        alpha = score_mat.softmax_rows()                             # (N, T-1)
        # attention-weighted sum of the bi-directional states
        ctx = None
        for t in range(len(bi_states)):
            w = alpha.data[:, t:t+1]
            term = bi_states[t] * Tensor(w, requires_grad=False)
            ctx = term if ctx is None else ctx + term
        static_t = Tensor(X_static, requires_grad=False)
        combo = ctx.concat_cols(static_t)
        out = combo.matmul(self.Wout) + self.bout
        return out, ctx

    def fit(self, X_seq, X_static, y, X_seq_val, X_static_val, y_val, epochs=400, lr=0.01, patience=40, verbose=False):
        opt = Adam(self.params, lr=lr)
        y_t = Tensor(y.reshape(-1,1), requires_grad=False)
        best_val, best_state, wait = np.inf, None, 0
        for ep in range(epochs):
            opt.zero_grad()
            pred, _ = self.forward(X_seq, X_static)
            loss = (pred - y_t).square().mean()
            loss.backward()
            opt.step()
            pred_val, _ = self.forward(X_seq_val, X_static_val)
            vloss = float(np.mean((pred_val.data.flatten() - y_val)**2))
            if vloss < best_val - 1e-6:
                best_val = vloss; wait = 0; best_state = [p.data.copy() for p in self.params]
            else:
                wait += 1
                if wait >= patience:
                    if verbose: print(f"early stop @ {ep}, best_val={best_val:.5f}")
                    break
            if verbose and ep % 50 == 0:
                print(f"epoch {ep} train_loss={loss.data:.5f} val_loss={vloss:.5f}")
        if best_state is not None:
            for p, s in zip(self.params, best_state):
                p.data = s
        return self

    def predict(self, X_seq, X_static):
        pred, ctx = self.forward(X_seq, X_static)
        return pred.data.flatten(), ctx.data
