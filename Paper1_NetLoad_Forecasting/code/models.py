import numpy as np
import torch
import torch.nn as nn

DEVICE = "cpu"

# ---------------- TFT-lite (proposed model) ----------------

class GRN(nn.Module):
    """Gated Residual Network (core TFT building block): a GLU-gated MLP with
    a residual/skip connection and layer norm."""
    def __init__(self, input_size, output_size, hidden_size=None, dropout=0.1):
        super().__init__()
        hidden_size = hidden_size or output_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)
        self.gate = nn.Linear(input_size, output_size)
        self.skip_proj = nn.Linear(input_size, output_size) if input_size != output_size else nn.Identity()
        self.layer_norm = nn.LayerNorm(output_size)

    def forward(self, x):
        h = self.fc2(self.dropout(self.elu(self.fc1(x))))
        g = torch.sigmoid(self.gate(x))
        h = h * g
        return self.layer_norm(self.skip_proj(x) + h)


class VariableSelectionNetwork(nn.Module):
    """Learns a per-timestep softmax weight over input features (channels),
    producing (a) a selected/weighted representation and (b) the weights
    themselves as a direct, per-feature interpretability signal."""
    def __init__(self, num_features, hidden_size, dropout=0.1):
        super().__init__()
        self.num_features = num_features
        self.hidden_size = hidden_size
        self.feature_grns = nn.ModuleList([GRN(1, hidden_size, dropout=dropout) for _ in range(num_features)])
        self.weight_grn = GRN(num_features, num_features, hidden_size=hidden_size, dropout=dropout)

    def forward(self, x):  # x: (batch, time, num_features)
        b, t, f = x.shape
        transformed = torch.stack(
            [self.feature_grns[i](x[..., i:i + 1]) for i in range(f)], dim=2
        )  # (batch, time, num_features, hidden)
        weight_logits = self.weight_grn(x)              # (batch, time, num_features)
        weights = torch.softmax(weight_logits, dim=-1)   # (batch, time, num_features)
        selected = (transformed * weights.unsqueeze(-1)).sum(dim=2)  # (batch, time, hidden)
        return selected, weights


class TFTLite(nn.Module):
    """Simplified, interpretable Temporal-Fusion-Transformer-style architecture:
    Variable Selection Network -> LSTM encoder (history) / LSTM decoder (known
    future calendar inputs) -> multi-head temporal self-attention -> per-horizon
    quantile output heads (p10/p50/p90).
    """
    def __init__(self, n_hist_features, n_cal_features, horizon=24, hidden_size=48,
                 n_heads=4, dropout=0.1, quantiles=(0.1, 0.5, 0.9)):
        super().__init__()
        self.horizon = horizon
        self.quantiles = quantiles
        self.hidden_size = hidden_size

        self.hist_vsn = VariableSelectionNetwork(n_hist_features, hidden_size, dropout)
        self.encoder_lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)

        self.cal_proj = GRN(n_cal_features, hidden_size, dropout=dropout)
        self.decoder_lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)

        self.attn = nn.MultiheadAttention(hidden_size, n_heads, batch_first=True, dropout=dropout)
        self.post_attn_grn = GRN(hidden_size, hidden_size, dropout=dropout)

        self.output_head = nn.Linear(hidden_size, len(quantiles))

    def forward(self, x_hist, x_fcal, return_interpretability=False):
        selected_hist, var_weights = self.hist_vsn(x_hist)       # (b, T_hist, h)
        enc_out, (h_n, c_n) = self.encoder_lstm(selected_hist)

        cal_embed = self.cal_proj(x_fcal)                        # (b, T_fut, h)
        dec_out, _ = self.decoder_lstm(cal_embed, (h_n, c_n))

        full_seq = torch.cat([enc_out, dec_out], dim=1)          # (b, T_hist+T_fut, h)
        attn_out, attn_weights = self.attn(dec_out, full_seq, full_seq)  # query=future steps
        fused = self.post_attn_grn(attn_out + dec_out)

        out = self.output_head(fused)   # (b, T_fut, n_quantiles)
        if return_interpretability:
            return out, var_weights, attn_weights
        return out


def quantile_loss(preds, target, quantiles=(0.1, 0.5, 0.9)):
    # preds: (b, T, Q), target: (b, T)
    losses = []
    for i, q in enumerate(quantiles):
        err = target - preds[..., i]
        losses.append(torch.max((q - 1) * err, q * err).mean())
    return sum(losses) / len(losses)


# ---------------- LSTM baseline (point forecast, no attention/VSN) ----------------

class LSTMBaseline(nn.Module):
    def __init__(self, n_hist_features, n_cal_features, horizon=24, hidden_size=48):
        super().__init__()
        self.encoder = nn.LSTM(n_hist_features, hidden_size, batch_first=True)
        self.cal_fc = nn.Linear(n_cal_features, hidden_size)
        self.decoder = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.out = nn.Linear(hidden_size, 1)

    def forward(self, x_hist, x_fcal):
        _, (h_n, c_n) = self.encoder(x_hist)
        cal = torch.relu(self.cal_fc(x_fcal))
        dec_out, _ = self.decoder(cal, (h_n, c_n))
        return self.out(dec_out).squeeze(-1)  # (b, horizon)


def train_torch_model(model, train_loader, val_loader, epochs=30, lr=1e-3, is_tft=False,
                       quantiles=(0.1, 0.5, 0.9), patience=6):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()
    best_val = np.inf
    best_state = None
    bad_epochs = 0
    for ep in range(epochs):
        model.train()
        for xh, xf, y in train_loader:
            opt.zero_grad()
            if is_tft:
                pred = model(xh, xf)
                loss = quantile_loss(pred, y, quantiles)
            else:
                pred = model(xh, xf)
                loss = mse(pred, y)
            loss.backward()
            opt.step()
        model.eval()
        val_losses = []
        with torch.no_grad():
            for xh, xf, y in val_loader:
                if is_tft:
                    pred = model(xh, xf)
                    vloss = quantile_loss(pred, y, quantiles)
                else:
                    pred = model(xh, xf)
                    vloss = mse(pred, y)
                val_losses.append(vloss.item())
        val_loss = float(np.mean(val_losses))
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val
