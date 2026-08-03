"""
Model architectures for zero-/few-shot load forecasting.

PatchTransformer: a compact patch-based transformer encoder, following the
patching principle used by real time-series foundation models (Nie et al.,
2023; Das et al., 2024): the 168-hour lookback is split into non-overlapping
24-hour patches (7 patches), each linearly embedded into a token, before a
standard multi-head self-attention transformer encoder processes the patch
sequence. This is the single shared architecture used for all three
learned models compared in this paper (TSFM zero-shot/fine-tuned,
Meta-Reptile, and FromScratch); what differs between them is not
architecture but how their parameters are initialized and trained,
isolating the training-strategy comparison this paper is about from any
architectural confound.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PATCH_LEN = 24
N_PATCHES = 168 // PATCH_LEN  # 7


class PatchTransformer(nn.Module):
    def __init__(self, n_hist_features=2, n_cal_features=7, horizon=24,
                 patch_len=PATCH_LEN, d_model=32, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.patch_len = patch_len
        self.n_patches = 168 // patch_len
        self.patch_embed = nn.Linear(patch_len * n_hist_features, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.cal_proj = nn.Linear(horizon * n_cal_features, d_model)
        self.head = nn.Linear(d_model * 2, horizon)

    def forward(self, x_hist, x_fut, return_attn=False):
        # x_hist: (batch, 168, n_hist_features); x_fut: (batch, 24, n_cal_features)
        batch = x_hist.shape[0]
        patches = x_hist.reshape(batch, self.n_patches, self.patch_len * x_hist.shape[-1])
        tokens = self.patch_embed(patches) + self.pos_embed
        if return_attn:
            # manually run the first encoder layer's self-attention to expose weights
            attn_out, attn_w = self.encoder.layers[0].self_attn(
                tokens, tokens, tokens, need_weights=True, average_attn_weights=True)
        enc_out = self.encoder(tokens)                      # (batch, n_patches, d_model)
        pooled = enc_out.mean(dim=1)                          # (batch, d_model)
        cal_flat = x_fut.reshape(batch, -1)
        cal_emb = torch.relu(self.cal_proj(cal_flat))
        combined = torch.cat([pooled, cal_emb], dim=-1)
        pred = self.head(combined)                            # (batch, horizon)
        if return_attn:
            return pred, attn_w
        return pred


def seasonal_naive_forecast(x_hist_unnorm_load, horizon=24):
    """Classical baseline: forecast tomorrow's load as the same hour one
    week (168 hours) before the forecast cutoff, i.e. the last 24 values
    of the 168-hour lookback window itself (the most recent same-hour-of-
    week observation available). x_hist_unnorm_load: (batch, 168)."""
    return x_hist_unnorm_load[:, -horizon:]


def train_model(model, train_loader, val_loader, epochs=15, patience=3, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()
    best_val, best_state, bad_epochs = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        for xh, xf, y in train_loader:
            opt.zero_grad()
            pred = model(xh, xf)
            loss = mse(pred, y)
            loss.backward()
            opt.step()
        model.eval()
        val_losses = []
        with torch.no_grad():
            for xh, xf, y in val_loader:
                pred = model(xh, xf)
                val_losses.append(mse(pred, y).item())
        val_loss = float(np.mean(val_losses))
        if val_loss < best_val - 1e-5:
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
