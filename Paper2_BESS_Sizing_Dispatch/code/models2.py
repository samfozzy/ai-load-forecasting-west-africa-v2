"""
Additional probabilistic (quantile) forecasting models for Paper 2's model
comparison, extending Paper 1's TFT-lite with three further architectures:
  1. LSTM-Quantile: the same LSTM backbone as Paper 1's LSTM ablation, with
     quantile output heads and pinball loss instead of point-forecast MSE.
  2. CNN-GRU-Quantile: a hybrid architecture combining 1D convolutional
     layers (local temporal pattern extraction) with a GRU (longer-range
     recurrent modeling), a hybrid design pattern well established in the
     load-forecasting literature (Dong et al., 2025).
  3. XGBoost-Quantile: gradient-boosted trees trained with the native
     quantile (pinball) regression objective, one model per quantile per
     horizon hour.
"""
import numpy as np
import torch
import torch.nn as nn

from models import quantile_loss, train_torch_model  # reuse from Paper 1


class LSTMQuantile(nn.Module):
    """LSTM encoder-decoder with quantile output heads. Architecturally
    identical to Paper 1's LSTM ablation up to the output layer; the only
    change is quantile heads + pinball loss instead of a single point
    output + MSE, isolating the effect of the loss/output change alone
    when compared against TFT-lite."""
    def __init__(self, n_hist_features, n_cal_features, horizon=24, hidden_size=48,
                 quantiles=(0.1, 0.5, 0.9)):
        super().__init__()
        self.quantiles = quantiles
        self.encoder = nn.LSTM(n_hist_features, hidden_size, batch_first=True)
        self.cal_fc = nn.Linear(n_cal_features, hidden_size)
        self.decoder = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.out = nn.Linear(hidden_size, len(quantiles))

    def forward(self, x_hist, x_fcal):
        _, (h_n, c_n) = self.encoder(x_hist)
        cal = torch.relu(self.cal_fc(x_fcal))
        dec_out, _ = self.decoder(cal, (h_n, c_n))
        return self.out(dec_out)  # (batch, horizon, n_quantiles)


class CNNGRUQuantile(nn.Module):
    """Hybrid CNN-GRU quantile forecaster. A stack of 1D convolutions over
    the historical window extracts local temporal features (e.g., diurnal
    ramp shapes, short cloud-driven transients) before a GRU models longer-
    range dependencies across the compressed representation; known-future
    calendar covariates are embedded and used to initialize a GRU decoder,
    mirroring the encoder-decoder pattern used throughout this pipeline."""
    def __init__(self, n_hist_features, n_cal_features, horizon=24, hidden_size=48,
                 conv_channels=32, quantiles=(0.1, 0.5, 0.9)):
        super().__init__()
        self.quantiles = quantiles
        self.conv1 = nn.Conv1d(n_hist_features, conv_channels, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(conv_channels, conv_channels, kernel_size=3, padding=1)
        self.act = nn.ReLU()
        self.pool = nn.AvgPool1d(kernel_size=2)  # halves the sequence length: 168 -> 84
        self.gru_encoder = nn.GRU(conv_channels, hidden_size, batch_first=True)
        self.cal_fc = nn.Linear(n_cal_features, hidden_size)
        self.gru_decoder = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.out = nn.Linear(hidden_size, len(quantiles))

    def forward(self, x_hist, x_fcal):
        # x_hist: (batch, 168, n_features) -> conv over the time axis
        x = x_hist.transpose(1, 2)               # (batch, n_features, 168)
        x = self.act(self.conv1(x))
        x = self.pool(x)                          # (batch, conv_channels, 84)
        x = self.act(self.conv2(x))
        x = x.transpose(1, 2)                      # (batch, 84, conv_channels)
        _, h_n = self.gru_encoder(x)               # h_n: (1, batch, hidden)
        cal = torch.relu(self.cal_fc(x_fcal))
        dec_out, _ = self.gru_decoder(cal, h_n)
        return self.out(dec_out)


def train_quantile_torch_model(model, train_loader, val_loader, epochs=40, lr=1e-3,
                                 quantiles=(0.1, 0.5, 0.9), patience=6):
    """Generic quantile-loss training loop for LSTMQuantile / CNNGRUQuantile,
    matching Paper 1's train_torch_model but always in quantile-loss mode."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_val = np.inf
    best_state = None
    bad_epochs = 0
    for ep in range(epochs):
        model.train()
        for xh, xf, y in train_loader:
            opt.zero_grad()
            pred = model(xh, xf)
            loss = quantile_loss(pred, y, quantiles)
            loss.backward()
            opt.step()
        model.eval()
        val_losses = []
        with torch.no_grad():
            for xh, xf, y in val_loader:
                pred = model(xh, xf)
                val_losses.append(quantile_loss(pred, y, quantiles).item())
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
