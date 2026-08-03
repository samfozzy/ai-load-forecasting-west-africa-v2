"""
Model architectures for the Niger agrivoltaic load forecasting case study.

Four models, all forecasting 24-hour-ahead demand_mw jointly across all 20
zones:
  1. PI-GNN   : Physics-Informed Graph Attention Network + GRU encoder-decoder,
                trained with a physics-consistency loss term alongside the
                data loss (the proposed model).
  2. GNN-abl  : identical architecture to PI-GNN but trained with the data
                loss only (lambda_physics = 0), isolating the physics term's
                contribution.
  3. LSTM     : per-zone independent LSTM encoder-decoder, no graph structure
                at all (isolates the contribution of the graph itself).
  4. CNN-LSTM : hybrid 1D-convolutional + LSTM baseline, also per-zone
                independent, following the established hybrid pattern from
                Paper 2 but without spatial (graph) structure, to separate
                the value of "hybrid architecture" from the value of "graph
                structure" specifically.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConvLayer(nn.Module):
    """Graph convolution layer (Kipf-Welling normalized-adjacency style),
    implemented as a single batched matrix multiplication against a fixed,
    precomputed symmetric-normalized adjacency matrix rather than an
    explicit scatter-based attention mechanism, for computational
    tractability on CPU. A learned per-node gating scalar is applied
    after aggregation, giving each zone an interpretable, inspectable
    weight on how much it relies on its graph neighbors versus its own
    features at each layer (Section 4.2's variable-selection-style
    interpretability channel, adapted to the graph setting)."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=True)
        self.gate = nn.Linear(in_dim, 1)

    def forward(self, h, adj_norm):
        # h: (batch, Z, in_dim); adj_norm: (Z, Z) fixed, precomputed
        agg = torch.einsum("zy,byd->bzd", adj_norm, h)   # neighbor aggregation
        g = torch.sigmoid(self.gate(h))                   # (batch, Z, 1) self-vs-neighbor gate
        out = self.W(g * h + (1 - g) * agg)
        return F.elu(out), g.squeeze(-1)


class PIGNN(nn.Module):
    """Physics-Informed Graph Convolutional Network + GRU encoder-decoder.
    At every historical timestep, two graph convolution layers let each
    zone's representation absorb information from its hydraulically/
    electrically/meteorologically connected neighbors (Section 3's zone
    graph) before a per-zone GRU models the temporal sequence. A GRU
    decoder, initialized per zone from the encoder's final state and
    driven by known-future calendar covariates, produces the 24-hour
    forecast for every zone."""
    def __init__(self, n_hist_features, n_cal_features, n_zones=20, hidden_size=32, gat_dim=24):
        super().__init__()
        self.n_zones = n_zones
        self.gc1 = GraphConvLayer(n_hist_features, gat_dim)
        self.gc2 = GraphConvLayer(gat_dim, gat_dim)
        self.combine = nn.Linear(n_hist_features + gat_dim, hidden_size)
        self.encoder = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.cal_fc = nn.Linear(n_cal_features, hidden_size)
        self.decoder = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.out = nn.Linear(hidden_size, 1)

    def forward(self, x_hist, x_fut, adj_norm, return_gates=False):
        # x_hist: (batch, 168, Z, Fh); x_fut: (batch, 24, Z, Fc)
        batch, T, Z, Fh = x_hist.shape
        x_bt = x_hist.reshape(batch * T, Z, Fh)
        g1, gate1 = self.gc1(x_bt, adj_norm)
        g2, gate2 = self.gc2(g1, adj_norm)
        combined = torch.tanh(self.combine(torch.cat([x_bt, g2], dim=-1)))
        seq = combined.reshape(batch, T, Z, -1)

        seq_flat = seq.permute(0, 2, 1, 3).reshape(batch * Z, T, -1)
        _, h_n = self.encoder(seq_flat)

        cal_flat = x_fut.permute(0, 2, 1, 3).reshape(batch * Z, x_fut.shape[1], -1)
        cal_emb = torch.relu(self.cal_fc(cal_flat))
        dec_out, _ = self.decoder(cal_emb, h_n)
        pred = self.out(dec_out).squeeze(-1)
        pred = pred.reshape(batch, Z, x_fut.shape[1]).permute(0, 2, 1)
        if return_gates:
            gate1 = gate1.reshape(batch, T, Z).mean(dim=1)  # (batch, Z)
            return pred, gate1
        return pred


class LSTMBaseline(nn.Module):
    """Per-zone independent LSTM encoder-decoder, no graph message passing.
    Every zone is forecast entirely from its own history."""
    def __init__(self, n_hist_features, n_cal_features, hidden_size=32):
        super().__init__()
        self.encoder = nn.LSTM(n_hist_features, hidden_size, batch_first=True)
        self.cal_fc = nn.Linear(n_cal_features, hidden_size)
        self.decoder = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.out = nn.Linear(hidden_size, 1)

    def forward(self, x_hist, x_fut, edge_index=None):
        batch, T, Z, Fh = x_hist.shape
        x_flat = x_hist.permute(0, 2, 1, 3).reshape(batch * Z, T, Fh)
        _, (h_n, c_n) = self.encoder(x_flat)
        cal_flat = x_fut.permute(0, 2, 1, 3).reshape(batch * Z, x_fut.shape[1], -1)
        cal_emb = torch.relu(self.cal_fc(cal_flat))
        dec_out, _ = self.decoder(cal_emb, (h_n, c_n))
        pred = self.out(dec_out).squeeze(-1)
        pred = pred.reshape(batch, Z, x_fut.shape[1]).permute(0, 2, 1)
        return pred


class CNNLSTMBaseline(nn.Module):
    """Hybrid 1D convolution + LSTM baseline, per-zone independent (no
    graph structure), matching Paper 2's hybrid-architecture pattern but
    without any spatial mechanism, to separate the value of hybrid
    architecture from the value of the graph specifically."""
    def __init__(self, n_hist_features, n_cal_features, hidden_size=32, conv_channels=24):
        super().__init__()
        self.conv1 = nn.Conv1d(n_hist_features, conv_channels, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(conv_channels, conv_channels, kernel_size=3, padding=1)
        self.pool = nn.AvgPool1d(2)
        self.encoder = nn.LSTM(conv_channels, hidden_size, batch_first=True)
        self.cal_fc = nn.Linear(n_cal_features, hidden_size)
        self.decoder = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.out = nn.Linear(hidden_size, 1)

    def forward(self, x_hist, x_fut, edge_index=None):
        batch, T, Z, Fh = x_hist.shape
        x_flat = x_hist.permute(0, 2, 1, 3).reshape(batch * Z, T, Fh).transpose(1, 2)
        c = F.relu(self.conv1(x_flat))
        c = self.pool(c)
        c = F.relu(self.conv2(c)).transpose(1, 2)
        _, (h_n, c_n) = self.encoder(c)
        cal_flat = x_fut.permute(0, 2, 1, 3).reshape(batch * Z, x_fut.shape[1], -1)
        cal_emb = torch.relu(self.cal_fc(cal_flat))
        dec_out, _ = self.decoder(cal_emb, (h_n, c_n))
        pred = self.out(dec_out).squeeze(-1)
        pred = pred.reshape(batch, Z, x_fut.shape[1]).permute(0, 2, 1)
        return pred


def physics_reference_estimate(x_fut_ghi, x_fut_tamb, hargreaves_coeffs=None):
    """Placeholder hook: the actual physics reference is precomputed in the
    training script directly from the known Hargreaves/pump-power/cooling
    equations applied to the forecast window's own weather covariates, and
    passed to the training loop as a precomputed tensor rather than
    recomputed inside the model (see train_pignn.py)."""
    raise NotImplementedError("physics reference is precomputed in the training script")
