# -*- coding: utf-8 -*-
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

OUT = "/home/claude/work/equations"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Serif", "mathtext.fontset": "cm"})

# (id, latex, short description used only for our own bookkeeping)
equations = [
 (1,  r"$\phi(B)(1-B)^d y_t = \theta(B)\varepsilon_t$", "ARIMA(p,d,q) general form"),
 (2,  r"$\nabla y_t = y_t - y_{t-1} = (1-B)y_t$", "First-difference / backshift operator"),
 (3,  r"$y_t = c + \sum_{i=1}^{p}\phi_i\, y_{t-i} + \varepsilon_t$", "Autoregressive AR(p) component"),
 (4,  r"$y_t = \mu + \varepsilon_t + \sum_{j=1}^{q}\theta_j\, \varepsilon_{t-j}$", "Moving-average MA(q) component"),
 (5,  r"$l_t = \alpha\, y_t + (1-\alpha)(l_{t-1}+b_{t-1})$", "Holt-Winters (ETS) level update"),
 (6,  r"$b_t = \beta^{*}(l_t - l_{t-1}) + (1-\beta^{*})\,b_{t-1}$", "Holt-Winters (ETS) trend update"),
 (7,  r"$\hat y_{t+h|t} = l_t + \left(\sum_{i=1}^{h}\phi^{i}\right) b_t$", "Damped-trend ETS forecast, horizon h"),
 (8,  r"$\hat f(x) = \frac{1}{B}\sum_{b=1}^{B} T_b(x)$", "Random Forest ensemble prediction"),
 (9,  r"$\Delta = \mathrm{Var}(S) - \left(\frac{|S_L|}{|S|}\mathrm{Var}(S_L) + \frac{|S_R|}{|S|}\mathrm{Var}(S_R)\right)$", "Regression-tree variance-reduction split criterion"),
 (10, r"$\mathcal{L}(\phi) = \sum_{i=1}^{n} l(y_i,\hat y_i) + \sum_{k=1}^{K}\Omega(f_k)$", "XGBoost regularised objective function"),
 (11, r"$\Omega(f) = \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^{2}$", "XGBoost tree-complexity regularisation term"),
 (12, r"$F_m(x) = F_{m-1}(x) + \eta\, h_m(x)$", "Additive gradient-boosting update"),
 (13, r"$L_{\varepsilon}(y,\hat y) = \max\!\left(0,\, |y-\hat y| - \varepsilon\right)$", "SVR $\\varepsilon$-insensitive loss"),
 (14, r"$K(x,x') = \exp\left(-\gamma \|x-x'\|^{2}\right)$", "Radial basis function (RBF) kernel"),
 (15, r"$f_t = \sigma\left(W_f\,[h_{t-1},x_t] + b_f\right)$", "LSTM forget gate"),
 (16, r"$i_t = \sigma\left(W_i\,[h_{t-1},x_t] + b_i\right)$", "LSTM input gate"),
 (17, r"$\tilde C_t = \tanh\left(W_C\,[h_{t-1},x_t] + b_C\right)$", "LSTM candidate cell state"),
 (18, r"$C_t = f_t \odot C_{t-1} + i_t \odot \tilde C_t$", "LSTM cell-state update"),
 (19, r"$o_t = \sigma\left(W_o\,[h_{t-1},x_t] + b_o\right)$", "LSTM output gate"),
 (20, r"$h_t = o_t \odot \tanh(C_t)$", "LSTM hidden-state output"),
 (21, r"$z_t = \sigma\left(W_z\,[h_{t-1},x_t]\right)$", "GRU update gate"),
 (22, r"$r_t = \sigma\left(W_r\,[h_{t-1},x_t]\right)$", "GRU reset gate"),
 (23, r"$\tilde h_t = \tanh\left(W\,[r_t \odot h_{t-1},\, x_t]\right)$", "GRU candidate activation"),
 (24, r"$h_t = (1-z_t)\odot h_{t-1} + z_t \odot \tilde h_t$", "GRU hidden-state update"),
 (25, r"$y_t = L_t + N_t$", "Hybrid model decomposition (linear + nonlinear)"),
 (26, r"$\hat y_t = \hat L_t + \hat N_t\,,\qquad \hat N_t = \mathrm{LSTM}(N_{t-1},\dots,N_{t-k})$", "Hybrid ARIMA-LSTM combined forecast"),
 (27, r"$\hat y_t = \sum_{m=1}^{M} w_m\, f_m(x_t) + b$", "Stacking-ensemble meta-model"),
 (28, r"$\mathrm{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2$", "Mean squared error (training loss)"),
 (29, r"$\mathrm{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}$", "Root mean squared error"),
 (30, r"$\mathrm{MAE} = \frac{1}{n}\sum_{i=1}^{n}\left|y_i-\hat y_i\right|$", "Mean absolute error"),
 (31, r"$\mathrm{MAPE} = \frac{100\%}{n}\sum_{i=1}^{n}\left|\frac{y_i-\hat y_i}{y_i}\right|$", "Mean absolute percentage error"),
 (32, r"$R^{2} = 1 - \frac{\sum_i (y_i-\hat y_i)^2}{\sum_i (y_i-\bar y)^2}$", "Coefficient of determination"),
 (33, r"$x' = \frac{x-\min(x)}{\max(x)-\min(x)}$", "Min-max normalisation"),
 (34, r"$\sigma(x) = \frac{1}{1+e^{-x}}$", "Logistic sigmoid activation"),
 (35, r"$\mathrm{CAGR} = \left(\frac{V_f}{V_i}\right)^{1/n} - 1$", "Compound annual growth rate"),
 (36, r"$y(t) = \frac{K}{1+e^{-r(t-t_0)}}$", "Logistic technology-diffusion growth curve"),
]

for eid, tex, desc in equations:
    fig = plt.figure(figsize=(7.5, 0.85))
    fig.text(0.02, 0.5, tex, fontsize=17, ha="left", va="center", color="#111111")
    fig.savefig(f"{OUT}/eq{eid:02d}.png", dpi=300, bbox_inches="tight", pad_inches=0.06, transparent=True)
    plt.close(fig)

print(f"Rendered {len(equations)} equations to {OUT}/")
import json
with open(f"{OUT}/equations_manifest.json", "w") as f:
    json.dump([{"id": e[0], "latex": e[1], "desc": e[2]} for e in equations], f, indent=2)
