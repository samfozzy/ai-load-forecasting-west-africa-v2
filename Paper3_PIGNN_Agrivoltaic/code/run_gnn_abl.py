import numpy as np
import torch
from setup_common import *
from models3 import PIGNN

print("Training GNN-ablation (no physics loss)...")
train_loader = make_loader(idx_train, batch_size=96, shuffle=True)
val_loader = make_loader(idx_val, batch_size=96)
test_loader = make_loader(idx_test, batch_size=96)

gnn_abl = PIGNN(7, 7, n_zones=20, hidden_size=24, gat_dim=16)
gnn_abl, vloss = train_model(gnn_abl, train_loader, val_loader, is_gnn=True, use_physics=False,
                              epochs=15, patience=3)
gnn_abl.eval()
preds = []
with torch.no_grad():
    for xh, xf, y in test_loader:
        preds.append(gnn_abl(xh, xf, adj_norm).numpy())
pred = denorm_y(np.concatenate(preds, axis=0))

np.savez("result_gnn_abl.npz", pred=pred, y_test=y_test_actual)
print("GNN-ablation done. RMSE:", np.sqrt(np.mean((pred - y_test_actual) ** 2)))
