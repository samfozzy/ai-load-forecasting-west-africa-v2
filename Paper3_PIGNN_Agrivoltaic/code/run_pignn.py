import numpy as np
import torch
from setup_common import *
from models3 import PIGNN

print("Training PI-GNN (physics-informed)...")
phys_ref_train = physics_reference_for_batch(idx_train)
phys_ref_val = physics_reference_for_batch(idx_val)
phys_ref_train_n = (phys_ref_train - y_mean) / y_std
phys_ref_val_n = (phys_ref_val - y_mean) / y_std

train_loader = make_loader(idx_train, phys_ref_n=phys_ref_train_n, batch_size=96, shuffle=True)
val_loader = make_loader(idx_val, phys_ref_n=phys_ref_val_n, batch_size=96)
test_loader = make_loader(idx_test, batch_size=96)

pignn = PIGNN(7, 7, n_zones=20, hidden_size=24, gat_dim=16)
pignn, vloss = train_model(pignn, train_loader, val_loader, is_gnn=True, use_physics=True,
                            lambda_phys=0.3, epochs=15, patience=3)
pignn.eval()
preds, gates = [], []
with torch.no_grad():
    for xh, xf, y in test_loader:
        p, g = pignn(xh, xf, adj_norm, return_gates=True)
        preds.append(p.numpy())
        gates.append(g.numpy())
pred = denorm_y(np.concatenate(preds, axis=0))
gate_avg = np.concatenate(gates, axis=0).mean(axis=0)  # (20,) avg self-vs-neighbor gate per zone

phys_ref_test = physics_reference_for_batch(idx_test)
np.savez("result_pignn.npz", pred=pred, y_test=y_test_actual, phys_ref_test=phys_ref_test, gate_avg=gate_avg)
print("PI-GNN done. RMSE:", np.sqrt(np.mean((pred - y_test_actual) ** 2)))
