import numpy as np
import torch
from setup_common import *
from models3 import PIGNN

# Use only the most recent 25% of the training set, simulating a newly
# commissioned facility with limited operating history -- exactly the
# data-scarce condition this pipeline's papers are framed around.
n_train_full = len(idx_train)
n_scarce = max(int(n_train_full * 0.25), 40)
idx_train_scarce = idx_train[-n_scarce:]
print(f"Data-scarcity test: using {n_scarce} of {n_train_full} training days ({n_scarce/n_train_full*100:.0f}%)")

phys_ref_train_s = physics_reference_for_batch(idx_train_scarce)
phys_ref_val = physics_reference_for_batch(idx_val)
phys_ref_train_s_n = (phys_ref_train_s - y_mean) / y_std
phys_ref_val_n = (phys_ref_val - y_mean) / y_std

train_loader_phys = make_loader(idx_train_scarce, phys_ref_n=phys_ref_train_s_n, batch_size=32, shuffle=True)
train_loader_plain = make_loader(idx_train_scarce, batch_size=32, shuffle=True)
val_loader_phys = make_loader(idx_val, phys_ref_n=phys_ref_val_n, batch_size=96)
val_loader_plain = make_loader(idx_val, batch_size=96)
test_loader = make_loader(idx_test, batch_size=96)

print("\nTraining PI-GNN under data scarcity...")
pignn_s = PIGNN(7, 7, n_zones=20, hidden_size=24, gat_dim=16)
pignn_s, _ = train_model(pignn_s, train_loader_phys, val_loader_phys, is_gnn=True, use_physics=True,
                          lambda_phys=0.3, epochs=15, patience=3)
pignn_s.eval()
preds = []
with torch.no_grad():
    for xh, xf, y in test_loader:
        preds.append(pignn_s(xh, xf, adj_norm).numpy())
pred_pignn_s = denorm_y(np.concatenate(preds, axis=0))
rmse_pignn_s = np.sqrt(np.mean((pred_pignn_s - y_test_actual) ** 2))
print("PI-GNN (data-scarce) RMSE:", rmse_pignn_s)

print("\nTraining GNN-ablation under data scarcity...")
gnn_abl_s = PIGNN(7, 7, n_zones=20, hidden_size=24, gat_dim=16)
gnn_abl_s, _ = train_model(gnn_abl_s, train_loader_plain, val_loader_plain, is_gnn=True, use_physics=False,
                            epochs=15, patience=3)
gnn_abl_s.eval()
preds = []
with torch.no_grad():
    for xh, xf, y in test_loader:
        preds.append(gnn_abl_s(xh, xf, adj_norm).numpy())
pred_gnn_abl_s = denorm_y(np.concatenate(preds, axis=0))
rmse_gnn_abl_s = np.sqrt(np.mean((pred_gnn_abl_s - y_test_actual) ** 2))
print("GNN-ablation (data-scarce) RMSE:", rmse_gnn_abl_s)

np.savez("result_data_scarcity.npz", pred_pignn_s=pred_pignn_s, pred_gnn_abl_s=pred_gnn_abl_s,
         y_test=y_test_actual, n_scarce=n_scarce, n_train_full=n_train_full,
         rmse_pignn_s=rmse_pignn_s, rmse_gnn_abl_s=rmse_gnn_abl_s)
print(f"\nImprovement from physics loss under scarcity: {(1 - rmse_pignn_s/rmse_gnn_abl_s)*100:.1f}%")
