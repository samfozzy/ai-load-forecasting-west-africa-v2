import numpy as np
import torch
from setup_common import *
from models3 import PIGNN

idx_train_strat = idx_train[::4]
n_strat = len(idx_train_strat)
print(f"Stratified data-scarcity test: {n_strat} of {len(idx_train)} training days, full seasonal spread")

phys_ref_train_s = physics_reference_for_batch(idx_train_strat)
phys_ref_val = physics_reference_for_batch(idx_val)
phys_ref_train_s_n = (phys_ref_train_s - y_mean) / y_std
phys_ref_val_n = (phys_ref_val - y_mean) / y_std

train_loader_phys = make_loader(idx_train_strat, phys_ref_n=phys_ref_train_s_n, batch_size=32, shuffle=True)
train_loader_plain = make_loader(idx_train_strat, batch_size=32, shuffle=True)
val_loader_phys = make_loader(idx_val, phys_ref_n=phys_ref_val_n, batch_size=96)
val_loader_plain = make_loader(idx_val, batch_size=96)
test_loader = make_loader(idx_test, batch_size=96)

print("\nTraining PI-GNN, stratified scarce data...")
pignn_st = PIGNN(7, 7, n_zones=20, hidden_size=24, gat_dim=16)
pignn_st, _ = train_model(pignn_st, train_loader_phys, val_loader_phys, is_gnn=True, use_physics=True,
                           lambda_phys=0.3, epochs=15, patience=3)
pignn_st.eval()
preds = []
with torch.no_grad():
    for xh, xf, y in test_loader:
        preds.append(pignn_st(xh, xf, adj_norm).numpy())
pred_pignn_st = denorm_y(np.concatenate(preds, axis=0))
rmse_pignn_st = np.sqrt(np.mean((pred_pignn_st - y_test_actual) ** 2))
print("PI-GNN (stratified scarce) RMSE:", rmse_pignn_st)

print("\nTraining GNN-ablation, stratified scarce data...")
gnn_abl_st = PIGNN(7, 7, n_zones=20, hidden_size=24, gat_dim=16)
gnn_abl_st, _ = train_model(gnn_abl_st, train_loader_plain, val_loader_plain, is_gnn=True, use_physics=False,
                             epochs=15, patience=3)
gnn_abl_st.eval()
preds = []
with torch.no_grad():
    for xh, xf, y in test_loader:
        preds.append(gnn_abl_st(xh, xf, adj_norm).numpy())
pred_gnn_abl_st = denorm_y(np.concatenate(preds, axis=0))
rmse_gnn_abl_st = np.sqrt(np.mean((pred_gnn_abl_st - y_test_actual) ** 2))
print("GNN-ablation (stratified scarce) RMSE:", rmse_gnn_abl_st)

np.savez("result_data_scarcity_stratified.npz", pred_pignn_st=pred_pignn_st, pred_gnn_abl_st=pred_gnn_abl_st,
         y_test=y_test_actual, n_strat=n_strat,
         rmse_pignn_st=rmse_pignn_st, rmse_gnn_abl_st=rmse_gnn_abl_st)
print(f"\nChange from physics loss, stratified scarcity: {(1 - rmse_pignn_st/rmse_gnn_abl_st)*100:.1f}%")
