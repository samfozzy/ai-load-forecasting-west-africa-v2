"""
Multi-seed robustness check for Paper 3's central full-data finding:
PI-GNN vs GNN-ablation (Table 1: near-tie, 0.0674 vs 0.0673 RMSE at the
original seed 11). Retrained under 2 additional seeds (3 total) given the
higher per-model training cost in this paper's graph neural network
pipeline relative to Papers 1-2.
"""
import numpy as np
import torch
import sys
sys.path.insert(0, "/home/claude/paper3")
from setup_common import (adj_norm, idx_train, idx_val, idx_test,
                           y_mean, y_std, denorm_y, make_loader, train_model,
                           physics_reference_for_batch, y_test_actual)
from models3 import PIGNN

if len(sys.argv) > 1:
    SEEDS = [int(s) for s in sys.argv[1:]]
else:
    SEEDS = [11, 7, 202]
print("Running seeds:", SEEDS)

results_pignn = []
results_abl = []

for seed in SEEDS:
    print(f"\n=== Seed {seed} ===")
    torch.manual_seed(seed); np.random.seed(seed)

    phys_ref_train = physics_reference_for_batch(idx_train)
    phys_ref_val = physics_reference_for_batch(idx_val)
    phys_ref_train_n = (phys_ref_train - y_mean) / y_std
    phys_ref_val_n = (phys_ref_val - y_mean) / y_std
    train_loader_phys = make_loader(idx_train, phys_ref_n=phys_ref_train_n, batch_size=96, shuffle=True)
    val_loader_phys = make_loader(idx_val, phys_ref_n=phys_ref_val_n, batch_size=96)
    train_loader_plain = make_loader(idx_train, batch_size=96, shuffle=True)
    val_loader_plain = make_loader(idx_val, batch_size=96)
    test_loader = make_loader(idx_test, batch_size=96)

    pignn = PIGNN(7, 7, n_zones=20, hidden_size=24, gat_dim=16)
    pignn, _ = train_model(pignn, train_loader_phys, val_loader_phys, is_gnn=True, use_physics=True,
                            lambda_phys=0.3, epochs=15, patience=3)
    pignn.eval()
    preds = []
    with torch.no_grad():
        for xh, xf, y in test_loader:
            preds.append(pignn(xh, xf, adj_norm).numpy())
    pred_pignn = denorm_y(np.concatenate(preds, axis=0))
    rmse_pignn = np.sqrt(np.mean((pred_pignn - y_test_actual) ** 2))
    print(f"  PI-GNN RMSE: {rmse_pignn:.4f}")
    results_pignn.append(rmse_pignn)

    torch.manual_seed(seed); np.random.seed(seed)
    gnn_abl = PIGNN(7, 7, n_zones=20, hidden_size=24, gat_dim=16)
    gnn_abl, _ = train_model(gnn_abl, train_loader_plain, val_loader_plain, is_gnn=True, use_physics=False,
                              epochs=15, patience=3)
    gnn_abl.eval()
    preds = []
    with torch.no_grad():
        for xh, xf, y in test_loader:
            preds.append(gnn_abl(xh, xf, adj_norm).numpy())
    pred_abl = denorm_y(np.concatenate(preds, axis=0))
    rmse_abl = np.sqrt(np.mean((pred_abl - y_test_actual) ** 2))
    print(f"  GNN-ablation RMSE: {rmse_abl:.4f}")
    results_abl.append(rmse_abl)

results_pignn_arr = np.array(results_pignn)
results_abl_arr = np.array(results_abl)

out_path = "/home/claude/paper3_multiseed_results.npz"
import os
if os.path.exists(out_path):
    prev = np.load(out_path)
    all_seeds = np.concatenate([prev["seeds"], np.array(SEEDS)])
    all_pignn = np.concatenate([prev["rmse_pignn"], results_pignn_arr])
    all_abl = np.concatenate([prev["rmse_abl"], results_abl_arr])
else:
    all_seeds, all_pignn, all_abl = np.array(SEEDS), results_pignn_arr, results_abl_arr
_, uidx = np.unique(all_seeds, return_index=True)
all_seeds, all_pignn, all_abl = all_seeds[uidx], all_pignn[uidx], all_abl[uidx]

print(f"\n=== Cumulative summary ({len(all_seeds)} seeds: {list(all_seeds)}) ===")
print(f"PI-GNN RMSE:       {all_pignn.mean():.4f}" + (f" +/- {all_pignn.std(ddof=1):.4f}" if len(all_seeds)>1 else ""))
print(f"GNN-ablation RMSE: {all_abl.mean():.4f}" + (f" +/- {all_abl.std(ddof=1):.4f}" if len(all_seeds)>1 else ""))
wins = (all_pignn < all_abl).sum()
print(f"PI-GNN beats GNN-ablation in {wins}/{len(all_seeds)} seeds")

np.savez(out_path, seeds=all_seeds, rmse_pignn=all_pignn, rmse_abl=all_abl)
print("Saved.")
