import numpy as np
import torch
import sys, os
sys.path.insert(0, "/home/claude/paper3")
from setup_common import (adj_norm, idx_train, idx_val, idx_test,
                           y_mean, y_std, denorm_y, make_loader, train_model,
                           physics_reference_for_batch, y_test_actual)
from models3 import PIGNN

seed = int(sys.argv[1])
which = sys.argv[2]

torch.manual_seed(seed); np.random.seed(seed)
test_loader = make_loader(idx_test, batch_size=96)

if which == "pignn":
    phys_ref_train = physics_reference_for_batch(idx_train)
    phys_ref_val = physics_reference_for_batch(idx_val)
    phys_ref_train_n = (phys_ref_train - y_mean) / y_std
    phys_ref_val_n = (phys_ref_val - y_mean) / y_std
    train_loader = make_loader(idx_train, phys_ref_n=phys_ref_train_n, batch_size=96, shuffle=True)
    val_loader = make_loader(idx_val, phys_ref_n=phys_ref_val_n, batch_size=96)
    model = PIGNN(7, 7, n_zones=20, hidden_size=24, gat_dim=16)
    model, _ = train_model(model, train_loader, val_loader, is_gnn=True, use_physics=True,
                            lambda_phys=0.3, epochs=15, patience=3)
else:
    train_loader = make_loader(idx_train, batch_size=96, shuffle=True)
    val_loader = make_loader(idx_val, batch_size=96)
    model = PIGNN(7, 7, n_zones=20, hidden_size=24, gat_dim=16)
    model, _ = train_model(model, train_loader, val_loader, is_gnn=True, use_physics=False,
                            epochs=15, patience=3)

model.eval()
preds = []
with torch.no_grad():
    for xh, xf, y in test_loader:
        preds.append(model(xh, xf, adj_norm).numpy())
pred = denorm_y(np.concatenate(preds, axis=0))
rmse = np.sqrt(np.mean((pred - y_test_actual) ** 2))
print(f"RESULT seed={seed} which={which} rmse={rmse:.4f}")

out_path = "/home/claude/paper3_multiseed_raw.csv"
import csv
write_header = not os.path.exists(out_path)
with open(out_path, "a", newline="") as f:
    w = csv.writer(f)
    if write_header:
        w.writerow(["seed", "which", "rmse"])
    w.writerow([seed, which, rmse])
