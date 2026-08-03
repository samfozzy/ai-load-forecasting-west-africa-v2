import numpy as np
import torch
from setup_common import *
from models3 import LSTMBaseline

print("Training LSTM baseline (no graph)...")
train_loader = make_loader(idx_train, batch_size=96, shuffle=True)
val_loader = make_loader(idx_val, batch_size=96)
test_loader = make_loader(idx_test, batch_size=96)

lstm = LSTMBaseline(7, 7, hidden_size=24)
lstm, vloss = train_model(lstm, train_loader, val_loader, is_gnn=False, use_physics=False,
                           epochs=15, patience=3)
lstm.eval()
preds = []
with torch.no_grad():
    for xh, xf, y in test_loader:
        preds.append(lstm(xh, xf).numpy())
pred = denorm_y(np.concatenate(preds, axis=0))

np.savez("result_lstm.npz", pred=pred, y_test=y_test_actual)
print("LSTM done. RMSE:", np.sqrt(np.mean((pred - y_test_actual) ** 2)))
