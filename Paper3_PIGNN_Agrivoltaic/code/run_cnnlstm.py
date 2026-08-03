import numpy as np
import torch
from setup_common import *
from models3 import CNNLSTMBaseline

print("Training CNN-LSTM hybrid baseline (no graph)...")
train_loader = make_loader(idx_train, batch_size=96, shuffle=True)
val_loader = make_loader(idx_val, batch_size=96)
test_loader = make_loader(idx_test, batch_size=96)

cnnlstm = CNNLSTMBaseline(7, 7, hidden_size=24, conv_channels=16)
cnnlstm, vloss = train_model(cnnlstm, train_loader, val_loader, is_gnn=False, use_physics=False,
                              epochs=15, patience=3)
cnnlstm.eval()
preds = []
with torch.no_grad():
    for xh, xf, y in test_loader:
        preds.append(cnnlstm(xh, xf).numpy())
pred = denorm_y(np.concatenate(preds, axis=0))

np.savez("result_cnnlstm.npz", pred=pred, y_test=y_test_actual)
print("CNN-LSTM done. RMSE:", np.sqrt(np.mean((pred - y_test_actual) ** 2)))
