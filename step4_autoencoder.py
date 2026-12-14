import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn

torch.manual_seed(0)

# --- DATA
d = sio.loadmat("data/CSTH_Data.mat")
train_raw = d["TrainData"].T
test_raw = d["TestData"].T

train_part = train_raw[0:1400]
val_part = train_raw[1400:1700]
mean = train_part.mean(axis=0)
std = train_part.std(axis=0)
train_z = (train_part - mean) / std
val_z = (val_part - mean) / std
test_z = (test_raw - mean) / std

def make_windows(data, size):
    windows = []
    for start in range(len(data) - size + 1):
        piece = data[start:start + size]
        windows.append(piece.T)
    return np.array(windows, dtype=np.float32)

W = 32
X_train = make_windows(train_z, W)
X_val = make_windows(val_z, W)
X_test = make_windows(test_z, W)
test_labels = np.array([0] * 200 + [1] * 200)
y_test = test_labels[W - 1:]

# model
class AutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(6, 16, kernel_size=4, stride=2, padding=1),    # 32 -> 16 time steps
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=4, stride=2, padding=1),   # 16 -> 8
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=4, stride=2, padding=1),   # 8 -> 4
            nn.ReLU(),
            nn.Conv1d(32, 10, kernel_size=4, stride=2, padding=1),   # 4 -> 2
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(10, 32, kernel_size=4, stride=2, padding=1),   # 2 -> 4
            nn.ReLU(),
            nn.ConvTranspose1d(32, 32, kernel_size=4, stride=2, padding=1),   # 4 -> 8
            nn.ReLU(),
            nn.ConvTranspose1d(32, 16, kernel_size=4, stride=2, padding=1),   # 8 -> 16
            nn.ReLU(),
            nn.ConvTranspose1d(16, 6, kernel_size=4, stride=2, padding=1),    # 16 -> 32
        )

    def forward(self, y):
        v = self.encoder(y)        
        y_hat = self.decoder(v)      
        return y_hat, v

model = AutoEncoder()
Xtr = torch.from_numpy(X_train)
y_hat, v = model(Xtr[:5])
print("input:", Xtr[:5].shape, " code v:", v.shape, " output:", y_hat.shape)

# training
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
epochs = 100
batch = 64

for epoch in range(epochs):
    model.train()
    order = torch.randperm(len(Xtr))
    total = 0.0
    for i in range(0, len(Xtr), batch):
        y = Xtr[order[i:i + batch]]
        y_hat, _ = model(y)
        loss = ((y - y_hat) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
    if epoch % 10 == 0 or epoch == epochs - 1:
        print(f"epoch {epoch:3d}   loss {total / len(Xtr):.4f}")


        # fault detection
import matplotlib.pyplot as plt

def score(model, X):
    model.eval()
    with torch.no_grad():
        Xt = torch.from_numpy(X)
        X_hat, _ = model(Xt)
        J = torch.sqrt(((Xt - X_hat) ** 2).sum(dim=(1, 2)))
    return J.numpy()

J_val = score(model, X_val)
threshold = J_val.max()
print("threshold:", round(float(threshold), 3))

J_test = score(model, X_test)
alarm = (J_test > threshold).astype(int)

TP = ((alarm == 1) & (y_test == 1)).sum()
FN = ((alarm == 0) & (y_test == 1)).sum()
FP = ((alarm == 1) & (y_test == 0)).sum()
TN = ((alarm == 0) & (y_test == 0)).sum()
FDR = TP / (TP + FN)
FAR = FP / (FP + TN)
print(f"TP={TP}  FN={FN}  FP={FP}  TN={TN}")
print(f"FDR = {FDR:.3f}   (share of fault windows caught)")
print(f"FAR = {FAR:.3f}   (share of normal windows wrongly alarmed)")

t = np.arange(W, 401)
plt.figure(figsize=(9, 3.5))
plt.plot(t, J_test, "r", label="J_rec (reconstruction error)")
plt.axhline(threshold, color="k", linestyle="--", label="threshold")
plt.axvline(200, color="gray", linestyle=":", label="fault starts")
plt.xlabel("time step (end of window)")
plt.ylabel("J_rec")
plt.legend()
plt.tight_layout()
plt.show()