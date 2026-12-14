import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

torch.manual_seed(0)

# data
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

# encoder and decoder
def soft_threshold(x, delta):
    # S_delta(x) = sign(x) * max(|x| - delta, 0)           (Eq. 16)
    return torch.sign(x) * torch.relu(torch.abs(x) - delta)

class UnrolledAE(nn.Module):
    def __init__(self, channels=(6, 16, 32, 32, 10), K=4):
        super().__init__()
        self.L = len(channels) - 1        # number of layers L = 4    (Eq. 7)
        self.K = K                        # number of iterations K = 4
        self.D = nn.ParameterList()       # dictionaries           (Eq. 7)
        self.rho = nn.ParameterList()     # sets step sizes lambda_l   (Eq. 16)
        self.alpha = nn.ParameterList()   # sparsity weights alpha_l  (Eq. 8)
        for l in range(self.L):
            c_in, c_out = channels[l], channels[l + 1]
            self.D.append(nn.Parameter(torch.randn(c_out, c_in, 4)))
            self.rho.append(nn.Parameter(torch.tensor([2.0])))
            self.alpha.append(nn.Parameter(0.01 * torch.ones(1, c_out, 1)))

    def atoms(self, l):
        # each atom scaled to length 1
        w = self.D[l]
        return w / w.flatten(1).norm(dim=1)[:, None, None]

    def Dt(self, x, l):
        return F.conv1d(x, self.atoms(l), stride=2, padding=1)

    def Dv(self, v, l):
        # D_l v : from layer l back down to layer l-1
        return F.conv_transpose1d(v, self.atoms(l), stride=2, padding=1)

    def lipschitz(self, l, n):
        # largest eigenvalue of D_l^T D_l (power iteration)
        u = torch.ones(1, self.D[l].shape[0], n)
        with torch.no_grad():
            for _ in range(20):
                u = self.Dt(self.Dv(u, l), l)
                u = u / u.norm()
        return self.Dt(self.Dv(u, l), l).norm()

    def encode(self, y):
        # lambda_l = sigmoid(rho_l) / Lip_l
        lam = [torch.sigmoid(self.rho[l]) / self.lipschitz(l, y.shape[-1] // 2 ** (l + 1)) for l in range(self.L)]
        # threshold delta_l = alpha_l * lambda_l                    (Eq. 16)
        delta = [torch.abs(self.alpha[l]) * lam[l] for l in range(self.L)]

        v = [y]
        for l in range(self.L):
            v.append(soft_threshold(lam[l] * self.Dt(v[l], l), delta[l]))

        for k in range(self.K):
            new = [y]
            for l in range(self.L):
                v_l = v[l + 1]
                Wv = v_l - lam[l] * self.Dt(self.Dv(v_l, l), l)
                new.append(soft_threshold(Wv + lam[l] * self.Dt(new[l], l), delta[l]))   # Eq. 16
            v = new

        return v[-1]

    def decode(self, v):
        x = v
        for l in reversed(range(self.L)):
            x = self.Dv(x, l)
        return x

    def forward(self, y):
        v = self.encode(y)
        y_hat = self.decode(v)
        return y_hat, v

# memory module
def hard_shrink(w, sigma, eps=1e-12):
    # (Eq. 20)
    return torch.relu(w - sigma) * w / (torch.abs(w - sigma) + eps)

class Memory(nn.Module):
    def __init__(self, n_items=50, dim=20, sigma=0.0025):
        super().__init__()
        self.M = nn.Parameter(torch.empty(n_items, dim).uniform_(-1 / dim ** 0.5, 1 / dim ** 0.5))   # memory matrix
        self.sigma = sigma                                  # shrinkage threshold (Eq. 19)

    def forward(self, v):
        cs = F.normalize(v, dim=1) @ F.normalize(self.M, dim=1).t()   # cosine similarity (Eq. 17)
        w = torch.softmax(cs, dim=1)                                   # (Eq. 18)
        w = hard_shrink(w, self.sigma)                                 # (Eq. 20)
        w = w / (w.sum(dim=1, keepdim=True) + 1e-12)
        v_hat = w @ self.M                                             # (Eq. 21)
        return v_hat, w

def entropy_loss(w):
    # (Eq. 22)
    return (-(w * torch.log(w + 1e-12)).sum(dim=1)).mean()

class MemoryAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.ae = UnrolledAE()
        self.memory = Memory()

    def forward(self, y):
        v = self.ae.encode(y)
        v_flat = v.reshape(len(v), -1)
        v_hat_flat, w = self.memory(v_flat)
        v_hat = v_hat_flat.reshape(v.shape)
        y_hat = self.ae.decode(v_hat)
        return y_hat, v_hat, w

model = MemoryAE()
Xtr = torch.from_numpy(X_train)
y_hat, v_hat, w = model(Xtr[:5])
print("input:", Xtr[:5].shape, " v_hat:", v_hat.shape, " weights w:", w.shape, " output:", y_hat.shape)

# training
eta1 = 1e-4       # (Eq. 28)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
epochs = 100
batch = 64

for epoch in range(epochs):
    model.train()
    order = torch.randperm(len(Xtr))
    total = 0.0
    for i in range(0, len(Xtr), batch):
        y = Xtr[order[i:i + batch]]
        y_hat, v_hat, w = model(y)
        loss = ((y - y_hat) ** 2).mean() + eta1 * entropy_loss(w)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
    if epoch % 10 == 0 or epoch == epochs - 1:
        print(f"epoch {epoch:3d}   loss {total / len(Xtr):.4f}")

# fault detection
def score(model, X):
    model.eval()
    with torch.no_grad():
        Xt = torch.from_numpy(X)
        X_hat, _, _ = model(Xt)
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

# inside the memory
with torch.no_grad():
    v_val = model.ae.encode(torch.from_numpy(X_val))
    _, _, w_val = model(torch.from_numpy(X_val))
print("largest |v| from the encoder:", round(v_val.abs().max().item(), 3))
print("biggest memory weight per window (average):", round(w_val.max(dim=1).values.mean().item(), 3))
print("lambda * Lip per layer:", [round(torch.sigmoid(p).item(), 3) for p in model.ae.rho])
print("memory items used per window (average):", round((1 / (w_val ** 2).sum(dim=1)).mean().item(), 1), "of", w_val.shape[1])

t = np.arange(W, 401)
plt.figure(figsize=(9, 3.5))
plt.plot(t, J_test, "r", label="J_rec (Eq. 29)")
plt.axhline(threshold, color="k", linestyle="--", label="threshold (Eq. 31)")
plt.axvline(200, color="gray", linestyle=":", label="fault starts")
plt.xlabel("time step (end of window)")
plt.ylabel("J_rec")
plt.legend()
plt.tight_layout()
plt.show()