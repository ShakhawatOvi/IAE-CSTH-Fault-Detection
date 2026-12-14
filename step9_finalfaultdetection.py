import time
import os
import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import itertools
import math
from sklearn.decomposition import MiniBatchDictionaryLearning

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

# centre c (Deep SVDD)
with torch.no_grad():
    _, v_hat_all, _ = model(Xtr)
    c = v_hat_all.reshape(len(Xtr), -1).mean(dim=0)
print("centre c (first 5 of 20):", c[:5].numpy().round(4))

# training
eta1 = 1e-4       # (Eq. 28)
eta2 = 1e-4       # (Eq. 28)
gamma = 1e-5      # (Eq. 24)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
epochs = 100
batch = 64

t0 = time.time()
history = []
for epoch in range(epochs):
    model.train()
    order = torch.randperm(len(Xtr))
    total = 0.0
    for i in range(0, len(Xtr), batch):
        y = Xtr[order[i:i + batch]]
        y_hat, v_hat, w = model(y)
        L_rec = ((y - y_hat) ** 2).sum(dim=(1, 2)).mean()                     # Eq. 27
        L_mem = entropy_loss(w)                                                # Eq. 22
        dist2 = ((v_hat.reshape(len(y), -1) - c) ** 2).sum(dim=1)
        W_norm = sum((Dl ** 2).sum() for Dl in model.ae.D)
        L_svdd = dist2.mean() + gamma / 2 * W_norm                             # Eq. 24
        loss = L_rec + eta1 * L_mem + eta2 * L_svdd                            # Eq. 28
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
    history.append(total / len(Xtr))
    if epoch % 10 == 0 or epoch == epochs - 1:
        print(f"epoch {epoch:3d}   loss {total / len(Xtr):.3f}")
train_time = time.time() - t0

# fault detection
def scores(model, X):
    model.eval()
    with torch.no_grad():
        Xt = torch.from_numpy(X)
        X_hat, v_hat, _ = model(Xt)
        J_rec = torch.sqrt(((Xt - X_hat) ** 2).sum(dim=(1, 2)))                    # Eq. 29
        J_dis = torch.sqrt(((v_hat.reshape(len(Xt), -1) - c) ** 2).sum(dim=1))     # Eq. 30
    return J_rec.numpy(), J_dis.numpy()

def report(name, alarm, y):
    TP = ((alarm == 1) & (y == 1)).sum()
    FN = ((alarm == 0) & (y == 1)).sum()
    FP = ((alarm == 1) & (y == 0)).sum()
    TN = ((alarm == 0) & (y == 0)).sum()
    print(f"{name:14s} FDR = {TP / (TP + FN):.3f}   FAR = {FP / (FP + TN):.3f}   (TP={TP} FN={FN} FP={FP} TN={TN})")

rec_val, dis_val = scores(model, X_val)
th_rec = rec_val.max()                                    # Eq. 31
th_dis = dis_val.max()                                    # Eq. 32
Jr_val = rec_val / th_rec + dis_val / th_dis
th_r = Jr_val.max()
print(f"thresholds: J_rec {th_rec:.3f}   J_dis {th_dis:.4f}   J_r {th_r:.3f}")

rec_test, dis_test = scores(model, X_test)
Jr_test = rec_test / th_rec + dis_test / th_dis           # Eq. 33
report("J_rec alone", (rec_test > th_rec).astype(int), y_test)
report("J_dis alone", (dis_test > th_dis).astype(int), y_test)
report("combined J_r", (Jr_test > th_r).astype(int), y_test)    # Eq. 34

# plot the three scores
t = np.arange(W, 401)
fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
for ax, values, th, name in [(axes[0], rec_test, th_rec, "J_rec (Eq. 29)"),
                             (axes[1], dis_test, th_dis, "J_dis (Eq. 30)"),
                             (axes[2], Jr_test, th_r, "combined J_r (Eq. 33)")]:
    ax.plot(t, values, "r", label=name)
    ax.axhline(th, color="k", linestyle="--", label="threshold")
    ax.axvline(200, color="gray", linestyle=":")
    ax.legend(loc="upper left")
axes[2].set_xlabel("time step (end of window)")
plt.tight_layout()

# SHAP
NAMES = ["x1", "x2", "x3", "x4", "x5", "x6"]

def f(X):
    rec, dis = scores(model, X)
    return rec / th_rec + dis / th_dis

rng = np.random.default_rng(0)
background = X_val[rng.choice(len(X_val), 30, replace=False)]

def value_of(S, x):
    # v(S)                                                  (Eq. 37)
    hybrid = background.copy()
    for j in S:
        hybrid[:, j, :] = x[j, :]
    return f(hybrid).mean()

def shapley(x):
    V = len(NAMES)
    v = {}
    for size in range(V + 1):
        for S in itertools.combinations(range(V), size):
            v[S] = value_of(S, x)
    # Shapley values                                         (Eq. 36)
    phi = np.zeros(V)
    for j in range(V):
        for S in v:
            if j in S:
                continue
            s = len(S)
            weight = math.factorial(s) * math.factorial(V - s - 1) / math.factorial(V)
            S_with_j = tuple(sorted(S + (j,)))
            phi[j] += weight * (v[S_with_j] - v[S])
    return phi, v[()]

fault_windows = np.where(y_test == 1)[0][::2]
all_phi = []
for n, i in enumerate(fault_windows):
    phi, base = shapley(X_test[i])
    all_phi.append(phi)
    if (n + 1) % 20 == 0:
        print(f"SHAP: {n + 1} of {len(fault_windows)} windows done")
all_phi = np.array(all_phi)

# check Eq. 35 on one window
i = fault_windows[50]
phi, base = shapley(X_test[i])
print(f"\nOne fault window: base {base:.3f} + sum of SHAP values {phi.sum():.3f} = {base + phi.sum():.3f}"
      f"   f(x) = {f(X_test[i:i + 1])[0]:.3f}")
for name, p in zip(NAMES, phi):
    print(f"   {name}: {p:+.3f}")

importance = np.abs(all_phi).mean(axis=0)                 # Eq. 38
print("\nGlobal importance (Eq. 38), mean |SHAP value| over 100 fault windows:")
for name, imp in zip(NAMES, importance):
    print(f"   {name}: {imp:.3f}")
print("Most important variable:", NAMES[int(np.argmax(importance))], "  (true faulty variable: x2)")

# plot SHAP
fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.barh(NAMES[::-1], importance[::-1])
ax1.set_xlabel("mean |SHAP value|  (Eq. 38)")
ax1.set_title("Global importance, 100 fault windows")
colors = ["tab:red" if p > 0 else "tab:blue" for p in phi[::-1]]
ax2.barh(NAMES[::-1], phi[::-1], color=colors)
ax2.axvline(0, color="k", linewidth=0.8)
ax2.set_xlabel("SHAP value (push on J_r)")
ax2.set_title(f"One fault window: base {base:.2f} -> J_r {base + phi.sum():.2f}")
plt.tight_layout()

# scenario B: injected fault
hold_part = train_raw[1700:2000]
hold_z = (hold_part - mean) / std

seq_B = hold_z.copy()
seq_B[100:, 4] += np.linspace(0.0, 3.0, 200)       # x5: drift from 0 to 3
seq_B[100:, 5] += 1.5                              # x6: bias of 1.5

X_B = make_windows(seq_B, W)
y_B = np.array([0] * 100 + [1] * 200)[W - 1:]
print("\nScenario B windows:", X_B.shape, "  normal:", (y_B == 0).sum(), "  fault:", (y_B == 1).sum())

def metrics(alarm, y):
    TP = ((alarm == 1) & (y == 1)).sum()
    FN = ((alarm == 0) & (y == 1)).sum()
    FP = ((alarm == 1) & (y == 0)).sum()
    TN = ((alarm == 0) & (y == 0)).sum()
    FDR = TP / (TP + FN)
    FAR = FP / (FP + TN)
    ACC = (TP + TN) / len(y)
    F1 = 2 * TP / (2 * TP + FP + FN)
    onset = np.argmax(y == 1)
    hits = np.where(alarm[onset:] == 1)[0]
    delay = int(hits[0]) if len(hits) else None
    return FDR, FAR, ACC, F1, delay

rec_B, dis_B = scores(model, X_B)
Jr_B = rec_B / th_rec + dis_B / th_dis            # Eq. 33
for title, rec, dis, Jr, y in [("Scenario A (x2 bias)", rec_test, dis_test, Jr_test, y_test),
                               ("Scenario B (x5 drift + x6 bias)", rec_B, dis_B, Jr_B, y_B)]:
    print("\n" + title)
    for name, alarm in [("J_rec alone", rec > th_rec), ("J_dis alone", dis > th_dis),
                        ("combined J_r", Jr > th_r)]:                 # Eq. 34
        FDR, FAR, ACC, F1, delay = metrics(alarm.astype(int), y)
        print(f"   {name:14s} FDR {FDR:.3f}  FAR {FAR:.3f}  ACC {ACC:.3f}  F1 {F1:.3f}  delay {delay}")

# SHAP for scenario B
fault_B = np.where(y_B == 1)[0][::2]
phi_B = []
for n, i in enumerate(fault_B):
    phi_B.append(shapley(X_B[i])[0])
    if (n + 1) % 20 == 0:
        print(f"SHAP B: {n + 1} of {len(fault_B)} windows done")
importance_B = np.abs(np.array(phi_B)).mean(axis=0)  # Eq. 38
print("\nScenario B, global importance (Eq. 38):")
for name, imp in zip(NAMES, importance_B):
    print(f"   {name}: {imp:.3f}")
top2 = np.argsort(importance_B)[::-1][:2]
print("Two most important:", NAMES[top2[0]], NAMES[top2[1]], "  (true faulty variables: x5, x6)")

# plot scenario B
t_B = np.arange(W, 301)
fig3, axes3 = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
for ax, values, th, name in [(axes3[0], rec_B, th_rec, "J_rec (Eq. 29)"),
                             (axes3[1], dis_B, th_dis, "J_dis (Eq. 30)"),
                             (axes3[2], Jr_B, th_r, "combined J_r (Eq. 33)")]:
    ax.plot(t_B, values, "r", label=name)
    ax.axhline(th, color="k", linestyle="--", label="threshold")
    ax.axvline(100, color="gray", linestyle=":")
    ax.legend(loc="upper left")
axes3[0].set_title("Scenario B: x5 drift + x6 bias")
axes3[2].set_xlabel("time step (end of window)")
plt.tight_layout()

fig4 = plt.figure(figsize=(6, 3.5))
plt.barh(NAMES[::-1], importance_B[::-1])
plt.xlabel("mean |SHAP value|  (Eq. 38)")
plt.title("Scenario B: global importance, 100 fault windows")
plt.tight_layout()

# comparison: dictionary learning
t0 = time.time()
dl = MiniBatchDictionaryLearning(n_components=64, alpha=1.0, batch_size=64, max_iter=50,
                                 transform_algorithm="lasso_lars", transform_alpha=1.0, random_state=0)
dl.fit(X_train.reshape(len(X_train), -1))
dl_time = time.time() - t0

def dl_error(X):
    Xf = X.reshape(len(X), -1)
    return np.linalg.norm(Xf - dl.transform(Xf) @ dl.components_, axis=1)

th_dl = dl_error(X_val).max()

# comparison: plain autoencoder
class PlainAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(6, 16, 4, 2, 1), nn.ReLU(),       # 32 -> 16
            nn.Conv1d(16, 32, 4, 2, 1), nn.ReLU(),      # 16 -> 8
            nn.Conv1d(32, 32, 4, 2, 1), nn.ReLU(),      # 8 -> 4
            nn.Conv1d(32, 10, 4, 2, 1))                 # 4 -> 2
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(10, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose1d(32, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose1d(32, 16, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose1d(16, 6, 4, 2, 1))

    def forward(self, y):
        return self.decoder(self.encoder(y))

torch.manual_seed(0)
plain = PlainAE()
opt_plain = torch.optim.Adam(plain.parameters(), lr=1e-3)
t0 = time.time()
for epoch in range(epochs):
    plain.train()
    order = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), batch):
        y = Xtr[order[i:i + batch]]
        loss = ((y - plain(y)) ** 2).sum(dim=(1, 2)).mean()   # Eq. 27
        opt_plain.zero_grad()
        loss.backward()
        opt_plain.step()
plain_time = time.time() - t0

def plain_score(X):
    plain.eval()
    with torch.no_grad():
        Xt = torch.from_numpy(X)
        return torch.sqrt(((Xt - plain(Xt)) ** 2).sum(dim=(1, 2))).numpy()   # Eq. 29

th_plain = plain_score(X_val).max()

# comparison table
methods = {
    "Dictionary learning": ((dl_error(X_test) > th_dl).astype(int),
                            (dl_error(X_B) > th_dl).astype(int), dl_time),
    "Plain AE": ((plain_score(X_test) > th_plain).astype(int),
                 (plain_score(X_B) > th_plain).astype(int), plain_time),
    "Proposed (Model 4)": ((Jr_test > th_r).astype(int), (Jr_B > th_r).astype(int), train_time),
}
table = {}
for k, (title, y) in enumerate([("Scenario A (x2 bias)", y_test), ("Scenario B (x5 drift + x6 bias)", y_B)]):
    print(f"\n{title}")
    print(f"   {'method':20s} FDR    FAR    ACC    F1     delay  train time")
    for name, m in methods.items():
        FDR, FAR, ACC, F1, delay = metrics(m[k], y)
        table[(name, k)] = (FDR, FAR)
        print(f"   {name:20s} {FDR:.3f}  {FAR:.3f}  {ACC:.3f}  {F1:.3f}  {str(delay):>5s}  {m[2]:6.1f} s")

# plot FDR and FAR
names = list(methods)
x = np.arange(len(names))
fig5, axes5 = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for k, title in enumerate(["Scenario A: x2 bias", "Scenario B: x5 drift + x6 bias"]):
    ax = axes5[k]
    ax.bar(x - 0.2, [table[(n, k)][0] for n in names], 0.4, label="FDR (higher is better)")
    ax.bar(x + 0.2, [table[(n, k)][1] for n in names], 0.4, label="FAR (lower is better)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_title(title)
fig5.legend(*axes5[0].get_legend_handles_labels(), loc="upper center", ncol=2)
plt.tight_layout(rect=(0, 0, 1, 0.9))

# plot test data of both scenarios
fig6, axes6 = plt.subplots(6, 2, figsize=(12, 10), sharex="col")
for col, (seq, onset, title) in enumerate([
        (test_z, 200, "Scenario A: x2 bias (fault in the dataset)"),
        (seq_B, 100, "Scenario B: x5 drift + x6 bias (injected)")]):
    for j in range(6):
        ax = axes6[j, col]
        ax.plot(seq[:, j], lw=0.8)
        ax.axvspan(onset, len(seq), color="red", alpha=0.1)
        ax.set_ylabel(NAMES[j])
    axes6[0, col].set_title(title)
    axes6[5, col].set_xlabel("time step")
plt.tight_layout()

# training loss
fig7 = plt.figure(figsize=(6, 3.5))
plt.plot(history)
plt.xlabel("epoch")
plt.ylabel("total loss (Eq. 28)")
plt.title("Training loss of the proposed model")
plt.tight_layout()

# original and reconstructed windows
pair = [150 - (W - 1), 300 - (W - 1)]           # windows ending at t = 150 and t = 300
model.eval()
with torch.no_grad():
    rebuilt, _, _ = model(torch.from_numpy(X_test[pair]))
rebuilt = rebuilt.numpy()
fig8, axes8 = plt.subplots(2, 6, figsize=(16, 5), sharey=True)
for r, tag in enumerate(["normal window (t = 150)", "fault window (t = 300)"]):
    for j in range(6):
        axes8[r, j].plot(X_test[pair][r, j], "k--", lw=1, label="original")
        axes8[r, j].plot(rebuilt[r, j], lw=1.3, label="reconstructed")
        axes8[r, j].set_title(f"{NAMES[j]}, {tag}", fontsize=8)
axes8[0, 0].legend(fontsize=7)
plt.tight_layout()

# save all figures
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Results")
os.makedirs(OUT, exist_ok=True)
for f_, fname in [(fig,  "scenarioA_scores.png"),
                  (fig2, "scenarioA_shap.png"),
                  (fig3, "scenarioB_scores.png"),
                  (fig4, "scenarioB_shap.png"),
                  (fig5, "comparison_FDR_FAR.png"),
                  (fig6, "test_data_both_scenarios.png"),
                  (fig7, "fig2_training_loss.png"),
                  (fig8, "fig3_reconstruction.png")]:
    f_.savefig(os.path.join(OUT, fname), dpi=160, bbox_inches="tight")

print("All 8 figures saved in", OUT)
plt.show()