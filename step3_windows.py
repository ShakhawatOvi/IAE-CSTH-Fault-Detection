import numpy as np
import scipy.io as sio

# Load ----
d = sio.loadmat("data/CSTH_Data.mat")
train_raw = d["TrainData"].T
test_raw = d["TestData"].T

# Split and standardise 
train_part = train_raw[0:1400]
val_part = train_raw[1400:1700]
mean = train_part.mean(axis=0)
std = train_part.std(axis=0)
train_z = (train_part - mean) / std
val_z = (val_part - mean) / std
test_z = (test_raw - mean) / std

# cuts data into windows 
def make_windows(data, size):
    windows = []
    for start in range(len(data) - size + 1):
        piece = data[start:start + size]   # 32 rows x 6 sensors
        windows.append(piece.T)            # flip to 6 sensors x 32 rows
    return np.array(windows, dtype=np.float32)

W = 32
X_train = make_windows(train_z, W)
X_val = make_windows(val_z, W)
X_test = make_windows(test_z, W)
print("X_train:", X_train.shape)
print("X_val:  ", X_val.shape)
print("X_test: ", X_test.shape)

# Labels for the test windows
test_labels = np.array([0] * 200 + [1] * 200)   
y_test = test_labels[W - 1:]                    
print("y_test:", y_test.shape, " normal:", (y_test == 0).sum(), " fault:", (y_test == 1).sum())

print("same numbers?", np.allclose(X_train[0][1], train_z[0:32, 1]))
print("x2 in window ending at step 200 (last 5):", X_test[200 - W][1][-5:].round(2))
print("x2 in window ending at step 202 (last 5):", X_test[202 - W][1][-5:].round(2))