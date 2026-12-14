import numpy as np
import scipy.io as sio

# ---- 1. Load the data (same as Step 1) ----
d = sio.loadmat("data/CSTH_Data.mat")
train_raw = d["TrainData"].T
test_raw = d["TestData"].T

# ---- 2. Split the 2000 normal rows, keeping time order ----
train_part = train_raw[0:1400]
val_part = train_raw[1400:1700]
hold_part = train_raw[1700:2000]
print("sizes:", train_part.shape, val_part.shape, hold_part.shape)

# ---- 3. Mean and std of each sensor, from the TRAINING part only ----
mean = train_part.mean(axis=0)
std = train_part.std(axis=0)
print("mean:", mean)
print("std: ", std)

# ---- 4. Standardise every part with the same mean and std ----
train_z = (train_part - mean) / std
val_z = (val_part - mean) / std
hold_z = (hold_part - mean) / std
test_z = (test_raw - mean) / std

# ---- 5. Check the result ----
print("train_z mean:", train_z.mean(axis=0).round(3))
print("train_z std: ", train_z.std(axis=0).round(3))
print("test_z around the fault (time steps 199-202):")
print(test_z[198:202].round(2))