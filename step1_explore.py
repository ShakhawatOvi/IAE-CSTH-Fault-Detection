import scipy.io as sio

d = sio.loadmat("data/CSTH_Data.mat")

train = d["TrainData"].T
test = d["TestData"].T

print(train.shape)
print(test.shape)