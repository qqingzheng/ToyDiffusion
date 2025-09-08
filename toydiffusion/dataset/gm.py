import numpy as np
import torch


def generate_gm(n_samples=1000, noise=0.1):
    means = [np.array([4.0, 0.0]), np.array([4.0, 3.0]), np.array([4.0, -3.0])]
    std = 0.5
    n_each = n_samples // 3
    n_rest = n_samples - n_each * 3
    X_list = []
    y_list = []
    for i, mean in enumerate(means):
        n = n_each + (1 if i == 2 else 0) if i == 2 else n_each  # 最后一个补齐
        if i == 2:
            n += n_rest
        X = np.random.randn(n, 2) * std + mean
        y = np.full((n, 1), i, dtype=np.int32)
        X_list.append(X)
        y_list.append(y)
    X = np.vstack(X_list)
    y = np.vstack(y_list)
    
    idx = np.random.permutation(n_samples)
    X = X[idx]
    y = y[idx]

    return X, y.astype(np.int32) + 1  # [num_samples, 2] [num_samples, 1] zero for uncond

class GMDataset(torch.utils.data.Dataset):
    def __init__(self, n_samples=1000, noise=0.1):
        self.X, self.y = generate_gm(n_samples, noise)

    def __len__(self):
        return len(self.X)

    def normalize(self, x):
        return x
        # return (x - self.mean) / self.std

    def denormalize(self, x):
        return x
        # return (x * self.std) + self.mean

    @property
    def num_cond(self):
        return 2

    def __getitem__(self, idx):
        return torch.from_numpy(self.normalize(self.X[idx])), torch.from_numpy(
            self.y[idx].astype(np.float32)
        )
    