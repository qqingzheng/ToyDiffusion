import numpy as np
from sklearn.datasets import make_moons
import torch


def generate_two_moons(n_samples=1000, noise=0.1):
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=42)

    return X, y.astype(np.int32)[:, np.newaxis] + 1  # [num_samples, 2] [num_samples, 1] zero for uncond


class TwoMoonsDataset(torch.utils.data.Dataset):
    def __init__(self, n_samples=1000, noise=0.1):
        self.X, self.y = generate_two_moons(n_samples, noise)

        # Normalize data
        self.mean = np.array([0.5, 0.25])
        self.std = np.array([0.87, 0.5])

    def __len__(self):
        return len(self.X)

    def normalize(self, x):
        return (x - self.mean) / self.std

    def denormalize(self, x):
        return (x * self.std) + self.mean

    @property
    def num_cond(self):
        return 2

    def __getitem__(self, idx):
        return torch.from_numpy(self.normalize(self.X[idx])), torch.from_numpy(
            self.y[idx].astype(np.float32)
        )


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    dataset = TwoMoonsDataset()
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1000, shuffle=True)
    X, y = next(iter(dataloader))
    X = dataset.denormalize(X)
    
    X = X.numpy()
    y = y.numpy()

    # 计算X在不同轴上的均值
    mean_x = np.mean(X, axis=0)
    print(f"X轴均值: {mean_x[0]:.4f}, Y轴均值: {mean_x[1]:.4f}")

    # 计算X在不同轴上的方差
    var_x = np.var(X, axis=0)
    print(f"X轴方差: {var_x[0]:.4f}, Y轴方差: {var_x[1]:.4f}")

    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.Spectral)
    plt.show()
