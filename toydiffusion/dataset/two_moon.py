import numpy as np
from sklearn.datasets import make_moons
import torch

def generate_two_moons(n_samples=1000, noise=0.1):
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=42)

    # Normalize data
    min_values = np.array([-1.0, -0.75])[np.newaxis, :]
    max_minus_min_values = np.array([3, 1.75])[np.newaxis, :]

    X_normalized = (X - min_values) / max_minus_min_values # Scale to [0, 1]
    X_normalized = X_normalized * 2 - 1 # Scale to [-1, 1]
    return X_normalized, y.astype(np.int32)[:, np.newaxis] # [num_samples, 2] [num_samples, 1]

class TwoMoonsDataset(torch.utils.data.Dataset):
    def __init__(self, n_samples=1000, noise=0.1):
        self.X, self.y = generate_two_moons(n_samples, noise)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx]), torch.from_numpy(self.y[idx])

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    dataset = TwoMoonsDataset()
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=100, shuffle=True)
    X, y = next(iter(dataloader))
    X = X.numpy()
    y = y.numpy()
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.Spectral)
    plt.show()