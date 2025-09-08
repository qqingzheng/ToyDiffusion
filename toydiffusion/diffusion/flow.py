import torch
import torch.nn as nn
from toydiffusion.diffusion.base import DiffusionBase


class FlowModel:
    def __init__(self, T):
        self.T = T
        super().__init__()

    def forward(self, x, t, noise):
        t = t.view(-1, 1)
        return (1 - t / self.T) * x + (t / self.T) * noise

    def backward(self, x, t, pred_v, sample: bool = False):
        return x - (1 / self.T) * pred_v
