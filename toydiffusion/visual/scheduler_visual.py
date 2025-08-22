import torch
from toydiffusion.diffusion.base import DiffusionBase
import matplotlib.pyplot as plt


class SchedulerVisual:
    def __init__(self, diffusion: DiffusionBase) -> None:
        self.alphas = diffusion.alphas
        self.alphas_bar = diffusion.alphas_bar
        self.betas = diffusion.betas
        self.betas_bar = diffusion.betas_bar

    def visual_alphas(self):
        plt.plot(self.alphas, label="alphas")
        plt.plot(self.alphas_bar, label="alphas_bar")
        plt.legend()
        plt.show()

    def visual_betas(self):
        plt.plot(self.betas, label="betas")
        plt.plot(self.betas_bar, label="betas_bar")
        plt.legend()
        plt.show()
