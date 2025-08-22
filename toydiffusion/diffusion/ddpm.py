import torch
import torch.nn as nn
from toydiffusion.diffusion.base import DiffusionBase

schedulers = {"official": lambda t, T: torch.sqrt(1 - (0.02 * t / T))}

class DDPM(DiffusionBase):
    def __init__(self, T: int) -> None:
        self.T = T
        self.scheduler = schedulers["official"]
        self.alphas = self.scheduler(torch.arange(T), T).unsqueeze(1)
        self.betas = torch.sqrt(1 - self.alphas**2).unsqueeze(1)
        self.alphas_bar = torch.cumprod(self.alphas, dim=0)
        self.betas_bar = torch.sqrt(1 - self.alphas_bar**2)
        super().__init__()

    def forward(self, x, t, noise):
        x_t = self.alphas_bar[t] * x + self.betas_bar[t] * noise
        return x_t

    def backward(self, x, t, pred_noise, sample: bool = False):
        assert t > 0, "t must be greater than 0"

        x_pred = 1 / self.alphas_bar[t] * (x - self.betas_bar[t] * pred_noise)

        x_t_1 = (
            self.alphas[t] * self.betas_bar[t - 1] ** 2 / self.betas_bar[t] ** 2 * x
            + self.alphas_bar[t - 1]
            * self.betas[t] ** 2
            / self.betas_bar[t] ** 2
            * x_pred
        )

        if sample:
            mu = x_t_1
            var = (
                self.betas_bar[t - 1] ** 2 * self.betas[t] ** 2 / self.betas_bar[t] ** 2
            )
            x_t_1 = torch.normal(mu, torch.sqrt(var))

        return x_t_1
