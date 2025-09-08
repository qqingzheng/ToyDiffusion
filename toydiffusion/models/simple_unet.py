import torch
import torch.nn as nn


class SimpleUNet(nn.Module):
    def __init__(
        self, input_dim=2, hidden_dim=128, time_embed_dim=32, cond_embed_dim=32
    ):
        super().__init__()
        self.time_embed_dim = time_embed_dim

        self.time_embed = nn.Sequential(
            nn.Linear(1, time_embed_dim),
            nn.ReLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        self.condition_embed = nn.Sequential(
            nn.Linear(1, cond_embed_dim),
            nn.ReLU(),
            nn.Linear(cond_embed_dim, cond_embed_dim),
        )

        self.encoder1 = nn.Sequential(
            nn.Linear(input_dim + time_embed_dim + cond_embed_dim, hidden_dim),
            nn.ReLU(),
        )
        self.encoder2 = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU())
        self.encoder3 = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 4), nn.ReLU()
        )

        self.decoder1 = nn.Sequential(
            nn.Linear(hidden_dim // 4, hidden_dim // 2), nn.ReLU()
        )
        self.decoder2 = nn.Sequential(nn.Linear(hidden_dim // 2, hidden_dim), nn.ReLU())
        self.decoder3 = nn.Linear(hidden_dim, input_dim)

    def forward(self, x, t, cond):
        bsz = x.shape[0]
        t_embed = self.time_embed(t.float().unsqueeze(-1))

        if cond is not None:
            cond_embed = self.condition_embed(cond.float())
        else:
            cond_embed = self.condition_embed(
                torch.zeros(bsz, 1, device=x.device, dtype=x.dtype)
            )

        x_t = torch.cat([x, t_embed, cond_embed], dim=-1)

        e1 = self.encoder1(x_t)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)

        d1 = self.decoder1(e3)
        d1 = d1 + e2

        d2 = self.decoder2(d1)
        d2 = d2 + e1

        noise_pred = self.decoder3(d2)

        return noise_pred
