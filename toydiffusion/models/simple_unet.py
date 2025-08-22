import torch
import torch.nn as nn

class SimpleUNet(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=128, time_embed_dim=32):
        super().__init__()
        self.time_embed_dim = time_embed_dim
        
        self.time_embed = nn.Sequential(
            nn.Linear(1, time_embed_dim),
            nn.ReLU(),
            nn.Linear(time_embed_dim, time_embed_dim)
        )
        
        self.encoder1 = nn.Sequential(
            nn.Linear(input_dim + time_embed_dim, hidden_dim),
            nn.ReLU()
        )
        self.encoder2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )
        self.encoder3 = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU()
        )
        
        self.decoder1 = nn.Sequential(
            nn.Linear(hidden_dim // 4, hidden_dim // 2),
            nn.ReLU()
        )
        self.decoder2 = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU()
        )
        self.decoder3 = nn.Linear(hidden_dim, input_dim)
    
    def forward(self, x, t):
        t_embed = self.time_embed(t.float().unsqueeze(-1))
        x_t = torch.cat([x, t_embed], dim=-1)
        
        e1 = self.encoder1(x_t)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        
        d1 = self.decoder1(e3)
        d1 = d1 + e2
        
        d2 = self.decoder2(d1)
        d2 = d2 + e1
        
        noise_pred = self.decoder3(d2)
        
        return noise_pred