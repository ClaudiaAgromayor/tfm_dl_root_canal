"""U-Net 3D con puertas de atención (Oktay et al. 2018) para los parches simulados.

Igual que CanalUNet3D (mismos bloques, profundidad y canales), pero cada conexión de salto pasa antes por una
«puerta»: una máscara de 0 a 1 por vóxel, calculada con la señal del nivel inferior, que atenúa lo que la red
considera irrelevante (p. ej. hueso lejos del conducto). Devuelve logits.
"""
import torch
import torch.nn as nn

from models.CanalUNet3D import CanalUNet3D


class AttGate(nn.Module):
    def __init__(self, ch_g, ch_x, ch_i):
        super().__init__()
        self.wg = nn.Conv3d(ch_g, ch_i, 1)
        self.wx = nn.Conv3d(ch_x, ch_i, 1)
        self.psi = nn.Conv3d(ch_i, 1, 1)

    def forward(self, g, x):
        a = torch.sigmoid(self.psi(torch.relu(self.wg(g) + self.wx(x))))
        return x * a


class CanalAttUNet3D(CanalUNet3D):
    def __init__(self, in_channels=1, out_channels=1, init_features=16, depth=4, dropout=0.2):
        super().__init__(in_channels, out_channels, init_features, depth, dropout)
        f = init_features
        self.gates = nn.ModuleList(AttGate(f * 2 ** i, f * 2 ** i, max(f * 2 ** i // 2, 8)) for i in reversed(range(depth)))

    def forward(self, x):
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, gate, skip in zip(self.ups, self.decoders, self.gates, reversed(skips)):
            u = up(x)
            x = dec(torch.cat((u, gate(u, skip)), dim=1))
        return self.head(x)
