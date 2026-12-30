"""U-Net 3D con bloques RESIDUALES (idea de ResNet, la que usa nnU-Net «ResEnc»), para los parches simulados.

Igual que CanalUNet3D (mismos canales, max-pooling, convolución transpuesta, GroupNorm, logits a la salida), pero cada
bloque suma su entrada a su salida: y = ReLU(x' + F(x)), con x' = x o una conv 1×1×1 si cambia el nº de canales.
Esa «vía directa» hace que el gradiente llegue mejor a las capas profundas y suele entrenar más rápido y estable.
"""
import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, cin, cout, dropout=0.0):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv3d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(8, cout), nn.ReLU(inplace=True),
            nn.Dropout3d(dropout),
            nn.Conv3d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(8, cout))
        self.skip = nn.Identity() if cin == cout else nn.Sequential(nn.Conv3d(cin, cout, 1, bias=False), nn.GroupNorm(8, cout))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.f(x) + self.skip(x))


class CanalResUNet3D(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, init_features=16, depth=4, dropout=0.1):
        super().__init__()
        f = init_features
        self.pool = nn.MaxPool3d(2, 2)
        self.encoders = nn.ModuleList()
        ch = in_channels
        for i in range(depth):
            self.encoders.append(ResBlock(ch, f * 2 ** i, dropout))
            ch = f * 2 ** i
        self.bottleneck = ResBlock(ch, f * 2 ** depth, dropout)
        self.ups, self.decoders = nn.ModuleList(), nn.ModuleList()
        ch = f * 2 ** depth
        for i in reversed(range(depth)):
            self.ups.append(nn.ConvTranspose3d(ch, f * 2 ** i, kernel_size=2, stride=2))
            self.decoders.append(ResBlock(f * 2 ** i * 2, f * 2 ** i, dropout))
            ch = f * 2 ** i
        self.head = nn.Conv3d(f, out_channels, kernel_size=1)

    def forward(self, x):
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = dec(torch.cat((up(x), skip), dim=1))
        return self.head(x)
