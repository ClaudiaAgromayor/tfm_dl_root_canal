"""SoftDiceBCE + clDice (Shit et al., CVPR 2021): penaliza que el conducto salga cortado.

clDice compara el ESQUELETO blando de la predicción con la etiqueta y el de la etiqueta con la predicción
(precisión y sensibilidad de topología). El esqueleto blando se obtiene con erosiones/aperturas por pooling,
así que es derivable. `iters` ~ radio máximo del conducto en vóxeles (a 75 µm, 0,2–0,6 mm de diámetro: 3–8 vóxeles).
Pesos: un peso 0 pone a 0 predicción y etiqueta en ese vóxel (se ignora). Formas: Bx1xDxHxW.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from losses.SoftDiceBCE import SoftDiceBCE


def _erode(x):
    return torch.min(torch.min(-F.max_pool3d(-x, (3, 1, 1), 1, (1, 0, 0)), -F.max_pool3d(-x, (1, 3, 1), 1, (0, 1, 0))),
                     -F.max_pool3d(-x, (1, 1, 3), 1, (0, 0, 1)))


def _dilate(x):
    return F.max_pool3d(x, 3, 1, 1)


def soft_skeleton(x, iters):
    skel = F.relu(x - _dilate(_erode(x)))
    for _ in range(iters):
        x = _erode(x)
        delta = F.relu(x - _dilate(_erode(x)))
        skel = skel + F.relu(delta - skel * delta)
    return skel


class SoftDiceBCEclDice(nn.Module):
    def __init__(self, bce_weight=1.0, dice_weight=1.0, cl_weight=1.0, iters=4, eps=1e-6):
        super().__init__()
        self.base = SoftDiceBCE(bce_weight, dice_weight, eps)
        self.cl_weight, self.iters, self.eps = cl_weight, iters, eps

    def forward(self, logits, target, weight=None):
        base = self.base(logits, target, weight)
        w = torch.ones_like(target, dtype=torch.float32) if weight is None else weight.float()
        p = torch.sigmoid(logits.float()) * w
        t = target.float() * w
        sp, st = soft_skeleton(p, self.iters), soft_skeleton(t, self.iters)
        dims = tuple(range(1, p.ndim))
        prec = ((sp * t).sum(dims) + self.eps) / (sp.sum(dims) + self.eps)
        sens = ((st * p).sum(dims) + self.eps) / (st.sum(dims) + self.eps)
        cl = 1 - 2 * prec * sens / (prec + sens)
        return base + self.cl_weight * cl.mean()
