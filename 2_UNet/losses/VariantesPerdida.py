"""Otras pérdidas para la búsqueda de parámetros, con la misma interfaz que SoftDiceBCE (logits, objetivo blando 0..1,
mapa de pesos; un peso 0 quita el vóxel de todo). Formas: Bx1xDxHxW.

- SoftTverskyBCE: Tversky blando + BCE. Tversky = Dice con pesos distintos para falsos positivos (alpha) y falsos
  negativos (beta). Con beta > alpha castiga más DEJARSE conducto que pintar de más: pensado para conductos finos
  (el tercio apical), donde la red tiende a quedarse corta.
- SoftDiceFocal: Dice blando + BCE «focal» (gamma): baja el peso de los vóxeles que ya están bien clasificados y
  concentra el aprendizaje en los difíciles (bordes, ápice).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _peso(target, weight):
    return torch.ones_like(target) if weight is None else weight.float()


class SoftTverskyBCE(nn.Module):
    def __init__(self, bce_weight=1.0, tversky_weight=1.0, alpha=0.3, beta=0.7, eps=1e-6):
        super().__init__()
        self.bw, self.tw, self.a, self.b, self.eps = bce_weight, tversky_weight, alpha, beta, eps

    def forward(self, logits, target, weight=None):
        logits, target = logits.float(), target.float()
        w = _peso(target, weight)
        bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * w).sum() / w.sum().clamp(min=1.0)
        p = torch.sigmoid(logits)
        dims = tuple(range(1, p.ndim))
        tp = (p * target * w).sum(dims)
        fp = (p * (1 - target) * w).sum(dims)
        fn = ((1 - p) * target * w).sum(dims)
        tv = 1 - (tp + self.eps) / (tp + self.a * fp + self.b * fn + self.eps)
        return self.bw * bce + self.tw * tv.mean()


class SoftDiceFocal(nn.Module):
    def __init__(self, focal_weight=1.0, dice_weight=1.0, gamma=2.0, eps=1e-6):
        super().__init__()
        self.fw, self.dw, self.g, self.eps = focal_weight, dice_weight, gamma, eps

    def forward(self, logits, target, weight=None):
        logits, target = logits.float(), target.float()
        w = _peso(target, weight)
        p = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        pt = p * target + (1 - p) * (1 - target)               # probabilidad dada a lo correcto (vale con objetivo blando)
        focal = ((1 - pt).clamp(min=0) ** self.g * bce * w).sum() / w.sum().clamp(min=1.0)
        dims = tuple(range(1, p.ndim))
        inter = (p * target * w).sum(dims)
        den = (p * w).sum(dims) + (target * w).sum(dims)
        dice = 1 - (2 * inter + self.eps) / (den + self.eps)
        return self.fw * focal + self.dw * dice.mean()
