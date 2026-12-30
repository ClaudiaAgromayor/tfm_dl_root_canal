"""Línea base SIN red: umbral de gris + huecos encerrados, evaluada en los mismos parches fijos que la red.

    python baseline_umbral.py -c configs/sim_canal.yml --holdout Diente_35 Diente_51 --out results/comparacion_modelos/umbral_fold0.json

Regla (la misma idea que preprocess_microct.py, pero sobre el CBCT simulado): diente = gris > umbral de Otsu del parche;
conducto = hueco del diente en cada corte axial (relleno de huecos menos diente), sin trozos < `min_vox` vóxeles.
No usa etiquetas ni entrenamiento. Es el mínimo que una red tiene que superar.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

from dataloader.SimCBCT import SimCBCT
from metrics_canal import metrics_by_thirds

THIRDS = ("apical", "medio", "coronal", "total")


def umbral_conducto(img, min_vox=30):
    tooth = img > threshold_otsu(img)
    filled = np.stack([ndi.binary_fill_holes(s) for s in tooth])
    canal = filled & ~tooth
    lab, n = ndi.label(canal)
    if n:
        sizes = ndi.sum(canal, lab, range(1, n + 1))
        canal = np.isin(lab, 1 + np.flatnonzero(sizes >= min_vox))
    return canal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", type=Path, required=True)
    ap.add_argument("--holdout", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exclude", nargs="*", default=[], help="(solo por coherencia con train_sim: la línea base no entrena)")
    ap.add_argument("--val-patches", type=int, default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    base = a.config.resolve().parent.parent
    d = cfg["data"]
    torch.set_default_device("cuda")
    bank = SimCBCT((base / d["root"]).resolve(), a.holdout, (base / d["simulator_config"]).resolve(), seed=0, prefetch=0,
                   crop_overrides={"third_weights": [1, 1, 1]}).fixed_bank(a.val_patches or d["val_patches"], seed=12345)
    agg = {k: {"dice": [], "jaccard": [], "hd95_mm": []} for k in THIRDS}
    for item in bank:
        pred = umbral_conducto(item["image"][0].cpu().numpy())
        gt = item["label"][0].cpu().numpy() > 0
        keep = item["weight"][0].cpu().numpy() > 0
        r = metrics_by_thirds(pred & keep, gt & keep, item["meta"]["thirds"], 0.075)
        for k in THIRDS:
            for q in agg[k]:
                agg[k][q].append(r[k][q])
    val = {k: {q: (float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")) for q, v in dd.items()} for k, dd in agg.items()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"resumen": {"dientes_fuera": a.holdout, "validacion_final": val}}, indent=1))
    print(json.dumps(val, indent=1))


if __name__ == "__main__":
    main()
