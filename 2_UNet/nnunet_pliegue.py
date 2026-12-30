"""nnU-Net (ResEnc M) en UN pliegue de la comparación, evaluado con las mismas métricas y los mismos parches que la U-Net.

    python nnunet_pliegue.py --fold 0 [--epochs 50] [--patches-por-diente 20] [--tag largo]   # con el python del entorno tfm
    (--tag: otra variante con su propio Dataset de nnU-Net (id 510+pliegue) y su salida results/comparacion_modelos/nnunet_<tag>/)

Lo que hace (qué → cómo):
1. Exporta parches de CBCT simulado (los mismos de `SimCBCT`) al formato de nnU-Net: entrenamiento = parches de los dientes
   de entrenamiento del pliegue; "test" de nnU-Net = los parches FIJOS de validación (semilla 12345) del diente fuera.
2. nnU-Net planifica (ResEnc M), entrena con todos los parches de entrenamiento (`-f all`: sin su validación cruzada
   interna, que mezclaría parches del mismo diente) y predice los parches fuera.
3. Evalúa con metrics_canal.metrics_by_thirds (Dice, Jaccard, HD95 por tercios) y guarda
   results/comparacion_modelos/nnunet/fold{k}.json en el mismo formato que la línea base.
Diferencias con la U-Net propia (hay que decirlas al comparar): nnU-Net entrena con un conjunto FIJO de parches
(no simula al vuelo), con etiqueta DURA (sin etiqueta blanda ni mapa de pesos), y con su propio aumento de datos y
planificación. nnU-Net corre en otro entorno (D:\\envs_nnunet) y solo se llama por línea de órdenes.
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import yaml

from dataloader.SimCBCT import SimCBCT
from metrics_canal import metrics_by_thirds

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "comparacion_modelos"
NN_SCRIPTS = Path(r"D:\envs_nnunet\Scripts")
WORK = Path(r"D:\nnunet_work")
THIRDS = ("apical", "medio", "coronal", "total")


def nii(arr, path, label=False):
    img = sitk.GetImageFromArray(arr.astype(np.uint8 if label else np.float32))
    img.SetSpacing((0.075, 0.075, 0.075))
    sitk.WriteImage(img, str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=50, choices=[5, 10, 20, 50, 100, 250, 500])
    ap.add_argument("--patches-por-diente", type=int, default=20)
    ap.add_argument("--config", type=Path, default=HERE / "configs" / "sim_canal_unet.yml")
    ap.add_argument("--tag", default="", help="variante (p. ej. largo): Dataset 510+pliegue y salida nnunet_<tag>/")
    a = ap.parse_args()
    nombre = "nnunet" + (f"_{a.tag}" if a.tag else "")
    final = OUT / nombre / f"fold{a.fold}.json"
    if final.exists():
        print("ya hecho", final)
        return
    plan = json.loads((OUT / "plan.json").read_text())
    hold, test = plan["pliegues"][a.fold], plan["test"]
    assert not set(hold) & set(test)
    train_names = [n for n in plan["dientes"] if n not in hold and n not in test]
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    d = cfg["data"]
    root, sim_cfg = (HERE / d["root"]).resolve(), (HERE / d["simulator_config"]).resolve()
    ds_id = (510 if a.tag else 500) + a.fold
    ds = f"Dataset{ds_id}_fold{a.fold}"
    raw, pre, res = WORK / "raw", WORK / "preprocessed", WORK / "results"
    for p in (raw / ds / "imagesTr", raw / ds / "labelsTr", raw / ds / "imagesTs", pre, res):
        p.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "nnUNet_raw": str(raw), "nnUNet_preprocessed": str(pre), "nnUNet_results": str(res)}

    torch.set_default_device("cuda")
    if not list((raw / ds / "imagesTr").glob("*.nii.gz")):
        src = SimCBCT(root, train_names, sim_cfg, seed=100 + a.fold, prefetch=0)
        n = a.patches_por_diente * len(train_names)
        for i in range(n):
            it = src._one(src.teeth[i % len(src.teeth)], src.rng)
            nii(it["image"][0].cpu().numpy(), raw / ds / "imagesTr" / f"p{i:05d}_0000.nii.gz")
            nii((it["label"][0].cpu().numpy() > 0), raw / ds / "labelsTr" / f"p{i:05d}.nii.gz", label=True)
        (raw / ds / "dataset.json").write_text(json.dumps({
            "channel_names": {"0": "CBCT_sim"}, "labels": {"background": 0, "canal": 1},
            "numTraining": n, "file_ending": ".nii.gz"}, indent=1))
        bank = SimCBCT(root, hold, sim_cfg, seed=0, prefetch=0, crop_overrides={"third_weights": [1, 1, 1]}).fixed_bank(d["val_patches"], seed=12345)
        meta = []
        for j, it in enumerate(bank):
            nii(it["image"][0].cpu().numpy(), raw / ds / "imagesTs" / f"v{j:03d}_0000.nii.gz")
            meta.append({"label": it["label"][0].cpu().numpy() > 0, "keep": it["weight"][0].cpu().numpy() > 0, "thirds": it["meta"]["thirds"]})
        np.savez_compressed(WORK / f"banco{a.tag}_fold{a.fold}.npz", **{f"{k}_{j}": m[k] for j, m in enumerate(meta) for k in m})
        print(f"exportados {n} parches de entrenamiento ({len(train_names)} dientes) y {len(bank)} de validación ({hold})", flush=True)
    del_cuda = torch.cuda.empty_cache()

    trainer = f"nnUNetTrainer_{a.epochs}epochs"
    plans = "nnUNetResEncUNetMPlans"
    run = lambda exe, *args: subprocess.run([str(NN_SCRIPTS / f"{exe}.exe"), *map(str, args)], env=env, check=True)
    run("nnUNetv2_plan_and_preprocess", "-d", ds_id, "-pl", "nnUNetPlannerResEncM", "-c", "3d_fullres", "--verify_dataset_integrity")
    run("nnUNetv2_train", ds_id, "3d_fullres", "all", "-tr", trainer, "-p", plans)
    pred = WORK / f"pred{a.tag}_fold{a.fold}"
    run("nnUNetv2_predict", "-i", raw / ds / "imagesTs", "-o", pred, "-d", ds_id, "-c", "3d_fullres", "-tr", trainer, "-p", plans, "-f", "all")

    z = np.load(WORK / f"banco{a.tag}_fold{a.fold}.npz")
    agg = {k: {"dice": [], "jaccard": [], "hd95_mm": []} for k in THIRDS}
    j = 0
    while f"label_{j}" in z:
        p = sitk.GetArrayFromImage(sitk.ReadImage(str(pred / f"v{j:03d}.nii.gz"))) > 0
        keep = z[f"keep_{j}"]
        r = metrics_by_thirds(p & keep, z[f"label_{j}"] & keep, z[f"thirds_{j}"], 0.075)
        for k in THIRDS:
            for q in agg[k]:
                agg[k][q].append(r[k][q])
        j += 1
    val = {k: {q: (float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")) for q, v in dd.items()} for k, dd in agg.items()}
    final.parent.mkdir(parents=True, exist_ok=True)
    final.write_text(json.dumps({"resumen": {"dientes_fuera": hold, "dientes_test_excluidos": test, "epochs": a.epochs,
                                             "parches_por_diente": a.patches_por_diente,
                                             "validacion_final": val, "entrenamiento_final": None}}, indent=1))
    print(json.dumps(val, indent=1))


if __name__ == "__main__":
    main()
