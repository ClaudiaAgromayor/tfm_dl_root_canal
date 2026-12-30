"""Reevalúa los modelos YA ENTRENADOS de la comparación con muchos más parches, todos en los mismos parches.

    python reevaluar.py [--parches 48] [--parches-entrenamiento 24] [--referencia nnunet]

Por qué: durante el entrenamiento cada pliegue se valida con solo 6 parches repartidos entre 4 dientes (1-2 por diente).
Con tan pocos, el Dice cambia mucho por azar y diferencias de 0,01-0,02 entre modelos no significan nada.

Qué hace (qué -> cómo):
1. Banco fijo por pliegue: para cada pliegue de plan.json fabrica UNA vez `--parches` parches de los dientes de
   validación (semilla 2027; 12 por diente con 48 y 4 dientes) y `--parches-entrenamiento` de los dientes de
   entrenamiento (semilla 2028), repartidos a partes iguales entre tercios. Los guarda en
   results/comparacion_modelos/reevaluacion/bancos/fold{i}/ (imagen .nii.gz; etiqueta, zona ignorada y tercios .npz).
2. Evalúa en esos mismos parches cada modelo que encuentre:
   - `umbral` (baseline_umbral.umbral_conducto);
   - cada carpeta results/entrenamientos_sim/<nombre>_fold{i}/ con last.pt (U-Net, clDice, atención, búsqueda...);
     comprueba que su diente de validación es el del pliegue y que no entrenó con dientes de validación ni de test;
   - cada nnU-Net de D:\\nnunet_work\\results (Dataset50i = `nnunet`, Dataset51i = `nnunet_largo`).
3. Guarda las métricas de cada parche (reevaluacion/<modelo>/fold{i}.json) y escribe reevaluacion/resumen.md:
   media ± desviación entre pliegues, Dice en dientes de entrenamiento (sobreajuste) y la diferencia EMPAREJADA por
   diente frente a `--referencia`, con intervalo de confianza del 95 % por bootstrap sobre dientes (la unidad
   independiente es el diente, no el parche).
Lo ya evaluado se salta: se puede relanzar después de entrenar modelos nuevos.
Los dientes de test (plan.json) NO se tocan aquí.
"""
import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import yaml

from baseline_umbral import umbral_conducto
from dataloader.SimCBCT import SimCBCT
from metrics_canal import metrics_by_thirds
from train_sim import build_model

HERE = Path(__file__).resolve().parent
CMP = HERE / "results" / "comparacion_modelos"
OUT = CMP / "reevaluacion"
RUNS = HERE / "results" / "entrenamientos_sim"
NN_WORK = Path(r"D:\nnunet_work")
NN_SCRIPTS = Path(r"D:\envs_nnunet\Scripts")
NN_BASES = {500: "nnunet", 510: "nnunet_largo"}           # id del Dataset de nnU-Net (base + pliegue) -> nombre
SEED_VAL, SEED_TR = 2027, 2028
VOX = 0.075
TERCIOS = ("total", "apical", "medio", "coronal")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # CPU solo para probar el script
NN_EXTRA = []                                          # opciones extra de nnUNetv2_predict (pruebas)


def nii_w(arr, path):
    img = sitk.GetImageFromArray(arr.astype(np.float32))
    img.SetSpacing((VOX, VOX, VOX))
    sitk.WriteImage(img, str(path))


def nii_r(path):
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))


def nombres_cortos():
    """título del yml -> nombre corto de comparar_modelos.MODELOS (sim_canal_unet_largo -> unet_largo)."""
    from comparar_modelos import MODELOS
    out = {}
    for k, y in MODELOS.items():
        if y and (HERE / y).exists():
            out[yaml.safe_load((HERE / y).read_text(encoding="utf-8"))["title"]] = k
    return out


# ---------------------------------------------------------------- 1. bancos fijos
def banco(plan, i, n_val, n_tr):
    d = OUT / "bancos" / f"fold{i}"
    marca = d / "hecho.json"
    if marca.exists():
        info = json.loads(marca.read_text())
        assert info["parches_val"] == n_val and info["parches_entr"] == n_tr, f"{d} se hizo con otro nº de parches: bórralo"
        return d, info
    cfg = yaml.safe_load((HERE / "configs" / "sim_canal.yml").read_text(encoding="utf-8"))["data"]
    root, sim_cfg = (HERE / cfg["root"]).resolve(), (HERE / cfg["simulator_config"]).resolve()
    hold = plan["pliegues"][i]
    entr = [n for n in plan["dientes"] if n not in hold and n not in plan["test"]]
    info = {"pliegue": i, "parches_val": n_val, "parches_entr": n_tr, "semillas": [SEED_VAL, SEED_TR]}
    for kind, teeth, n, seed in (("val", hold, n_val, SEED_VAL), ("entr", entr, n_tr, SEED_TR)):
        (d / kind).mkdir(parents=True, exist_ok=True)
        src = SimCBCT(root, teeth, sim_cfg, seed=0, prefetch=0, crop_overrides={"third_weights": [1, 1, 1]})
        rng = np.random.default_rng(seed)
        meta, quien = {}, []
        for j in range(n):                                   # misma regla que SimCBCT.fixed_bank: dientes por turnos
            t = src.teeth[j % len(src.teeth)]
            it = src._one(t, rng)
            nii_w(it["image"][0].cpu().numpy(), d / kind / f"p{j:03d}_0000.nii.gz")
            meta[f"label_{j}"] = it["label"][0].cpu().numpy() > 0
            meta[f"keep_{j}"] = it["weight"][0].cpu().numpy() > 0
            meta[f"thirds_{j}"] = np.asarray(it["meta"]["thirds"])
            quien.append(t.name)
            del it
        np.savez_compressed(d / f"{kind}_meta.npz", **meta)
        info[f"dientes_{kind}"] = quien
        print(f"banco pliegue {i} {kind}: {n} parches de {sorted(set(quien))}", flush=True)
    if DEV.type == "cuda":
        torch.cuda.empty_cache()
    marca.write_text(json.dumps(info, indent=1))
    return d, info


def puntuar(pred_de, d, info, kind):
    """pred_de(j) -> máscara binaria del parche j. Devuelve la lista de {diente, métricas por tercio}."""
    z = np.load(d / f"{kind}_meta.npz")
    filas = []
    for j, diente in enumerate(info[f"dientes_{kind}"]):
        keep = z[f"keep_{j}"]
        r = metrics_by_thirds(pred_de(j) & keep, z[f"label_{j}"] & keep, z[f"thirds_{j}"], VOX)
        filas.append({"diente": diente, "parche": j, **r})
    return filas


# ---------------------------------------------------------------- 2. modelos
@torch.no_grad()
def eval_red(run, d, info):
    ck = torch.load(run / "last.pt", map_location=DEV, weights_only=False)
    cfg = ck["cfg"]
    mf = torch.channels_last_3d if cfg["trainer"].get("channels_last", False) else torch.contiguous_format
    model = build_model(cfg).to(DEV)
    model.load_state_dict(ck["model"])
    model = model.to(memory_format=mf).eval()
    amp = cfg["trainer"]["amp"] == "bf16" and DEV.type == "cuda"

    def pred_de(kind):
        def f(j):
            x = torch.from_numpy(nii_r(d / kind / f"p{j:03d}_0000.nii.gz"))[None, None].to(DEV).to(memory_format=mf)
            with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=amp):
                logit = model(x)
            return (torch.sigmoid(logit.float())[0, 0] > 0.5).cpu().numpy()
        return f
    out = {k: puntuar(pred_de(k), d, info, k) for k in ("val", "entr")}
    del model
    if DEV.type == "cuda":
        torch.cuda.empty_cache()
    return out


def eval_umbral(d, info):
    return {k: puntuar(lambda j, k=k: umbral_conducto(nii_r(d / k / f"p{j:03d}_0000.nii.gz")), d, info, k) for k in ("val", "entr")}


def eval_nnunet(ds_dir, ds_id, nombre, i, d, info):
    tr_dir = next(p for p in ds_dir.iterdir() if p.is_dir() and (p / "fold_all").exists())
    trainer, plans, conf = tr_dir.name.split("__")
    env = {**os.environ, "nnUNet_raw": str(NN_WORK / "raw"), "nnUNet_preprocessed": str(NN_WORK / "preprocessed"),
           "nnUNet_results": str(NN_WORK / "results")}
    out = {}
    for kind in ("val", "entr"):
        pred = OUT / "pred_nnunet" / nombre / f"fold{i}" / kind
        if len(list(pred.glob("p*.nii.gz"))) < len(info[f"dientes_{kind}"]):
            subprocess.run([str(NN_SCRIPTS / "nnUNetv2_predict.exe"), "-i", str(d / kind), "-o", str(pred), "-d", str(ds_id),
                            "-c", conf, "-tr", trainer, "-p", plans, "-f", "all", "-device", DEV.type, *NN_EXTRA], env=env, check=True)
        out[kind] = puntuar(lambda j, pred=pred: nii_r(pred / f"p{j:03d}.nii.gz") > 0, d, info, kind)
    return out, trainer


def comprobar_run(run, plan, i):
    """El modelo de este pliegue no puede haber visto ni sus dientes de validación ni los de test."""
    c = yaml.safe_load((run / "config.yml").read_text(encoding="utf-8"))
    hold = plan["pliegues"][i]
    assert sorted(c["holdout_usado"]) == sorted(hold), f"{run.name}: valida en {c['holdout_usado']}, el pliegue {i} es {hold}"
    fuga = set(c["dientes_entrenamiento"]) & (set(hold) | set(plan["test"]))
    assert not fuga, f"{run.name}: entrenó con dientes de validación/test {fuga}"


# ---------------------------------------------------------------- 3. resumen
def media_tercio(filas, t, q):
    v = [f[t][q] for f in filas]
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def por_diente(filas):
    g = {}
    for f in filas:
        g.setdefault(f["diente"], []).append(f["total"]["dice"])
    return {k: float(np.nanmean(v)) for k, v in g.items()}


def resumen(ref):
    res = {}
    for m in sorted(p for p in OUT.iterdir() if p.is_dir() and p.name not in ("bancos", "pred_nnunet")):
        for f in sorted(m.glob("fold*.json")):
            res.setdefault(m.name, {})[int(f.stem[4:])] = json.loads(f.read_text())
    ms = lambda v: f"{np.nanmean(v):.3f} ± {np.nanstd(v):.3f}" if len(v) and np.isfinite(v).any() else "—"
    L = ["# Reevaluación con más parches (mismos parches para todos los modelos)\n",
         "Cada pliegue: parches fijos de sus 4 dientes de validación (semilla 2027) y de sus dientes de entrenamiento "
         "(semilla 2028). Media ± desviación entre pliegues de la media por parche. Última iteración de cada modelo.\n",
         "| modelo | pliegues | tercio | Dice | Jaccard | HD95 (mm) | Dice en dientes de entrenamiento |", "|---|---|---|---|---|---|---|"]
    orden = sorted(res, key=lambda m: -np.mean([media_tercio(v["val"], "total", "dice") for v in res[m].values()]))
    for m in orden:
        folds = res[m]
        for t in TERCIOS:
            g = lambda q, k="val": [media_tercio(v[k], t, q) for v in folds.values()]
            tr = ms(g("dice", "entr")) if t == "total" else ""
            L.append(f"| {m} | {len(folds)} | {t} | {ms(g('dice'))} | {ms(g('jaccard'))} | {ms(g('hd95_mm'))} | {tr} |")
    # diferencia emparejada por diente frente a la referencia
    dientes = {m: {k: v for f in res[m].values() for k, v in por_diente(f["val"]).items()} for m in res}
    if ref in dientes:
        rng = np.random.default_rng(0)
        L += ["", f"## Diferencia de Dice total frente a `{ref}`, emparejada por diente",
              "Positivo = mejor que la referencia. IC 95 %: bootstrap (10 000 remuestreos) sobre dientes. "
              "Si el intervalo contiene el 0, la diferencia no está demostrada con estos dientes.\n",
              "| modelo | dientes | diferencia media | IC 95 % | dientes en que gana |", "|---|---|---|---|---|"]
        for m in orden:
            if m == ref:
                continue
            comun = sorted(set(dientes[m]) & set(dientes[ref]))
            if not comun:
                continue
            dif = np.array([dientes[m][t] - dientes[ref][t] for t in comun])
            bs = rng.choice(dif, (10000, len(dif))).mean(1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            L.append(f"| {m} | {len(comun)} | {dif.mean():+.3f} | [{lo:+.3f}, {hi:+.3f}] | {(dif > 0).sum()} de {len(dif)} |")
    L += ["", "## Dice total por diente de validación", "",
          "| diente | " + " | ".join(orden) + " |", "|---|" + "---|" * len(orden)]
    for t in sorted({t for m in dientes for t in dientes[m]}):
        L.append(f"| {t} | " + " | ".join(f"{dientes[m][t]:.3f}" if t in dientes[m] else "—" for m in orden) + " |")
    (OUT / "resumen.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parches", type=int, default=48, help="parches de validación por pliegue")
    ap.add_argument("--parches-entrenamiento", type=int, default=24, help="parches de dientes de entrenamiento por pliegue")
    ap.add_argument("--referencia", default="nnunet")
    ap.add_argument("--solo-resumen", action="store_true")
    ap.add_argument("--pliegues", type=int, nargs="*", default=None, help="solo estos pliegues (pruebas)")
    ap.add_argument("--salida", type=Path, default=None, help="otra carpeta de salida (pruebas)")
    ap.add_argument("--sin-tta", action="store_true", help="nnU-Net sin test-time augmentation (solo pruebas rápidas)")
    a = ap.parse_args()
    global OUT
    if a.salida:
        OUT = a.salida
    if a.sin_tta:
        NN_EXTRA.append("--disable_tta")
    plan = json.loads((CMP / "plan.json").read_text())
    if not a.solo_resumen:
        torch.set_default_device(DEV)
        cortos = nombres_cortos()
        for i in (a.pliegues if a.pliegues is not None else range(len(plan["pliegues"]))):
            d, info = banco(plan, i, a.parches, a.parches_entrenamiento)
            tareas = [("umbral", lambda: eval_umbral(d, info))]
            for run in sorted(RUNS.glob(f"*_fold{i}")):
                if (run / "last.pt").exists() and (run / "metrics.json").exists():
                    base = re.sub(rf"_fold{i}$", "", run.name)
                    tareas.append((cortos.get(base, base), lambda run=run: (comprobar_run(run, plan, i), eval_red(run, d, info))[1]))
            for b, nombre in NN_BASES.items():
                ds_dir = NN_WORK / "results" / f"Dataset{b + i}_fold{i}"
                if ds_dir.exists() and any((p / "fold_all" / "checkpoint_final.safetensors").exists() or
                                           (p / "fold_all" / "checkpoint_final.pth").exists() for p in ds_dir.iterdir() if p.is_dir()):
                    tareas.append((nombre, lambda ds_dir=ds_dir, b=b, nombre=nombre: eval_nnunet(ds_dir, b + i, nombre, i, d, info)[0]))
            for nombre, f in tareas:
                dest = OUT / nombre / f"fold{i}.json"
                if dest.exists():
                    continue
                print(f"evaluando {nombre} en el pliegue {i}", flush=True)
                try:
                    r = f()
                except AssertionError:
                    raise                                    # fuga de datos o banco distinto: parar siempre
                except Exception as e:                       # un modelo que falla no para a los demás
                    print(f"FALLÓ {nombre} pliegue {i}: {type(e).__name__}: {e}", flush=True)
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(json.dumps({"pliegue": i, "dientes_val": plan["pliegues"][i], **r}))
    resumen(a.referencia)


if __name__ == "__main__":
    main()
