"""Bucle de entrenamiento con CBCT simulado (etapa 3: solo infraestructura).

    python train_sim.py -c configs/sim_canal.yml [--holdout Diente_35] [--iterations 200] [--tag fold35]

- Los dientes se descubren por carpeta (dataloader/SimCBCT.py). Se entrena con todos menos los de `holdout`;
  la validación usa parches FIJOS (semilla fija) del diente dejado fuera, nunca recortes del mismo diente.
- Pérdida con etiqueta blanda y mapa de pesos (losses/SoftDiceBCE.py); Adam; bf16.
- Los parches de entrenamiento se centran según `crop.third_weights` del yaml del simulador (por defecto a partes
  iguales entre tercios); `--third-weights proporcional` recupera el muestreo antiguo (según el volumen de conducto).
  La validación usa SIEMPRE parches repartidos a partes iguales entre tercios, para que el ápice cuente igual.
- Métricas por tercios (apical, medio, coronal) en cada validación (metrics_canal.py).
- Guarda en project_dir/<title>_<tag>/: log.txt, metrics.json, last.pt, config.yml.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from dataloader.SimCBCT import SimCBCT, discover_teeth
from losses.SoftDiceBCE import SoftDiceBCE
from losses.SoftDiceBCEclDice import SoftDiceBCEclDice
from losses.VariantesPerdida import SoftDiceFocal, SoftTverskyBCE
from metrics_canal import metrics_by_thirds
from models.CanalAttUNet3D import CanalAttUNet3D
from models.CanalResUNet3D import CanalResUNet3D
from models.CanalUNet3D import CanalUNet3D


def build_model(cfg):
    m = cfg["model"]
    redes = {"CanalUNet3D": CanalUNet3D, "CanalAttUNet3D": CanalAttUNet3D, "CanalResUNet3D": CanalResUNet3D}
    assert m["name"] in redes, f"red desconocida {m['name']}; hay {list(redes)}"
    cls = redes[m["name"]]
    return cls(1, 1, m["init_features"], m["depth"], m["dropout"])


@torch.no_grad()
def validate(model, bank, loss_fn, amp, voxel_mm=0.075, mf=torch.contiguous_format):
    model.eval()
    agg = {k: {"dice": [], "jaccard": [], "hd95_mm": []} for k in ("apical", "medio", "coronal", "total")}
    losses = []
    for item in bank:
        x, y, w = item["image"][None].to(memory_format=mf), item["target"][None], item["weight"][None]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logit = model(x)
        losses.append(float(loss_fn(logit, y, w)))
        pred = (torch.sigmoid(logit.float())[0, 0] > 0.5).cpu().numpy()
        gt = item["label"][0].cpu().numpy() > 0
        keep = item["weight"][0].cpu().numpy() > 0           # lo ignorado no cuenta en las métricas
        r = metrics_by_thirds(pred & keep, gt & keep, item["meta"]["thirds"], voxel_mm)
        for k in agg:
            for q in ("dice", "jaccard", "hd95_mm"):
                agg[k][q].append(r[k][q])
    model.train()
    out = {k: {q: (float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")) for q, v in d.items()} for k, d in agg.items()}
    out["loss"] = float(np.mean(losses))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", type=Path, required=True)
    ap.add_argument("--holdout", nargs="*", default=None, help="sustituye a data.holdout")
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=None, help="sustituye a seed del yml (muestreo y pesos iniciales)")
    ap.add_argument("--third-weights", choices=["config", "equilibrado", "proporcional"], default="config",
                    help="muestreo de entrenamiento por tercios: el del yaml del simulador, a partes iguales o proporcional al volumen")
    ap.add_argument("--exclude", nargs="*", default=[], help="dientes de TEST: no se usan ni para entrenar ni para validar")
    ap.add_argument("--val-patches", type=int, default=None, help="sustituye a data.val_patches")
    ap.add_argument("--resume", action="store_true",
                    help="si existe ckpt.pt en la carpeta de salida, continúa desde ahí (se guarda cada trainer.ckpt_every it.)")
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    base = a.config.resolve().parent.parent
    d = cfg["data"]
    holdout = a.holdout if a.holdout is not None else d["holdout"]
    iters = a.iterations or cfg["trainer"]["iterations"]
    cfg["trainer"]["iterations"] = iters                 # que config.yml y last.pt guarden lo que se entrenó de verdad
    root = (base / d["root"]).resolve()
    sim_cfg = (base / d["simulator_config"]).resolve()
    seed = cfg["seed"] if a.seed is None else a.seed
    over = {"config": {}, "equilibrado": {"third_weights": [1, 1, 1]}, "proporcional": {"third_weights": None}}[a.third_weights]
    torch.manual_seed(seed)
    np.random.seed(seed)
    assert torch.cuda.is_available(), "hace falta GPU (la máquina del laboratorio)"
    torch.set_default_device("cuda")

    names = [p.name for p in discover_teeth(root) if p.name not in a.exclude]
    assert not set(holdout) & set(a.exclude), "un diente no puede ser a la vez de validación y de test"
    train_names = [n for n in names if n not in holdout]
    assert train_names, "no queda ningún diente para entrenar"
    print(f"dientes: {names} | entrenamiento: {train_names} | fuera (validación): {holdout}")
    out_dir = (base / cfg["project_dir"] / f"{cfg['title']}{('_' + a.tag) if a.tag else ''}")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yml").write_text(yaml.safe_dump({**cfg, "holdout_usado": holdout, "dientes_entrenamiento": train_names,
                                                  "semilla_usada": seed, "muestreo_tercios_entrenamiento": a.third_weights}), encoding="utf-8")

    train = SimCBCT(root, train_names, sim_cfg, seed=seed, prefetch=d["prefetch"], crop_overrides=over,
                    workers=d.get("workers", 1), side_stream=d.get("side_stream", False),
                    readers=d.get("readers", 0))
    n_val = a.val_patches or d["val_patches"]
    bank = (SimCBCT(root, holdout, sim_cfg, seed=0, prefetch=0, crop_overrides={"third_weights": [1, 1, 1]})
            .fixed_bank(n_val, seed=12345) if holdout else [])

    # parches fijos de dientes DE ENTRENAMIENTO: si aquí el Dice es mucho mayor que en los dientes fuera, hay sobreajuste
    train_bank = (SimCBCT(root, train_names[:4], sim_cfg, seed=0, prefetch=0, crop_overrides={"third_weights": [1, 1, 1]})
                  .fixed_bank(n_val, seed=54321) if holdout else [])

    torch.backends.cudnn.benchmark = cfg["trainer"].get("cudnn_benchmark", False)   # tamaños fijos: elige el kernel más rápido
    # channels_last_3d: otro orden de los datos en memoria que las convoluciones 3D de las tarjetas modernas aprovechan
    # mejor. MEDIDO (red sola, lote 2 de 128³, bf16): 0,26 -> 0,14 s/it en CanalUNet3D y 0,30 -> 0,15 en CanalAttUNet3D
    mf = torch.channels_last_3d if cfg["trainer"].get("channels_last", False) else torch.contiguous_format
    model = build_model(cfg).cuda().to(memory_format=mf)
    o = cfg["optimizer"]
    # Adam (weight_decay = penalización L2 dentro del gradiente), AdamW (weight decay «desacoplado», la forma correcta
    # de regularizar con Adam) o SGD con momento de Nesterov (la receta de nnU-Net: lr 0,01, momento 0,99, poly)
    if o["name"] == "Adam":
        opt = torch.optim.Adam(model.parameters(), lr=o["learning_rate"], weight_decay=o["weight_decay"])
    elif o["name"] == "AdamW":
        opt = torch.optim.AdamW(model.parameters(), lr=o["learning_rate"], weight_decay=o["weight_decay"])
    elif o["name"] == "SGD":
        opt = torch.optim.SGD(model.parameters(), lr=o["learning_rate"], momentum=o.get("momentum", 0.99),
                              nesterov=o.get("nesterov", True), weight_decay=o["weight_decay"])
    else:
        raise ValueError(f"optimizador desconocido: {o['name']}")
    L = cfg["loss"]
    if L["name"] == "SoftDiceBCE":
        loss_fn = SoftDiceBCE(L["bce_weight"], L["dice_weight"])
    elif L["name"] == "SoftDiceBCEclDice":
        loss_fn = SoftDiceBCEclDice(L["bce_weight"], L["dice_weight"], L.get("cl_weight", 1.0), L.get("skel_iters", 4))
    elif L["name"] == "SoftTverskyBCE":
        loss_fn = SoftTverskyBCE(L.get("bce_weight", 1.0), L.get("tversky_weight", 1.0), L.get("alpha", 0.3), L.get("beta", 0.7))
    elif L["name"] == "SoftDiceFocal":
        loss_fn = SoftDiceFocal(L.get("focal_weight", 1.0), L.get("dice_weight", 1.0), L.get("gamma", 2.0))
    else:
        raise ValueError(f"pérdida desconocida: {L['name']}")
    amp = cfg["trainer"]["amp"] == "bf16"
    # tasa de aprendizaje: constante (por defecto, como en las configs anteriores) o `cosine` (baja de lr a 1 % de lr
    # siguiendo medio coseno en las `iters` iteraciones; fijo, no se ajusta con los datos de validación)
    # `poly`: lr·(1 - it/iters)^0,9 (nnU-Net). `warmup_iters` > 0: la tasa sube en línea recta desde casi 0 al principio.
    sched, kind, warm = None, cfg["trainer"].get("lr_schedule", "constant"), int(cfg["trainer"].get("warmup_iters", 0))
    if kind == "cosine" and not warm:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=0.01 * o["learning_rate"])
    elif kind in ("cosine", "poly", "constant") and (kind != "constant" or warm):
        def factor(k):                                  # k = pasos dados (0 al principio)
            if k < warm:
                return (k + 1) / warm
            u = (k - warm) / max(1, iters - warm)
            if kind == "cosine":
                return float(0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * u)))
            return float((1 - min(u, 1.0)) ** 0.9) if kind == "poly" else 1.0
        sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    elif kind != "constant":
        raise ValueError(f"lr_schedule desconocido: {kind}")
    clip = float(cfg["trainer"].get("grad_clip", 0))     # recorte de la norma del gradiente (nnU-Net usa 12); 0 = no
    n_par = sum(p.numel() for p in model.parameters())
    print(f"modelo {cfg['model']['name']}: {n_par / 1e6:.2f} M parámetros | lote {d['batch_size']} | {iters} iteraciones")

    # punto de guardado: modelo, optimizador, planificador, contadores, historial y estado de los generadores aleatorios.
    # Se escribe en un fichero temporal y se renombra, así un corte a mitad de escritura no lo deja a medias.
    ckpt_path, ck_every = out_dir / "ckpt.pt", int(cfg["trainer"].get("ckpt_every", 0))
    history, t_data, t_step, t_off, start_it = [], 0.0, 0.0, 0.0, 1
    if a.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cuda", weights_only=False)
        assert ck["iters"] == iters and ck["holdout"] == holdout and ck["seed"] == seed, "el punto de guardado es de otra configuración"
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if sched is not None:
            sched.load_state_dict(ck["sched"])
        history, t_data, t_step, t_off, start_it = ck["history"], ck["t_data"], ck["t_step"], ck["t_s"], ck["it"] + 1
        train.rng.bit_generator.state = ck["np_rng"]
        torch.set_rng_state(ck["torch_rng"].cpu())
        torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        print(f"RETOMADO desde la iteración {ck['it']} ({ckpt_path})", flush=True)
    log = open(out_dir / "log.txt", "w", encoding="utf-8")
    for r in history:                                   # el registro vuelve a lo que había en el punto de guardado
        log.write(json.dumps(r) + "\n")
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    model.train()
    for it in range(start_it, iters + 1):
        t0 = time.time()
        b = train.next_batch(d["batch_size"])
        torch.cuda.synchronize()
        t1 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logit = model(b["image"].to(memory_format=mf))
        loss = loss_fn(logit, b["target"], b["weight"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        if sched is not None:
            sched.step()
        torch.cuda.synchronize()
        t2 = time.time()
        t_data += t1 - t0
        t_step += t2 - t1
        row = {"it": it, "loss": float(loss), "t_s": round(t_off + time.time() - t_start, 2)}
        if it % cfg["trainer"]["val_every"] == 0 or it == iters:
            if bank:
                row["val"] = validate(model, bank, loss_fn, amp, mf=mf)
                row["val_entrenamiento"] = validate(model, train_bank, loss_fn, amp, mf=mf)
            row["lr"] = opt.param_groups[0]["lr"]
            row["s_por_it_datos"] = t_data / it
            row["s_por_it_red"] = t_step / it
            row["gpu_pico_GB"] = torch.cuda.max_memory_allocated() / 1e9
            print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()
        history.append(row)
        if ck_every and it % ck_every == 0 and it < iters:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict() if sched else None,
                        "it": it, "iters": iters, "holdout": holdout, "seed": seed, "history": history,
                        "t_data": t_data, "t_step": t_step, "t_s": t_off + time.time() - t_start,
                        "np_rng": train.rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state()}, out_dir / "ckpt.tmp")
            (out_dir / "ckpt.tmp").replace(ckpt_path)
    total = t_off + time.time() - t_start
    train.close()
    torch.save({"model": model.state_dict(), "cfg": cfg, "holdout": holdout}, out_dir / "last.pt")
    summary = {"iteraciones": iters, "segundos_total": total, "s_por_iteracion": total / iters,
               "s_esperando_datos_por_it": t_data / iters, "s_en_la_red_por_it": t_step / iters,
               "gpu_pico_GB": torch.cuda.max_memory_allocated() / 1e9, "parametros_M": n_par / 1e6,
               "dientes_entrenamiento": train_names, "dientes_fuera": holdout,
               "validacion_final": next((r["val"] for r in reversed(history) if "val" in r), None),
               "dientes_test_excluidos": a.exclude,
               "entrenamiento_final": next((r["val_entrenamiento"] for r in reversed(history) if "val_entrenamiento" in r), None)}
    (out_dir / "metrics.json").write_text(json.dumps({"resumen": summary, "historia": history}, indent=1))
    ckpt_path.unlink(missing_ok=True)                   # terminado: el punto de guardado ya no hace falta
    print("RESUMEN", json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
