"""Búsqueda de parámetros: tipo de red, pérdida, optimizador, tasa de aprendizaje, regularización y tamaño de lote.

    python buscar_parametros.py [--iterations 2000] [--pliegues 0 1]

Diseño (fijado antes de ver resultados):
- Se cambia UN factor cada vez respecto a la receta base (configs/sim_canal_unet_largo.yml), en entrenamientos cortos
  (2000 iteraciones, mismo coseno) en los pliegues 0 y 1 (8 dientes de validación). Solo dientes de validación de
  esos pliegues: los de test (plan.json) no se tocan nunca.
- Antes de cada variante nueva, una SONDA de 30 iteraciones mide memoria y velocidad: si no cabe en la GPU
  (> 14,5 GB) o va lenta (> 1,5 s por paso de red = desborde a la RAM), se descarta sin entrenarla.
- Cada variante se mide con reevaluar.py (48 parches por pliegue, los mismos para todas).
- Fase 2: se combinan los ganadores de cada grupo (los que superan a la base en Dice medio por diente) en UNA
  variante combinada, que también se entrena y mide.
- Se elige la de mayor Dice total medio por diente en los 8 dientes y se escribe configs/sim_canal_mejor.yml (receta
  completa, 8000 iteraciones las pone comparar_modelos.py). Sesgo conocido: los pliegues 0 y 1 sirven para elegir y
  luego también entran en la media de 4 pliegues; la cifra honesta es la del test, al final, una sola vez.
- Límite conocido: 2000 iteraciones premian lo que aprende rápido (p. ej. una tasa alta); no garantiza que sea lo
  mejor a 8000.
Salida: results/busqueda/ (variantes.json, sondas, ranking.md) y configs/busqueda/*.yml. Reanudable.
"""
import argparse
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
CMP = HERE / "results" / "comparacion_modelos"
OUTB = HERE / "results" / "busqueda"
CFGB = HERE / "configs" / "busqueda"
BASE = HERE / "configs" / "sim_canal_unet_largo.yml"
PY = sys.executable

# grupo -> {nombre: cambios respecto a la base}. "base" es la receta actual.
VARIANTES = {
    "base": {"base": {}},
    "optimizador": {
        "lr3e-4": {"optimizer": {"learning_rate": 3e-4}},
        "lr3e-3": {"optimizer": {"learning_rate": 3e-3}},
        "adamw_wd1e-2": {"optimizer": {"name": "AdamW", "weight_decay": 1e-2}},
        "sgd_nnunet": {"optimizer": {"name": "SGD", "learning_rate": 1e-2, "momentum": 0.99, "nesterov": True, "weight_decay": 3e-5},
                       "trainer": {"lr_schedule": "poly", "grad_clip": 12}},
        "warmup200": {"trainer": {"warmup_iters": 200}},
    },
    "regularizacion": {
        "dropout0": {"model": {"dropout": 0.0}},
        "dropout0.3": {"model": {"dropout": 0.3}},
        "clip12": {"trainer": {"grad_clip": 12}},
    },
    "perdida": {
        "tversky_a3b7": {"loss": {"name": "SoftTverskyBCE", "bce_weight": 1.0, "tversky_weight": 1.0, "alpha": 0.3, "beta": 0.7}},
        "focal_dice": {"loss": {"name": "SoftDiceFocal", "focal_weight": 1.0, "dice_weight": 1.0, "gamma": 2.0}},
        "dice2_bce1": {"loss": {"dice_weight": 2.0}},
    },
    "red": {
        "resunet": {"model": {"name": "CanalResUNet3D"}},
        "ancho32": {"model": {"init_features": 32}},
        "prof5": {"model": {"depth": 5}},
    },
    "lote": {
        "lote4": {"data": {"batch_size": 4}},
    },
}


def mezclar(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = mezclar(out.get(k, {}), v) if isinstance(v, dict) else v
    return out


def cfg_de(nombre, cambios):
    c = mezclar(yaml.safe_load(BASE.read_text(encoding="utf-8")), cambios)
    c["title"] = f"busqueda_{nombre}"
    # rutas absolutas: train_sim.py resuelve las relativas desde la carpeta padre del yml, y estos viven en configs/busqueda/
    for k in ("root", "simulator_config"):
        c["data"][k] = str((HERE / c["data"][k]).resolve())
    c["project_dir"] = str(HERE / "results" / "entrenamientos_sim")
    c["trainer"]["val_every"] = 500
    CFGB.mkdir(parents=True, exist_ok=True)
    f = CFGB / f"{nombre}.yml"
    f.write_text("# generado por buscar_parametros.py\n" + yaml.safe_dump(c, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return f, c


def sonda(nombre, cfg_file, plan):
    """30 iteraciones: ¿cabe y va a buena velocidad? Resultado en results/busqueda/sondas/<nombre>.json."""
    dest = OUTB / "sondas" / f"{nombre}.json"
    if dest.exists():
        return json.loads(dest.read_text())
    c = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    c["title"], c["project_dir"] = f"sonda_{nombre}", str(HERE / "results" / "sondas")
    tmp = OUTB / "sondas" / f"{nombre}.yml"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(yaml.safe_dump(c, sort_keys=False, allow_unicode=True), encoding="utf-8")
    run = HERE / "results" / "sondas" / f"sonda_{nombre}"
    shutil.rmtree(run, ignore_errors=True)
    r = subprocess.run([PY, "train_sim.py", "-c", str(tmp), "--holdout", *plan["pliegues"][0], "--exclude", *plan["test"],
                        *plan["excluidos"], "--iterations", "30", "--seed", "33"], cwd=HERE, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    res = {"ok": False, "motivo": ""}
    if r.returncode != 0 or not (run / "metrics.json").exists():
        res["motivo"] = "falló: " + (r.stderr or r.stdout)[-1500:]
    else:
        s = json.loads((run / "metrics.json").read_text())["resumen"]
        res.update(gpu_pico_GB=s["gpu_pico_GB"], s_red_por_it=s["s_en_la_red_por_it"], s_datos_por_it=s["s_esperando_datos_por_it"],
                   parametros_M=s["parametros_M"])
        # 13,5 y no 14,5: en el entrenamiento real el pico sube 1-2 GB sobre el de la sonda (resunet 13,3 -> 14,4;
        # lote4 14,3 -> 16,5, que desbordó a la RAM y fue a 9 s/it; visto el 2026-12-30)
        if s["gpu_pico_GB"] > 13.5:
            res["motivo"] = f"no cabe: {s['gpu_pico_GB']:.1f} GB"
        elif s["s_en_la_red_por_it"] > 1.5:
            res["motivo"] = f"demasiado lenta: {s['s_en_la_red_por_it']:.2f} s/it de red (¿desborde a la RAM?)"
        else:
            res["ok"] = True
    shutil.rmtree(run, ignore_errors=True)
    dest.write_text(json.dumps(res, indent=1))
    print(f"sonda {nombre}: {res}", flush=True)
    return res


def entrenar(nombre, cfg_file, plan, pliegues, iters):
    for i in pliegues:
        marca = HERE / "results" / "entrenamientos_sim" / f"busqueda_{nombre}_fold{i}" / "metrics.json"
        if marca.exists():
            continue
        print(f">> {nombre} pliegue {i}", flush=True)
        subprocess.run([PY, "train_sim.py", "-c", str(cfg_file), "--holdout", *plan["pliegues"][i], "--exclude", *plan["test"],
                        *plan["excluidos"], "--iterations", str(iters), "--tag", f"fold{i}", "--seed", "33", "--resume"], cwd=HERE)


def puntos(nombre, pliegues):
    """Dice total medio por diente de validación (reevaluación con 48 parches) en los pliegues dados."""
    vals = []
    for i in pliegues:
        f = CMP / "reevaluacion" / f"busqueda_{nombre}" / f"fold{i}.json"
        if not f.exists():
            return None
        g = {}
        for fila in json.loads(f.read_text())["val"]:
            g.setdefault(fila["diente"], []).append(fila["total"]["dice"])
        vals += [float(np.nanmean(v)) for v in g.values()]
    return float(np.mean(vals)), vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=2000)
    ap.add_argument("--pliegues", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()
    plan = json.loads((CMP / "plan.json").read_text())
    OUTB.mkdir(parents=True, exist_ok=True)
    todas = {n: (g, ch) for g, d in VARIANTES.items() for n, ch in d.items()}

    # fase 1: un factor cada vez
    estado = {}
    for nombre, (grupo, cambios) in todas.items():
        cfg_file, _ = cfg_de(nombre, cambios)
        s = sonda(nombre, cfg_file, plan)
        estado[nombre] = {"grupo": grupo, "cambios": cambios, "sonda": s}
        if s["ok"]:
            entrenar(nombre, cfg_file, plan, a.pliegues, a.iterations)
    subprocess.run([PY, "reevaluar.py"], cwd=HERE)

    # fase 2: combinar los ganadores de cada grupo
    for n in estado:
        estado[n]["puntos"] = puntos(n, a.pliegues) if estado[n]["sonda"]["ok"] else None
    base = estado["base"]["puntos"][0]
    comb, ganadores = {}, []
    for g in VARIANTES:
        if g == "base":
            continue
        cand = [(estado[n]["puntos"][0], n) for n in VARIANTES[g] if estado[n]["puntos"]]
        if cand and max(cand)[0] > base:
            ganadores.append(max(cand)[1])
            comb = mezclar(comb, VARIANTES[g][max(cand)[1]])
    if len(ganadores) >= 2:
        nombre = "combinada"
        cfg_file, _ = cfg_de(nombre, comb)
        s = sonda(nombre, cfg_file, plan)
        estado[nombre] = {"grupo": "combinada", "cambios": comb, "sonda": s, "de": ganadores}
        if s["ok"]:
            entrenar(nombre, cfg_file, plan, a.pliegues, a.iterations)
            subprocess.run([PY, "reevaluar.py"], cwd=HERE)
            estado[nombre]["puntos"] = puntos(nombre, a.pliegues)

    # elección y ranking
    validos = {n: e for n, e in estado.items() if e.get("puntos")}
    mejor = max(validos, key=lambda n: validos[n]["puntos"][0])
    rb = np.array(validos["base"]["puntos"][1])
    L = [f"# Búsqueda de parámetros ({a.iterations} iteraciones, pliegues {a.pliegues}, 48 parches por pliegue)\n",
         "Dice total medio por diente de validación. Diferencia emparejada por diente frente a `base`; IC 95 % bootstrap "
         "sobre dientes (si contiene el 0, la mejora no está demostrada).\n",
         "| variante | grupo | Dice | diferencia | IC 95 % | sonda |", "|---|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    for n in sorted(estado, key=lambda n: -(estado[n]["puntos"][0] if estado[n].get("puntos") else -1)):
        e = estado[n]
        if not e.get("puntos"):
            L.append(f"| {n} | {e['grupo']} | — | | | {e['sonda'].get('motivo', '')[:80]} |")
            continue
        dif = np.array(e["puntos"][1]) - rb
        lo, hi = np.percentile(rng.choice(dif, (10000, len(dif))).mean(1), [2.5, 97.5])
        so = e["sonda"]
        L.append(f"| {n}{' ⭐' if n == mejor else ''} | {e['grupo']} | {e['puntos'][0]:.3f} | {dif.mean():+.3f} | [{lo:+.3f}, {hi:+.3f}] | "
                 f"{so['gpu_pico_GB']:.1f} GB, {so['s_red_por_it']:.2f} s/it red |")
    if "combinada" in estado:
        L.append(f"\nCombinada = {estado['combinada']['de']}.")
    L.append(f"\nElegida: **{mejor}** -> configs/sim_canal_mejor.yml")
    (OUTB / "ranking.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (OUTB / "variantes.json").write_text(json.dumps(estado, indent=1, default=str))
    c = mezclar(yaml.safe_load(BASE.read_text(encoding="utf-8")), estado[mejor]["cambios"])
    c["title"] = "sim_canal_mejor"
    (HERE / "configs" / "sim_canal_mejor.yml").write_text(
        f"# Elegida por buscar_parametros.py: variante '{mejor}' (ver results/busqueda/ranking.md)\n"
        + yaml.safe_dump(c, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
