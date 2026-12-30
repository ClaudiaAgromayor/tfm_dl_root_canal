"""Informe para estudiar los entrenamientos: curvas, comparaciones, imágenes de parches y tablas.

    python informe_entrenamiento.py [--sin-imagenes] [--modelos-imagen nnunet unet_largo] [--salida results/informe]

Se puede lanzar en cualquier momento, también con entrenamientos en marcha: solo lee lo que ya existe y trabaja en
CPU (no quita GPU). Solo hace figuras y tablas: qué significan y qué se concluye está en docs/ENTRENAMIENTO.md
(el único documento de entrenamiento y resultados; enlaza estas figuras por su nombre, que no cambia al regenerar).

Qué lee:
- results/entrenamientos_sim/<run>/metrics.json: la pérdida de CADA iteración y las validaciones periódicas
  (Dice/Jaccard/HD95 por tercio en dientes de validación y de entrenamiento, pérdida, tasa de aprendizaje, tiempos).
- D:\\nnunet_work\\results/Dataset5xx_*/.../training_log_*.txt: la curva de nnU-Net por época.
- results/comparacion_modelos/reevaluacion/<modelo>/fold*.json: las métricas de cada parche de la reevaluación
  (48 parches por pliegue), que es la medida fiable para comparar modelos.
- results/busqueda/sondas/*.json: memoria y velocidad de cada variante de la búsqueda.
- Los bancos fijos de parches (imágenes) y las predicciones de nnU-Net guardadas por reevaluar.py; las predicciones
  de las redes propias se calculan aquí en CPU, solo para los parches que se dibujan.

Qué escribe en --salida: curvas/ (una figura por entrenamiento), nnunet/, comparacion/, busqueda/, reevaluacion/,
imagenes/ y tablas/ (CSV con todos los números, para hacer gráficas propias).
"""
import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                      # noqa: E402
import numpy as np                                                   # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE / "results" / "entrenamientos_sim"
REEV = HERE / "results" / "comparacion_modelos" / "reevaluacion"
BUSQ = HERE / "results" / "busqueda"
NN_RES = Path(r"D:\nnunet_work\results")
NN_BASES = {500: "nnunet", 510: "nnunet_largo"}
TERCIOS = ("apical", "medio", "coronal")

# Paleta validada (skill dataviz, superficie blanca): orden fijo, nunca rotado.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS, REF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"
COL_VAL, COL_ENTR = C[0], C[1]                                       # validación = azul, entrenamiento = naranja
COL_TERCIO = {"apical": C[6], "medio": C[3], "coronal": C[2]}
ORDEN_MODELOS = ["umbral", "unet", "unet_cldice", "unet_largo", "attunet_largo", "nnunet", "mejor", "nnunet_largo"]

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
    "legend.frameon": False, "lines.linewidth": 1.6, "axes.axisbelow": True,
})


def color_modelo(m):
    """Color fijo por modelo (sigue a la entidad, no a su puesto en el ranking)."""
    return C[ORDEN_MODELOS.index(m)] if m in ORDEN_MODELOS else REF


def guardar(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def suavizar(y, w):
    if len(y) < w or w < 2:
        return np.arange(len(y)), np.asarray(y)
    k = np.ones(w) / w
    return np.arange(w - 1, len(y)), np.convolve(y, k, mode="valid")


def bootstrap(dif, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    bs = rng.choice(dif, (n, len(dif))).mean(1)
    return np.percentile(bs, [2.5, 97.5])


def escribir_csv(path, filas):
    if not filas:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    claves = list(dict.fromkeys(k for f in filas for k in f))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=claves, delimiter=";")
        w.writeheader()
        w.writerows(filas)


# ============================================================ lectura
def nombre_corto(base):
    try:
        from reevaluar import nombres_cortos
        return nombres_cortos().get(base, base)
    except Exception:
        return base


def leer_runs():
    """{carpeta: {...}} de cada entrenamiento terminado o en marcha (con metrics.json, o solo log.txt si está en curso)."""
    try:
        from reevaluar import nombres_cortos
        cortos = nombres_cortos()
    except Exception:
        cortos = {}
    out = {}
    for run in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        m = re.match(r"(.+)_fold(\d+)$", run.name)
        if not m:
            continue
        mf, lf = run / "metrics.json", run / "log.txt"
        if mf.exists():
            j = json.loads(mf.read_text())
            hist, res, terminado = j["historia"], j["resumen"], True
        elif lf.exists():
            hist = [json.loads(l) for l in lf.read_text().splitlines() if l.startswith("{")]
            res, terminado = {}, False
        else:
            continue
        base = m.group(1)
        out[run.name] = {"run": run, "base": base, "modelo": cortos.get(base, base), "pliegue": int(m.group(2)),
                         "hist": hist, "res": res, "terminado": terminado}
    return out


def leer_nnunet():
    """{(nombre, pliegue): lista de épocas} a partir de los training_log de nnU-Net."""
    out = {}
    if not NN_RES.exists():
        return out
    for ds in sorted(NN_RES.glob("Dataset*_fold*")):
        m = re.match(r"Dataset(\d+)_fold(\d+)", ds.name)
        ident, i = int(m.group(1)), int(m.group(2))
        nombre = NN_BASES.get(ident - i, f"nnunet_{ident - i}")
        logs = sorted(ds.glob("*/fold_all/training_log_*.txt"))
        ep = {}
        for lf in logs:
            cur = None
            for line in lf.read_text(encoding="utf-8", errors="replace").splitlines():
                txt = line.split(": ", 1)[-1].strip()
                if (mm := re.match(r"Epoch (\d+)$", txt)):
                    cur = int(mm.group(1))
                    ep[cur] = {"epoca": cur}
                elif cur is None:
                    continue
                elif txt.startswith("Current learning rate"):
                    ep[cur]["lr"] = float(txt.split(":")[1])
                elif txt.startswith("train_loss"):
                    ep[cur]["train_loss"] = float(txt.split()[1])
                elif txt.startswith("val_loss"):
                    ep[cur]["val_loss"] = float(txt.split()[1])
                elif txt.startswith("Pseudo dice"):
                    nums = re.findall(r"\(([-\d.eE]+)\)", txt) or re.findall(r"[-+]?\d*\.\d+", txt)
                    ep[cur]["pseudo_dice"] = float(nums[0]) if nums else float("nan")
                elif txt.startswith("Epoch time"):
                    ep[cur]["s_por_epoca"] = float(txt.split(":")[1].split()[0])
        filas = [ep[k] for k in sorted(ep) if "train_loss" in ep[k]]
        if filas:
            out[(nombre, i)] = filas
    return out


def leer_reevaluacion():
    """{modelo: {pliegue: json}} de la reevaluación con 48 parches."""
    res = {}
    if not REEV.exists():
        return res
    for m in sorted(p for p in REEV.iterdir() if p.is_dir() and p.name not in ("bancos", "pred_nnunet")):
        for f in sorted(m.glob("fold*.json")):
            res.setdefault(m.name, {})[int(f.stem[4:])] = json.loads(f.read_text())
    return res


def por_diente(res_m, kind="val", q="dice", tercio="total"):
    g = {}
    for fold in res_m.values():
        for f in fold[kind]:
            g.setdefault(f["diente"], []).append(f[tercio][q])
    return {k: float(np.nanmean(v)) for k, v in g.items() if np.isfinite(v).any()}


# ============================================================ 1. curvas de cada entrenamiento
def filas_val(hist, clave):
    return [r for r in hist if clave in r]


def figura_run(nombre, r, dest):
    hist = r["hist"]
    it = np.array([h["it"] for h in hist if "loss" in h])
    loss = np.array([h["loss"] for h in hist if "loss" in h])
    val, ent = filas_val(hist, "val"), filas_val(hist, "val_entrenamiento")
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.2))
    ax = ax.ravel()
    # (a) pérdida
    w = max(25, len(loss) // 80)
    ax[0].plot(it, loss, color=COL_ENTR, alpha=0.18, lw=0.6)
    xs, ys = suavizar(loss, w)
    ax[0].plot(it[xs], ys, color=COL_ENTR, label=f"entrenamiento (media móvil de {w} it.)")
    if val:
        ax[0].plot([v["it"] for v in val], [v["val"]["loss"] for v in val], "o-", color=COL_VAL, ms=4,
                   label="dientes de validación")
    if ent:
        ax[0].plot([v["it"] for v in ent], [v["val_entrenamiento"]["loss"] for v in ent], "s--", color=COL_ENTR, ms=4,
                   lw=1.2, label="dientes de entrenamiento (parches fijos)")
    ax[0].set(title="Pérdida (más baja = mejor)", xlabel="iteración", ylabel="pérdida")
    ax[0].set_ylim(0, max(0.05, np.percentile(loss, 99)) * 1.05)
    ax[0].legend(fontsize=7.5)
    # (b) Dice total validación vs entrenamiento
    for filas, k, col, lab, mk in ((val, "val", COL_VAL, "dientes de validación", "o-"),
                                   (ent, "val_entrenamiento", COL_ENTR, "dientes de entrenamiento", "s--")):
        if filas:
            ax[1].plot([v["it"] for v in filas], [v[k]["total"]["dice"] for v in filas], mk, color=col, ms=4, label=lab)
    ax[1].set(title="Dice total (más alto = mejor)", xlabel="iteración", ylabel="Dice", ylim=(0, 1))
    ax[1].legend(fontsize=7.5, loc="lower right")
    # (c) Dice por tercio en validación
    for t in TERCIOS:
        if val:
            ax[2].plot([v["it"] for v in val], [v["val"][t]["dice"] for v in val], "o-", color=COL_TERCIO[t], ms=4, label=t)
    ax[2].set(title="Dice por tercio (dientes de validación)", xlabel="iteración", ylabel="Dice", ylim=(0, 1))
    ax[2].legend(fontsize=7.5, loc="lower right")
    # (d) HD95
    for filas, k, col, lab, mk in ((val, "val", COL_VAL, "dientes de validación", "o-"),
                                   (ent, "val_entrenamiento", COL_ENTR, "dientes de entrenamiento", "s--")):
        if filas:
            ax[3].plot([v["it"] for v in filas], [v[k]["total"]["hd95_mm"] for v in filas], mk, color=col, ms=4, label=lab)
    ax[3].set(title="HD95 total (más bajo = mejor)", xlabel="iteración", ylabel="mm")
    ax[3].set_ylim(bottom=0)
    ax[3].legend(fontsize=7.5)
    # (e) tasa de aprendizaje
    lr = [(v["it"], v["lr"]) for v in val if "lr" in v]
    if lr:
        ax[4].plot(*zip(*lr), "o-", color=INK2, ms=3)
        ax[4].set(title="Tasa de aprendizaje", xlabel="iteración", ylabel="lr")
        ax[4].ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
    else:
        ax[4].text(0.5, 0.5, "tasa de aprendizaje no registrada\n(entrenamiento anterior al 2026-12-29)",
                   ha="center", va="center", color=INK2, transform=ax[4].transAxes)
        ax[4].set_axis_off()
    # (f) tiempo por iteración
    td = [(v["it"], v["s_por_it_datos"], v["s_por_it_red"]) for v in val if "s_por_it_red" in v]
    if td:
        x, a, b = zip(*td)
        ax[5].plot(x, b, "o-", color=C[6], ms=3, label="en la red (GPU)")
        ax[5].plot(x, a, "s--", color=C[3], ms=3, label="esperando datos (CPU)")
        ax[5].set(title="Segundos por iteración", xlabel="iteración", ylabel="s / it")
        ax[5].set_ylim(bottom=0)
        ax[5].legend(fontsize=7.5)
    else:
        ax[5].text(0.5, 0.5, "tiempos no registrados", ha="center", va="center", color=INK2, transform=ax[5].transAxes)
        ax[5].set_axis_off()
    s = r["res"]
    info = (f"{s.get('iteraciones', it.max() if len(it) else '?')} iteraciones | {s.get('parametros_M', float('nan')):.2f} M parámetros | "
            f"pico GPU {s.get('gpu_pico_GB', float('nan')):.1f} GB | {s.get('s_por_iteracion', float('nan')):.2f} s/it | "
            f"validación: {', '.join(s.get('dientes_fuera', []))}" if s else "EN CURSO")
    fig.suptitle(f"{nombre}\n{info}", fontsize=10.5, y=1.0)
    fig.text(0.5, -0.01, "La validación durante el entrenamiento usa pocos parches (6 por pliegue): es ruidosa. "
             "La medida fiable para comparar modelos es la reevaluación (carpeta reevaluacion/).",
             ha="center", color=INK2, fontsize=8)
    fig.tight_layout()
    guardar(fig, dest)


# ============================================================ 2. nnU-Net
def figura_nnunet(clave, ep, dest):
    nombre, i = clave
    e = [x["epoca"] for x in ep]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    ax[0].plot(e, [x["train_loss"] for x in ep], color=COL_ENTR, label="entrenamiento")
    ax[0].plot(e, [x.get("val_loss", np.nan) for x in ep], color=COL_VAL, label="«validación» interna")
    ax[0].set(title="Pérdida de nnU-Net (Dice negativo + CE: más baja = mejor)", xlabel="época", ylabel="pérdida")
    ax[0].legend(fontsize=7.5)
    pd = np.array([x.get("pseudo_dice", np.nan) for x in ep])
    ax[1].plot(e, pd, "o", color=COL_VAL, ms=2.5, alpha=0.5, label="por época")
    ema = []
    for v in pd:                                                     # misma media exponencial que usa nnU-Net
        ema.append(v if not ema else 0.9 * ema[-1] + 0.1 * v)
    ax[1].plot(e, ema, color=COL_VAL, label="media exponencial")
    ax[1].set(title="Pseudo-Dice interno", xlabel="época", ylabel="Dice", ylim=(0, 1))
    ax[1].legend(fontsize=7.5, loc="lower right")
    ax[2].plot(e, [x.get("lr", np.nan) for x in ep], color=INK2)
    ax[2].set(title="Tasa de aprendizaje (poly)", xlabel="época", ylabel="lr")
    ax[3].plot(e, [x.get("s_por_epoca", np.nan) for x in ep], color=C[6])
    ax[3].set(title="Segundos por época (250 iteraciones)", xlabel="época", ylabel="s")
    ax[3].set_ylim(bottom=0)
    fig.suptitle(f"{nombre}, pliegue {i}", fontsize=10.5)
    fig.text(0.5, -0.04, "OJO: nnU-Net se entrenó con fold «all»: su «validación» interna son los MISMOS parches de "
             "dientes de entrenamiento. No mide generalización; la comparación justa está en reevaluacion/.",
             ha="center", color=INK2, fontsize=8)
    fig.tight_layout()
    guardar(fig, dest)


# ============================================================ 3. comparación de modelos (curvas superpuestas)
def figura_comparacion(runs, modelos, dest, titulo):
    pliegues = sorted({r["pliegue"] for r in runs.values() if r["modelo"] in modelos})
    if not pliegues:
        return
    fig, ax = plt.subplots(2, len(pliegues), figsize=(4.2 * len(pliegues), 6.4), squeeze=False, sharey="row")
    for c, i in enumerate(pliegues):
        for m in modelos:
            r = next((r for r in runs.values() if r["modelo"] == m and r["pliegue"] == i), None)
            if r is None:
                continue
            val = filas_val(r["hist"], "val")
            ax[0, c].plot([v["it"] for v in val], [v["val"]["total"]["dice"] for v in val], "o-", ms=3,
                          color=color_modelo(m), label=m)
            loss = np.array([h["loss"] for h in r["hist"] if "loss" in h])
            xs, ys = suavizar(loss, 100)
            ax[1, c].plot(xs + 1, ys, color=color_modelo(m), label=m)
        ax[0, c].set(title=f"pliegue {i}: Dice en validación", xlabel="iteración", ylim=(0, 1))
        ax[1, c].set(title=f"pliegue {i}: pérdida de entrenamiento (media de 100 it.)", xlabel="iteración")
    ax[0, 0].set_ylabel("Dice (6 parches)")
    ax[1, 0].set_ylabel("pérdida")
    ax[0, -1].legend(fontsize=7.5, loc="lower right")
    fig.suptitle(titulo, fontsize=10.5)
    fig.tight_layout()
    guardar(fig, dest)


# ============================================================ 4. búsqueda de parámetros
def variantes_busqueda():
    try:
        from buscar_parametros import VARIANTES
        return [(g, n) for g, vs in VARIANTES.items() for n in vs]
    except Exception:
        return []


def curva_media(runs, base, clave_fn):
    """Media entre pliegues (0 y 1) de una curva de validación, en las iteraciones comunes."""
    curvas = []
    for r in runs.values():
        if r["base"] == base:
            val = filas_val(r["hist"], "val")
            curvas.append({v["it"]: clave_fn(v) for v in val})
    if not curvas:
        return [], []
    its = sorted(set.intersection(*(set(c) for c in curvas)))
    return its, [float(np.mean([c[k] for c in curvas])) for k in its]


def figuras_busqueda(runs, out):
    vs = [(g, n) for g, n in variantes_busqueda() if any(r["base"] == f"busqueda_{n}" for r in runs.values())]
    if not vs:
        return []
    otros = [(g, n) for g, n in vs if n != "base"]
    filas = int(np.ceil(len(otros) / 4))
    hechas = []
    for clave, titulo, fn, ylim in (
            ("dice", "Dice en validación (media de los pliegues 0 y 1; 6 parches: ruidoso)", lambda v: v["val"]["total"]["dice"], (0, 1)),
            ("perdida", "Pérdida de entrenamiento (media móvil de 100 it.)", None, None)):
        fig, ax = plt.subplots(filas, 4, figsize=(15, 3.0 * filas), squeeze=False, sharex=True, sharey=True)
        for k, (g, n) in enumerate(otros):
            a = ax.ravel()[k]
            for nom, col, lab in (("base", REF, "base"), (n, C[0], n)):
                if fn:
                    x, y = curva_media(runs, f"busqueda_{nom}", fn)
                    a.plot(x, y, "o-", ms=3, color=col, label=lab)
                else:
                    for r in runs.values():
                        if r["base"] == f"busqueda_{nom}":
                            loss = np.array([h["loss"] for h in r["hist"] if "loss" in h])
                            xs, ys = suavizar(loss, 100)
                            a.plot(xs + 1, ys, color=col, lw=1.2, label=lab if r["pliegue"] == 0 else None)
            a.set_title(f"{n}  ({g})", fontsize=9)
            if ylim:
                a.set_ylim(*ylim)
            a.legend(fontsize=7, loc="lower right" if fn else "upper right")
        for a in ax.ravel()[len(otros):]:
            a.set_axis_off()
        fig.suptitle(f"Búsqueda de parámetros: {titulo}. Gris = receta base; azul = la variante", fontsize=10.5)
        fig.tight_layout()
        guardar(fig, out / f"busqueda_{clave}.png")
        hechas.append(f"busqueda_{clave}.png")
    return hechas


def figura_sondas(out):
    sondas = []
    for f in sorted((BUSQ / "sondas").glob("*.json")) if (BUSQ / "sondas").exists() else []:
        j = json.loads(f.read_text())
        sondas.append({"variante": f.stem, **j})
    if not sondas:
        return sondas
    fig, ax = plt.subplots(1, 2, figsize=(13, 0.32 * len(sondas) + 1.4), sharey=True)
    y = np.arange(len(sondas))
    pico = [s.get("gpu_pico_GB", np.nan) for s in sondas]
    vel = [s.get("s_red_por_it", np.nan) for s in sondas]
    col = [C[0] if s.get("ok") else C[7] for s in sondas]
    ax[0].barh(y, pico, color=col, height=0.6)
    ax[0].axvline(14.5, color=INK, lw=1, ls="--")
    ax[0].text(14.5, len(sondas) - 0.4, " límite 14,5 GB", color=INK, fontsize=8, va="bottom")
    ax[0].set(title="Pico de memoria de PyTorch en la GPU (de 16 GB)", xlabel="GB")
    ax[1].barh(y, vel, color=col, height=0.6)
    ax[1].axvline(1.5, color=INK, lw=1, ls="--")
    ax[1].set(title="Segundos por iteración en la red (sonda de 30 it.)", xlabel="s / it")
    ax[0].set_yticks(y, [s["variante"] + ("" if s.get("ok") else "  (descartada)") for s in sondas])
    ax[0].invert_yaxis()
    fig.suptitle("Sondas de la búsqueda (azul = aceptada, rojo = descartada)", fontsize=10.5)
    fig.tight_layout()
    guardar(fig, out / "sondas.png")
    return sondas


# ============================================================ 5. reevaluación (la comparación fiable)
def figuras_reevaluacion(res, out, modelos, ref, sufijo, titulo):
    modelos = [m for m in modelos if m in res]
    if not modelos:
        return {}
    dd = {m: por_diente(res[m]) for m in modelos}
    orden = sorted(modelos, key=lambda m: np.mean(list(dd[m].values())))
    hechas = {}
    # A. Dice por diente
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(orden) + 1.5))
    rng = np.random.default_rng(1)
    for k, m in enumerate(orden):
        v = np.array(list(dd[m].values()))
        ax.scatter(v, k + rng.uniform(-0.15, 0.15, len(v)), s=16, color=color_modelo(m) if m in ORDEN_MODELOS else C[0],
                   alpha=0.55, edgecolor="white", linewidth=0.5)
        ax.plot(v.mean(), k, "D", ms=8, color=INK, mec="white", mew=1.5)
        ax.text(1.005, k, f"{v.mean():.3f}", va="center", fontsize=8, color=INK, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(orden)), orden)
    ax.set(xlabel="Dice total medio por diente de validación", title=f"{titulo}: cada punto es un diente, ◆ = media")
    ax.set_xlim(left=max(0, min(min(d.values()) for d in dd.values()) - 0.05), right=1)
    guardar(fig, out / f"dice_por_diente{sufijo}.png")
    hechas["dice_por_diente"] = f"dice_por_diente{sufijo}.png"
    # B. por tercios
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(orden) + 1.5))
    for k, m in enumerate(orden):
        for d_, t in zip((-0.2, 0, 0.2), TERCIOS):
            v = np.mean(list(por_diente(res[m], tercio=t).values()))
            ax.plot(v, k + d_, "o", ms=7, color=COL_TERCIO[t], mec="white", mew=1, label=t if k == 0 else None)
    ax.set_yticks(range(len(orden)), orden)
    ax.set(xlabel="Dice medio (sobre dientes)", title=f"{titulo}: Dice por tercio")
    ax.legend(fontsize=8, loc="lower left")
    guardar(fig, out / f"tercios{sufijo}.png")
    hechas["tercios"] = f"tercios{sufijo}.png"
    # C. diferencia emparejada frente a la referencia
    if ref in dd:
        otros = [m for m in orden if m != ref]
        fig, ax = plt.subplots(figsize=(8, 0.5 * len(otros) + 1.5))
        filas = []
        for k, m in enumerate(otros):
            comun = sorted(set(dd[m]) & set(dd[ref]))
            if not comun:
                continue
            dif = np.array([dd[m][t] - dd[ref][t] for t in comun])
            lo, hi = bootstrap(dif)
            col = C[0] if lo > 0 else (C[7] if hi < 0 else REF)
            ax.plot([lo, hi], [k, k], color=col, lw=3, solid_capstyle="round")
            ax.plot(dif.mean(), k, "o", ms=8, color=col, mec="white", mew=1.5)
            ax.text(1.005, k, f"{dif.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] · gana en {(dif > 0).sum()}/{len(dif)}",
                    va="center", fontsize=7.5, color=INK, transform=ax.get_yaxis_transform())
            filas.append({"modelo": m, "referencia": ref, "dientes": len(dif), "diferencia": dif.mean(), "ic_lo": lo,
                          "ic_hi": hi, "gana_en": int((dif > 0).sum())})
        ax.axvline(0, color=INK, lw=1)
        ax.set_yticks(range(len(otros)), otros)
        ax.set(xlabel=f"diferencia de Dice frente a {ref} (positivo = mejor)",
               title=f"{titulo}: diferencia emparejada por diente, IC 95 % (bootstrap)")
        guardar(fig, out / f"diferencia{sufijo}.png")
        hechas["diferencia"] = f"diferencia{sufijo}.png"
        hechas["_filas_dif"] = filas
    # D. sobreajuste: dientes de entrenamiento frente a validación
    fig, ax = plt.subplots(figsize=(6, 5.6))
    for m in orden:
        xs = [np.nanmean([f["total"]["dice"] for f in v["entr"]]) for v in res[m].values() if v.get("entr")]
        ys = [np.nanmean([f["total"]["dice"] for f in v["val"]]) for v in res[m].values() if v.get("entr")]
        ax.scatter(xs, ys, s=40, color=color_modelo(m) if m in ORDEN_MODELOS else C[0], edgecolor="white", label=m)
    lim = ax.get_xlim()[0], 1
    ax.plot(lim, lim, color=INK2, lw=1, ls="--")
    ax.text(0.98, 0.985, "y = x", transform=ax.transAxes, ha="right", va="top", color=INK2, fontsize=8)
    ax.set(xlabel="Dice en dientes de ENTRENAMIENTO", ylabel="Dice en dientes de VALIDACIÓN",
           title=f"{titulo}: sobreajuste (cada punto = un pliegue)\nlejos por debajo de la diagonal = memoriza")
    ax.legend(fontsize=7.5, loc="lower right")
    guardar(fig, out / f"sobreajuste{sufijo}.png")
    hechas["sobreajuste"] = f"sobreajuste{sufijo}.png"
    # E. mapa diente x modelo
    dientes = sorted({t for m in orden for t in dd[m]}, key=lambda t: int(t.split("_")[1]))
    M = np.array([[dd[m].get(t, np.nan) for m in orden[::-1]] for t in dientes])
    fig, ax = plt.subplots(figsize=(1.0 * len(orden) + 2.5, 0.36 * len(dientes) + 1.6))
    im = ax.imshow(M, cmap="Blues", vmin=np.nanmin(M), vmax=np.nanmax(M), aspect="auto")
    for (a, b), v in np.ndenumerate(M):
        if np.isfinite(v):
            ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if v > np.nanmin(M) + 0.6 * (np.nanmax(M) - np.nanmin(M)) else INK)
    ax.set_xticks(range(len(orden)), orden[::-1], rotation=30, ha="right")
    ax.set_yticks(range(len(dientes)), dientes)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04, label="Dice")
    ax.set_title(f"{titulo}: Dice por diente de validación")
    guardar(fig, out / f"mapa_dientes{sufijo}.png")
    hechas["mapa"] = f"mapa_dientes{sufijo}.png"
    # F. HD95 por diente
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(orden) + 1.5))
    for k, m in enumerate(orden):
        v = np.array(list(por_diente(res[m], q="hd95_mm").values()))
        ax.scatter(v, k + rng.uniform(-0.15, 0.15, len(v)), s=16, color=color_modelo(m) if m in ORDEN_MODELOS else C[0],
                   alpha=0.55, edgecolor="white", linewidth=0.5)
        ax.plot(np.median(v), k, "D", ms=8, color=INK, mec="white", mew=1.5)
    ax.set_yticks(range(len(orden)), orden)
    ax.set_xscale("log")
    ax.set(xlabel="HD95 total medio por diente (mm, escala logarítmica; más bajo = mejor)",
           title=f"{titulo}: HD95, cada punto es un diente, ◆ = mediana")
    guardar(fig, out / f"hd95_por_diente{sufijo}.png")
    hechas["hd95"] = f"hd95_por_diente{sufijo}.png"
    return hechas


def figura_tamano(res, out, modelos):
    modelos = [m for m in modelos if m in res][:4]
    if not modelos:
        return None
    fig, ax = plt.subplots(1, len(modelos), figsize=(4.2 * len(modelos), 3.8), sharey=True, squeeze=False)
    for a, m in zip(ax[0], modelos):
        for t in TERCIOS:
            x = [f[t]["n_gt"] for v in res[m].values() for f in v["val"] if f[t]["n_gt"] > 0]
            y = [f[t]["dice"] for v in res[m].values() for f in v["val"] if f[t]["n_gt"] > 0]
            a.scatter(x, y, s=10, alpha=0.5, color=COL_TERCIO[t], label=t, edgecolor="none")
        a.set_xscale("log")
        a.set(title=m, xlabel="vóxeles de conducto en el tercio del parche", ylim=(0, 1))
    ax[0, 0].set_ylabel("Dice")
    ax[0, -1].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("¿Falla más cuando hay poco conducto en el parche? (cada punto = un tercio de un parche)", fontsize=10.5)
    fig.tight_layout()
    guardar(fig, out / "dice_frente_a_tamano.png")
    return "dice_frente_a_tamano.png"


# ============================================================ 6. imágenes de parches
def nii(path):
    import SimpleITK as sitk
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))


def predictor(modelo, i, runs):
    """Función j -> máscara binaria para el parche j del banco de validación del pliegue i, o None."""
    if modelo.startswith("nnunet"):
        d = REEV / "pred_nnunet" / modelo / f"fold{i}" / "val"
        return (lambda j: nii(d / f"p{j:03d}.nii.gz") > 0) if d.exists() else None
    r = next((r for r in runs.values() if r["modelo"] == modelo and r["pliegue"] == i and r["terminado"]), None)
    if r is None or not (r["run"] / "last.pt").exists():
        return None
    import torch
    from train_sim import build_model
    torch.set_num_threads(4)                                         # no robar todos los núcleos al entrenamiento
    ck = torch.load(r["run"] / "last.pt", map_location="cpu", weights_only=False)
    net = build_model(ck["cfg"]).cpu()
    net.load_state_dict(ck["model"])
    net.eval()
    banco = REEV / "bancos" / f"fold{i}" / "val"

    def f(j):
        with torch.no_grad():
            x = torch.from_numpy(nii(banco / f"p{j:03d}_0000.nii.gz"))[None, None].float().cpu()
            return (torch.sigmoid(net(x))[0, 0] > 0.5).numpy()
    return f


def panel_corte(a, img, gt, pr, eje, k):
    sl = [slice(None)] * 3
    sl[eje] = k
    sl = tuple(sl)
    a.imshow(img[sl], cmap="gray", vmin=np.percentile(img, 1), vmax=np.percentile(img, 99.5), interpolation="nearest")
    if gt[sl].any():
        a.contour(gt[sl], levels=[0.5], colors=[C[0]], linewidths=1.2)
    if pr is not None and pr[sl].any():
        a.contour(pr[sl], levels=[0.5], colors=[C[1]], linewidths=1.2)
    a.set_xticks([]), a.set_yticks([])
    a.grid(False)


def panel_proyeccion(a, gt, pr, eje):
    g, p = gt.any(eje), (pr.any(eje) if pr is not None else np.zeros_like(gt.any(eje)))
    rgb = np.ones(g.shape + (3,))
    hexrgb = lambda h: np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    rgb[g & p] = hexrgb("#666666")
    rgb[g & ~p] = hexrgb(C[0])
    rgb[~g & p] = hexrgb(C[1])
    a.imshow(rgb, interpolation="nearest")
    a.set_xticks([]), a.set_yticks([])
    a.grid(False)


def figuras_imagenes(res, runs, out, modelos_img):
    hechas = []
    for i in sorted(res.get("nnunet", {}) or next(iter(res.values()), {})):
        info = json.loads((REEV / "bancos" / f"fold{i}" / "hecho.json").read_text())
        z = np.load(REEV / "bancos" / f"fold{i}" / "val_meta.npz")
        ref = next((m for m in modelos_img if m in res and i in res[m]), None)
        if ref is None:
            continue
        filas = [f for f in res[ref][i]["val"] if f["total"]["n_gt"] > 500]
        filas.sort(key=lambda f: f["total"]["dice"])
        elegidos = {"peor": filas[0], "mediano": filas[len(filas) // 2], "mejor": filas[-1]}
        preds = {m: predictor(m, i, runs) for m in modelos_img}
        preds = {m: p for m, p in preds.items() if p is not None}
        for etiqueta, f in elegidos.items():
            j = f["parche"]
            img = nii(REEV / "bancos" / f"fold{i}" / "val" / f"p{j:03d}_0000.nii.gz")
            gt = z[f"label_{j}"] & z[f"keep_{j}"]
            cz, cy, cx = [int(round(c)) for c in np.argwhere(gt).mean(0)]
            mods = list(preds)
            fig, ax = plt.subplots(len(mods), 5, figsize=(14, 2.9 * len(mods) + 0.6), squeeze=False)
            for r_, m in enumerate(mods):
                pr = preds[m](j) & z[f"keep_{j}"]
                d_ = next((x["total"]["dice"] for x in res[m][i]["val"] if x["parche"] == j), np.nan) if m in res and i in res[m] else np.nan
                for c_, (eje, k, nom) in enumerate(((0, cz, "corte axial (z)"), (1, cy, "corte coronal (y)"), (2, cx, "corte sagital (x)"))):
                    panel_corte(ax[r_, c_], img, gt, pr, eje, k)
                    if r_ == 0:
                        ax[r_, c_].set_title(nom)
                for c_, eje, nom in ((3, 0, "proyección 3D desde arriba"), (4, 2, "proyección 3D de lado")):
                    panel_proyeccion(ax[r_, c_], gt, pr, eje)
                    if r_ == 0:
                        ax[r_, c_].set_title(nom)
                ax[r_, 0].set_ylabel(f"{m}\nDice {d_:.3f}", fontsize=9, color=INK)
            fig.suptitle(f"Pliegue {i} · {f['diente']} · parche {j} · caso {etiqueta} según {ref} "
                         f"(Dice total {f['total']['dice']:.3f})\n"
                         "cortes: contorno azul = etiqueta del µCT, naranja = predicción · proyecciones: gris = acierto, "
                         "azul = conducto que falta, naranja = conducto que sobra", fontsize=9.5)
            fig.tight_layout()
            nombre = f"pliegue{i}_{etiqueta}_{f['diente']}_p{j:03d}.png"
            guardar(fig, out / nombre)
            hechas.append(nombre)
        # parches de dientes de entrenamiento: lo que ve la red
        ze = np.load(REEV / "bancos" / f"fold{i}" / "entr_meta.npz")
        n = min(8, len(info["dientes_entr"]))
        fig, ax = plt.subplots(2, n, figsize=(1.9 * n, 4.2), squeeze=False)
        for j in range(n):
            img = nii(REEV / "bancos" / f"fold{i}" / "entr" / f"p{j:03d}_0000.nii.gz")
            gt = ze[f"label_{j}"]
            k = int(round(np.argwhere(gt).mean(0)[2])) if gt.any() else img.shape[2] // 2
            panel_corte(ax[0, j], img, gt, None, 2, k)
            panel_proyeccion(ax[1, j], gt, gt, 2)
            ax[0, j].set_title(info["dientes_entr"][j], fontsize=8)
        ax[0, 0].set_ylabel("CBCT simulado\n+ etiqueta", fontsize=8)
        ax[1, 0].set_ylabel("conducto\n(proyección)", fontsize=8)
        fig.suptitle(f"Pliegue {i}: parches de dientes de entrenamiento (128³ vóxeles de 75 µm = 9,6 mm de lado)", fontsize=9.5)
        fig.tight_layout()
        guardar(fig, out / f"pliegue{i}_parches_entrenamiento.png")
        hechas.append(f"pliegue{i}_parches_entrenamiento.png")
    return hechas


# ============================================================ 7. tablas
def tablas(runs, nn, res, sondas, out):
    filas = []
    for n, r in runs.items():
        s = r["res"]
        vf, ef = s.get("validacion_final", {}), s.get("entrenamiento_final", {})
        filas.append({"carpeta": n, "modelo": r["modelo"], "pliegue": r["pliegue"], "terminado": r["terminado"],
                      "iteraciones": s.get("iteraciones"), "horas": (s.get("segundos_total") or 0) / 3600,
                      "s_por_it": s.get("s_por_iteracion"), "s_datos_por_it": s.get("s_esperando_datos_por_it"),
                      "s_red_por_it": s.get("s_en_la_red_por_it"), "gpu_pico_GB": s.get("gpu_pico_GB"),
                      "parametros_M": s.get("parametros_M"),
                      **{f"val6_dice_{t}": vf.get(t, {}).get("dice") for t in ("total",) + TERCIOS},
                      **{f"entr_dice_{t}": ef.get(t, {}).get("dice") for t in ("total",) + TERCIOS},
                      "dientes_validacion": " ".join(s.get("dientes_fuera", []))})
    escribir_csv(out / "entrenamientos.csv", filas)
    curvas = []
    for n, r in runs.items():
        for h in r["hist"]:
            for conj, k in (("validacion", "val"), ("dientes_entrenamiento", "val_entrenamiento")):
                if k in h:
                    for t in ("total",) + TERCIOS:
                        curvas.append({"carpeta": n, "modelo": r["modelo"], "pliegue": r["pliegue"], "it": h["it"],
                                       "conjunto": conj, "tercio": t, **h[k][t], "perdida": h[k].get("loss"),
                                       "lr": h.get("lr")})
    escribir_csv(out / "curvas_validacion.csv", curvas)
    perd = [{"carpeta": n, "it": h["it"], "perdida": h["loss"]} for n, r in runs.items() for h in r["hist"] if "loss" in h]
    escribir_csv(out / "perdida_por_iteracion.csv", perd)
    escribir_csv(out / "nnunet_epocas.csv", [{"modelo": k[0], "pliegue": k[1], **e} for k, ep in nn.items() for e in ep])
    parches = []
    for m, folds in res.items():
        for i, v in folds.items():
            for kind in ("val", "entr"):
                for f in v.get(kind, []):
                    for t in ("total",) + TERCIOS:
                        parches.append({"modelo": m, "pliegue": i, "conjunto": kind, "diente": f["diente"],
                                        "parche": f["parche"], "tercio": t, **f[t]})
    escribir_csv(out / "reevaluacion_parches.csv", parches)
    escribir_csv(out / "sondas.csv", sondas)


# ============================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, default=HERE / "results" / "informe")
    ap.add_argument("--sin-imagenes", action="store_true", help="no dibuja parches (es lo único que calcula redes)")
    ap.add_argument("--modelos-imagen", nargs="*", default=["nnunet", "unet_largo", "mejor", "nnunet_largo"])
    a = ap.parse_args()
    out = a.salida
    runs, nn, res = leer_runs(), leer_nnunet(), leer_reevaluacion()
    print(f"{len(runs)} entrenamientos, {len(nn)} nnU-Net, {len(res)} modelos reevaluados", flush=True)

    for n, r in runs.items():
        figura_run(n, r, out / "curvas" / f"{n}.png")
    for k, ep in nn.items():
        figura_nnunet(k, ep, out / "nnunet" / f"{k[0]}_fold{k[1]}.png")
    figura_comparacion(runs, ["unet", "unet_cldice", "unet_largo", "attunet_largo", "mejor"], out / "comparacion" / "curvas_modelos.png",
                       "Modelos de la comparación: curvas por pliegue")
    fb = figuras_busqueda(runs, out / "busqueda")
    sondas = figura_sondas(out / "busqueda")

    comp = [m for m in ORDEN_MODELOS if m in res]
    fr = figuras_reevaluacion(res, out / "reevaluacion", comp, "nnunet", "", "Modelos (4 pliegues, 16 dientes)")
    busq = [m for m in res if m.startswith("busqueda_")]
    fbz = figuras_reevaluacion({m: {i: v for i, v in res[m].items() if i in (0, 1)} for m in busq}, out / "reevaluacion",
                               busq, "busqueda_base", "_busqueda", "Búsqueda (pliegues 0 y 1, 8 dientes)") if busq else {}
    ft = figura_tamano(res, out / "reevaluacion", [m for m in ("nnunet", "unet_largo", "mejor", "nnunet_largo") if m in res])
    fi = [] if a.sin_imagenes else figuras_imagenes(res, runs, out / "imagenes", a.modelos_imagen)
    tablas(runs, nn, res, sondas, out / "tablas")
    escribir_csv(out / "tablas" / "diferencias.csv", fr.get("_filas_dif", []) + fbz.get("_filas_dif", []))
    print(f"figuras y tablas en {out}; la explicación y las conclusiones están en docs/ENTRENAMIENTO.md", flush=True)


if __name__ == "__main__":
    main()
