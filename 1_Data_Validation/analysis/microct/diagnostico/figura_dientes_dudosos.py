"""Figura para entender un diente dudoso: vista longitudinal, cortes transversales a varias alturas y perfiles.

Por cada diente pedido escribe `<out>/Diente_N_explicado.png` con:
  A) proyección de máximo (lo más brillante en cada línea de vista), corona arriba, etiqueta en rojo,
     y líneas numeradas en las alturas de los cortes;
  1-6) cortes transversales (axiales) a esas alturas, recortados al diente, con el borde de la etiqueta;
  B) sección mayor del conducto en cada altura (mm²) frente a un diente de referencia: si nunca llega
     a 1,5 mm² no se detecta cámara pulpar;
  C) área de material muy brillante (gris normalizado > 2; la dentina vale ~1 y el esmalte ~1,5) en cada
     altura: dónde hay restauraciones.

Solo lee (`norm.npy`, `canal_completo.npy`, `info.json`); no cambia nada.

    python figura_dientes_dudosos.py --dientes Diente_2 Diente_58 --referencia Diente_7 \
        --zoom Diente_2:11.2,12.2,12.7 Diente_58:12.3,12.7,13.3   # salida por defecto: results/auditoria_datos/3_apartados
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
RES = HERE.parents[2] / "results"
BRILLO = 2.0  # gris normalizado por encima del cual se considera material muy brillante


def perfiles(d, paso=1):
    """Por corte z: sección mayor del conducto (mm²), área brillante (mm²) y área del diente (mm²)."""
    info = json.loads((d / "info.json").read_text())
    vx = info["voxel_mm"]
    norm = np.load(d / "norm.npy", mmap_mode="r")
    can = np.load(d / "canal_completo.npy", mmap_mode="r")
    nz = norm.shape[0]
    zs = np.arange(0, nz, paso)
    sec, bri, die = np.zeros(len(zs)), np.zeros(len(zs)), np.zeros(len(zs))
    for k, z in enumerate(zs):
        c = np.asarray(can[z]).astype(bool)
        if c.any():
            lab, n = ndi.label(c)
            sec[k] = np.bincount(lab.ravel())[1:].max() * vx * vx
        s = np.asarray(norm[z])
        bri[k] = np.count_nonzero(s > BRILLO) * vx * vx
        die[k] = np.count_nonzero(s > 0.5) * vx * vx
    return info, zs, sec, bri, die


def proyeccion(d, eje):
    norm = np.load(d / "norm.npy", mmap_mode="r")
    can = np.load(d / "canal_completo.npy", mmap_mode="r")
    nz = norm.shape[0]
    P = np.zeros((nz, norm.shape[2 if eje == 1 else 1]), np.float32)
    L = np.zeros_like(P, dtype=bool)
    for z0 in range(0, nz, 64):
        P[z0:z0 + 64] = np.asarray(norm[z0:z0 + 64]).max(axis=eje)
        L[z0:z0 + 64] = np.asarray(can[z0:z0 + 64]).any(axis=eje)
    return P, L


def recorte(sl, margen=15):
    m = sl > 0.5
    if not m.any():
        return slice(None), slice(None)
    ys, xs = np.where(m)
    return (slice(max(ys.min() - margen, 0), ys.max() + margen),
            slice(max(xs.min() - margen, 0), xs.max() + margen))


def figura(d, ref, out):
    info, zs, sec, bri, die = perfiles(d)
    vx = info["voxel_mm"]
    z0c, z1c = info["separacion"]["canal_solo_z_vox"]
    dientez = zs[die > 0.5]
    zt0, zt1 = int(dientez.min()), int(dientez.max())
    # alturas de corte: 4 dentro del conducto, 2 por encima del final de la etiqueta (zona de la cámara)
    alt = [z0c + f * (z1c - z0c) for f in (0.1, 0.4, 0.7, 0.95)]
    alt += [z1c + f * (zt1 - z1c) for f in (0.15, 0.4)]
    alt = [int(round(a)) for a in alt]

    rinfo, rzs, rsec, _, rdie = perfiles(ref)
    rvx = rinfo["voxel_mm"]
    rz0 = rzs[rdie > 0.5].min()

    P, L = proyeccion(d, eje=2)  # vista lateral (se proyecta a lo largo de x)
    norm = np.load(d / "norm.npy", mmap_mode="r")
    can = np.load(d / "canal_completo.npy", mmap_mode="r")

    fig = plt.figure(figsize=(17, 10.5))
    gs = fig.add_gridspec(3, 5, width_ratios=[1.5, 1, 1, 1, 1.6], hspace=0.35, wspace=0.25)
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(P, cmap="gray", vmin=0, vmax=2.5, origin="lower", aspect="equal")
    rgba = np.zeros(L.shape + (4,)); rgba[L] = (1, 0, 0, 0.8)
    ax.imshow(rgba, origin="lower", aspect="equal")
    for i, a in enumerate(alt, 1):
        ax.axhline(a, color="yellow", lw=0.8)
        ax.text(5, a + 6, str(i), color="yellow", fontsize=11, weight="bold")
    ax.set_title(f"A) {d.name}: vista de lado (corona arriba)\nrojo = conducto etiquetado; amarillo = alturas de los cortes", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])

    for i, a in enumerate(alt):
        axc = fig.add_subplot(gs[i // 2, 1 + i % 2]) if i < 4 else fig.add_subplot(gs[2, 1 + (i - 4)])
        sl = np.asarray(norm[a]); cm = np.asarray(can[a]).astype(bool)
        ry, rx = recorte(sl)
        axc.imshow(sl[ry, rx], cmap="gray", vmin=0, vmax=2.5)
        if cm[ry, rx].any():
            axc.contour(cm[ry, rx], levels=[0.5], colors="red", linewidths=0.8)
        if (sl[ry, rx] > BRILLO).any():
            axc.contour(sl[ry, rx] > BRILLO, levels=[0.5], colors="yellow", linewidths=0.6)
        h = (a - zt0) * vx
        s = sec[np.searchsorted(zs, a)]
        axc.set_title(f"{i + 1}) {h:.1f} mm sobre la punta\nsección mayor del conducto {s:.2f} mm²", fontsize=8)
        axc.set_xticks([]); axc.set_yticks([])
        axc.plot([5, 5 + 1 / vx], [sl[ry, rx].shape[0] - 8] * 2, color="white", lw=2)
        axc.text(5, sl[ry, rx].shape[0] - 14, "1 mm", color="white", fontsize=7)
    # cortes 7-8 vacíos -> usar para texto
    axt = fig.add_subplot(gs[2, 3]); axt.axis("off")
    av = info["separacion"].get("avisos", [])
    txt = (f"Volumen etiquetado: {info['volumen_canal_mm3']:.1f} mm³\n"
           f"Referencia {ref.name}: {rinfo['volumen_canal_mm3']:.1f} mm³\n"
           f"Mayor sección en la raíz: {info['separacion']['mayor_seccion_en_la_raiz_mm2']:.2f} mm²\n"
           f"Avisos: {'sí: no se detectó cámara' if av else 'ninguno'}\n\n"
           "Rojo = etiqueta; amarillo = gris > 2\n"
           "Gris: 0 = aire, ~1 = dentina,\n~1,5 = esmalte, > 2 = muy brillante")
    axt.text(0, 0.95, txt, va="top", fontsize=9, family="monospace")

    axb = fig.add_subplot(gs[0:2, 4])
    axb.plot(sec, (zs - zt0) * vx, color="red", label=d.name)
    axb.plot(rsec, (rzs - rz0) * rvx, color="gray", label=f"{ref.name} (bueno)")
    axb.axvline(1.5, ls="--", color="k", lw=0.8)
    axb.text(1.55, 0.5, "umbral de cámara\n1,5 mm²", fontsize=7)
    for i, a in enumerate(alt, 1):
        axb.axhline((a - zt0) * vx, color="y", lw=0.6)
    axb.set_xlabel("sección mayor del conducto en esa altura (mm²)")
    axb.set_ylabel("altura sobre la punta de la raíz (mm)")
    axb.set_title("B) ¿Hay cámara pulpar? En el diente bueno la\nsección se dispara en la cámara; aquí no", fontsize=9)
    axb.legend(fontsize=8); axb.set_xlim(0, max(4, rsec.max() * 1.05))

    axc = fig.add_subplot(gs[2, 4])
    axc.plot((zs - zt0) * vx, bri, color="tab:orange")
    axc.axvspan((z0c - zt0) * vx, (z1c - zt0) * vx, color="red", alpha=0.12, label="tramo etiquetado")
    axc.set_xlabel("altura sobre la punta (mm)"); axc.set_ylabel("mm² con gris > 2")
    axc.set_title("C) Material muy brillante (restauración) por altura", fontsize=9)
    axc.legend(fontsize=7)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{d.name}_explicado.png"
    fig.savefig(f, dpi=110, bbox_inches="tight"); plt.close(fig)
    _resumen(d, f, zs, bri, sec, z0c, z1c, zt0, zt1, vx)
    return zt0, vx


def zoom(d, alturas, out):
    """Cortes ampliados a alturas dadas (mm sobre la punta de la raíz)."""
    norm = np.load(d / "norm.npy", mmap_mode="r")
    can = np.load(d / "canal_completo.npy", mmap_mode="r")
    vx = json.loads((d / "info.json").read_text())["voxel_mm"]
    zt0 = next(z for z in range(norm.shape[0]) if np.count_nonzero(np.asarray(norm[z]) > 0.5) > 50)
    fig, axs = plt.subplots(1, len(alturas), figsize=(5.2 * len(alturas), 5.4))
    for ax, h in zip(np.atleast_1d(axs), alturas):
        z = int(round(zt0 + h / vx))
        sl = np.asarray(norm[z]); ry, rx = recorte(sl, 10)
        ax.imshow(sl[ry, rx], cmap="gray", vmin=0, vmax=2.5)
        cm = np.asarray(can[z]).astype(bool)[ry, rx]
        if cm.any():
            ax.contour(cm, levels=[0.5], colors="red", linewidths=0.8)
        if (sl[ry, rx] > BRILLO).any():
            ax.contour(sl[ry, rx] > BRILLO, levels=[0.5], colors="yellow", linewidths=0.6)
        ax.plot([5, 5 + 1 / vx], [sl[ry, rx].shape[0] - 8] * 2, color="white", lw=2)
        ax.text(5, sl[ry, rx].shape[0] - 14, "1 mm", color="white", fontsize=8)
        ax.set_title(f"{d.name}: corte a {h} mm sobre la punta\nrojo = etiqueta; amarillo = gris > 2", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    f = out / f"{d.name}_zoom.png"
    fig.savefig(f, dpi=110, bbox_inches="tight"); plt.close(fig)
    print("  ->", f)


def _resumen(d, f, zs, bri, sec, z0c, z1c, zt0, zt1, vx):
    zb = zs[bri > 0.05]
    print(f"{d.name}: etiqueta z {z0c}-{z1c} ({(z0c - zt0) * vx:.1f}-{(z1c - zt0) * vx:.1f} mm), diente hasta {(zt1 - zt0) * vx:.1f} mm; "
          f"brillante (>0,05 mm²) en {((zb.min() - zt0) * vx if len(zb) else float('nan')):.1f}-{((zb.max() - zt0) * vx if len(zb) else float('nan')):.1f} mm, "
          f"máx {bri.max():.1f} mm²; sección máx {sec.max():.2f} mm² -> {f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dientes", nargs="+", required=True)
    ap.add_argument("--referencia", default="Diente_7")
    ap.add_argument("--resultados", type=Path, default=RES / "microct")
    ap.add_argument("--zoom", nargs="*", default=[], help="cortes ampliados, p. ej. Diente_2:12.2,12.7")
    ap.add_argument("--out", type=Path, default=RES / "auditoria_datos" / "3_apartados")
    a = ap.parse_args()
    alturas = {}
    for z in a.zoom:  # formato Diente_N:12.2,12.7
        n, hs = z.split(":")
        alturas[n] = [float(h) for h in hs.split(",")]
    for n in a.dientes:
        figura(a.resultados / n, a.resultados / a.referencia, a.out)
        if n in alturas:
            zoom(a.resultados / n, alturas[n], a.out)
