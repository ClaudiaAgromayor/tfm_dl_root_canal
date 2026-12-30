"""
Figuras para docs/REUNION_DENTISTAS.md (se generan con los datos ligeros de results/visor/ y results/medidas/).

    python figuras_reunion.py            # salida: results/medidas/reunion/*.png

Todas salen de los µCT (16 µm), máscara por umbral sin validar. La figura 1 es un ESQUEMA (no es un resultado).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch
from scipy import ndimage as ndi
from skimage.measure import regionprops, label

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VIS = ROOT / "results" / "visor"
MED = ROOT / "results" / "medidas"
OUT = MED / "reunion"
OUT.mkdir(parents=True, exist_ok=True)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "#fdfdfb"})
AZ, VE, NA, GR = "#2a74d5", "#1aa97a", "#e8662f", "#333333"


def cargar(d):
    return np.load(VIS / f"{d}.npz")


def cortes(z, cid):
    """Todos los cortes de la galería de un conducto con sus medidas."""
    k = cid.replace(".", "_")
    g = {n: z[f"{k}__g_{n}"] for n in ("idx", "img", "rad", "ang_mayor", "ang_menor", "centro_px", "paso")}
    t = {n: z[f"{k}__t_{n}"] for n in ("d_desde_apice_mm", "d_eq_mm", "d_mayor_mm", "d_menor_mm", "d_edt_mm", "alargamiento")}
    return g, t


def region_central(img, h):
    lab = label(img >= 0.5)
    l0 = lab[h, h]
    if l0 == 0:
        return None
    return lab == l0


def dibujar_corte(ax, g, t, k, titulo, diam=("mayor", "menor", "eq", "edt")):
    img = g["img"][k].astype(float) / 255
    paso = float(g["paso"])
    h = img.shape[0] // 2
    ext = (np.array([-h - .5, h + .5]) * paso)
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, extent=[ext[0], ext[1], ext[1], ext[0]])
    ax.contour(np.linspace(ext[0], ext[1], img.shape[1]), np.linspace(ext[0], ext[1], img.shape[0]), img, levels=[0.5], colors="#d00000", linewidths=1.2)
    ti = int(g["idx"][k])
    ci, cj = g["centro_px"][k] * paso
    th = np.linspace(0, 2 * np.pi, 120)
    if np.isfinite(ci):
        ax.plot(cj, ci, "+", color="#d00000", ms=12, mew=2)
        if "eq" in diam and np.isfinite(t["d_eq_mm"][ti]):
            ax.plot(cj + t["d_eq_mm"][ti] / 2 * np.cos(th), ci + t["d_eq_mm"][ti] / 2 * np.sin(th), "--", color=NA, lw=2)
        rad = g["rad"][k]
        for nm, ang, col in (("mayor", g["ang_mayor"][k], AZ), ("menor", g["ang_menor"][k], VE)):
            if nm in diam and np.isfinite(ang):
                a = int(ang)
                r1, r2 = rad[a], rad[a + 180]
                di, dj = np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))
                ax.plot([cj - r2 * dj, cj + r1 * dj], [ci - r2 * di, ci + r1 * di], color=col, lw=3)
    reg = region_central(img, h)
    if reg is not None and "edt" in diam:
        e = ndi.distance_transform_edt(np.pad(reg, 1))[1:-1, 1:-1]
        ii, jj = np.unravel_index(np.argmax(e), e.shape)
        r = (e[ii, jj] - 0.2) * paso
        ax.plot((jj - h) * paso + r * np.cos(th), (ii - h) * paso + r * np.sin(th), ":", color=GR, lw=2.5)
    ax.set_xlim(-0.8, 0.8)
    ax.set_ylim(0.8, -0.8)
    ax.set_title(titulo, fontsize=10)
    ax.set_xlabel("mm")


# ----------------------------------------------------------------------------------------------------- figura 1
def fig1():
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    ax.text(6, 4.35, "ESQUEMA (no es un resultado): el dentista abre un CBCT y tiene que elegir el 36 o el 46", ha="center", fontsize=12, weight="bold")
    # arcada: 6 dientes en fila
    for i, (n, col) in enumerate(zip(["33", "34", "35", "36", "37", "38"], ["#cfd8e3"] * 3 + ["#ffd9c2"] + ["#cfd8e3"] * 2)):
        ax.add_patch(FancyBboxPatch((0.4 + i * 0.95, 2.2), 0.8, 1.2, boxstyle="round,pad=0.05", fc=col, ec="#555"))
        ax.text(0.8 + i * 0.95, 2.8, n, ha="center", va="center", fontsize=11, weight="bold" if n == "36" else None)
    ax.text(3.3, 1.95, "el sistema marca los dientes que detecta", ha="center", fontsize=9)
    ax.annotate("", xy=(3.3 + 0.0, 3.55), xytext=(3.3, 3.95), arrowprops=dict(arrowstyle="->", color=NA, lw=2))
    # tres posibles vistas
    vistas = [("A. Panorámica\n(arcada\ndesplegada)", "ve todos los dientes\ny el nº de cada uno"),
              ("B. Axial\n(rodaja\nhorizontal)", "se ve la fila de dientes\ndesde arriba"),
              ("C. 3D", "intuitiva, pero\ndifícil de pinchar")]
    for i, (t, d) in enumerate(vistas):
        x0 = 6.9 + i * 1.7
        ax.add_patch(FancyBboxPatch((x0, 1.5), 1.5, 1.9, boxstyle="round,pad=0.04", fc="white", ec="#888"))
        ax.text(x0 + 0.75, 2.85, t, ha="center", va="center", fontsize=9, weight="bold")
        ax.text(x0 + 0.75, 2.0, d, ha="center", va="center", fontsize=8)
    ax.text(6, 0.9, "Pregunta: ¿qué vista usarían ustedes para decir «este es el 36» (o el 46)? ¿Les basta un clic sobre el diente marcado\n"
                    "o prefieren escribir el número FDI? ¿El CBCT trae siempre el 36/46 en el campo de visión?", ha="center", fontsize=10)
    ax.text(6, 0.25, "Estado: la detección automática de dientes aún no está elegida ni probada (docs/PROYECTO.md, apartado 8).", ha="center", fontsize=8, color="#666")
    fig.savefig(OUT / "fig1_elegir_diente.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------- figura 2 y 5
def candidatos():
    """Cortes reales: el más redondo, el más ovalado y el más 'cacahuete' (menor solidez)."""
    res = []
    for d in ("Diente_35", "Diente_51", "Diente_52"):
        z = cargar(d)
        for cid in [str(i) for i in z["ids"]]:
            g, t = cortes(z, cid)
            h = g["img"].shape[1] // 2
            for k in range(len(g["idx"])):
                ti = int(g["idx"][k])
                if not (np.isfinite(t["d_eq_mm"][ti]) and np.isfinite(g["centro_px"][k][0])):
                    continue
                if t["d_desde_apice_mm"][ti] < 1.0:
                    continue
                reg = region_central(g["img"][k].astype(float) / 255, h)
                if reg is None or reg[0].any() or reg[-1].any() or reg[:, 0].any() or reg[:, -1].any():
                    continue
                rp = regionprops(reg.astype(int))[0]
                res.append(dict(d=d, cid=cid, k=k, ti=ti, sol=rp.solidity, alarg=float(t["alargamiento"][ti]), deq=float(t["d_eq_mm"][ti]),
                                valido=bool(np.isfinite(t["d_mayor_mm"][ti])), apice=float(t["d_desde_apice_mm"][ti])))
    return res


def fig2_y_5(c):
    deq_ok = [r for r in c if r["valido"] and 0.25 < r["deq"] < 0.8]
    redondo = min(deq_ok, key=lambda r: abs(r["alarg"] - 1.0) + (1 - r["sol"]) * 3)
    oval = min(deq_ok, key=lambda r: abs(r["alarg"] - 2.0) + (1 - r["sol"]) * 3)
    cacahuete = min([r for r in c if 0.25 < r["deq"] < 0.9 and r["alarg"] < 3.5], key=lambda r: r["sol"])
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.8))
    for ax, r, nm in zip(axs, (redondo, oval, cacahuete), ("redondo", "ovalado", "el más irregular que hay\n(con cola o cintura)")):
        z = cargar(r["d"])
        g, t = cortes(z, r["cid"])
        dibujar_corte(ax, g, t, r["k"], f"{nm}\n{r['d']}, conducto {r['cid']}, a {r['apice']:.1f} mm del ápice\n(alargamiento {r['alarg']:.1f}, solidez {r['sol']:.2f})")
    axs[0].plot([], [], color=AZ, lw=3, label="diámetro mayor")
    axs[0].plot([], [], color=VE, lw=3, label="diámetro menor")
    axs[0].plot([], [], "--", color=NA, lw=2, label="círculo de igual área")
    axs[0].plot([], [], ":", color=GR, lw=2.5, label="círculo más grande que cabe")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.suptitle("¿Qué es «el diámetro» de un conducto? Redondo: todos coinciden. Cuanto más plano, más se separan (cortes reales del µCT)", fontsize=11)
    fig.tight_layout(rect=(0, 0.1, 1, 0.94))
    fig.savefig(OUT / "fig2_que_diametro.png", dpi=140)
    plt.close(fig)
    # figura 5: cacahuete, qué fracción del corte «toca» un instrumento redondo de cada diámetro
    z = cargar(cacahuete["d"])
    g, t = cortes(z, cacahuete["cid"])
    k, ti = cacahuete["k"], cacahuete["ti"]
    img = g["img"][k].astype(float) / 255
    paso = float(g["paso"])
    h = img.shape[0] // 2
    reg = region_central(img, h)
    ii, jj = np.indices(img.shape)
    ci, cj = h + g["centro_px"][k] / 1.0
    area = reg.sum()
    e = ndi.distance_transform_edt(np.pad(reg, 1))[1:-1, 1:-1]
    mi, mj = np.unravel_index(np.argmax(e), e.shape)
    opciones = [("menor / inscrito", float(np.nanmin([t["d_edt_mm"][ti], t["d_menor_mm"][ti] if np.isfinite(t["d_menor_mm"][ti]) else 9])), VE),
                ("equivalente", float(t["d_eq_mm"][ti]), NA)]
    if np.isfinite(t["d_mayor_mm"][ti]):
        opciones.append(("mayor", float(t["d_mayor_mm"][ti]), AZ))
    fig, axs = plt.subplots(1, len(opciones), figsize=(4.4 * len(opciones), 4.9))
    axs = np.atleast_1d(axs)
    for ax, (nm, D, col) in zip(axs, opciones):
        r_px = D / 2 / paso
        # un instrumento redondo de diámetro D, colocado en el punto más ancho de la sección (esfera inscrita): lo más favorable
        circ = (ii - mi) ** 2 + (jj - mj) ** 2 <= r_px ** 2
        tocado = (circ & reg).sum() / area
        ext = np.array([-h - .5, h + .5]) * paso
        rgb = np.zeros(img.shape + (3,))
        rgb[reg] = (0.85, 0.85, 0.85)
        rgb[reg & circ] = (0.45, 0.75, 0.55)
        rgb[~reg & circ] = (0.95, 0.8, 0.8)
        ax.imshow(rgb, extent=[ext[0], ext[1], ext[1], ext[0]])
        th = np.linspace(0, 2 * np.pi, 120)
        ax.plot((mj - h) * paso + D / 2 * np.cos(th), (mi - h) * paso + D / 2 * np.sin(th), color=col, lw=2.5)
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(1.1, -1.1)
        ax.set_title(f"instrumento de {D:.2f} mm ({nm})\ncubre el {100 * tocado:.0f} % del corte", fontsize=10)
        ax.set_xlabel("mm")
    fig.suptitle(f"Corte irregular ({cacahuete['d']}, conducto {cacahuete['cid']}): verde = lo que toca un instrumento redondo colocado en el punto más ancho; "
                 "gris = lo que queda sin tocar.\nSOLO ILUSTRA LA GEOMETRÍA: no dice cuánto hay que limpiar (eso lo deciden ustedes).", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "fig5_cacahuete_instrumento.png", dpi=140)
    plt.close(fig)
    print("cortes elegidos:", redondo, oval, cacahuete, sep="\n  ")


# ----------------------------------------------------------------------------------------------------- figura 3
def fig3():
    d = "Diente_35"
    z = cargar(d)
    cid = "2.1"
    P = z["2_1__final"].astype(float)
    med = json.loads((MED / d / "medidas.json").read_text(encoding="utf-8"))
    cond = [c for g in med["grupos"] for c in g["conductos"] if c["id"] == cid][0]
    ch = P[-1] - P[0]
    hz = np.array([0.0, ch[1], ch[2]])
    hz /= np.linalg.norm(hz)
    X = (P[:, 1:] - P[0, 1:]) @ hz[1:]
    Zc = P[:, 0] - P[0, 0]
    fig, axs = plt.subplots(1, 2, figsize=(12, 6.2), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axs[0]
    ax.plot(X, Zc, color="#111", lw=3, label="línea central")
    ax.plot([0, X[-1]], [0, Zc[-1]], color=NA, lw=2.5, label="cuerda orificio → ápice")
    ax.axvline(0, color=AZ, ls="--", lw=2, label="vertical (eje z del escáner)")
    ang = cond["inclinacion_cuerda_vs_z_deg"]
    ax.set_aspect("equal")
    ax.text(X[-1] * 0.45, Zc[-1] * 0.25, f"{ang:.1f}°", color=NA, fontsize=14, weight="bold")
    ax.set_title(f"{d}, conducto {cid}: inclinación de la cuerda respecto a la vertical = {ang:.1f}°", fontsize=10)
    ax.set_xlabel("mm (plano que contiene la vertical y la cuerda)")
    ax.set_ylabel("mm (corona arriba)")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax = axs[1]
    ax.axis("off")
    sc = cond["schneider_3d"]
    txt = ("Tres formas de decir «cuánto está inclinado el conducto»:\n\n"
           f"1. Cuerda frente a la vertical del escáner: {ang:.1f}°.\n    Cambia si giras el diente; en el µCT de un diente extraído\n    ni siquiera se sabe qué lado era el vestibular.\n\n"
           f"2. Ángulo de Schneider 3D: {sc.get('angulo_deg'):.1f}°\n    (entre el tramo recto de arriba y el segmento\n    «inicio de la curva → ápice»). No depende de cómo\n    está girado el diente.\n\n"
           f"3. Giro máximo en cuerdas de 1 mm: {cond['giro_max_en_Dk']['angulo_deg']}°.\n    Mide la curva más cerrada, no la inclinación global.\n\n"
           "Preguntas para ustedes:\n  • ¿Qué ángulo usan en clínica (Schneider en radiografía)?\n  • ¿Respecto a qué eje: el del diente, el de la arcada,\n    la vertical de la imagen?\n  • ¿Cómo cambia la elección del instrumento / la técnica\n    según el ángulo?  (no lo afirmamos: es pregunta abierta)")
    ax.text(0, 0.98, txt, va="top", fontsize=10.5, family="DejaVu Sans")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_inclinacion.png", dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------- figura 4
def fig4():
    d, cid = "Diente_35", "2.1"
    z = cargar(d)
    g, t = cortes(z, cid)
    dd = t["d_desde_apice_mm"]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axs[0]
    ax.axvspan(0, 1.0, color="#f3d9d0", alpha=0.7)
    ax.text(0.5, 0.97, "zona apical\n(< 1 mm)", ha="center", va="top", fontsize=8, transform=ax.get_xaxis_transform())
    ax.plot(dd, t["d_mayor_mm"], color=AZ, lw=2, label="mayor")
    ax.plot(dd, t["d_eq_mm"], color=NA, lw=2, label="equivalente")
    ax.plot(dd, t["d_menor_mm"], color=VE, lw=2, label="menor")
    ax.plot(dd, t["d_edt_mm"], ":", color=GR, lw=2.5, label="esfera inscrita")
    for x in (0.5, 1, 2, 3, 5):
        ax.axvline(x, color="#999", lw=0.6, ls="--")
        ax.text(x, 1.01, f"{x:g}", ha="center", va="bottom", fontsize=8, color="#555", transform=ax.get_xaxis_transform())
    ax.set_xlabel("distancia desde el extremo apical (mm) → hacia el orificio\n(las rayas son los puntos en los que damos el diámetro)", labelpad=14)
    ax.set_ylabel("diámetro (mm)")
    ax.set_ylim(0, 1.6)
    ax.set_title(f"{d}, conducto {cid}: el diámetro NO es constante a lo largo del conducto", fontsize=10, pad=22)
    ax.legend(frameon=False, ncol=4, fontsize=9, loc="upper right")
    ax = axs[1]
    ax.axis("off")
    ax.text(0, 0.98, "Qué podemos dar (hoy, en el µCT):\n"
                     "  • el perfil completo, corte a corte (0,04 mm);\n"
                     "  • el diámetro a 0,5 · 1 · 2 · 3 · 5 mm del ápice;\n"
                     "  • el diámetro por tercios (apical, medio, coronal);\n"
                     "  • el visor 3D: pintar el conducto por diámetro\n    y enseñar solo los tramos entre dos valores.\n\n"
                     "Qué NO sabemos:\n"
                     "  • cuánto error tiene a 75 µm (CBCT): el diámetro\n    apical es impreciso (docs/MEDICION.md);\n\n"
                     "Preguntas para ustedes:\n"
                     "  • ¿Se instrumenta el conducto entero o solo\n    hasta una longitud de trabajo? ¿Cuál?\n"
                     "  • ¿Les interesa el conducto entero o los\n    primeros mm desde el ápice?\n"
                     "  • ¿Qué estrechamiento sería un problema?", va="top", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_perfil_diametro.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    c = candidatos()
    fig2_y_5(c)
    fig3()
    fig4()
    print("hecho →", OUT)
