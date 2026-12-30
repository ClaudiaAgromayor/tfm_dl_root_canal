"""
Figuras EXTRA para los apartados 6 (curvatura y ángulos) y 7 (diámetros) de docs/MEDICION.md: dibujan de dónde sale cada
número, paso a paso. Complementan a las figuras 8–12 de `figuras_explicacion.py` (que no se tocan).

Uso (después de medir_conductos.py sobre el mismo diente, porque se leen sus CSV):
  python figuras_curvatura_diametros.py results/microct/Diente_35 --canal 2.1
Salida: results/medidas/explicacion/Diente_35/fig08a_*.png … fig10f_*.png (no va a git: es un resultado local).

Convención de color (la misma en todas las figuras; tres tonos validados + un gris oscuro, y siempre con etiqueta directa
y estilo de línea distinto, así que el color nunca es la única señal):
  naranja = el círculo de igual área / el círculo osculador (lo «calculado»)      azul  = diámetro mayor / recta 1
  aqua    = diámetro menor / segundo tramo                                          gris oscuro punteado = esfera inscrita
Las figuras con formas sintéticas usan las MISMAS funciones de canal_medidas.py que las medidas reales.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import canal_medidas as cm  # noqa: E402
import figuras_explicacion as fe  # noqa: E402
import degradacion_resolucion as dr  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Arc, Circle, FancyArrowPatch  # noqa: E402

INK, INK2, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e6e5e1"
AZUL, NARANJA, AQUA, GRIS = "#2a78d6", "#eb6834", "#1baf7a", "#3a3a38"
FORMA = "#d9dbe0"                                    # relleno neutro de las formas (conducto)
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "bold", "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "savefig.facecolor": SURF, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#b9b8b3", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.8,
                     "legend.frameon": False})


def flecha(ax, p, q, color=INK, lw=2, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color, lw=lw, shrinkA=0, shrinkB=0, **kw))


def seccion_sintetica(f, c=70, paso=0.016, ss=4):
    """Sección blanda (valores 0–1) de una forma dada por f(x, y) → bool, con submuestreo ss×ss (bordes con volumen parcial)."""
    n = 2 * c + 1
    g = (np.arange(n * ss) - (n * ss - 1) / 2) / ss          # coordenadas en píxeles, centradas
    X, Y = np.meshgrid(g * paso, g * paso)
    m = f(X, Y).astype(float)
    return m.reshape(n, ss, n, ss).mean(axis=(1, 3)), c, paso


# ----------------------------------------------------------------------------------------------- 6.1 curvatura a escala
def fig08a(out):
    casos = [("recta", 0.0), ("curva suave", 1 / 6.0), ("curva media", 1 / 2.0), ("curva cerrada", 1 / 0.61)]
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.9))
    Ltot, ds1 = 3.0, 1.0
    for a, (nom, k) in zip(ax, casos):
        s = np.linspace(0, Ltot, 200)
        if k == 0:
            x, y = s, 0 * s
        else:
            R = 1 / k
            x, y = R * np.sin(s / R), R * (1 - np.cos(s / R))
            ph = np.linspace(0, 2 * np.pi, 400)
            a.plot(R * np.sin(ph), R * (1 - np.cos(ph)), "--", color=NARANJA, lw=1.6)
            a.plot(0, R, "+", color=NARANJA, ms=9, mew=2)
            a.plot([0, 0], [0, R], "-", color=NARANJA, lw=1.2)
            xt = -0.12 if R >= 2.5 else -(R + 0.12)
            a.text(xt, R / 2 if R >= 2.5 else R, f"R = {R:.2f} mm" if R < 5 else "R = 6 mm", color=INK, ha="right", va="center", fontsize=9)
        a.plot(x, y, "-", color=INK, lw=3.2, solid_capstyle="round")
        sel = s <= ds1
        a.plot(x[sel], y[sel], "-", color=AZUL, lw=5.5, solid_capstyle="round", alpha=0.9)
        th = k * ds1
        for sv in (0.0, ds1):
            xv, yv = (sv, 0.0) if k == 0 else (R * np.sin(sv / R), R * (1 - np.cos(sv / R)))
            tx, ty = np.cos(k * sv), np.sin(k * sv)
            flecha(a, (xv, yv), (xv + 0.9 * tx, yv + 0.9 * ty), color=INK, lw=1.8)
        a.set_xlim(-2.6, 6.2)
        a.set_ylim(-1.3, 5.6)
        a.set_aspect("equal")
        a.axis("off")
        a.set_title(f"{nom}\nκ = {k:.2f} mm⁻¹", color=INK)
        a.text(3.0, -0.9, f"en 1 mm (tramo azul)\nla flecha gira {np.degrees(th):.0f}°", ha="center", va="top", color=INK2, fontsize=9.5)
    ax[0].plot([-1.6, -0.6], [-1.15, -1.15], "-", color=INK, lw=2)
    ax[0].text(-1.1, -1.05, "1 mm", ha="center", va="bottom", fontsize=8, color=INK2)
    fig.suptitle("La curvatura κ = «cuántos grados gira la dirección por cada milímetro». Misma escala en los cuatro dibujos; "
                 "negro = 3 mm de conducto, azul = el primer milímetro, flechas = dirección (tangente)", y=1.02, fontsize=10.5, color=INK2)
    fig.tight_layout()
    fe.guardar(fig, out, "fig08a_curvatura_a_escala.png")


# ------------------------------------------------------------------------------------ 6.5 derivar amplifica el ruido
def fig08b(out, R=6.0, L=8.0, ds=0.04, ruido_mm=0.005, sigma_mm=0.25):
    rng = np.random.default_rng(3)
    s = np.arange(0, L, ds)
    ph = s / R
    P0 = np.stack([np.zeros_like(s), R * (1 - np.cos(ph)), R * np.sin(ph)], 1)               # (z, y, x)
    P = P0 + rng.normal(0, ruido_mm, P0.shape)

    def theta(Pp):
        T = np.gradient(Pp, ds, axis=0)
        return np.degrees(np.unwrap(np.arctan2(T[:, 1], T[:, 2])))
    th_v = np.degrees(ph)
    th_r = theta(P)
    Ps = cm.suavizar(P, ds, sigma_mm)
    k_r = cm.curvatura(P, ds)
    k_s = cm.curvatura(Ps, ds)
    m = slice(int(0.5 / ds), len(s) - int(0.5 / ds))
    rms_r = float(np.sqrt(np.mean((k_r - 1 / R)[m] ** 2)))
    rms_s = float(np.sqrt(np.mean((k_s - 1 / R)[m] ** 2)))
    fig, ax = plt.subplots(4, 1, figsize=(10.5, 11.2), sharex=True)
    ax[0].plot(s, P0[:, 1], "-", color=INK, lw=2.5, label="verdad")
    ax[0].plot(s, P[:, 1], ".", color=NARANJA, ms=3.2, label=f"medida (error de {ruido_mm * 1000:.0f} µm por coordenada)")
    ax[0].set_ylabel("posición y (mm)")
    ax[0].set_title("① Lo que medimos: la posición de la línea. Con 5 µm de error la curva «se ve perfecta»")
    ax[0].legend(loc="upper left", fontsize=9)
    ax[1].plot(s[1:-1], th_r[1:-1], "-", color=GRIS, lw=1, alpha=0.7, label=f"sin suavizar (desviación típica {np.std((th_r - th_v)[m]):.1f}°)")
    ax[1].plot(s, th_v, "-", color=INK, lw=2.2, label="verdad")
    ax[1].set_ylabel("dirección θ (°)")
    ax[1].set_title("② Primera derivada: la dirección de la tangente. El error de posición ya se nota (÷ 0,04 mm)")
    ax[1].legend(loc="upper left", fontsize=9)
    lim = 4.0
    ax[2].plot(s, np.clip(k_r, -lim, lim), "-", color=GRIS, lw=0.9, alpha=0.8, label=f"sin suavizar (error típico {rms_r:.2f} mm⁻¹)")
    ax[2].axhline(1 / R, color=INK, lw=2.2, label="verdad: 1/R = 0,167 mm⁻¹")
    ax[2].set_ylim(-0.3, lim)
    ax[2].set_ylabel("κ (mm⁻¹)")
    ax[2].set_title(f"③ Segunda derivada: la curvatura. El error se amplifica otra vez (÷ 0,04 mm): {rms_r / (1 / R):.0f} veces la curvatura real")
    ax[2].legend(loc="upper left", fontsize=9)
    ax[3].plot(s, k_s, "-", color=NARANJA, lw=2.4, label=f"suavizando antes con σ = {sigma_mm} mm (error típico {rms_s:.3f} mm⁻¹)")
    ax[3].axhline(1 / R, color=INK, lw=1.6, ls="--", label="verdad")
    ax[3].set_ylim(-0.3, lim)
    ax[3].set_ylabel("κ (mm⁻¹)")
    ax[3].set_xlabel("distancia recorrida s (mm)")
    ax[3].set_title("④ Lo que hacemos: suavizar ANTES de derivar. Misma escala que ③")
    ax[3].legend(loc="upper left", fontsize=9)
    for a in ax:
        a.grid(alpha=0.6)
        a.axvspan(0, 0.5, color="#efeeea", zorder=0)
        a.axvspan(L - 0.5, L, color="#efeeea", zorder=0)
    ax[3].text(0.25, 3.2, "extremos\n(no se\ncuentan)", ha="center", va="top", fontsize=7.5, color=INK2)
    fig.suptitle("Arco de radio 6 mm (κ = 0,167 mm⁻¹) con un error de posición de solo 5 µm: de la posición a la curvatura", y=0.995, color=INK2)
    fig.tight_layout()
    fe.guardar(fig, out, "fig08b_derivar_amplifica_el_ruido.png")


# --------------------------------------------------------------------------------------- 6.4 κ con puntos reales
def fig09a(ctx, out, n_lado=12):
    Q, t = ctx["Qg"], ctx["tabla"]
    kap = t["kappa_mm-1"]
    ds = float(np.linalg.norm(np.diff(Q, axis=0), axis=1).mean())
    T = cm.tangentes(Q)
    marg = int(round(0.5 / ds))
    inter = np.arange(max(marg, n_lado + 1), len(Q) - max(marg, n_lado + 1))
    cand = [j for j in inter[::2] if kap[j] >= np.percentile(kap[inter], 55)]
    var = [np.std(kap[j - n_lado:j + n_lado + 1]) / np.mean(kap[j - n_lado:j + n_lado + 1]) for j in cand]
    i = int(cand[int(np.argmin(var))])                                          # curvatura visible Y estable en ± n_lado puntos
    r1 = np.gradient(Q, ds, axis=0)
    r2 = np.gradient(r1, ds, axis=0)
    Ti = T[i]
    Ni = r2[i] - (r2[i] @ Ti) * Ti
    Ni /= np.linalg.norm(Ni)
    pl = lambda V: np.stack([(V - Q[i]) @ Ti, (V - Q[i]) @ Ni], -1)                 # coordenadas en el plano (T, N)
    sel = np.abs(np.arange(len(Q)) - i) <= int(1.3 / ds)
    P2 = pl(Q[sel])
    ja, jb = i - n_lado, i + n_lado
    ta, tb = T[ja], T[jb]
    dth = cm.angulo_entre(ta, tb)
    dsv = (jb - ja) * ds
    k_apr = np.radians(dth) / dsv
    fig, ax = plt.subplots(1, 3, figsize=(17.5, 5.6), gridspec_kw={"width_ratios": [1.5, 1, 1.5]})
    a = ax[0]
    a.plot(P2[:, 0], P2[:, 1], "o", color=INK, ms=3.2)
    a.plot(P2[:, 0], P2[:, 1], "-", color=INK, lw=0.7, alpha=0.5)
    for j, col in ((ja, AZUL), (i, INK2), (jb, AZUL)):
        p = pl(Q[j:j + 1])[0]
        tj = np.array([T[j] @ Ti, T[j] @ Ni])
        flecha(a, p, p + 0.45 * tj, color=col, lw=2.2)
        a.plot(*p, "o", color=col, ms=8)
    pa, pb = pl(Q[ja:ja + 1])[0], pl(Q[jb:jb + 1])[0]
    a.annotate("", xy=(pb[0], -0.18), xytext=(pa[0], -0.18), arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.4))
    a.text((pa[0] + pb[0]) / 2, -0.24, f"Δs = {dsv:.2f} mm (recorrido entre los dos puntos azules)", ha="center", va="top", color=INK2, fontsize=9)
    a.set_aspect("equal")
    a.set_title("① Los puntos de la línea central (uno cada 0,04 mm)\ny la dirección (tangente) en tres de ellos")
    a.set_xlabel("a lo largo de la dirección T (mm)")
    a.set_ylabel("hacia donde se curva, N (mm)")
    a.set_ylim(-0.4, P2[:, 1].max() + 0.25)
    a.grid(alpha=0.6)
    b = ax[1]
    b.set_aspect("equal")
    th = np.radians(dth)                                   # la curva gira hacia N: la 2.ª dirección queda por encima de la 1.ª
    flecha(b, (0, 0), (1.0, 0), color=AZUL, lw=2.8)
    flecha(b, (0, 0), (np.cos(th), np.sin(th)), color=AZUL, lw=2.8)
    b.text(1.02, 0, "dirección antes", color=INK2, fontsize=9, va="center")
    b.text(np.cos(th) * 1.02, np.sin(th) * 1.02, "dirección después", color=INK2, fontsize=9, va="bottom")
    b.add_patch(Arc((0, 0), 0.7, 0.7, theta1=0, theta2=dth, color=NARANJA, lw=3))
    b.text(0.42 * np.cos(th / 2), 0.42 * np.sin(th / 2), f"Δθ = {dth:.1f}°", color=INK, fontsize=11, fontweight="bold", va="center")
    b.set_xlim(-0.3, 1.6)
    b.set_ylim(-0.6, 0.6)
    b.axis("off")
    b.set_title("② Las dos direcciones juntas:\nel ángulo Δθ que ha girado")
    b.text(0.55, -0.5, f"κ ≈ Δθ / Δs = {np.radians(dth):.3f} rad / {dsv:.2f} mm\n= {k_apr:.2f} mm⁻¹", ha="center", color=INK, fontsize=11)
    c = ax[2]
    c.plot(P2[:, 0], P2[:, 1], "-", color=INK, lw=2.4, label="línea central")
    R = 1 / kap[i]
    ph = np.linspace(-1.5, 1.5, 300)
    c.plot(R * np.sin(ph), R * (1 - np.cos(ph)), "--", color=NARANJA, lw=2.4, label=f"círculo de radio R = 1/κ = {R:.2f} mm")
    c.plot(0, 0, "o", color=INK, ms=8)
    c.set_aspect("equal")
    c.set_xlim(-1.4, 1.4)
    c.set_ylim(-0.4, 1.9)
    c.set_xlabel("a lo largo de T (mm)")
    c.set_title(f"③ El mismo punto con la fórmula del código: κ = {kap[i]:.2f} mm⁻¹.\nEl círculo que mejor imita la curva (círculo osculador)")
    c.legend(loc="upper center", fontsize=9)
    c.grid(alpha=0.6)
    fig.suptitle(f"{ctx['dte']}, conducto {ctx['cid']}: cómo se calcula κ en un punto real (± {n_lado} puntos = ± {n_lado * ds:.2f} mm). "
                 f"A mano Δθ/Δs da {k_apr:.2f} y la fórmula del código {kap[i]:.2f} mm⁻¹", y=1.02, color=INK2, fontsize=10)
    fig.tight_layout()
    fe.guardar(fig, out, "fig09a_kappa_con_puntos_reales.png")


# ----------------------------------------------------------------------------------------------- 6.7 los ángulos
def plano_de_dos_vectores(a, b):
    """Base (e1, e2) del plano que contiene a y b: en él, el ángulo entre a y b se ve SIN deformar."""
    e1 = a / np.linalg.norm(a)
    w = b - (b @ e1) * e1
    return e1, w / np.linalg.norm(w)


def fig09b(ctx, out, Dk_mm=1.0, tol_mm=0.1):
    Q, t = ctx["Qg"], ctx["tabla"]
    n = len(Q)
    ds = float(t["s_desde_orificio_mm"][-1] / (n - 1))
    s = np.arange(n) * ds
    sch = cm.angulo_schneider_3d(Q, ds, tol_mm=tol_mm)
    if sch.get("angulo_deg") is None or sch.get("s_C_mm") is None:
        print("   fig09b: este conducto no tiene punto C; se omite")
        return
    a_i, b_i = int(round(0.3 / ds)), int(round(1.3 / ds))
    k = int(round(sch["s_C_mm"] / ds))
    d1 = (Q[b_i] - Q[a_i]) / np.linalg.norm(Q[b_i] - Q[a_i])
    rel = Q[b_i:] - Q[a_i]
    dist = np.linalg.norm(rel - np.outer(rel @ d1, d1), axis=1)
    kk = int(round(Dk_mm / ds))
    ang_g = np.array([cm.angulo_entre(Q[i] - Q[i - kk], Q[i + kk] - Q[i]) for i in range(kk, n - kk)])
    jg = int(np.argmax(ang_g)) + kk
    fig = plt.figure(figsize=(16.5, 10.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[0.8, 0.8, 1.5])

    def vista(a, base, origen, puntos, vec_ref):
        """Dibuja en el plano `base` (vec_ref apunta hacia abajo = hacia el ápice) los `puntos` relativos a `origen`."""
        e1, e2 = base
        return lambda V: np.stack([(np.atleast_2d(V) - origen) @ e2, -(np.atleast_2d(V) - origen) @ e1], -1)

    # ① Schneider: el plano que contiene la recta 1 y el segmento C → extremo apical
    a = fig.add_subplot(gs[:, 0])
    vC = Q[-1] - Q[k]
    pr = vista(a, plano_de_dos_vectores(d1, vC), Q[k], None, d1)
    P2 = pr(Q)
    a.plot(P2[:, 0], P2[:, 1], "-", color=INK, lw=2.4)
    a.plot(*P2[0], "o", color=INK, ms=9, mfc="white", mew=2)
    a.text(P2[0, 0] + 0.15, P2[0, 1], "orificio", fontsize=9, color=INK2, va="center")
    a.plot(*P2[-1], "s", color=INK, ms=8)
    a.text(P2[-1, 0] + 0.15, P2[-1, 1], "extremo apical", fontsize=9, color=INK2, va="center")
    a.plot(P2[a_i:b_i + 1, 0], P2[a_i:b_i + 1, 1], "-", color=AZUL, lw=6, solid_capstyle="round", label="tramo recto (0,3–1,3 mm)")
    pa_ = pr(Q[a_i])[0]
    dv = np.array([0.0, -1.0])                                   # la recta 1 apunta hacia abajo en este plano
    a.plot([pa_[0], pa_[0] + 0.0], [pa_[1], pa_[1] - 9.0], "--", color=AZUL, lw=1.8, label="recta 1 prolongada")
    a.plot([P2[k, 0], P2[-1, 0]], [P2[k, 1], P2[-1, 1]], "-", color=NARANJA, lw=3.2, label="segmento C → extremo apical")
    a.plot(*P2[k], "o", color=NARANJA, ms=11, mec=INK)
    a.text(P2[k, 0] + 0.2, P2[k, 1] + 0.25, f"C (a {s[k]:.1f} mm del orificio)", fontsize=9, color=INK)
    th_b = np.degrees(np.arctan2(P2[-1, 1] - P2[k, 1], P2[-1, 0] - P2[k, 0]))
    a.add_patch(Arc(P2[k], 2.6, 2.6, theta1=-90, theta2=th_b, color=INK, lw=2.4) if th_b > -90 else Arc(P2[k], 2.6, 2.6, theta1=th_b, theta2=-90, color=INK, lw=2.4))
    a.text(P2[k, 0] + 1.0, P2[k, 1] - 1.9, f"{sch['angulo_deg']:.1f}°", fontsize=12, fontweight="bold", color=INK)
    a.set_aspect("equal")
    a.legend(loc="lower left", fontsize=8.5)
    a.set_title(f"① Ángulo de Schneider 3D = {sch['angulo_deg']:.1f}°\n(entre la recta 1 y el segmento naranja)")
    a.set_xlabel("mm (plano que contiene los dos vectores:\nel ángulo se ve sin deformar)")
    a.grid(alpha=0.5)
    # ③ giro máximo
    c = fig.add_subplot(gs[:, 1])
    va, vb = Q[jg] - Q[jg - kk], Q[jg + kk] - Q[jg]
    pr3 = vista(c, plano_de_dos_vectores(va, vb), Q[jg], None, va)
    sel = np.abs(np.arange(n) - jg) <= int(2.5 / ds)
    P3 = pr3(Q[sel])
    c.plot(P3[:, 0], P3[:, 1], "-", color=INK, lw=2.4)
    pA, pM, pB = pr3(Q[jg - kk])[0], pr3(Q[jg])[0], pr3(Q[jg + kk])[0]
    c.plot([pA[0], pM[0]], [pA[1], pM[1]], "-", color=AQUA, lw=5.5, solid_capstyle="round", label=f"cuerda de {Dk_mm:g} mm antes")
    c.plot([pM[0], pB[0]], [pM[1], pB[1]], "-", color=NARANJA, lw=5.5, solid_capstyle="round", label=f"cuerda de {Dk_mm:g} mm después")
    dirA = (pM - pA) / np.linalg.norm(pM - pA)
    c.plot([pM[0], pM[0] + 1.1 * dirA[0]], [pM[1], pM[1] + 1.1 * dirA[1]], ":", color=AQUA, lw=2.4)
    for p_ in (pA, pM, pB):
        c.plot(*p_, "o", color=INK, ms=7)
    th1, th2 = np.degrees(np.arctan2(dirA[1], dirA[0])), np.degrees(np.arctan2((pB - pM)[1], (pB - pM)[0]))
    lo_, hi_ = sorted((th1, th2))
    c.add_patch(Arc(pM, 1.1, 1.1, theta1=lo_, theta2=hi_, color=INK, lw=2.4))
    c.text(pM[0] + 0.6, pM[1] - 0.2, f"{ang_g[jg - kk]:.0f}°", fontsize=12, fontweight="bold", color=INK)
    c.set_aspect("equal")
    c.legend(loc="lower left", fontsize=8.5)
    c.set_title(f"③ Giro máximo en cuerdas de 1 mm = {ang_g[jg - kk]:.1f}°\n(a {s[jg]:.1f} mm del orificio)")
    c.set_xlabel("mm (plano de las dos cuerdas)")
    c.grid(alpha=0.5)
    # ② distancia a la recta 1
    b = fig.add_subplot(gs[0, 2])
    b.plot(s[b_i:], dist, "-", color=INK, lw=2.2)
    b.axhline(tol_mm, color=NARANJA, ls="--", lw=1.6)
    b.text(5.0, tol_mm + 0.03, "tolerancia 0,1 mm", color=INK, ha="right", va="bottom", fontsize=9)
    b.plot(s[k], dist[k - b_i], "o", color=NARANJA, ms=10, mec=INK)
    b.text(s[k] + 0.1, dist[k - b_i] + 0.12, f"C a {s[k]:.2f} mm del orificio", color=INK, fontsize=9.5)
    b.axvspan(0.3, 1.3, color=AZUL, alpha=0.18)
    b.text(0.8, 1.0, "tramo\nrecto", ha="center", va="top", color=INK2, fontsize=9)
    b.set_xlim(0, 5)
    b.set_ylim(-0.03, 1.1)
    b.set_xlabel("distancia desde el orificio (mm)")
    b.set_ylabel("separación respecto a la recta 1 (mm)")
    b.set_title("② Dónde está C: el primer punto que se aleja de la recta 1 más de 0,1 mm\n(la curva sigue subiendo hasta 5 mm; solo se ve el principio)")
    b.grid(alpha=0.6)
    # ④ giro a lo largo del conducto
    d = fig.add_subplot(gs[1, 2])
    d.plot(s[kk:n - kk], ang_g, "-", color=INK, lw=2.2)
    d.plot(s[jg], ang_g[jg - kk], "o", color=NARANJA, ms=10, mec=INK)
    d.text(s[jg] - 0.2, ang_g[jg - kk], f"máximo: {ang_g[jg - kk]:.1f}°  ", fontsize=9.5, va="center", ha="right")
    d.set_xlabel("distancia desde el orificio (mm)")
    d.set_ylabel("giro entre la cuerda anterior y la siguiente (°)")
    d.set_title("④ El giro a lo largo del conducto: se queda con el máximo")
    d.grid(alpha=0.6)
    fig.suptitle(f"{ctx['dte']}, conducto {ctx['cid']}: los dos ángulos que se calculan sobre la línea central suavizada (orificio arriba, ápice abajo)", y=0.995, color=INK2)
    fig.tight_layout()
    fe.guardar(fig, out, "fig09b_angulos.png")


# ---------------------------------------------------------------------------------------- 7.1 cuatro diámetros, esquema
def medidas_forma(sec, c, paso):
    dd = cm.diametros_seccion(sec, c, paso)
    R = dd["region"]
    e = ndi.distance_transform_edt(R)
    cand = np.argwhere(e >= 0.98 * e.max())                       # varias posiciones empatan en una hoja plana: la más cercana al centro
    ref = np.array(dd["centro_ij"]) if dd["centro_ij"] is not None else np.array(R.shape) / 2
    jj = tuple(cand[int(np.argmin(np.linalg.norm(cand - ref, axis=1)))])
    return dd, 2 * e.max() * paso, jj


def dibujar_medidas(a, sec, c, paso, dd, d_esf, jj, lim, leyenda=True):
    ext = (-(c + 0.5) * paso, (c + 0.5) * paso) * 2
    a.imshow(np.where(sec > 0.02, sec, np.nan), origin="lower", extent=(ext[0], ext[1], ext[2], ext[3]), cmap="Greys", vmin=0, vmax=2.6,
             interpolation="nearest")
    if dd["centro_ij"] is None:
        a.set_xlim(-lim, lim)
        a.set_ylim(-lim, lim)
        a.set_aspect("equal")
        a.axis("off")
        return
    ci, cj = dd["centro_ij"]
    xc, yc = (cj - c) * paso, (ci - c) * paso
    a.add_patch(Circle((xc, yc), dd["d_eq"] / 2, fill=False, ec=NARANJA, lw=2.6, ls="--"))
    a.add_patch(Circle(((jj[1] - c) * paso, (jj[0] - c) * paso), d_esf / 2, fill=False, ec=GRIS, lw=2.2, ls=":"))
    if np.isfinite(dd["d_mayor"]):
        ang = np.deg2rad(np.arange(360))
        rad = dd["rad"]
        D = rad[:180] + rad[180:]
        for idx, col in ((int(np.argmax(D)), AZUL), (int(np.argmin(D)), AQUA)):
            p1 = (xc + rad[idx] * np.sin(ang[idx]), yc + rad[idx] * np.cos(ang[idx]))
            p2 = (xc + rad[idx + 180] * np.sin(ang[idx + 180]), yc + rad[idx + 180] * np.cos(ang[idx + 180]))
            a.plot([p1[0], p2[0]], [p1[1], p2[1]], "-", color=col, lw=3.4, solid_capstyle="round")
    a.plot(xc, yc, "+", color=INK, ms=10, mew=1.8)
    a.set_xlim(-lim, lim)
    a.set_ylim(-lim, lim)
    a.set_aspect("equal")
    a.set_xticks([])
    a.set_yticks([])
    for sp in a.spines.values():
        sp.set_visible(False)


def fig10a(out):
    paso = 0.016
    rot = np.deg2rad(25)
    formas = [
        ("redondo", lambda X, Y: X ** 2 + Y ** 2 <= 0.2 ** 2),
        ("óvalo", lambda X, Y: ((X * np.cos(rot) + Y * np.sin(rot)) / 0.38) ** 2 + ((-X * np.sin(rot) + Y * np.cos(rot)) / 0.19) ** 2 <= 1),
        ("hoja plana", lambda X, Y: (np.abs(X) <= 0.36) & (np.abs(Y) <= 0.085) | ((np.abs(X) - 0.36) ** 2 + Y ** 2 <= 0.085 ** 2)),
        ("media luna", lambda X, Y: (X ** 2 + (Y - 0.2) ** 2 <= 0.34 ** 2) & ~((X - 0.0) ** 2 + (Y - 0.35) ** 2 <= 0.30 ** 2)),
    ]
    fig, ax = plt.subplots(2, 4, figsize=(17, 8.6), gridspec_kw={"height_ratios": [1.25, 1]})
    for j, (nom, f) in enumerate(formas):
        sec, c, _ = seccion_sintetica(f, 70, paso)
        dd, d_esf, jj = medidas_forma(sec, c, paso)
        dibujar_medidas(ax[0, j], sec, c, paso, dd, d_esf, jj, 0.6)
        ax[0, j].set_title(nom, fontsize=12)
        vals = [("D_eq", dd["d_eq"], NARANJA), ("mayor", dd["d_mayor"], AZUL), ("menor", dd["d_menor"], AQUA), ("esfera", d_esf, GRIS)]
        b = ax[1, j]
        for x, (nm, v, col) in enumerate(vals):
            if np.isfinite(v):
                b.bar(x, v, color=col, width=0.62)
                b.text(x, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=9.5, color=INK)
            else:
                b.text(x, 0.03, "no\nválido", ha="center", va="bottom", fontsize=8.5, color=INK2)
        b.set_xticks(range(4))
        b.set_xticklabels([v[0] for v in vals], fontsize=9)
        b.set_ylim(0, 1.0)
        b.set_yticks([0, 0.25, 0.5, 0.75, 1.0] if j == 0 else [])
        if j == 0:
            b.set_ylabel("mm")
        b.grid(axis="y", alpha=0.6)
        b.set_axisbelow(True)
        al = dd["alargamiento"]
        b.set_xlabel(f"alargamiento {al:.1f}" + ("" if dd["motivo"] is None else "\n(barrido no válido)"), fontsize=9, color=INK2)
    ax[0, 0].text(-0.53, -0.53, "naranja discontinuo = círculo de igual área (D_eq)\nazul = diámetro mayor    aqua = diámetro menor\n"
                  "gris punteado = esfera inscrita    + = centro de gravedad", fontsize=8.5, color=INK2, va="bottom")
    fig.suptitle("La misma pregunta, «¿cuánto mide el diámetro?», con cuatro formas de conducto. En un círculo las cuatro medidas coinciden; "
                 "cuanto más plana la forma, más se separan", y=1.0, fontsize=10.5, color=INK2)
    fig.tight_layout()
    fe.guardar(fig, out, "fig10a_cuatro_diametros_esquema.png")


# ------------------------------------------------------------------------------ 7.3 la sección a distintas resoluciones
def fig10f(ctx, out, d0=0.52, mitad=2.0, res_um=(16, 32, 75)):
    v = ctx["v"]
    k, _, _, _, (T, U, W) = fe.seccion_en(ctx, d0, mitad)
    Q = ctx["Qg"]
    fig = plt.figure(figsize=(16.5, 10.5))
    gs = fig.add_gridspec(2, len(res_um), height_ratios=[1.4, 1])
    lim = 0.7
    resumen = []
    for j, um in enumerate(res_um):
        V = v if abs(um - v * 1000) < 0.5 else um / 1000
        vol = ctx["vol"] if V == v else dr.reducir_blanda(ctx["vol"], v, V)
        Qc = Q if V == v else Q - (0.5 * V - 0.5 * v)
        sec, paso, c = cm.secciones(vol, V, Qc[k:k + 1], T[k:k + 1], U[k:k + 1], W[k:k + 1], mitad)
        sec = sec[0]
        dd = cm.diametros_seccion(sec, c, paso)
        a = fig.add_subplot(gs[0, j])
        ext = (-(c + 0.5) * paso, (c + 0.5) * paso)
        a.imshow(sec, origin="lower", extent=(ext[0], ext[1], ext[0], ext[1]), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        xs = (np.arange(sec.shape[1]) - c) * paso
        a.contour(xs, xs, sec, levels=[0.5], colors=[NARANJA], linewidths=1.4)
        if dd["centro_ij"] is not None:
            xc, yc = (dd["centro_ij"][1] - c) * paso, (dd["centro_ij"][0] - c) * paso
            a.add_patch(Circle((xc, yc), dd["d_eq"] / 2, fill=False, ec="white", lw=2.2, ls="--"))
        a.set_xlim(-lim, lim)
        a.set_ylim(-lim, lim)
        a.set_xticks([])
        a.set_yticks([])
        npx = dd["d_eq"] / paso if np.isfinite(dd["d_eq"]) else float("nan")
        a.set_title(f"vóxel de {V * 1000:.0f} µm\n(el conducto mide ≈ {npx:.0f} píxeles de ancho)")
        a.plot([-0.62, -0.62 + 0.2], [-0.62, -0.62], "-", color="white", lw=3)
        a.text(-0.52, -0.58, "0,2 mm", color="white", ha="center", va="bottom", fontsize=9)
        resumen.append((V * 1000, dd["d_eq"], dd["d_mayor"], dd["d_menor"], dd["motivo"]))
    b = fig.add_subplot(gs[1, :])
    anch, xs0 = 0.24, np.arange(len(res_um))
    for off, idx, nom, col in ((-anch, 1, "D_eq (círculo de igual área)", NARANJA), (0, 2, "mayor", AZUL), (anch, 3, "menor", AQUA)):
        vals = np.array([r[idx] for r in resumen], float)
        b.bar(xs0 + off, np.nan_to_num(vals), width=anch * 0.92, color=col, label=nom)
        for x, vv in zip(xs0 + off, vals):
            b.text(x, (0 if not np.isfinite(vv) else vv) + 0.008, f"{vv:.2f}" if np.isfinite(vv) else "no\nválido", ha="center", va="bottom", fontsize=9)
    b.set_xticks(xs0)
    b.set_xticklabels([f"{r[0]:.0f} µm" for r in resumen])
    b.set_ylabel("diámetro (mm)")
    b.set_ylim(0, max(0.55, np.nanmax([r[2] for r in resumen] + [r[1] for r in resumen]) * 1.2))
    b.legend(loc="upper left", fontsize=9, ncol=3)
    b.grid(axis="y", alpha=0.6)
    b.set_axisbelow(True)
    fig.suptitle(f"{ctx['dte']}, conducto {ctx['cid']}, sección a {ctx['d'][k]:.2f} mm del extremo apical: la MISMA sección con la máscara de 16 µm bajada a 32 y 75 µm "
                 "(etiqueta blanda; naranja = borde al 50 %; blanco discontinuo = círculo de igual área)", y=0.995, color=INK2, fontsize=10)
    fig.tight_layout()
    fe.guardar(fig, out, "fig10f_resolucion_de_la_seccion.png")


# ------------------------------------------------------------------------------------- 7.4 el barrido, desenrollado
def fig10c(ctx, out, d0=1.0, mitad=2.0):
    k, sec, paso, c, _ = fe.seccion_en(ctx, d0, mitad)
    dd = cm.diametros_seccion(sec, c, paso)
    if dd["rad"] is None or not np.isfinite(dd["d_mayor"]):
        print("   fig10c: el barrido no es válido en esta sección; se omite")
        return
    rad = dd["rad"]
    ci, cj = dd["centro_ij"]
    xc, yc = (cj - c) * paso, (ci - c) * paso
    D = rad[:180] + rad[180:]
    ang = np.deg2rad(np.arange(360))
    im, iM = int(np.argmin(D)), int(np.argmax(D))
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.8), gridspec_kw={"width_ratios": [1.1, 1.2, 1.2]})
    a = ax[0]
    ext = (-mitad, mitad)
    a.imshow(np.where(dd["region"], 1.0, np.nan), origin="lower", extent=(ext[0], ext[1], ext[0], ext[1]), cmap="Greys", vmin=0, vmax=2.6, interpolation="nearest")
    norm = plt.Normalize(D.min(), D.max())
    segs, cols = [], []
    for al in range(0, 180, 3):
        p1 = (xc + rad[al] * np.sin(ang[al]), yc + rad[al] * np.cos(ang[al]))
        p2 = (xc + rad[al + 180] * np.sin(ang[al + 180]), yc + rad[al + 180] * np.cos(ang[al + 180]))
        segs.append([p1, p2])
        cols.append(plt.cm.Greys(0.25 + 0.7 * norm(D[al])))
    a.add_collection(LineCollection(segs, colors=cols, linewidths=1.1))
    for idx, col in ((iM, AZUL), (im, AQUA)):
        p1 = (xc + rad[idx] * np.sin(ang[idx]), yc + rad[idx] * np.cos(ang[idx]))
        p2 = (xc + rad[idx + 180] * np.sin(ang[idx + 180]), yc + rad[idx + 180] * np.cos(ang[idx + 180]))
        a.plot([p1[0], p2[0]], [p1[1], p2[1]], "-", color=col, lw=3.8, solid_capstyle="round")
    a.plot(xc, yc, "+", color=INK, ms=14, mew=2.4)
    a.set_xlim(-0.55, 0.55)
    a.set_ylim(-0.55, 0.55)
    a.set_aspect("equal")
    a.set_xlabel("W (mm)")
    a.set_ylabel("U (mm)")
    a.set_title("① Desde el centro se lanzan rayos en todas las direcciones\n(aquí un diámetro cada 3°; más oscuro = más largo)")
    a.text(-0.53, -0.53, "el ángulo α de cada diámetro\nes la dirección del rayo", fontsize=8.5, color=INK2, va="bottom")
    b = ax[1]
    al = np.arange(360)
    b.plot(al, rad, "-", color=INK, lw=2)
    b.plot([iM, iM + 180], [rad[iM], rad[iM + 180]], "o", color=AZUL, ms=9, mec=INK)
    b.plot([im, im + 180], [rad[im], rad[im + 180]], "o", color=AQUA, ms=9, mec=INK)
    b.annotate("", xy=(iM + 180, rad[iM + 180]), xytext=(iM, rad[iM]), arrowprops=dict(arrowstyle="-", color=AZUL, lw=0))
    b.set_xlim(0, 360)
    b.set_xlabel("ángulo del rayo α (°)")
    b.set_ylabel("radio R(α): del centro a la pared (mm)")
    b.set_title("② La distancia del centro a la pared en cada dirección\n(se repite con otra forma a los 180°)")
    b.grid(alpha=0.6)
    b.text(iM, rad[iM], f"  R({iM}°) = {rad[iM]:.2f}", color=INK, fontsize=8.5, va="bottom")
    b.text(iM + 180, rad[iM + 180], f"  R({iM + 180}°) = {rad[iM + 180]:.2f}", color=INK, fontsize=8.5, va="bottom")
    d_ = ax[2]
    d_.plot(np.arange(180), D, "-", color=INK, lw=2.2)
    d_.axhline(dd["d_eq"], color=NARANJA, ls="--", lw=2)
    d_.text(179, dd["d_eq"], f"D_eq = {dd['d_eq']:.2f}  ", color=INK, ha="right", va="bottom", fontsize=9.5)
    d_.plot(iM, D[iM], "o", color=AZUL, ms=11, mec=INK)
    d_.text(iM, D[iM], f"  mayor = {D[iM]:.2f} mm (a {iM}°)", color=INK, fontsize=9.5, va="bottom")
    d_.plot(im, D[im], "o", color=AQUA, ms=11, mec=INK)
    d_.text(im, D[im], f"  menor = {D[im]:.2f} mm (a {im}°)", color=INK, fontsize=9.5, va="top")
    d_.set_xlabel("ángulo α (°)")
    d_.set_ylabel("diámetro D(α) = R(α) + R(α + 180°) (mm)")
    d_.set_title("③ Se suman los dos radios opuestos: diámetro en cada dirección.\nEl mayor y el menor son el máximo y el mínimo")
    d_.set_ylim(0, D.max() * 1.18)
    d_.grid(alpha=0.6)
    fig.suptitle(f"{ctx['dte']}, conducto {ctx['cid']}, sección a {ctx['d'][k]:.2f} mm del extremo apical: el barrido angular paso a paso", y=1.02, color=INK2)
    fig.tight_layout()
    fe.guardar(fig, out, "fig10c_barrido_desenrollado.png")


# ------------------------------------------------------------------------------------ 7.4 cuando el barrido no vale
def fig10d(out):
    paso = 0.016
    dk = lambda X, Y, cx, cy, r: (X - cx) ** 2 + (Y - cy) ** 2 <= r ** 2
    formas = [
        ("óvalo: el barrido vale", lambda X, Y: (X / 0.34) ** 2 + (Y / 0.17) ** 2 <= 1),
        ("con una muesca: sigue valiendo", lambda X, Y: (((X / 0.40) ** 2 + (Y / 0.30) ** 2) <= 1) & ~dk(X, Y, 0, 0.30, 0.19)),
        ("media luna: los rayos cruzan la forma", lambda X, Y: dk(X, Y - 0.2, 0, 0, 0.34) & ~dk(X, Y - 0.2, 0, 0.15, 0.30)),
        ("luna fina: el centro cae fuera", lambda X, Y: dk(X, Y - 0.2, 0, 0, 0.34) & ~dk(X, Y - 0.2, 0, 0.10, 0.28)),
    ]
    fig, ax = plt.subplots(1, 4, figsize=(19, 5.8))
    for a, (nom, f) in zip(ax, formas):
        sec, c, _ = seccion_sintetica(f, 70, paso)
        dd = cm.diametros_seccion(sec, c, paso)
        R = dd["region"]
        ext = (-(c + 0.5) * paso, (c + 0.5) * paso)
        a.imshow(np.where(R, 1.0, np.nan), origin="lower", extent=(ext[0], ext[1], ext[0], ext[1]), cmap="Greys", vmin=0, vmax=2.6, interpolation="nearest")
        ii, jj = np.nonzero(R)
        yc, xc = (ii.mean() - c) * paso, (jj.mean() - c) * paso               # centroide de la forma (el que usa el código)
        rad = cm.radios_angulares(sec, c, paso, (ii.mean(), jj.mean()))
        ang = np.deg2rad(np.arange(360))
        fin_ = np.isfinite(rad)
        for al in range(0, 360, 12):
            if fin_[al]:
                a.plot([xc, xc + rad[al] * np.sin(ang[al])], [yc, yc + rad[al] * np.cos(ang[al])], "-", color="#9a9994", lw=0.7)
        if fin_.sum() > 100:
            a.plot(np.where(fin_, xc + rad * np.sin(ang), np.nan), np.where(fin_, yc + rad * np.cos(ang), np.nan), "-", color=NARANJA, lw=2.4)
        a.plot(xc, yc, "+", color=INK, ms=16, mew=2.6)
        a.set_xlim(-0.5, 0.5)
        a.set_ylim(-0.5, 0.5)
        a.set_aspect("equal")
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
        if fin_.sum() >= 300:
            a_poli = 0.5 * np.nansum(rad * np.roll(rad, -1)) * np.sin(np.deg2rad(1))
            err = a_poli / (R.sum() * paso ** 2) - 1
            txt = f"área del polígono naranja frente a la real: {100 * err:+.0f} %\n" + ("→ el barrido vale (límite ±12 %)" if abs(err) <= 0.12 else "→ no vale: se da D_eq, no mayor/menor")
        else:
            txt = "el centro (+) cae fuera de la forma:\nningún rayo sirve → no hay barrido"
        a.set_title(nom, fontsize=11)
        a.text(0, -0.49, txt, ha="center", va="bottom", fontsize=9.3, color=INK)
    fig.suptitle("Cuándo el barrido angular NO vale: se compara el área del contorno que dibujan los rayos (naranja) con el área real de la forma",
                 y=1.0, color=INK2, fontsize=10.5)
    fig.tight_layout()
    fe.guardar(fig, out, "fig10d_barrido_cuando_falla.png")


# --------------------------------------------------------------------------------------------- 7.5 esfera inscrita
def fig10e(ctx, out, d0=0.52, mitad=2.0):
    k, sec, paso, c, _ = fe.seccion_en(ctx, d0, mitad)
    dd = cm.diametros_seccion(sec, c, paso)
    R = dd["region"]
    e = ndi.distance_transform_edt(R) * paso
    cand = np.argwhere(e >= 0.98 * e.max())
    jj = tuple(cand[int(np.argmin(np.linalg.norm(cand - np.array([c, c]), axis=1)))])
    t = ctx["tabla"]
    kk = int(np.argmin(np.abs(t["d_desde_apice_mm"] - ctx["d"][k])))
    d3d = t["d_edt_mm"][kk]
    lim = 0.38
    ext = (-(c + 0.5) * paso, (c + 0.5) * paso)
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.6))
    ax[0].imshow(np.where(R, 1.0, np.nan), origin="lower", extent=(ext[0], ext[1], ext[0], ext[1]), cmap="Greys", vmin=0, vmax=2.6, interpolation="nearest")
    ax[0].set_title("① La sección del conducto (gris)\ny la pared (todo lo que no es gris)")
    im = ax[1].imshow(np.where(R, e, np.nan), origin="lower", extent=(ext[0], ext[1], ext[0], ext[1]), cmap="Blues", interpolation="nearest")
    ax[1].contour((np.arange(R.shape[1]) - c) * paso, (np.arange(R.shape[0]) - c) * paso, R.astype(float), levels=[0.5], colors=[INK2], linewidths=1)
    ax[1].plot((jj[1] - c) * paso, (jj[0] - c) * paso, "o", color=INK, ms=7)
    cb = fig.colorbar(im, ax=ax[1], shrink=0.72)
    cb.set_label("distancia a la pared (mm)")
    ax[1].set_title("② Para cada punto: distancia a la pared más cercana\n(más oscuro = más lejos). El punto negro es el máximo")
    ax[2].imshow(np.where(R, 1.0, np.nan), origin="lower", extent=(ext[0], ext[1], ext[0], ext[1]), cmap="Greys", vmin=0, vmax=2.6, interpolation="nearest")
    ax[2].add_patch(Circle(((jj[1] - c) * paso, (jj[0] - c) * paso), e.max(), fill=False, ec=GRIS, lw=2.8, ls=":"))
    ax[2].plot((jj[1] - c) * paso, (jj[0] - c) * paso, "o", color=INK, ms=7)
    ax[2].set_title(f"③ Esa distancia máxima es el radio de la esfera más grande\nque cabe: D = 2 × {e.max():.3f} = {2 * e.max():.3f} mm (en esta sección)")
    ax[2].text(0, -lim + 0.02, f"con la EDT 3D del código sale {d3d:.3f} mm", ha="center", va="bottom", fontsize=9.5, color=INK)
    for a in ax:
        a.set_xlim(-lim, lim)
        a.set_ylim(-lim, lim)
        a.set_aspect("equal")
        a.set_xlabel("W (mm)")
    ax[0].set_ylabel("U (mm)")
    fig.suptitle(f"{ctx['dte']}, conducto {ctx['cid']}, sección a {ctx['d'][k]:.2f} mm del extremo apical: de dónde sale la esfera inscrita "
                 "(aquí en 2D para verlo; el código la calcula en 3D, así que su valor es algo menor o igual)", y=1.02, color=INK2, fontsize=10)
    fig.tight_layout()
    fe.guardar(fig, out, "fig10e_esfera_inscrita.png")


# ------------------------------------------------------------------------------------------------------------ main
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="results/microct/Diente_XX")
    ap.add_argument("--canal", default="2.1", help="conducto G.B de medir_conductos.py")
    ap.add_argument("--medidas", type=Path, default=fe.RESULTS / "medidas", help="carpeta con los CSV de medir_conductos.py")
    ap.add_argument("--out", type=Path, default=None, help="por defecto results/medidas/explicacion/<diente>")
    ap.add_argument("--solo", nargs="*", default=None, help="figuras a dibujar (08a 08b 09a 09b 10a 10c 10d 10e 10f); por defecto todas")
    a = ap.parse_args()
    out = a.out or (a.medidas / "explicacion" / a.folder.name)
    quiere = lambda n: a.solo is None or n in a.solo
    print(f"[{a.folder.name}] canal {a.canal} → {out}")
    ctx = fe.preparar(a.folder, a.canal, a.medidas, False, SimpleNamespace(coarse=2))
    if quiere("08a"):
        fig08a(out)
    if quiere("08b"):
        fig08b(out)
    if quiere("09a"):
        fig09a(ctx, out)
    if quiere("09b"):
        fig09b(ctx, out)
    if quiere("10a"):
        fig10a(out)
    if quiere("10c"):
        fig10c(ctx, out)
    if quiere("10d"):
        fig10d(out)
    if quiere("10e"):
        fig10e(ctx, out)
    if quiere("10f"):
        fig10f(ctx, out)


if __name__ == "__main__":
    main()
