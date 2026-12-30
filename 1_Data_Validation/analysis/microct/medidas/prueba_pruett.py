"""
Prueba analítica de `curvas_pruett_3d` (canal_medidas.py): líneas centrales exactas hechas de tramos rectos y arcos
de radio y ángulo conocidos, en un plano inclinado, sin ruido y con ruido de 5 y 10 µm. Imprime, para cada caso,
las curvas encontradas (radio, ángulo del arco / ángulo entre rectas) para compararlas con las de verdad.

Uso:  python prueba_pruett.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import canal_medidas as cm  # noqa: E402


def linea(piezas, ds=0.01, ruido=0.0, seed=0):
    """Piezas: ("r", largo_mm) o ("a", radio_mm, ángulo_°, sentido ±1). Devuelve (Q remuestreada a 0,04 mm, ds)."""
    p, th, P = np.zeros(2), 0.0, [np.zeros(2)]
    for pz in piezas:
        if pz[0] == "r":
            for _ in range(int(pz[1] / ds)):
                p = p + ds * np.array([np.sin(th), -np.cos(th)])
                P.append(p.copy())
        else:
            R, ang, sg = pz[1], np.deg2rad(pz[2]), pz[3]
            for _ in range(int(R * ang / ds)):
                th += sg * ds / R
                p = p + ds * np.array([np.sin(th), -np.cos(th)])
                P.append(p.copy())
    P = np.array(P)
    P3 = np.c_[P[:, 1], P[:, 0] * 0.6, P[:, 0] * 0.8]           # plano inclinado
    P3 = P3 + np.random.default_rng(seed).normal(0, ruido, P3.shape)
    Q = cm.remuestrear(cm.suavizar(P3, ds, 0.15) if ruido else P3, 0.04)
    return Q, cm.longitud_polilinea(Q) / (len(Q) - 1)


CASOS = {
    "una curva R6 30°": [("r", 3), ("a", 6, 30, 1), ("r", 3)],
    "una curva R2 60°": [("r", 3), ("a", 2, 60, 1), ("r", 3)],
    "una curva R8 20°": [("r", 3), ("a", 8, 20, 1), ("r", 3)],
    "dos mismo sentido R6 30° + R4 45°": [("r", 3), ("a", 6, 30, 1), ("r", 2), ("a", 4, 45, 1), ("r", 2)],
    "S: R5 35° + R3 40° al revés": [("r", 3), ("a", 5, 35, 1), ("r", 2), ("a", 3, 40, -1), ("r", 2)],
    "floja R30 6° + fuerte R4 40°": [("r", 2), ("a", 30, 6, 1), ("r", 3), ("a", 4, 40, 1), ("r", 2)],
    "curva hasta el ápice R6 70°": [("r", 3), ("a", 6, 70, 1)],
    "dos pegadas R5 25°+R5 25° (0,3 mm recto)": [("r", 3), ("a", 5, 25, 1), ("r", 0.3), ("a", 5, 25, 1), ("r", 2)],
}

if __name__ == "__main__":
    for nom, pz in CASOS.items():
        for ru, sd in ((0, 0), (0.005, 1), (0.01, 2)):
            Q, ds = linea(pz, ruido=ru, seed=sd)
            r = cm.curvas_pruett_3d(Q, ds)
            txt = "; ".join(f"R={c['radio_mm']:.2f} ang={c['angulo_deg']:.1f}/{c['angulo_entre_rectas_deg']:.1f}"
                            f"{'' if c['ajuste_fiable'] else ' NOfiable'}" for c in r["curvas"])
            print(f"{nom:42s} {ru * 1000:>2.0f}µm -> {r['n_curvas']}: {txt}")
