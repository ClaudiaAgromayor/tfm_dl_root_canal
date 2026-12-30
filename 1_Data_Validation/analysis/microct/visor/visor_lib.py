"""
Visor interactivo de los conductos (µCT) para enseñar a los dentistas. Se usa desde `visor_dientes.ipynb`:

    from visor_lib import Visor
    Visor().mostrar()

Lee los ficheros ligeros de `results/visor/Diente_XX.npz` (los crea `preparar_visor.py`). No toca los .npy de 1,4 GB.
Convención: mm, coordenadas del diente (z, y, x), corona hacia ARRIBA (z alto). En el dibujo 3D: x = x, y = y, z = z.
"""
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import ipywidgets as W
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from IPython.display import display

ROOT = Path(__file__).resolve().parents[3]               # 1_Data_Validation
DIR = ROOT / "results" / "visor"

# variable de color → (columna de la tabla, texto, unidades)
VARIABLES = {
    "ninguna": (None, "un solo color", ""),
    "d_edt_mm": ("d_edt_mm", "diámetro de la esfera inscrita (el círculo más grande que cabe)", "mm"),
    "d_menor_mm": ("d_menor_mm", "diámetro menor (la parte más estrecha del corte)", "mm"),
    "d_mayor_mm": ("d_mayor_mm", "diámetro mayor (la parte más ancha del corte)", "mm"),
    "d_eq_mm": ("d_eq_mm", "diámetro equivalente (círculo con la misma área)", "mm"),
    "kappa_mm-1": ("kappa_mm-1", "curvatura κ (1/radio de la curva; más alto = curva más cerrada)", "mm⁻¹"),
}
COLORES_CONDUCTO = ["#2a74d5", "#e8662f", "#1aa97a", "#8a5fd0", "#c9a227"]


def _circulo(cx, cy, r, n=100):
    t = np.linspace(0, 2 * np.pi, n)
    return cx + r * np.cos(t), cy + r * np.sin(t)


class Visor:
    def __init__(self, dientes=None):
        disp = sorted(p.stem for p in DIR.glob("Diente_*.npz"))
        if dientes:
            disp = [d for d in disp if d in dientes]
        if not disp:
            raise FileNotFoundError(f"No hay ficheros en {DIR}. Ejecuta preparar_visor.py primero.")
        self.D = None
        # --- controles
        self.w_diente = W.Dropdown(options=disp, description="Diente", layout=W.Layout(width="200px"))
        self.w_conductos = W.SelectMultiple(description="Conductos", rows=4, layout=W.Layout(width="230px"))
        est = {"description_width": "initial"}
        self.c_malla = W.Checkbox(True, description="canal (superficie)", indent=False, layout=W.Layout(width="150px"))
        self.c_tosca = W.Checkbox(True, description="línea tosca (EDT)", indent=False, layout=W.Layout(width="160px"))
        self.c_ctosca = W.Checkbox(True, description="centroides de la tosca", indent=False, layout=W.Layout(width="190px"))
        self.c_mov = W.Checkbox(True, description="flechas tosca → centroide", indent=False, layout=W.Layout(width="200px"))
        self.c_final = W.Checkbox(True, description="línea final (afinada)", indent=False, layout=W.Layout(width="180px"))
        self.c_cfinal = W.Checkbox(False, description="centroides de la final", indent=False, layout=W.Layout(width="190px"))
        self.w_color = W.Dropdown(options=[(VARIABLES[k][1], k) for k in VARIABLES], value="d_edt_mm",
                                  description="Colorear / filtrar por", style=est, layout=W.Layout(width="620px"))
        self.w_rango = W.FloatRangeSlider(description="mostrar solo entre", min=0, max=1, value=(0, 1), step=0.01,
                                          readout_format=".2f", style=est, layout=W.Layout(width="520px"))
        self.w_opac = W.FloatSlider(value=0.35, min=0.05, max=1.0, step=0.05, description="opacidad canal", style=est,
                                    layout=W.Layout(width="320px"))
        self.w_cond = W.Dropdown(description="Conducto del corte", style=est, layout=W.Layout(width="230px"))
        self.w_pos = W.IntSlider(description="posición (0 = orificio)", min=0, max=1, value=0, style=est,
                                 layout=W.Layout(width="620px"), continuous_update=False)
        self.fig3d = go.FigureWidget()
        self.figsec = go.FigureWidget()
        self.figperf = go.FigureWidget()
        self.txt = W.HTML()
        self._bloquear = False
        self.w_diente.observe(self._cambiar_diente, "value")
        for w in (self.w_conductos, self.c_malla, self.c_tosca, self.c_ctosca, self.c_mov, self.c_final, self.c_cfinal, self.w_opac):
            w.observe(self._actualizar_3d, "value")
        self.w_color.observe(self._cambiar_variable, "value")
        self.w_rango.observe(self._actualizar_3d, "value")
        self.w_cond.observe(self._cambiar_conducto, "value")
        self.w_pos.observe(self._actualizar_corte, "value")
        self._cambiar_diente()

    # ------------------------------------------------------------------ datos
    def _cargar(self, nombre):
        z = np.load(DIR / f"{nombre}.npz")
        D = {"v": float(z["voxel_mm"]), "vert": z["vertices"], "caras": z["caras"], "ids": [str(i) for i in z["ids"]], "c": {}}
        for cid in D["ids"]:
            k = cid.replace(".", "_")
            c = {"tosca": z[f"{k}__tosca"], "cent_tosca": z[f"{k}__cent_tosca"], "final": z[f"{k}__final"],
                 "cent_final": z[f"{k}__cent_final"], "t": {}, "g": {}}
            for col in ("d_desde_apice_mm", "s_desde_orificio_mm", "kappa_mm-1", "area_mm2", "d_eq_mm", "d_mayor_mm", "d_menor_mm",
                        "d_edt_mm", "alargamiento"):
                nm = f"{k}__t_{col}"
                if nm in z:
                    c["t"][col] = z[nm]
            for g in ("idx", "img", "U", "W", "rad", "ang_mayor", "ang_menor", "centro_px", "paso"):
                c["g"][g] = z[f"{k}__g_{g}"]
            D["c"][cid] = c
        # valor de cada vértice de la malla = valor del punto más cercano de la línea final (solo para colorear/filtrar)
        todos = np.vstack([D["c"][i]["final"] for i in D["ids"]])
        etiq = np.concatenate([[n] * len(D["c"][i]["final"]) for n, i in enumerate(D["ids"])])
        arbol = cKDTree(todos)
        _, j = arbol.query(D["vert"])
        D["vert_conducto"] = etiq[j]
        D["vert_valor"] = {}
        for var, (col, _, _) in VARIABLES.items():
            if col is None:
                continue
            val = np.concatenate([D["c"][i]["t"][col] for i in D["ids"]])
            ok = np.isfinite(val)
            at = cKDTree(todos[ok])
            dist, jj = at.query(D["vert"])
            out = val[ok][jj].astype(np.float32)
            out[dist > 0.5] = np.nan               # sin medida a menos de 0,5 mm: «sin dato» (no se inventa)
            D["vert_valor"][var] = out
        return D

    def _cambiar_diente(self, *_):
        self.D = self._cargar(self.w_diente.value)
        self._bloquear = True
        self.w_conductos.options = [(f"conducto {i}", n) for n, i in enumerate(self.D["ids"])]
        self.w_conductos.value = tuple(range(len(self.D["ids"])))
        self.w_cond.options = self.D["ids"]
        self.w_cond.value = self.D["ids"][0]
        self._bloquear = False
        self._dibujar_3d_base()
        self._cambiar_variable()          # dibuja la malla y las líneas (llama a _actualizar_3d)
        self._cambiar_conducto()          # ajusta el deslizador, dibuja el perfil y el corte

    def _cambiar_variable(self, *_):
        var = self.w_color.value
        self._bloquear = True
        if var != "ninguna":
            todos = np.concatenate([self.D["c"][i]["t"][VARIABLES[var][0]] for i in self.D["ids"]])
            todos = todos[np.isfinite(todos)]
            lo, hi = float(np.floor(np.nanmin(todos) * 100) / 100), float(np.ceil(np.nanmax(todos) * 100) / 100)
            self.w_rango.min, self.w_rango.max = -1e9, 1e9      # evita que el valor viejo choque con el rango nuevo
            self.w_rango.min, self.w_rango.max, self.w_rango.value = lo, hi, (lo, hi)
            self.w_rango.step = max((hi - lo) / 200, 0.001)
            self.w_rango.disabled = False
        else:
            self.w_rango.disabled = True
        self._bloquear = False
        self._actualizar_3d()

    def _cambiar_conducto(self, *_):
        if self.D is None or self._bloquear:
            return
        n = len(self.D["c"][self.w_cond.value]["g"]["idx"])
        self._bloquear = True
        self.w_pos.max = n - 1
        self.w_pos.value = min(self.w_pos.value, n - 1)
        self._bloquear = False
        self._dibujar_perfil()
        self._actualizar_corte()

    # ------------------------------------------------------------------ 3D
    @staticmethod
    def _sep(listas):
        """Une varias polilíneas en un solo trazo, separadas con NaN (así son 1 trazo y no 5)."""
        out = []
        for L in listas:
            out.append(L)
            out.append(np.full((1, 3), np.nan))
        return np.vstack(out) if out else np.zeros((0, 3))

    def _dibujar_3d_base(self):
        D = self.D
        f = self.fig3d
        with f.batch_update():
            f.data = []
            e = np.zeros(1)
            f.add_trace(go.Mesh3d(x=e, y=e, z=e, i=[0], j=[0], k=[0], name="canal", showlegend=True, color="#d9c9a8", opacity=0.35,
                                  flatshading=False, lighting=dict(ambient=0.55, diffuse=0.7, specular=0.2), hoverinfo="skip"))
            f.add_trace(go.Scatter3d(x=e, y=e, z=e, mode="lines", name="línea tosca (EDT)", line=dict(color="#e8662f", width=5), hoverinfo="skip"))
            f.add_trace(go.Scatter3d(x=e, y=e, z=e, mode="markers", name="centroides de la tosca", marker=dict(size=2.2, color="#b3261e"), hoverinfo="skip"))
            f.add_trace(go.Scatter3d(x=e, y=e, z=e, mode="lines", name="tosca → centroide", line=dict(color="#555", width=2), hoverinfo="skip"))
            f.add_trace(go.Scatter3d(x=e, y=e, z=e, mode="lines", name="línea final", line=dict(color="#111111", width=6), hoverinfo="skip"))
            f.add_trace(go.Scatter3d(x=e, y=e, z=e, mode="markers", name="centroides de la final", marker=dict(size=2.2, color="#1a8a4a"), hoverinfo="skip"))
            f.add_trace(go.Scatter3d(x=e, y=e, z=e, mode="markers", name="punto del corte", marker=dict(size=7, color="#d00000", symbol="diamond"), hoverinfo="skip"))
            f.add_trace(go.Scatter3d(x=e, y=e, z=e, mode="lines", name="plano del corte", line=dict(color="#d00000", width=5), hoverinfo="skip"))
            f.update_layout(height=620, margin=dict(l=0, r=0, t=30, b=0), legend=dict(orientation="h", y=1.02),
                            scene=dict(aspectmode="data", xaxis_title="x (mm)", yaxis_title="y (mm)", zaxis_title="z (mm) — corona arriba",
                                       camera=dict(eye=dict(x=1.6, y=-1.4, z=0.6))))

    def _actualizar_3d(self, *_):
        if self.D is None or self._bloquear:
            return
        D = self.D
        sel = list(self.w_conductos.value)
        ids_sel = [D["ids"][n] for n in sel]
        f = self.fig3d
        var = self.w_color.value
        with f.batch_update():
            # malla: se filtran las caras por conducto y por rango del diámetro
            V, C = D["vert"], D["caras"]
            keep_v = np.isin(D["vert_conducto"], sel)
            val = D["vert_valor"].get(var)
            if val is not None:
                lo, hi = self.w_rango.value
                keep_v &= np.isfinite(val) & (val >= lo - 1e-9) & (val <= hi + 1e-9)
            caras = C[keep_v[C].all(axis=1)] if keep_v.any() else np.zeros((0, 3), int)
            m = f.data[0]
            m.visible = bool(self.c_malla.value) and len(caras) > 0
            if len(caras):
                m.x, m.y, m.z = V[:, 2], V[:, 1], V[:, 0]
                m.i, m.j, m.k = caras[:, 0], caras[:, 1], caras[:, 2]
                m.opacity = self.w_opac.value
                if val is not None:
                    todos = np.concatenate([D["c"][i]["t"][VARIABLES[var][0]] for i in D["ids"]])
                    m.intensity = np.where(np.isfinite(val), val, np.nanmin(todos))
                    m.cmin, m.cmax = float(np.nanpercentile(todos, 2)), float(np.nanpercentile(todos, 98))
                    m.colorscale = "Viridis"
                    m.showscale = True
                    m.colorbar = dict(title=f"{VARIABLES[var][2]}", len=0.5, x=0.98)
                    m.color = None
                else:
                    m.intensity = None
                    m.showscale = False
                    m.color = "#d9c9a8"

            def poner(idx, listas, visible):
                t = f.data[idx]
                P = self._sep(listas)
                t.x, t.y, t.z = P[:, 2], P[:, 1], P[:, 0]
                t.visible = bool(visible) and len(listas) > 0

            poner(1, [D["c"][i]["tosca"] for i in ids_sel], self.c_tosca.value)
            poner(2, [D["c"][i]["cent_tosca"] for i in ids_sel], self.c_ctosca.value)
            segs = []
            for i in ids_sel:
                a, b = D["c"][i]["tosca"], D["c"][i]["cent_tosca"]
                for p, q in zip(a[::2], b[::2]):                   # una flecha de cada dos (si no, se ve un cepillo)
                    if np.all(np.isfinite(q)):
                        segs.append(np.vstack([p, q]))
            poner(3, segs, self.c_mov.value)
            poner(4, [D["c"][i]["final"] for i in ids_sel], self.c_final.value)
            poner(5, [D["c"][i]["cent_final"] for i in ids_sel], self.c_cfinal.value)
        self._marcar_corte_3d()

    def _marcar_corte_3d(self):
        if self.D is None:
            return
        cid = self.w_cond.value
        c = self.D["c"][cid]
        g = c["g"]
        k = min(self.w_pos.value, len(g["idx"]) - 1)
        P = c["final"][g["idx"][k]]
        U, Wv = g["U"][k], g["W"][k]
        h = 1.0
        cuadro = np.array([P + a * h * U + b * h * Wv for a, b in ((-1, -1), (-1, 1), (1, 1), (1, -1), (-1, -1))])
        with self.fig3d.batch_update():
            self.fig3d.data[6].x, self.fig3d.data[6].y, self.fig3d.data[6].z = [P[2]], [P[1]], [P[0]]
            self.fig3d.data[7].x, self.fig3d.data[7].y, self.fig3d.data[7].z = cuadro[:, 2], cuadro[:, 1], cuadro[:, 0]

    # ------------------------------------------------------------------ perfil de diámetros
    def _dibujar_perfil(self):
        if self.D is None or self._bloquear:
            return
        c = self.D["c"][self.w_cond.value]
        d = c["t"]["d_desde_apice_mm"]
        f = self.figperf
        with f.batch_update():
            f.data = []
            for col, nombre, color, dash in (("d_mayor_mm", "mayor", "#2a74d5", "solid"), ("d_menor_mm", "menor", "#1aa97a", "solid"),
                                             ("d_eq_mm", "equivalente (misma área)", "#e8662f", "solid"),
                                             ("d_edt_mm", "esfera inscrita", "#333333", "dot")):
                f.add_trace(go.Scatter(x=d, y=c["t"][col], mode="lines", name=nombre, line=dict(color=color, dash=dash, width=2.5)))
            f.add_trace(go.Scatter(x=[0, 0], y=[0, 1], mode="lines", name="corte actual", line=dict(color="#d00000", width=2), showlegend=False))
            f.update_layout(height=380, margin=dict(l=50, r=10, t=40, b=45), title=dict(text="Diámetro a lo largo del conducto", font=dict(size=14)),
                            xaxis=dict(title="distancia desde el extremo apical (mm) →  hacia el orificio", rangemode="tozero"),
                            yaxis=dict(title="diámetro (mm)", rangemode="tozero"), legend=dict(orientation="h", y=-0.28))

    # ------------------------------------------------------------------ corte perpendicular
    def _actualizar_corte(self, *_):
        if self.D is None or self._bloquear:
            return
        cid = self.w_cond.value
        c = self.D["c"][cid]
        g = c["g"]
        k = min(self.w_pos.value, len(g["idx"]) - 1)
        ti = int(g["idx"][k])                                    # índice en la tabla
        paso = float(g["paso"])
        img = g["img"][k].astype(np.float32) / 255.0
        h = img.shape[0] // 2
        ax = (np.arange(img.shape[0]) - h) * paso
        f = self.figsec
        t = c["t"]
        with f.batch_update():
            f.data = []
            f.add_trace(go.Heatmap(x=ax, y=ax, z=img, colorscale="Greys_r", zmin=0, zmax=1, showscale=False, hoverinfo="skip"))
            f.add_trace(go.Contour(x=ax, y=ax, z=img, contours=dict(start=0.5, end=0.5, size=1, coloring="none"), line=dict(color="#d00000", width=2),
                                   showscale=False, hoverinfo="skip", name="borde (umbral 0,5)"))
            ci, cj = (g["centro_px"][k] * paso) if np.all(np.isfinite(g["centro_px"][k])) else (np.nan, np.nan)
            if np.isfinite(ci):
                f.add_trace(go.Scatter(x=[cj], y=[ci], mode="markers", name="centroide", marker=dict(symbol="cross-thin", size=16, color="#d00000", line=dict(width=3, color="#d00000"))))
            f.add_trace(go.Scatter(x=[0], y=[0], mode="markers", name="punto de la línea", marker=dict(symbol="x", size=11, color="#f2b705", line=dict(width=2, color="#f2b705"))))
            # barrido angular: diámetro mayor y menor
            rad = g["rad"][k]
            am, an = g["ang_mayor"][k], g["ang_menor"][k]
            for ang, nombre, color in ((am, "diámetro mayor", "#2a74d5"), (an, "diámetro menor", "#1aa97a")):
                if np.isfinite(ang) and np.isfinite(ci):
                    a = int(ang)
                    r1, r2 = rad[a], rad[a + 180]
                    th = np.deg2rad(a)
                    di, dj = np.cos(th), np.sin(th)                      # (i, j) = (U, W)
                    x = [cj - r2 * dj, cj + r1 * dj]
                    y = [ci - r2 * di, ci + r1 * di]
                    f.add_trace(go.Scatter(x=x, y=y, mode="lines", name=f"{nombre} = {r1 + r2:.2f} mm", line=dict(color=color, width=4)))
            # círculo de igual área
            deq = t["d_eq_mm"][ti]
            if np.isfinite(deq) and np.isfinite(ci):
                x, y = _circulo(cj, ci, deq / 2)
                f.add_trace(go.Scatter(x=x, y=y, mode="lines", name=f"círculo de igual área = {deq:.2f} mm", line=dict(color="#e8662f", dash="dash", width=3)))
            # círculo más grande que cabe (en este corte 2D)
            b = img >= 0.5
            lab, _ = ndi.label(b)
            l0 = lab[h, h]
            if l0 > 0 or np.isfinite(ci):
                if l0 == 0 and np.isfinite(ci):
                    l0 = lab[int(round(h + ci / paso)), int(round(h + cj / paso))] if 0 <= int(round(h + ci / paso)) < lab.shape[0] and 0 <= int(round(h + cj / paso)) < lab.shape[1] else 0
                if l0 > 0:
                    reg = lab == l0
                    e = ndi.distance_transform_edt(np.pad(reg, 1))[1:-1, 1:-1]
                    ii, jj = np.unravel_index(np.argmax(e), e.shape)
                    r = (e[ii, jj] - 0.2) * paso
                    x, y = _circulo((jj - h) * paso, (ii - h) * paso, max(r, 0))
                    f.add_trace(go.Scatter(x=x, y=y, mode="lines", name=f"círculo más grande que cabe = {2 * r:.2f} mm", line=dict(color="#333", dash="dot", width=3)))
            f.update_layout(height=380, margin=dict(l=45, r=10, t=40, b=45), title=dict(text="Corte perpendicular al conducto (visto desde la corona)", font=dict(size=14)),
                            xaxis=dict(title="mm", scaleanchor="y", constrain="domain"), yaxis=dict(title="mm", constrain="domain"),
                            legend=dict(orientation="h", y=-0.28, font=dict(size=10)))
        d_apex = float(t["d_desde_apice_mm"][ti])
        with self.figperf.batch_update():
            self.figperf.data[-1].x = [d_apex, d_apex]
            ymax = float(np.nanmax([np.nanmax(t[cc]) for cc in ("d_mayor_mm", "d_eq_mm") if np.isfinite(t[cc]).any()]))
            self.figperf.data[-1].y = [0, ymax * 1.05]
        def fmt(x):
            return "—" if not np.isfinite(x) else f"{x:.2f}"
        self.txt.value = (f"<b>Conducto {cid}</b> · a <b>{d_apex:.2f} mm</b> del extremo apical · "
                          f"mayor {fmt(t['d_mayor_mm'][ti])} · menor {fmt(t['d_menor_mm'][ti])} · equivalente {fmt(t['d_eq_mm'][ti])} · "
                          f"esfera inscrita 3D {fmt(t['d_edt_mm'][ti])} mm · alargamiento {fmt(t['alargamiento'][ti])} "
                          "<i>(«—» = no hay valor fiable en este corte; 1 = redondo, ≥ 4 = hoja plana)</i>")
        self._marcar_corte_3d()

    # ------------------------------------------------------------------ montaje
    def mostrar(self):
        capas = W.HBox([self.c_malla, self.c_tosca, self.c_ctosca, self.c_mov, self.c_final, self.c_cfinal], layout=W.Layout(flex_flow="row wrap"))
        fila1 = W.HBox([self.w_diente, self.w_conductos])
        fila2 = W.VBox([self.w_color, self.w_rango, self.w_opac])
        corte = W.VBox([W.HBox([self.w_cond, self.w_pos]), self.txt])
        caja = W.VBox([fila1, capas, fila2, self.fig3d, corte, W.HBox([self.figsec, self.figperf])])
        display(caja)
        return caja
