"""Etapa 3 del plan de medición: ¿cuánto cambian las medidas al bajar la resolución, SIN red y con la máscara perfecta?

Coge la máscara del conducto de un µCT a 16 µm (`canal_solo_conducto.npy`), la baja a 32, 64 y 75 µm como ETIQUETA
BLANDA (fracción de conducto por vóxel, promedio por cajas exactas: así sale una etiqueta ideal de CBCT) y mide cada
conducto con exactamente las mismas funciones que `medir_conductos.py`. Compara cada resolución con la de 16 µm.
El resultado dice cuánto error de medida es inevitable solo por la resolución, aunque la segmentación fuera perfecta.

    python degradacion_resolucion.py ../../../results/microct/Diente_35 ../../../results/microct/Diente_51 ...
    python degradacion_resolucion.py results/microct/Diente_52 --voxeles-um 16 32 75

Salida por diente en <out>/Diente_XX/: resolucion.json (todo) y resolucion.csv (una fila por conducto y resolución,
con el error relativo a 16 µm). Un conducto de una resolución se empareja con el de 16 µm cuyo extremo apical está
más cerca (máx. --tol-emparejar-mm); los que no se emparejan se listan como «perdido» o «extra».

Cuidado con lo que NO es: la referencia (16 µm) es la máscara por umbral, sin validar por un experto, así que esto mide
solo el efecto de la resolución sobre la medida, no el error frente a la anatomía real. Y la máscara blanda sale de la
máscara binaria de 16 µm, no de un CBCT real: no incluye ruido, desenfoque ni segmentación imperfecta.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(HERE))
import canal_medidas as cm  # noqa: E402
import medir_conductos as mc  # noqa: E402


# ------------------------------------------------------------------------------------ reducción exacta
def pesos_1d(n_in: int, v_in: float, V_out: float) -> np.ndarray:
    """Matriz (n_out × n_in): fracción de cada vóxel fino que cae en cada caja gruesa. Solo cajas completas."""
    n_out = int(np.floor(n_in * v_in / V_out + 1e-9))
    lo = np.arange(n_out) * V_out
    hi = lo + V_out
    a, b = np.arange(n_in) * v_in, (np.arange(n_in) + 1) * v_in
    W = np.clip(np.minimum(hi[:, None], b[None, :]) - np.maximum(lo[:, None], a[None, :]), 0, None) / V_out
    return W.astype(np.float32)


def reducir_blanda(m: np.ndarray, v_in: float, V_out: float) -> np.ndarray:
    """Máscara binaria (z,y,x) a `V_out` mm promediando cajas exactas (separable; por losas para no llenar la RAM)."""
    if abs(V_out - v_in) < 1e-9:
        return m.astype(np.float32)
    Wz, Wy, Wx = (pesos_1d(n, v_in, V_out) for n in m.shape)
    inter = np.empty((m.shape[0], Wy.shape[0], Wx.shape[0]), np.float32)
    for k in range(m.shape[0]):
        inter[k] = Wy @ m[k].astype(np.float32) @ Wx.T
    return np.tensordot(Wz, inter, axes=(1, 0)).astype(np.float32)


# --------------------------------------------------------------------------------------- medir un volumen
def medir_volumen(soft: np.ndarray, v: float, a, desplaz_mm: np.ndarray):
    """Mide todos los conductos de un volumen (binario 0/1 o blando). Devuelve lista de dicts con la medida y el
    extremo apical y el orificio en mm del sistema de coordenadas del µCT de 16 µm (para emparejar)."""
    grupos = cm.agrupar_conductos((soft >= 0.5).astype(np.uint8), v, a.gap_mm, a.min_mm3)
    f = max(1, int(round(a.coarse * 0.016 / v))) if v < 0.05 else 1
    salida = []
    for gi, g in enumerate(grupos, 1):
        o = g["origen"]
        sl = tuple(slice(o[k], o[k] + g["mask"].shape[k]) for k in range(3))
        # volumen blando solo del grupo (y 1 vóxel de borde, que lleva el volumen parcial); lo de otros grupos, fuera
        borde = ndi.binary_dilation(g["mask"], structure=np.ones((3, 3, 3), bool))
        vol_g = (soft[sl] * borde).astype(np.float32)
        # los cortes sin encerrar que la unión en z declara conducto (huecos de la máscara) valen 1, como en
        # medir_conductos.py (que usa la máscara unida); así a 16 µm el resultado es idéntico al ya publicado
        vol_g[g["mask"] & (soft[sl] < 0.5)] = 1.0
        edt3 = cm.edt_con_extension_superior(g["mask"], int(np.ceil(1.0 / v)), g["z_top"]).astype(np.float32)
        ramas, _ = cm.ramas_por_apices(g["mask"], v, f=f, min_rama_mm=a.min_rama_mm,
                                       zona_apical_mm=a.zona_apical_mm, max_ramas=a.max_ramas)
        if len(ramas) > 1:
            conj, _ = cm.fusionar_ramas_misma_seccion(g["mask"], v, ramas, a.umbral_fusion)
            ramas = [max((ramas[i] for i in g_), key=cm.longitud_polilinea) for g_ in conj]
            ramas.sort(key=lambda P: -cm.longitud_polilinea(P))
        for bi, P0 in enumerate(ramas, 1):
            res, tabla, Q, perf = mc.medir_rama(vol_g, edt3, v, P0, a, g["z_top"] * v)
            org = np.array(o) * v + desplaz_mm
            res["id"] = f"{gi}.{bi}"
            res["apice_mm_zyx"] = [round(float(x), 4) for x in Q[-1] + org]
            res["orificio_mm_zyx"] = [round(float(x), 4) for x in Q[0] + org]
            res["volumen_grupo_mm3"] = round(float(vol_g.sum() * v ** 3), 4)
            salida.append(res)
    return salida


# --------------------------------------------------------------------------------------------- comparar
def valores(res: dict) -> dict:
    """Las medidas que se comparan entre resoluciones (todas salen de `medir_rama`)."""
    out = {"longitud_arco_mm": res["longitud_arco_mm"], "cuerda_mm": res["cuerda_mm"],
           "kappa_mediana_mm-1": res["kappa_mediana_mm-1"], "kappa_p95_mm-1": res["kappa_p95_interior_mm-1"],
           "schneider_3d_deg": res["schneider_3d"].get("angulo_deg"), "giro_max_deg": res["giro_max_en_Dk"]["angulo_deg"],
           "inclinacion_cuerda_vs_z_deg": res["inclinacion_cuerda_vs_z_deg"]}
    for d0 in mc.DIST_FIJAS_MM:
        k = f"{d0:g}_mm_del_apice"
        out[f"d_eq_{d0:g}mm_del_apice"] = res["distancias_fijas"].get(k, {}).get("d_eq_mm")
    for t in ("apical", "medio", "coronal"):
        tt = res["tercios"][t]
        out[f"d_eq_mediana_{t}"] = tt.get("d_eq_mm_mediana")
        out[f"kappa_mediana_{t}"] = tt.get("kappa_mediana_mm-1")
    return out


def error(ref, x):
    if ref is None or x is None:
        return None
    return round(float(x) - float(ref), 4)


def procesar(folder: Path, out_root: Path, a):
    t0 = time.time()
    info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
    v16 = float(info["voxel_mm"])
    solo = np.load(folder / "canal_solo_conducto.npy", mmap_mode="r")
    corona = info.get("orientacion", {}).get("corona_en_z", "alto")
    nz = solo.shape[0]
    sl = ndi.find_objects((np.asarray(solo) > 0).astype(np.uint8))[0]
    mrg = int(round(a.margen_mm / v16))
    sl = tuple(slice(max(s.start - mrg, 0), min(s.stop + mrg, n)) for s, n in zip(sl, solo.shape))
    caja = np.asarray(solo[sl], np.uint8)
    c0 = np.array([s.start for s in sl], float)
    if corona == "bajo":                                     # trabajamos con la corona hacia z alto, como medir_conductos.py
        caja = caja[::-1]
        c0[0] = nz - sl[0].stop
    nombre = folder.name
    out = out_root / nombre
    out.mkdir(parents=True, exist_ok=True)
    print(f"[{nombre}] caja {caja.shape} a {v16 * 1000:.1f} µm, corona en z {corona}")
    vol_ref = float(caja.sum() * v16 ** 3)
    por_res, referencia = {}, None
    for um in a.voxeles_um:
        es_ref = abs(um - v16 * 1000) < 0.5                  # el vóxel real es 15,999 µm, no 16 exactos
        V = v16 if es_ref else um / 1000.0
        t1 = time.time()
        soft = reducir_blanda(caja, v16, V)
        # centro del vóxel grueso j (convención j·V) en las coordenadas del µCT fino (centro del fino i = i·v16)
        desplaz = c0 * v16 if es_ref else c0 * v16 - 0.5 * v16 + 0.5 * V
        medidas = medir_volumen(soft, V, a, desplaz)
        por_res[um] = {"voxel_um": um, "forma": list(soft.shape), "volumen_mm3": round(float(soft.sum() * V ** 3), 4),
                       "volumen_ref_16um_mm3": round(vol_ref, 4), "conductos": medidas, "tiempo_s": round(time.time() - t1, 1)}
        print(f"   {um:g} µm: {len(medidas)} conductos, volumen {por_res[um]['volumen_mm3']} mm³ "
              f"(16 µm: {vol_ref:.3f}), {por_res[um]['tiempo_s']} s")
        if es_ref:
            referencia = medidas
        del soft
    if referencia is None:
        raise SystemExit("hace falta la resolución del µCT (16) en --voxeles-um como referencia")
    filas, comparacion = [], {}
    ref_ap = np.array([c["apice_mm_zyx"] for c in referencia])
    for um, r in por_res.items():
        comp = {"emparejados": [], "perdidos": [], "extra": []}
        usados = set()
        for c in referencia:
            if not r["conductos"]:
                comp["perdidos"].append(c["id"])
                continue
            ap = np.array([x["apice_mm_zyx"] for x in r["conductos"]])
            d = np.linalg.norm(ap - np.array(c["apice_mm_zyx"]), axis=1)
            for j in np.argsort(d):
                if d[j] > a.tol_emparejar_mm:
                    comp["perdidos"].append(c["id"])
                    break
                if j in usados:
                    continue
                usados.add(int(j))
                x = r["conductos"][j]
                vr, vx = valores(c), valores(x)
                comp["emparejados"].append({"ref": c["id"], "id": x["id"], "distancia_apices_mm": round(float(d[j]), 3)})
                fila = {"diente": nombre, "voxel_um": um, "conducto_ref": c["id"], "conducto": x["id"],
                        "distancia_apices_mm": round(float(d[j]), 3)}
                for k in vr:
                    fila[k + "_ref"] = vr[k]
                    fila[k] = vx[k]
                    fila[k + "_error"] = error(vr[k], vx[k])
                    if vr[k] not in (None, 0) and vx[k] is not None and k.startswith(("longitud", "cuerda", "d_eq")):
                        fila[k + "_error_pct"] = round(100 * (float(vx[k]) - float(vr[k])) / float(vr[k]), 2)
                filas.append(fila)
                break
        comp["extra"] = [x["id"] for j, x in enumerate(r["conductos"]) if j not in usados]
        comparacion[um] = comp
        print(f"   {um:g} µm: emparejados {len(comp['emparejados'])}/{len(referencia)}, perdidos {comp['perdidos']}, extra {comp['extra']}")
    salida = {"diente": nombre, "voxel_um_referencia": v16 * 1000, "corona_en_z": corona,
              "aviso": "referencia = máscara del µCT por umbral (sin validar); resolución degradada desde la máscara binaria, "
                       "sin ruido ni desenfoque",
              "parametros": {k: (str(x) if isinstance(x, Path) else x) for k, x in vars(a).items() if k != "folders"},
              "resoluciones": por_res, "comparacion": comparacion}
    (out / "resolucion.json").write_text(json.dumps(salida, indent=1, ensure_ascii=False), encoding="utf-8")
    if filas:
        cols = list(dict.fromkeys(k for f in filas for k in f))
        with open(out / "resolucion.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(filas)
    print(f"[{nombre}] hecho en {time.time() - t0:.0f} s → {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", type=Path, nargs="+", help="results/microct/Diente_XX")
    ap.add_argument("--out", type=Path, default=HERE.parents[2] / "results" / "medidas" / "resolucion")
    ap.add_argument("--voxeles-um", type=float, nargs="+", default=[16, 32, 64, 75],
                    help="tamaños de vóxel a medir (µm); debe incluir el del µCT (16) como referencia")
    ap.add_argument("--margen-mm", type=float, default=0.5, help="margen de la caja alrededor del conducto")
    ap.add_argument("--tol-emparejar-mm", type=float, default=0.6, help="distancia máxima entre extremos apicales para emparejar")
    # mismos parámetros y valores por defecto que medir_conductos.py
    ap.add_argument("--gap-mm", type=float, default=0.13)
    ap.add_argument("--min-mm3", type=float, default=0.02)
    ap.add_argument("--metodo", default="ramas")
    ap.add_argument("--umbral-fusion", type=float, default=0.6)
    ap.add_argument("--zona-apical-mm", type=float, default=3.0)
    ap.add_argument("--coarse", type=int, default=2)
    ap.add_argument("--min-rama-mm", type=float, default=2.0)
    ap.add_argument("--max-ramas", type=int, default=4)
    ap.add_argument("--ds-mm", type=float, default=0.04)
    ap.add_argument("--suav-mm", type=float, default=0.25)
    ap.add_argument("--mitad-mm", type=float, default=2.0)
    ap.add_argument("--Dk-mm", type=float, default=1.0)
    ap.add_argument("--tol-mm", type=float, default=0.1)
    ap.add_argument("--ext-max-mm", type=float, default=2.0)
    a = ap.parse_args()
    for f in a.folders:
        procesar(f.resolve(), a.out.resolve(), a)


if __name__ == "__main__":
    main()
