"""
Prepara, para cada diente, un fichero LIGERO (.npz, unos MB) con lo que necesita el visor `visor_dientes.ipynb`,
porque las máscaras (`canal_solo_conducto.npy`) pesan 1,4 GB y no conviene cargarlas en una demo.

    python preparar_visor.py ../../../results/microct/Diente_35 ../../../results/microct/Diente_51 ...
    (salida: results/visor/Diente_XX.npz)

Qué guarda por diente (todo en mm, orden (z, y, x), coordenadas del diente, corona hacia z ALTO)
  * malla del conducto (marching cubes sobre la máscara a 48 µm): vertices, caras.
  * por conducto: línea TOSCA (camino de coste mínimo 1/EDT², `tosca`), centroides de las secciones perpendiculares a la
    tosca (`cent_tosca`), línea FINAL tras 3 vueltas de recentrado (`final`), centroides de las secciones perpendiculares
    a la final (`cent_final`), y la tabla de medidas por punto (curvatura, diámetros...).
  * por conducto, galería de secciones perpendiculares cada 0,2 mm: imagen (uint8 = fracción de conducto), vectores U/W
    del plano y diámetros (mayor/menor con su ángulo, equivalente, esfera inscrita).

Usa EXACTAMENTE las mismas funciones y parámetros por defecto que `medir_conductos.py` (si cambias allí los valores por
defecto, cámbialos aquí). La máscara es la del script (umbral), sin validar por un experto.
"""
import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                                   # 1_Data_Validation
sys.path.insert(0, str(ROOT / "analysis" / "microct" / "medidas"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
import canal_medidas as cm        # noqa: E402
import medir_conductos as mc      # noqa: E402
import json                       # noqa: E402

# mismos valores por defecto que medir_conductos.py (método «ramas»)
ARGS = SimpleNamespace(gap_mm=0.13, min_mm3=0.02, metodo="ramas", umbral_fusion=0.6, zona_apical_mm=3.0, coarse=2,
                       min_rama_mm=2.0, min_descenso_mm=1.0, max_ramas=4, ds_mm=0.04, suav_mm=0.25, mitad_mm=2.0,
                       Dk_mm=1.0, tol_mm=0.1, ext_max_mm=2.0)
PASO_GALERIA_MM = 0.2
MITAD_GALERIA_MM = 1.2


def malla(solo, v, f=3):
    """Superficie del conducto: media por bloques de f³ vóxeles + marching cubes a 0,5. Devuelve (vértices mm, caras)."""
    sl = ndi.find_objects((solo > 0).astype(np.uint8))[0]
    sl = tuple(slice(max(s.start - 4 * f, 0), min(s.stop + 4 * f, n)) for s, n in zip(sl, solo.shape))
    sub = (solo[sl] > 0).astype(np.float32)
    pad = [(0, (-s) % f) for s in sub.shape]
    sub = np.pad(sub, pad)
    g = sub.reshape(sub.shape[0] // f, f, sub.shape[1] // f, f, sub.shape[2] // f, f).mean(axis=(1, 3, 5))
    g = ndi.gaussian_filter(np.pad(g, 1), 0.7)
    vert, caras, _, _ = marching_cubes(g, level=0.5)
    off = np.array([s.start for s in sl], float)
    vert = ((vert - 1) * f + (f - 1) / 2.0 + off) * v        # centro del bloque, de vóxeles a mm
    return vert.astype(np.float32), caras.astype(np.int32)


def centroides(vol, v, P, mitad_mm=1.0):
    """Para cada punto de P: el centroide de la sección perpendicular (mm, coordenadas del diente) y si es válido."""
    T = cm.tangentes(P)
    U, W = cm._base_perpendicular(T)
    sec, paso, c = cm.secciones(vol, v, P, T, U, W, mitad_mm)
    out = np.full_like(P, np.nan)
    for i in range(len(P)):
        r = cm.centroide_seccion(sec[i], c, paso)
        if r is not None:
            out[i] = P[i] + r[0] * U[i] + r[1] * W[i]
    return out


def preparar(folder: Path, out_dir: Path):
    t0 = time.time()
    info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
    v = float(info["voxel_mm"])
    solo = np.load(folder / "canal_solo_conducto.npy", mmap_mode="r")
    corona = info.get("orientacion", {}).get("corona_en_z", "alto")
    solo = np.asarray(solo)
    if corona == "bajo":
        solo = solo[::-1]
    nombre = folder.name
    a = ARGS
    print(f"[{nombre}] vóxel {v * 1000:.1f} µm; malla…")
    vert, caras = malla(solo, v)
    datos = {"voxel_mm": np.array(v), "vertices": vert, "caras": caras}
    grupos = cm.agrupar_conductos(solo, v, a.gap_mm, a.min_mm3)
    ids = []
    for gi, g in enumerate(grupos, 1):
        vol0 = g["mask"].astype(np.float32)
        edt3 = cm.edt_con_extension_superior(g["mask"], int(np.ceil(1.0 / v)), g["z_top"]).astype(np.float32)
        ramas, _ = cm.ramas_por_apices(g["mask"], v, f=a.coarse, min_rama_mm=a.min_rama_mm, zona_apical_mm=a.zona_apical_mm,
                                       max_ramas=a.max_ramas)
        if len(ramas) > 1:
            conj, _ = cm.fusionar_ramas_misma_seccion(g["mask"], v, ramas, a.umbral_fusion)
            ramas = [max((ramas[i] for i in g_), key=cm.longitud_polilinea) for g_ in conj]
            ramas.sort(key=lambda P: -cm.longitud_polilinea(P))
        z_top_mm = g["z_top"] * v
        org = np.array(g["origen"]) * v
        for bi, P0 in enumerate(ramas, 1):
            cid = f"{gi}.{bi}"
            ids.append(cid)
            k = cid.replace(".", "_")
            res, tabla, Q, perf = mc.medir_rama(vol0, edt3, v, P0, a, z_top_mm)
            # --- línea tosca y sus centroides (misma preparación que la primera vuelta de refinar_linea_central)
            P0c = np.vstack([[z_top_mm, P0[0, 1], P0[0, 2]], P0])
            vol = cm.extender_arriba(vol0, int(round(z_top_mm / v)), 1.0, v)
            P0c, _ = cm.sin_retrocesos_z(P0c)
            Pt = cm.remuestrear(cm.suavizar(cm.remuestrear(P0c, a.ds_mm), a.ds_mm, 0.1), a.ds_mm)
            c_tosca = centroides(vol, v, Pt)
            c_final = centroides(vol, v, Q)
            datos[f"{k}__tosca"] = (Pt + org).astype(np.float32)
            datos[f"{k}__cent_tosca"] = (c_tosca + org).astype(np.float32)
            datos[f"{k}__final"] = (Q + org).astype(np.float32)
            datos[f"{k}__cent_final"] = (c_final + org).astype(np.float32)
            for col, arr in tabla.items():
                if col not in ("z_mm", "y_mm", "x_mm"):
                    datos[f"{k}__t_{col}"] = np.asarray(arr, np.float32)
            # --- galería de secciones perpendiculares
            T = cm.tangentes(Q)
            U, W = cm._base_perpendicular(T)
            paso_idx = max(int(round(PASO_GALERIA_MM / a.ds_mm)), 1)
            idx = np.arange(0, len(Q), paso_idx)
            sec, paso, c = perf["_sec"], perf["_paso"], perf["_c"]
            h = int(round(MITAD_GALERIA_MM / paso))
            imgs, rads, ang_mayor, ang_menor, cen = [], [], [], [], []
            for i in idx:
                s = sec[i][c - h:c + h + 1, c - h:c + h + 1]
                imgs.append(np.round(np.clip(s, 0, 1) * 255).astype(np.uint8))
                dd = cm.diametros_seccion(sec[i], c, paso)
                cen.append(dd["centro_ij"] if dd["centro_ij"] is not None else (np.nan, np.nan))
                rads.append(dd["rad"] if dd["rad"] is not None else np.full(360, np.nan))
                if np.isfinite(dd["d_mayor"]):
                    D = dd["rad"][:180] + dd["rad"][180:]
                    ang_mayor.append(float(np.nanargmax(D)))
                    ang_menor.append(float(np.nanargmin(D)))
                else:
                    ang_mayor.append(np.nan)
                    ang_menor.append(np.nan)
            cen = np.array(cen, float)
            cen = cen - c                                         # relativo al centro (píxeles de la sección completa)
            datos[f"{k}__g_idx"] = idx.astype(np.int32)
            datos[f"{k}__g_img"] = np.stack(imgs)
            datos[f"{k}__g_U"] = U[idx].astype(np.float32)
            datos[f"{k}__g_W"] = W[idx].astype(np.float32)
            datos[f"{k}__g_rad"] = np.array(rads, np.float32)
            datos[f"{k}__g_ang_mayor"] = np.array(ang_mayor, np.float32)
            datos[f"{k}__g_ang_menor"] = np.array(ang_menor, np.float32)
            datos[f"{k}__g_centro_px"] = cen.astype(np.float32)
            datos[f"{k}__g_paso"] = np.array(paso)
            print(f"   conducto {cid}: {len(Q)} puntos, {len(idx)} cortes en la galería")
    datos["ids"] = np.array(ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{nombre}.npz"
    np.savez_compressed(dest, **datos)
    print(f"[{nombre}] hecho en {time.time() - t0:.0f} s → {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", type=Path, nargs="+", help="results/microct/Diente_XX")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "visor")
    a = ap.parse_args()
    for f in a.folders:
        preparar(f.resolve(), a.out.resolve())


if __name__ == "__main__":
    main()
