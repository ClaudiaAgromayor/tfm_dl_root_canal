"""Auditoría de los µCT procesados: ¿están todos en los mismos rangos y sin fallos raros?

    python auditar_datos.py            # recorre results/microct/Diente_*  ->  results/auditoria_datos/auditoria.csv y .md

Por cada diente: vóxel (µm), anclas de normalización, pico de gris de la dentina y del esmalte YA normalizados
(el simulador supone dentina ≈ 0,975: `dentin_ref_norm`), fracción de fondo, volumen y longitud del conducto, nº de
conductos, orientación (corona en z), avisos de split_canal. Marca como «REVISAR» lo que se sale de la mediana de los
demás (|z robusta| > 3) o los avisos/orientaciones dudosas. Detecta también volúmenes duplicados (muestras del .raw).
No arregla nada: solo señala lo que hay que mirar a mano en 3D Slicer.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
RES = HERE.parents[3] / "results"
DATASETS = HERE.parents[3] / "datasets" / "MicroCT"


def pico(x, lo, hi, bins=200):
    h, e = np.histogram(x[(x > lo) & (x < hi)], bins=bins, range=(lo, hi))
    return float(0.5 * (e[np.argmax(h)] + e[np.argmax(h) + 1])) if h.sum() else float("nan")


def huella_raw(carpeta):
    raws = list((DATASETS / carpeta).glob("*.raw"))
    if not raws:
        return None
    r, n, h = raws[0], raws[0].stat().st_size, hashlib.md5()
    with open(r, "rb") as f:
        for off in (0, n // 3, 2 * n // 3, n - (1 << 20)):
            f.seek(off)
            h.update(f.read(1 << 20))
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=RES / "microct")
    a = ap.parse_args()
    filas = []
    for d in sorted(p for p in a.results.iterdir() if p.is_dir() and (p / "info.json").exists()):
        info = json.loads((d / "info.json").read_text(encoding="utf-8"))
        fila = {"diente": d.name, "voxel_um": round(info["voxel_mm"] * 1000, 2), "forma_zyx": "x".join(map(str, info["forma_zyx"])),
                "aire_raw": round(info["anclas"]["aire"]), "tejido_raw": round(info["anclas"]["tejido"]),
                "contraste_raw": round(info["anclas"]["tejido"] - info["anclas"]["aire"]), "huella_raw": huella_raw(d.name)}
        if (d / "norm.npy").exists():
            v = np.load(d / "norm.npy", mmap_mode="r")[::4, ::4, ::4].astype(np.float32).ravel()
            fila["pico_dentina_norm"] = round(pico(v, 0.6, 1.25), 3)
            fila["pico_esmalte_norm"] = round(pico(v, 1.25, 2.0), 3)
            fila["p99_norm"] = round(float(np.percentile(v, 99)), 3)
        sep = info.get("separacion") or {}
        fila["canal_mm3"] = round(info.get("volumen_canal_mm3", float("nan")), 1)
        fila["canal_solo_z_vox"] = sep.get("canal_solo_z_vox")
        if sep.get("canal_solo_z_vox"):
            fila["largo_conducto_mm"] = round((sep["canal_solo_z_vox"][1] - sep["canal_solo_z_vox"][0]) * info["voxel_mm"], 1)
        o = info.get("orientacion") or {}
        fila["corona_en_z"] = o.get("corona_en_z")
        fila["orientacion_dudosa"] = o.get("dudosa")
        fila["avisos"] = "; ".join(sep.get("avisos") or [])
        filas.append(fila)
    num = ["voxel_um", "contraste_raw", "pico_dentina_norm", "pico_esmalte_norm", "p99_norm", "canal_mm3", "largo_conducto_mm"]
    for k in num:
        v = np.array([f.get(k, np.nan) for f in filas], float)
        med = np.nanmedian(v)
        mad = np.nanmedian(np.abs(v - med)) * 1.4826 or 1e-9
        for f, x in zip(filas, v):
            f.setdefault("revisar", [])
            if np.isfinite(x) and abs(x - med) / mad > 3:
                f["revisar"].append(f"{k}={x:g} (mediana {med:g})")
    hu = {}
    for f in filas:
        hu.setdefault(f["huella_raw"], []).append(f["diente"])
    for f in filas:
        if f["huella_raw"] and len(hu[f["huella_raw"]]) > 1:
            f["revisar"].append(f"posible DUPLICADO con {[x for x in hu[f['huella_raw']] if x != f['diente']]}")
        if f.get("corona_en_z") == "bajo":
            f["revisar"].append("corona en z BAJO (camino de volteo no probado con un diente real)")
        if f.get("orientacion_dudosa"):
            f["revisar"].append("orientación dudosa")
        if f["avisos"]:
            f["revisar"].append("avisos de split_canal")
        if f.get("canal_solo_z_vox") is None:
            f["revisar"].append("sin split_canal (no tiene canal_solo_conducto)")
    out = RES / "auditoria_datos"
    out.mkdir(parents=True, exist_ok=True)
    cols = [c for c in filas[0] if c != "huella_raw"] + ["revisar"]
    with open(out / "auditoria.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for f in filas:
            w.writerow({**f, "revisar": " | ".join(f["revisar"])})
    L = ["# Auditoría de datos\n", f"{len(filas)} dientes. Rangos entre todos:\n", "| magnitud | mín | mediana | máx |", "|---|---|---|---|"]
    for k in num:
        v = np.array([f.get(k, np.nan) for f in filas], float)
        L.append(f"| {k} | {np.nanmin(v):g} | {np.nanmedian(v):g} | {np.nanmax(v):g} |")
    L += ["", "## A revisar a mano", ""]
    for f in filas:
        if f["revisar"]:
            L.append(f"- **{f['diente']}**: " + "; ".join(f["revisar"]))
    L.append("\n(El simulador supone dentina ≈ 0,975 en gris normalizado.)")
    (out / "auditoria.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
