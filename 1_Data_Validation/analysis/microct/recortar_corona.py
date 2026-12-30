"""Quita la parte coronal de un diente (imagen y etiquetas) a partir de un corte z: para dientes con una restauración
METÁLICA que el simulador no sabe reproducir (en un CBCT real el metal da rayas y sombras; aquí saldría como un bloque
blanco limpio y la red aprendería algo que no existe). Se usó en el diente 15 (2026-12-30).

    python recortar_corona.py results/microct/Diente_15 --auto [--metal-norm 2.5] [--margen-mm 0.5]
    python recortar_corona.py results/microct/Diente_15 --z-corte 827

Qué hace (qué -> cómo):
1. Busca el metal: vóxeles con gris normalizado > --metal-norm (el esmalte está en ~1,5; el metal del 15 en ~5) en
   piezas de >= 0,05 mm³. El corte queda --margen-mm por debajo (hacia el ápice) del primer corte con metal.
2. Pone a aire (0) la imagen y a 0 todas las máscaras (canal, canal_completo, canal_solo_conducto,
   camara_y_cavidades) desde el corte hacia la corona. NO cambia la forma de los ficheros: los índices z del resto
   (ápice, extensión del conducto) siguen valiendo. El diente queda como el 22 (solo raíz).
3. Actualiza info.json: recorta separacion.canal_solo_z_vox al corte, rehace los volúmenes y añade "recorte_corona"
   (corte, motivo, parámetros, lo quitado). Borra la caché de centros de parche (coords_*.npy) para que el simulador
   la rehaga.
4. Escribe control_recorte.png (cortes sagital y coronal con la línea del corte).

Para deshacerlo: volver a ejecutar preprocess_microct.py --force y split_canal.py sobre el diente.
split_canal.py se niega a trabajar sobre un diente recortado (sin la corona no puede orientar el diente).
"""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

MASKS = ("canal.npy", "canal_completo.npy", "canal_solo_conducto.npy", "camara_y_cavidades.npy")


def find_metal_z(norm, voxel, crown_high, thr, min_mm3=0.05, step=2):
    """Primer corte (desde el ápice) con metal: piezas > thr de >= min_mm3, buscadas a paso `step`."""
    lo, hi = [], []
    for z0 in range(0, norm.shape[0], 120):
        blk = np.asarray(norm[z0:z0 + 120:step, ::step, ::step], np.float32) > thr
        if not blk.any():
            continue
        lab, n = ndi.label(blk)
        big = np.flatnonzero(np.bincount(lab.ravel())[1:] * (voxel * step) ** 3 >= min_mm3) + 1
        zs = np.flatnonzero(np.isin(lab, big).any(axis=(1, 2)))
        if len(zs):
            lo.append(z0 + zs.min() * step)
            hi.append(z0 + zs.max() * step)
    if not lo:
        return None
    return int(min(lo) if crown_high else max(hi))


def control(folder, norm, canal, z_cut, crown_high):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = np.argwhere(np.asarray(canal[::4, ::4, ::4]) > 0) * 4
    cz, cy, cx = (pts.mean(0).astype(int) if len(pts) else np.array(norm.shape) // 2)
    fig, ax = plt.subplots(1, 2, figsize=(10, 7))
    for a, img, msk, t in ((ax[0], norm[:, :, cx], canal[:, :, cx], f"sagital x={cx}"),
                           (ax[1], norm[:, cy, :], canal[:, cy, :], f"coronal y={cy}")):
        a.imshow(np.asarray(img, np.float32), cmap="gray", vmin=0, vmax=1.8, aspect="auto")
        a.contour(np.asarray(msk), levels=[0.5], colors="lime", linewidths=0.8)
        a.axhline(z_cut, color="yellow", lw=0.8)
        a.set_title(f"{folder.name} {t}: verde = conducto; amarillo = corte (lo coronal pasa a aire)", fontsize=8)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(folder / "control_recorte.png", dpi=70)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path, help="results/microct/Diente_XX (ya con split_canal.py)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--auto", action="store_true", help="corte = primer corte con metal - margen")
    g.add_argument("--z-corte", type=int, help="corte z a mano (vóxeles)")
    ap.add_argument("--metal-norm", type=float, default=2.5, help="gris normalizado por encima del cual es metal")
    ap.add_argument("--margen-mm", type=float, default=0.5)
    ap.add_argument("--motivo", default="restauración metálica: el simulador no reproduce el metal ni sus artefactos")
    a = ap.parse_args()

    folder = a.folder
    info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
    if "recorte_corona" in info:
        raise SystemExit(f"{folder.name} ya está recortado: {info['recorte_corona']}")
    voxel = float(info["voxel_mm"])
    crown_high = info["orientacion"]["corona_en_z"] == "alto"
    norm = np.load(folder / "norm.npy", mmap_mode="r+")
    z_metal = None
    if a.auto:
        z_metal = find_metal_z(norm, voxel, crown_high, a.metal_norm)
        if z_metal is None:
            raise SystemExit(f"no hay metal > {a.metal_norm} en {folder.name}")
        m = int(round(a.margen_mm / voxel))
        z_cut = z_metal - m if crown_high else z_metal + m
    else:
        z_cut = a.z_corte
    coronal = slice(z_cut, None) if crown_high else slice(0, z_cut + 1)

    solo = np.load(folder / "canal_solo_conducto.npy", mmap_mode="r")
    quitado_solo = float(np.asarray(solo[coronal]).sum() * voxel ** 3)
    del solo
    norm[coronal] = 0
    norm.flush()
    del norm
    for name in MASKS:
        if (folder / name).exists():
            m_ = np.load(folder / name, mmap_mode="r+")
            m_[coronal] = 0
            m_.flush()
            del m_

    sep = info["separacion"]
    z0, z1 = sep["canal_solo_z_vox"]
    sep["canal_solo_z_vox"] = [z0, min(z1, z_cut - 1)] if crown_high else [max(z0, z_cut + 1), z1]
    vols = {}
    for k, name in (("completo", "canal_completo.npy"), ("solo_conducto", "canal_solo_conducto.npy"),
                    ("camara_y_cavidades", "camara_y_cavidades.npy")):
        if (folder / name).exists():
            vols[k] = round(float(np.load(folder / name, mmap_mode="r").sum(dtype=np.int64) * voxel ** 3), 3)
    sep["volumen_mm3"] = vols
    info["recorte_corona"] = {"z_corte_vox": int(z_cut), "z_primer_metal_vox": z_metal,
                              "lado_quitado": "z >= corte" if crown_high else "z <= corte",
                              "metal_norm": a.metal_norm if a.auto else None,
                              "margen_mm": a.margen_mm if a.auto else None, "motivo": a.motivo,
                              "conducto_quitado_mm3": round(quitado_solo, 3), "fecha": str(date.today()),
                              "deshacer": "preprocess_microct.py --force + split_canal.py"}
    (folder / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")   # ASCII: el simulador lo lee sin encoding
    for c in folder.glob("coords_*.npy"):
        c.unlink()
    control(folder, np.load(folder / "norm.npy", mmap_mode="r"), np.load(folder / "canal_solo_conducto.npy", mmap_mode="r"),
            z_cut, crown_high)
    print(json.dumps({"diente": folder.name, **info["recorte_corona"], "canal_solo_z_vox": sep["canal_solo_z_vox"],
                      "volumen_mm3": vols}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
