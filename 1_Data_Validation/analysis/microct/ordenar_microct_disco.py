"""Copia ordenada de los µCT del disco externo (E:) a datasets/, en el formato de Diente_35/51/52.

Qué hace: recorre las sesiones del disco (carpetas «Tomografia N [fecha]» y «Diente A pre_Diente B pre [fecha]»),
y copia de cada diente SOLO el volumen reconstruido (.raw), su .xtekVolume y su .xtekct (no las ~3000
proyecciones .tif ni los ficheros de VGStudio). Nunca borra ni mueve nada del disco.

Destino:
  datasets/MicroCT/Diente_N/                    dientes sueltos y válidos (lo que leen los scripts con --all)
  datasets/MicroCT_otros/pares_sin_separar/     un volumen con DOS dientes (hay que recortarlos)
  datasets/MicroCT_otros/no_validos/            carpetas marcadas «NO VALE» en el disco
  datasets/MicroCT_otros/postoperatorio/        scans «post»
  datasets/MicroCT/mapeo_copia_E.csv            origen -> destino de cada fichero (para poder rastrearlo)

Uso (en el entorno tfm):  python ordenar_microct_disco.py            # solo muestra el plan
                          python ordenar_microct_disco.py --copiar   # copia (reanudable)
"""
import argparse, csv, filecmp, re, shutil, sys
from pathlib import Path

HERE = Path(__file__).resolve()
DATASETS = HERE.parents[2] / "datasets"
ORIGENES = [Path(r"E:\micro-Cts preoperatorios"), Path(r"E:\micro-Cts 1 es preop otro postop")]


def leer_meta(p):
    d = {}
    for linea in p.read_text(encoding="latin-1", errors="replace").splitlines():
        if "=" in linea and not linea.startswith("["):
            k, v = linea.split("=", 1)
            d.setdefault(k.strip(), v.strip())
    return d


def volumen_valido(carpeta):
    """(raw, xtekVolume, meta): el .raw cuyo tamaño = vóxeles x 2 bytes (descarta p. ej. 'volume 1.raw')."""
    xv = next(carpeta.glob("*.xtekVolume"), None)
    if xv is None:
        return None
    m = leer_meta(xv)
    esperado = int(m["VoxelsX"]) * int(m["VoxelsY"]) * int(m["VoxelsZ"]) * 2
    raws = [r for r in carpeta.glob("*.raw") if r.stat().st_size == esperado]
    return (raws[0], xv, m) if raws else None


def planificar():
    """Lista de dicts: grupo, nombre destino, carpeta destino, ficheros (origen, nombre destino), nota."""
    plan = []
    for base in ORIGENES:
        for sesion in sorted(p for p in base.iterdir() if p.is_dir() and not p.name.startswith(("$", "System"))):
            for sub in sorted(p for p in sesion.iterdir() if p.is_dir()):
                n = sub.name
                m1 = re.fullmatch(r"Diente (\d+) (pre|post)_P2(_NO VALE)?", n)
                m2 = re.fullmatch(r"Diente (\d+) pre_ ?Diente (\d+) pre_P2", n)
                if not (m1 or m2):
                    continue
                v = volumen_valido(sub)
                if v is None:
                    continue
                raw, xv, meta = v
                limpio = n.replace("_NO VALE", "")
                xc = next((c for c in (sesion / f"{limpio}.xtekct", sesion / f"{limpio.replace(' pre_P2', '_P2')}.xtekct") if c.exists()), None)
                if m1:
                    num, fase, malo = m1.group(1), m1.group(2), bool(m1.group(3))
                    nombre = f"Diente_{num}" + ("_post" if fase == "post" else "") + ("_NO_VALE" if malo else "")
                    grupo = "no_validos" if malo else ("postoperatorio" if fase == "post" else "MicroCT")
                    stem = limpio
                else:
                    # par: solo si en la sesión no se han extraído ya los dientes por separado
                    if any(re.fullmatch(r"Diente \d+ (pre|post)_P2", s.name) for s in sesion.iterdir() if s.is_dir()):
                        continue
                    nombre = f"Par_{m2.group(1)}_{m2.group(2)}"
                    grupo, stem = "pares_sin_separar", limpio
                ficheros = [(raw, f"{stem}.raw"), (xv, f"{stem}.xtekVolume")]
                if xc:
                    ficheros.append((xc, f"{stem}.xtekct"))
                ident = next((i for i in sub.glob("identificaci*.txt") if i.stat().st_size > 0), None)
                if ident:
                    ficheros.append((ident, "identificacion.txt"))
                plan.append(dict(grupo=grupo, nombre=nombre, sesion=sesion.name, ficheros=ficheros,
                                 dims="x".join(meta[k] for k in ("VoxelsX", "VoxelsY", "VoxelsZ")),
                                 vox_um=f"{float(meta['VoxelSizeX']) * 1000:.2f}",
                                 nota="" if xc else "SIN .xtekct"))
    return plan


def destino(e):
    base = DATASETS / ("MicroCT" if e["grupo"] == "MicroCT" else f"MicroCT_otros/{e['grupo']}")
    return base / e["nombre"]


def quitar_duplicados(plan):
    """Sesiones repetidas (p. ej. «… [fecha] 2»): se omiten si el .raw es idéntico byte a byte."""
    vistos, res = {}, []
    for e in plan:
        raw = e["ficheros"][0][0]
        clave = (e["nombre"], e["grupo"])
        if clave in vistos:
            previo = vistos[clave]
            if filecmp.cmp(previo["ficheros"][0][0], raw, shallow=False):
                previo["nota"] += f" (sesión «{e['sesion']}» es idéntica, omitida)"
                continue
            e["nombre"] += "_b"
            e["nota"] += f" (mismo nombre que otra sesión pero DISTINTO; ver {previo['sesion']})"
        vistos[clave] = e
        res.append(e)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--copiar", action="store_true")
    a = ap.parse_args()
    plan = quitar_duplicados(planificar())
    total = sum(f.stat().st_size for e in plan for f, _ in e["ficheros"])
    print(f"{len(plan)} volúmenes, {total / 1e9:.0f} GB")
    for e in plan:
        ya = "ya está" if (destino(e) / e["ficheros"][0][1]).exists() else "nuevo"
        print(f"  {e['grupo']:18s} {e['nombre']:18s} {e['dims']:15s} {e['vox_um']} µm  [{ya}] {e['nota']}")
    if not a.copiar:
        return
    filas = []
    for e in plan:
        d = destino(e)
        d.mkdir(parents=True, exist_ok=True)
        for src, nom in e["ficheros"]:
            dst = d / nom
            if dst.exists() and dst.stat().st_size == src.stat().st_size:
                estado = "ya existía (mismo tamaño)"
            else:
                tmp = dst.with_name(dst.name + ".parcial")
                shutil.copyfile(src, tmp)
                if tmp.stat().st_size != src.stat().st_size:
                    sys.exit(f"Tamaño distinto tras copiar: {src}")
                tmp.replace(dst)
                estado = "copiado"
            print(f"{estado}: {dst.relative_to(DATASETS)}", flush=True)
            filas.append([str(dst.relative_to(DATASETS)), str(src), src.stat().st_size, e["sesion"], e["dims"], e["vox_um"], estado, e["nota"]])
    with open(DATASETS / "MicroCT" / "mapeo_copia_E.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["destino", "origen", "bytes", "sesion", "dims_xyz", "voxel_um", "estado", "nota"])
        w.writerows(filas)
    print("Hecho. Tabla: datasets/MicroCT/mapeo_copia_E.csv")


if __name__ == "__main__":
    main()
