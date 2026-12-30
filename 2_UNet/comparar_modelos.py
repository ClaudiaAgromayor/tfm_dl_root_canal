"""Comparación de modelos de segmentación con validación cruzada POR DIENTE y un grupo de TEST aparte.

    python comparar_modelos.py --iterations 1500            # umbral + U-Net + nnU-Net + U-Net con clDice (reanudable)
    python comparar_modelos.py --resumen                    # solo reconstruye resumen.md con lo que haya

Diseño anti-fuga / anti-sobreajuste (todo fijado ANTES de ver ningún resultado, en plan.json):
- Los dientes se reparten por DIENTE (nunca por parche). `test` (~20 %, semilla fija) no lo ve ningún modelo, ni para
  entrenar ni para validar: se evalúa una sola vez al final (evaluar_test.py). El resto se parte en K pliegues.
- En cada pliegue: entrena con los dientes de los otros pliegues y valida en el pliegue (parches fijos, semilla fija).
- Se informa SIEMPRE la última iteración (nunca la mejor de las validaciones, que sería elegir con los datos de
  validación). Iteraciones, pérdida y pesos son fijos y no se ajustan con estos pliegues.
- Se mide también en parches de dientes de entrenamiento: una diferencia grande con los dientes fuera = sobreajuste.
- Limitaciones que esto NO resuelve: no se sabe si dientes distintos vienen del mismo paciente; el preprocesado
  (umbral, cámara/conducto) se ajustó mirando 35, 51 y 52; las etiquetas no están revisadas por un experto.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "comparacion_modelos"
ROOT = HERE.parent / "1_Data_Validation" / "results" / "microct"
MODELOS = {"umbral": None, "unet": "configs/sim_canal_unet.yml", "nnunet": None, "unet_cldice": "configs/sim_canal_cldice.yml",
           # segunda ronda (entrenamiento largo con coseno): mismo reparto de dientes (plan.json)
           "unet_largo": "configs/sim_canal_unet_largo.yml", "attunet_largo": "configs/sim_canal_attunet_largo.yml",
           # tercera ronda: la receta elegida por buscar_parametros.py y nnU-Net con más parches y épocas
           "mejor": "configs/sim_canal_mejor.yml", "nnunet_largo": None}
SIN_TRAIN_SIM = ("umbral", "nnunet", "nnunet_largo")
NNUNET_ARGS = {"nnunet": [], "nnunet_largo": ["--tag", "largo", "--epochs", "100", "--patches-por-diente", "60"]}      # modelos que no pasan por train_sim.py (guardan fold{i}.json en comparacion_modelos/<modelo>/)
SEED_REPARTO = 2026


def salida(m, i):
    """metrics.json de train_sim.py para el modelo m y el pliegue i (carpeta = título del yml + tag)."""
    import yaml
    if not (HERE / MODELOS[m]).exists():              # p. ej. sim_canal_mejor.yml antes de la búsqueda
        return HERE / "results" / "entrenamientos_sim" / f"_sin_config_{m}_fold{i}" / "metrics.json"
    title = yaml.safe_load((HERE / MODELOS[m]).read_text(encoding="utf-8"))["title"]
    return HERE / "results" / "entrenamientos_sim" / f"{title}_fold{i}" / "metrics.json"


def hacer_plan(k, frac_test, excluir):          # `excluir`: dientes que no se usan para NADA (se anotan en plan.json)
    sys.path.insert(0, str(HERE))
    from dataloader.SimCBCT import discover_teeth
    names = sorted(p.name for p in discover_teeth(ROOT) if p.name not in excluir)
    plan_f = OUT / "plan.json"
    if plan_f.exists():                         # el reparto no cambia una vez creado (ni con dientes nuevos)
        return json.loads(plan_f.read_text())
    rng = np.random.default_rng(SEED_REPARTO)
    perm = list(rng.permutation(names))
    n_test = max(1, round(frac_test * len(names)))
    test, resto = sorted(perm[:n_test]), perm[n_test:]
    folds = [sorted(resto[i::k]) for i in range(k)]
    plan = {"semilla": SEED_REPARTO, "dientes": names, "test": test, "pliegues": folds, "excluidos": sorted(excluir)}
    OUT.mkdir(parents=True, exist_ok=True)
    plan_f.write_text(json.dumps(plan, indent=1))
    return plan


def correr(cmd, marca):
    if marca.exists():
        print("ya hecho:", marca)
        return
    print(">>", " ".join(map(str, cmd)), flush=True)
    r = subprocess.run(cmd, cwd=HERE)
    if r.returncode != 0:
        print("FALLÓ", marca, flush=True)


def resumen(plan):
    filas = {}
    for m in MODELOS:
        for i in range(len(plan["pliegues"])):
            f = OUT / m / f"fold{i}.json" if m in SIN_TRAIN_SIM else salida(m, i)
            if f.exists():
                r = json.loads(f.read_text())["resumen"]
                filas.setdefault(m, []).append((r.get("validacion_final"), r.get("entrenamiento_final")))
    L = ["# Comparación de modelos (validación cruzada por diente; última iteración; media ± desv. entre pliegues)\n",
         f"Test reservado (no usado aquí): {', '.join(map(str, plan['test']))}\n", "| modelo | pliegues | tercio | Dice | Jaccard | HD95 (mm) | Dice en dientes de entrenamiento |", "|---|---|---|---|---|---|---|"]
    ms = lambda v: f"{np.nanmean(v):.3f} ± {np.nanstd(v):.3f}" if len(v) and np.isfinite(v).any() else "—"
    for m, lst in filas.items():
        for t in ("total", "apical", "medio", "coronal"):
            g = lambda q, j=0: [x[j][t][q] for x in lst if x[j]]
            tr = ms(g("dice", 1)) if t == "total" else ""
            L.append(f"| {m} | {len(lst)} | {t} | {ms(g('dice'))} | {ms(g('jaccard'))} | {ms(g('hd95_mm'))} | {tr} |")
    (OUT / "resumen.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=1500)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--excluir", nargs="*", default=[], help="dientes que no se usan para nada (p. ej. no molares)")
    ap.add_argument("--modelos", nargs="+", default=list(MODELOS), choices=list(MODELOS))
    ap.add_argument("--resumen", action="store_true")
    a = ap.parse_args()
    plan = hacer_plan(a.folds, a.test_frac, a.excluir)
    print("test:", plan["test"], "| pliegues:", plan["pliegues"])
    if not a.resumen:
        py = sys.executable
        for i, hold in enumerate(plan["pliegues"]):
            for m in a.modelos:
                if m == "umbral":
                    correr([py, "baseline_umbral.py", "-c", "configs/sim_canal.yml", "--holdout", *hold, "--exclude", *plan["test"],
                            "--out", str(OUT / "umbral" / f"fold{i}.json")], OUT / "umbral" / f"fold{i}.json")
                elif m in NNUNET_ARGS:
                    correr([py, "nnunet_pliegue.py", "--fold", str(i), *NNUNET_ARGS[m]], OUT / m / f"fold{i}.json")
                else:
                    correr([py, "train_sim.py", "-c", MODELOS[m], "--holdout", *hold, "--exclude", *plan["test"], *plan["excluidos"], "--iterations",
                            str(a.iterations), "--tag", f"fold{i}", "--seed", "33", "--resume"], salida(m, i))
    resumen(plan)


if __name__ == "__main__":
    main()
