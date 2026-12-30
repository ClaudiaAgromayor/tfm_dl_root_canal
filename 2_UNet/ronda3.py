"""Cadena completa de la ronda 3, uno detrás de otro (se lanza desacoplada y es reanudable: cada paso salta lo ya hecho).

    python ronda3.py [--esperar-pid 17444]

1. Espera a que termine la ronda 2 (el proceso `--esperar-pid`, si se da).
2. reevaluar.py: todos los modelos ya entrenados, con 48 parches por pliegue (y 24 de dientes de entrenamiento).
3. buscar_parametros.py: 16 variantes de un factor (red, pérdida, optimizador, regularización, lote) a 2000
   iteraciones en los pliegues 0 y 1, más una combinada; escribe configs/sim_canal_mejor.yml.
4. comparar_modelos.py --modelos mejor nnunet_largo: la receta elegida en los 4 pliegues a 8000 iteraciones y
   nnU-Net con 60 parches por diente y 100 épocas.
5. reevaluar.py otra vez (solo evalúa lo nuevo) -> results/comparacion_modelos/reevaluacion/resumen.md.
Los dientes de test no se usan en ningún paso.
"""
import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
EXCLUIR = ["Diente_21", "Diente_15", "Diente_23", "Diente_2", "Diente_58"]


def vivo(pid):
    r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, errors="replace")
    return str(pid) in r.stdout


def paso(nombre, cmd, intentos=3):
    """Cada paso es reanudable, así que si falla (p. ej. un corte) se repite hasta `intentos` veces."""
    for k in range(1, intentos + 1):
        print(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} {nombre} (intento {k}): {' '.join(cmd)}", flush=True)
        t = time.time()
        r = subprocess.run([PY, "-X", "utf8", "-u", *cmd], cwd=HERE)
        print(f"===== {datetime.now():%H:%M:%S} {nombre} terminó con código {r.returncode} en {(time.time() - t) / 3600:.2f} h", flush=True)
        if r.returncode == 0:
            return 0
        time.sleep(60)
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--esperar-pid", type=int, default=None)
    a = ap.parse_args()
    if a.esperar_pid:
        print(f"{datetime.now():%H:%M:%S} esperando a que termine el proceso {a.esperar_pid} (ronda 2)", flush=True)
        while vivo(a.esperar_pid):
            time.sleep(60)
    paso("reevaluación de lo ya entrenado", ["reevaluar.py"])
    if paso("búsqueda de parámetros", ["buscar_parametros.py"]) != 0:
        sys.exit("la búsqueda falló 3 veces: paro la cadena en vez de seguir sin ella (mirar el error arriba)")
    if not (HERE / "configs" / "sim_canal_mejor.yml").exists():
        print("la búsqueda no eligió receta: sigo solo con nnunet_largo", flush=True)
        modelos = ["nnunet_largo"]
    else:
        modelos = ["mejor", "nnunet_largo"]
    paso("confirmación en 4 pliegues", ["comparar_modelos.py", "--iterations", "8000", "--folds", "4", "--excluir", *EXCLUIR,
                                         "--modelos", *modelos])
    paso("reevaluación final", ["reevaluar.py"])
    print(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} RONDA 3 TERMINADA", flush=True)


if __name__ == "__main__":
    main()
