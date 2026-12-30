"""Vigilante de la ronda 3: si la cadena se ha parado sin terminar, la vuelve a lanzar (es reanudable).

Lo ejecuta una tarea programada de Windows cada 15 minutos con pythonw.exe, que no abre ventana:
    schtasks /Query /TN TFM_vigilar_ronda3            (ver la tarea)
    schtasks /Delete /TN TFM_vigilar_ronda3 /F        (quitarla cuando ya no haga falta)

Qué hace cada vez:
1. Si el log dice «RONDA 3 TERMINADA», no hace nada.
2. Si hay algún proceso de la cadena vivo (ronda3, reevaluar, buscar_parametros, comparar_modelos, train_sim,
   nnunet_pliegue o nnU-Net), no hace nada: así nunca hay dos entrenamientos a la vez en la GPU.
3. Si no, relanza ronda3.py con la ventana oculta (vía WMI, para que no dependa de quién la lanzó) y lo anota
   en results/comparacion_modelos/vigilante.log.
"""
import json
import subprocess
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = r"C:\Users\tfg\.conda\envs\tfm\python.exe"
LOG = HERE / "results" / "comparacion_modelos" / "ronda3.log"
VLOG = HERE / "results" / "comparacion_modelos" / "vigilante.log"
CLAVES = ("ronda3.py", "reevaluar.py", "buscar_parametros.py", "comparar_modelos.py", "train_sim.py",
          "nnunet_pliegue.py", "nnUNetv2")
SIN_VENTANA = 0x08000000                      # CREATE_NO_WINDOW


def ps(script):
    r = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                       capture_output=True, text=True, errors="replace", creationflags=SIN_VENTANA)
    return r.stdout.strip()


def anota(msg):
    with VLOG.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


def main():
    import sys
    prueba = "--prueba" in sys.argv               # solo dice qué haría, no lanza nada
    if LOG.exists() and "RONDA 3 TERMINADA" in LOG.read_text(encoding="utf-8", errors="replace"):
        if prueba:
            print("terminada: no haría nada")
        return
    salida = ps("Get-CimInstance Win32_Process | ? { $_.CommandLine } | "
                "Select-Object ProcessId, CommandLine | ConvertTo-Json -Compress")
    procs = json.loads(salida) if salida else []
    procs = procs if isinstance(procs, list) else [procs]
    vivos = [p for p in procs if "vigilar_ronda3" not in p["CommandLine"]
             and any(c in p["CommandLine"] for c in CLAVES)]
    if prueba:
        print("vivos:", [(p["ProcessId"], p["CommandLine"][-60:]) for p in vivos] or "ninguno: relanzaría")
        return
    if vivos:
        return
    cmd =(f'cmd.exe /c "cd /d {HERE} && {PY} -X utf8 -u ronda3.py >> {LOG} 2>&1"')
    r = ps("$su = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; "
           f"$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments "
           f"@{{CommandLine='{cmd}'; ProcessStartupInformation=$su}}; \"$($r.ReturnValue) $($r.ProcessId)\"")
    anota(f"la cadena estaba parada sin terminar: relanzada (código y PID: {r})")
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} RELANZADA POR EL VIGILANTE (vigilar_ronda3.py)\n")


if __name__ == "__main__":
    main()
