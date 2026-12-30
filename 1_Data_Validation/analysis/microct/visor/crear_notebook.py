"""Genera visor_dientes.ipynb (python crear_notebook.py). El cuaderno es solo un envoltorio de visor_lib.py."""
import nbformat as nbf
from pathlib import Path
nb = nbf.v4.new_notebook()
M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
M("""# Visor de conductos (µCT) — para la reunión con los dentistas

Qué se ve: el conducto de un diente extraído (escáner µCT a 16 µm), la **línea tosca**, los **centroides** y la **línea final**,
y qué diámetro sale en cada punto. **Máscara por umbral propio, sin validar por un experto**; el nº de conductos de cada diente
**no está comprobado**.

**Cómo usarlo**
1. Elige el **diente** y los **conductos** (Ctrl+clic para varios).
2. Capas: *línea tosca* (camino por el medio calculado con la distancia a la pared, EDT), *centroides* (centro de gravedad de cada
   corte perpendicular), *flechas* (cuánto se mueve cada punto de la tosca hacia su centroide) y *línea final*.
3. **Colorear / filtrar por diámetro**: pinta el canal según el diámetro y deja ver **solo los tramos entre dos valores** (en vez de
   el canal entero). Gris/sin pintar = no hay medida fiable a menos de 0,5 mm (no se inventa).
4. Abajo: el **corte perpendicular** en la posición elegida (diámetro mayor, menor, círculo de igual área y círculo inscrito) y cómo
   cambian los cuatro diámetros a lo largo del conducto.

Los datos ligeros salen de `preparar_visor.py` (ya preparados en `results/visor/`)."""),
C("""import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd()))
from visor_lib import Visor
visor = Visor()
visor.mostrar();"""),
M("""## Cómo leerlo
* **Diámetro menor vs mayor vs círculo inscrito**: en un conducto redondo coinciden. En uno plano (hoja, cacahuete) el mayor se dispara y
  el menor/inscrito se queda pequeño: la pregunta clínica es *cuál de ellos* es el que importa para limpiar.
* **Línea final ≠ centroide de cada corte**: el centroide sirve para afinar la línea, pero en cortes alargados o curvos se separa de ella.
* Los diámetros de la zona apical (< ~1 mm) son poco fiables, y a 75 µm (CBCT) todavía más."""),
]
nb.metadata["kernelspec"] = {"display_name": "Python 3 (tfm)", "language": "python", "name": "python3"}
nbf.write(nb, Path(__file__).with_name("visor_dientes.ipynb"))
print("ok")
