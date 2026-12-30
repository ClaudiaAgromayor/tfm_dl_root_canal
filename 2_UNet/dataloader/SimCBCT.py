"""Parches de CBCT simulado para entrenar (etapa 3). No usa splits.json: descubre los dientes por carpeta.

Cada subcarpeta de `root` (p. ej. 1_Data_Validation/results/microct) que tenga info.json, norm.npy y
canal_solo_conducto.npy es un diente (los crea preprocess_microct.py + split_canal.py). Añadir un µCT = añadir su
carpeta; no hay lista que editar.

El simulador (1_Data_Validation/analysis/microct/simulate_cbct.py) genera cada parche en la GPU a partir del µCT:
imagen de 75 µm, etiqueta blanda (fracción de conducto por vóxel) y un mapa de pesos (0 = ignorar en la pérdida).
Hace falta generar en el proceso principal (la GPU no se comparte bien con procesos hijos), así que un hilo de
prefetch va preparando lotes mientras la red entrena.

    src = SimCBCT(root, train_teeth, sim_config_path, seed=0)
    batch = src.next_batch(2)               # image, target, weight: tensores Bx1xMxMxM en la GPU
    bank = SimCBCT(root, [held_out], sim_config_path).fixed_bank(6, seed=123)   # validación reproducible

`crop_overrides` cambia claves de `crop:` del yaml del simulador (p. ej. {"third_weights": None} para el muestreo
proporcional al volumen, {"third_weights": [1, 1, 1]} para repartir los parches a partes iguales entre los tercios).
"""
import contextlib
import queue
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import sys
import threading
from pathlib import Path

import numpy as np
import torch
import yaml

_MICROCT = Path(__file__).resolve().parents[2] / "1_Data_Validation" / "analysis" / "microct"
sys.path.insert(0, str(_MICROCT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import simulate_cbct as sc  # noqa: E402
from metrics_canal import third_map  # noqa: E402

_nullctx = contextlib.nullcontext
REQUIRED = ("info.json", "norm.npy", "canal_solo_conducto.npy")


def discover_teeth(root) -> list:
    """Carpetas-diente dentro de root, por orden alfabético."""
    root = Path(root)
    return sorted(p for p in root.iterdir() if p.is_dir() and all((p / f).exists() for f in REQUIRED))


def normalize_patch(img: torch.Tensor) -> torch.Tensor:
    """Gris robusto por parche (percentiles 1 y 99.5): así la red no depende de la escala de gris de un escáner."""
    lo, hi = torch.quantile(img.flatten(), torch.tensor([0.01, 0.995], device=img.device))
    return ((img - lo) / (hi - lo).clamp(min=1.0)).clamp(-0.5, 1.5)


class SimCBCT:
    def __init__(self, root, teeth=None, sim_config=None, seed=0, prefetch=2, crop_overrides=None, workers=1,
                 side_stream=False, readers=0, upload=False):
        folders = discover_teeth(root)
        if teeth is not None:
            names = {p.name: p for p in folders}
            missing = [t for t in teeth if t not in names]
            if missing:
                raise FileNotFoundError(f"dientes sin carpeta válida en {root}: {missing}; hay {sorted(names)}")
            folders = [names[t] for t in teeth]
        if not folders:
            raise FileNotFoundError(f"ningún diente en {root} (¿falta split_canal.py?)")
        cfg = yaml.safe_load(Path(sim_config).read_text(encoding="utf-8"))
        cfg["crop"].update(crop_overrides or {})
        self.sim = sc.Simulator(cfg)
        self.teeth = [sc.Tooth(f) for f in folders]
        self.m = self.sim.m
        self.rng = np.random.default_rng(seed)
        self.prefetch = prefetch
        # workers > 1: varios hilos preparan lotes a la vez (la lectura del disco y las copias son trabajo de CPU y se
        # solapan con el cálculo de la GPU). Cada hilo tiene su propio generador (derivado de `seed`), pero el orden en
        # que llegan los lotes depende de los tiempos: con workers > 1 el entrenamiento NO es reproducible al bit.
        # side_stream: los hilos simulan en su propio flujo de CUDA para que la GPU pueda solapar la simulación con el
        # paso de la red (que va en el flujo principal).
        self.workers, self.side_stream = max(1, int(workers)), bool(side_stream)
        # readers > 0: tubería en dos etapas (como los «workers» de nnU-Net/MONAI, pero sin duplicar la GPU): `readers`
        # hilos de CPU hacen Simulator.prepare (sortear la posición y leer los bloques del disco, ~80 % del tiempo) y UN
        # hilo hace Simulator.simulate en la GPU. Cada parche lleva su propio generador, sacado en orden del generador
        # principal, y los parches se consumen en el orden en que se pidieron: el resultado no depende del número de
        # lectores (reproducible), aunque la secuencia de parches no es la misma que con readers = 0.
        self.readers = int(readers)
        # upload: cada lector sube sus bloques a la GPU en su propio flujo de CUDA para solapar la copia RAM -> GPU con el
        # cálculo. MEDIDO: empeora (0,85-1,28 s por lote frente a 0,60) y gasta más GPU; apagado por defecto.
        self.upload = bool(upload)
        self._tls = threading.local()
        assert not (self.readers and self.workers > 1), "readers y workers > 1 no se combinan"
        self._pool = None
        self._rngs = ([self.rng] if self.workers == 1 else
                      [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(self.workers)])
        self._q, self._threads, self._stop = None, [], threading.Event()

    # ---- un parche
    def _one(self, tooth, rng):
        return self._post(tooth, *self.sim.patch(tooth, rng))

    def _post(self, tooth, out, P):
        thirds = third_map(tooth.info, P["start_zyx_vox"][0], self.sim.crop_size(tooth.voxel), self.m)
        return {"image": normalize_patch(out["image"])[None], "target": out["label_soft"][None],
                "weight": out["weight"][None], "label": out["label"][None],
                "meta": {"tooth": tooth.name, "params": P, "thirds": thirds}}

    def _batch(self, bs, rng):
        return self._stack([self._one(self.teeth[rng.integers(len(self.teeth))], rng) for _ in range(bs)])

    @staticmethod
    def _stack(items):
        return {"image": torch.stack([i["image"] for i in items]), "target": torch.stack([i["target"] for i in items]),
                "weight": torch.stack([i["weight"] for i in items]), "label": torch.stack([i["label"] for i in items]),
                "meta": [i["meta"] for i in items]}

    # ---- lotes para entrenar (con hilo de prefetch)
    def _prepare(self, tooth, rng):
        """En un hilo lector: sorteos + lectura del disco y, con `upload`, subida a la GPU en el flujo del lector."""
        prep = self.sim.prepare(tooth, rng)
        if self.upload:
            st = getattr(self._tls, "stream", None)
            if st is None:
                st = self._tls.stream = torch.cuda.Stream()
            with torch.cuda.stream(st):
                for k in ("norm", "canal", "chamber"):
                    if prep[k] is not None:
                        prep[k] = torch.from_numpy(prep[k]).to(sc.DEV, non_blocking=False)
            st.synchronize()                             # la copia ha terminado antes de entregar el parche
        return prep

    def _worker_readers(self, bs, rng):
        pend = deque()                                   # (diente, futuro) en el orden en que se pidieron

        def submit():
            tooth = self.teeth[int(rng.integers(len(self.teeth)))]
            child = np.random.default_rng(int(rng.integers(2 ** 63 - 1)))
            pend.append((tooth, self._pool.submit(self._prepare, tooth, child)))

        # side_stream: la simulación va en su propio flujo de CUDA y puede solaparse con el paso de la red
        stream = torch.cuda.Stream() if self.side_stream else None
        with torch.device(sc.DEV), (torch.cuda.stream(stream) if stream is not None else _nullctx()):
            while not self._stop.is_set():
                while len(pend) < self.readers + bs:     # siempre hay lecturas en marcha
                    submit()
                items = []
                for _ in range(bs):
                    tooth, fut = pend.popleft()
                    prep = fut.result()
                    if self.upload:                      # creados en el flujo del lector: avisar al asignador
                        cur = torch.cuda.current_stream()
                        for k in ("norm", "canal", "chamber"):
                            if prep[k] is not None:
                                prep[k].record_stream(cur)
                    items.append(self._post(tooth, *self.sim.simulate(tooth, prep)))
                b = self._stack(items)
                if stream is not None:
                    stream.synchronize()                 # el lote está completo antes de entregarlo
                while not self._stop.is_set():
                    try:
                        self._q.put(b, timeout=0.5)
                        break
                    except queue.Full:
                        pass

    def _worker(self, bs, rng):
        stream = torch.cuda.Stream() if (self.side_stream and torch.cuda.is_available()) else None
        with torch.device(sc.DEV):
            while not self._stop.is_set():
                if stream is not None:
                    with torch.cuda.stream(stream):
                        b = self._batch(bs, rng)
                    stream.synchronize()                 # el lote está completo antes de entregarlo
                else:
                    b = self._batch(bs, rng)
                while not self._stop.is_set():
                    try:
                        self._q.put(b, timeout=0.5)
                        break
                    except queue.Full:
                        pass

    def next_batch(self, bs):
        if self.prefetch <= 0:
            return self._batch(bs, self.rng)
        if not self._threads and self.readers:
            self._q = queue.Queue(maxsize=self.prefetch)
            self._pool = ThreadPoolExecutor(self.readers, thread_name_prefix="lector")
            t = threading.Thread(target=self._worker_readers, args=(bs, self.rng), daemon=True)
            t.start()
            self._threads.append(t)
        if not self._threads:
            self._q = queue.Queue(maxsize=self.prefetch)
            for r in self._rngs:
                t = threading.Thread(target=self._worker, args=(bs, r), daemon=True)
                t.start()
                self._threads.append(t)
        b = self._q.get()
        if self.side_stream:                              # los tensores se crearon en otro flujo: avisar al asignador
            cur = torch.cuda.current_stream()
            for k in ("image", "target", "weight", "label"):
                b[k].record_stream(cur)
        return b

    def close(self):
        self._stop.set()
        for t in self._threads:
            t.join(timeout=5)
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)

    # ---- validación reproducible: los mismos parches cada vez (misma semilla)
    def fixed_bank(self, n, seed):
        rng = np.random.default_rng(seed)
        return [self._one(self.teeth[i % len(self.teeth)], rng) for i in range(n)]
