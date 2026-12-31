"""Riconosce chi saluta con la mano: avambraccio alzato che oscilla."""
import asyncio
import time
from collections import deque

import cv2
import numpy as np

# punti COCO: spalla, gomito, polso
ARMS = {"sinistro": (5, 7, 9), "destro": (6, 8, 10)}
WINDOW = 3.0       # secondi osservati
SWING = 0.18       # ampiezza minima, in lunghezze di braccio
REVERSALS = 2      # cambi di direzione: destra-sinistra-destra
MIN_SAMPLES = 5
COOLDOWN = 20.0


def reversals(values, swing):
    """Conta i cambi di direzione piu' ampi di swing, ignorando il tremolio."""
    n, direction, low, high = 0, 0, values[0], values[0]
    for v in values[1:]:
        low, high = min(low, v), max(high, v)
        if direction >= 0 and high - v >= swing:
            n += direction == 1
            direction, low, high = -1, v, v
        elif direction <= 0 and v - low >= swing:
            n += direction == -1
            direction, low, high = 1, v, v
    return n


class Person:
    def __init__(self, pos):
        self.pos, self.seen = pos, 0.0
        self.arms = {a: deque() for a in ARMS}


class WaveLogic:
    def __init__(self):
        self.people, self.last, self.raised = [], -1e9, False

    def update(self, poses, now):
        """poses: array (17, 3) con x, y in pixel e fiducia. True se qualcuno saluta."""
        self.people = [p for p in self.people if now - p.seen < WINDOW]
        self.raised = waved = False
        free = list(self.people)
        for k in poses:
            if min(k[5, 2], k[6, 2]) < 0.4:
                continue
            pos = (k[5, :2] + k[6, :2]) / 2
            size = max(np.linalg.norm(k[s, :2] - k[e, :2]) for s, e, _ in ARMS.values())
            size = max(size, np.linalg.norm(k[5, :2] - k[6, :2]) * 0.6, 8)
            p = min(free, key=lambda q: np.linalg.norm(q.pos - pos), default=None)
            if p is None or np.linalg.norm(p.pos - pos) > size * 2.5:
                p = Person(pos)
                self.people.append(p)
            else:
                free.remove(p)
            p.pos, p.seen = pos, now
            for arm, (s, e, w) in ARMS.items():
                hist = p.arms[arm]
                while hist and now - hist[0][0] > WINDOW:
                    hist.popleft()
                if min(k[e, 2], k[w, 2]) < 0.4:
                    continue
                up = k[w, 1] < k[e, 1] - 0.35 * size and k[w, 1] < k[s, 1] + 0.35 * size
                self.raised |= bool(up)
                hist.append((now, bool(up), float((k[w, 0] - k[e, 0]) / size)))
                x = [v for _, u, v in hist if u]
                if up and len(x) >= MIN_SAMPLES and len(x) >= 0.7 * len(hist) \
                        and reversals(x, SWING) >= REVERSALS:
                    waved = True
        if waved and now - self.last >= COOLDOWN:
            self.last = now
            for p in self.people:
                for h in p.arms.values():
                    h.clear()
            return True
        return False


class PoseModel:
    def __init__(self, path, device):
        import openvino as ov
        core = ov.Core()
        model = core.read_model(path)
        conf = {"PERFORMANCE_HINT": "LATENCY"}
        if device == "CPU":
            conf["INFERENCE_NUM_THREADS"] = 2
        self.net = core.compile_model(model, device, conf)

    def __call__(self, bgr):
        h, w = bgr.shape[:2]
        r = 640 / max(h, w)
        nh, nw = round(h * r), round(w * r)
        pad = np.full((640, 640, 3), 114, np.uint8)
        pad[:nh, :nw] = cv2.resize(bgr, (nw, nh))
        x = pad[..., ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255
        o = self.net(x)[0][0].T
        o = o[o[:, 4] > 0.5]
        if not len(o):
            return []
        boxes = np.concatenate([o[:, :2] - o[:, 2:4] / 2, o[:, 2:4]], 1)
        keep = cv2.dnn.NMSBoxes(boxes.tolist(), o[:, 4].tolist(), 0.5, 0.5)
        k = o[np.array(keep).flatten(), 5:].reshape(-1, 17, 3)
        k[..., :2] /= r
        return list(k)


async def watch(session, url, cam, model, on_wave, status):
    """Guarda piano quando non c'e' nessuno, 5 volte al secondo quando c'e' qualcuno."""
    logic, someone = WaveLogic(), -1e9
    while True:
        start = time.monotonic()
        try:
            async with session.get(f"{url}/api/{cam}/latest.jpg", params={"h": "720", "quality": "85"}) as r:
                r.raise_for_status()
                jpg = await r.read()
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("immagine illeggibile")
            poses = await asyncio.to_thread(model, img)
            if poses:
                someone = start
            if logic.update(poses, start):
                status["ultimo_saluto"] = time.strftime("%H:%M:%S")
                on_wave(cam)
            status.update(ok=True, persone=len(poses), braccio_alzato=logic.raised,
                          ms=round((time.monotonic() - start) * 1000))
            period = 0.2 if start - someone < 10 else 1.0
        except Exception as err:
            status.update(ok=False, errore=str(err) or type(err).__name__)
            period = 5.0
        await asyncio.sleep(max(0.02, period - (time.monotonic() - start)))
