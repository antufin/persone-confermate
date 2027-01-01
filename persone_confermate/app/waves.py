"""Riconosce chi saluta con la mano: avambraccio alzato che oscilla."""
import asyncio
import threading
import time
from collections import deque

import aiohttp
import cv2
import numpy as np

# punti COCO: spalla, gomito, polso
ARMS = {"sinistro": (5, 7, 9), "destro": (6, 8, 10)}
WINDOW = 3.0       # secondi osservati
SWING = 0.28       # ampiezza minima, in lunghezze di braccio
REVERSALS = 3      # cambi di direzione: destra-sinistra-destra-sinistra
MIN_SAMPLES = 8
CONFIDENCE = 0.65  # sotto, il punto e' tirato a indovinare
MIN_SIZE = 22      # pixel: piu' piccolo, il tremolio sembra un gesto
STEADY = 0.4       # quanto puo' muoversi il gomito rispetto alla mano
SIDEWAYS = 1.5     # il gesto e' piu' largo che alto
SWING_PX = 36      # e in pixel: il tremolio dei punti non dipende dalla distanza
HAND_LOW = 0.3     # quanto la mano puo' scendere sotto la spalla in un fotogramma
HAND_MEDIAN = 0.07 # e quanto in media durante il gesto
# Saluto veloce: a 5 immagini al secondo il polso non disegna un arco, salta
# da un lato all'altro tra un'immagine e la successiva. Misure in avambracci.
FAST_FRAMES = 12   # circa 2,4 secondi
FAST_SHAKE = 0.16  # spostamento medio del polso tra due immagini
FAST_SHAKE_PX = 11 # lo stesso in pixel, per non contare il tremolio dei punti
FAST_NOISE = 3.7   # quante volte il polso deve agitarsi piu' delle spalle
FAST_FLIPS = 5     # cambi di lato nella finestra
FAST_CONFIDENCE = 0.8
FAST_FOREARM = 50  # pixel: piu' lontano il tremolio e' grande quanto il gesto
FAST_HOLD = 5      # immagini di fila in cui deve risultare vero
# Saluto netto: se la mano si agita molto piu' del corpo bastano 1,6 secondi.
QUICK_FRAMES = 7
QUICK_SHAKE = 0.2
QUICK_NOISE = 7
QUICK_FLIPS = 3
QUICK_HOLD = 2
# Gesto meno netto: da solo non basta, vale solo se il viso e' riconosciuto con sicurezza.
LOOSE_REVERSALS = 2
LOOSE_FAST_HOLD = 2
LOOSE_QUICK_NOISE = 4
TURNED = 0.2       # spalle invertite di almeno tanto, in lunghezze di braccio: e' girato di schiena
TURNED_FRAMES = 10 # circa 2 secondi: un fotogramma sbagliato non conta
TRACE = 1500       # fotogrammi con persone tenuti in memoria (circa 5 minuti)
COOLDOWN = 20.0
FACE_SURE = 0.9    # sopra, basta un'immagine per dire chi e'
FACE_LIKELY = 0.8  # sopra, servono due immagini d'accordo
FACE_SEEN = 0.5    # sotto, chi muove la mano non guarda la telecamera: non e' un saluto
FACE_TIME = 2.0    # secondi al massimo per cercare il viso


def fast_wave(rows, shake_min=FAST_SHAKE, noise_min=FAST_NOISE, flips_min=FAST_FLIPS):
    """rows: x polso-gomito, avambraccio, alzato, fiducia, x e y delle due spalle. Ritorna (e' un saluto, misure)."""
    dx, forearm, up, conf, *shoulders = np.array(rows, float).T
    f = np.median(forearm)
    step = np.diff(dx)
    big = step[np.abs(step) > 0.06 * f]
    flips = int((big[1:] * big[:-1] < 0).sum())
    shake = float(np.abs(step).mean() / max(f, 1))
    # Differenza seconda: camminare e' un moto regolare e non conta, il tremolio si'.
    # Se i punti tremano trema anche la spalla; in un saluto si agita solo la mano.
    noise = float(np.abs(np.diff(shoulders, 2)).mean())
    ratio = float(np.abs(np.diff(dx, 2)).mean()) / max(noise, 1)
    ok = (ratio >= noise_min and f >= FAST_FOREARM and np.median(conf) >= FAST_CONFIDENCE and up.mean() >= 0.8
          and shake >= max(shake_min, FAST_SHAKE_PX / f) and flips >= flips_min)
    return ok, {"scosse": flips, "agitazione": round(shake, 2), "su_spalla": round(ratio, 1), "avambraccio_px": round(float(f))}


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
        self.raw = {a: deque() for a in ARMS}
        self.fast = {a: deque(maxlen=FAST_FRAMES) for a in ARMS}
        self.held = dict.fromkeys(ARMS, 0)
        self.quick = dict.fromkeys(ARMS, 0)
        self.shoulders = deque(maxlen=TURNED_FRAMES)

    def turned(self, k, size):
        """Di fronte la spalla sinistra appare a destra; se e' a sinistra la persona da' le spalle.

        Chi mangia seduto di schiena muove le mani come chi saluta, e a volte Frigate
        crede di vedergli il viso: le spalle invece non ingannano."""
        self.shoulders.append((k[5, 0] - k[6, 0]) / size)
        return np.median(self.shoulders) < -TURNED


class WaveLogic:
    def __init__(self, loose=False):
        self.reversals = LOOSE_REVERSALS if loose else REVERSALS
        self.fast_hold = LOOSE_FAST_HOLD if loose else FAST_HOLD
        self.quick_noise = LOOSE_QUICK_NOISE if loose else QUICK_NOISE
        self.people, self.last, self.raised, self.best = [], -1e9, False, None
        self.missed, self.noted = None, -1e9
        self.waver = None  # punti di chi ha salutato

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
            turned = p.turned(k, size)
            for arm, (s, e, w) in ARMS.items():
                hist = p.arms[arm]
                while hist and now - hist[0][0] > WINDOW:
                    hist.popleft()
                forearm = np.linalg.norm(k[w, :2] - k[e, :2])
                lifted = k[e, 1] - k[w, 1] > 0.4 * forearm and k[w, 1] < k[s, 1] + HAND_LOW * size
                p.fast[arm].append((k[w, 0] - k[e, 0], forearm, lifted, k[[s, e, w], 2].min(), *k[5:7, :2].flat))
                if len(p.fast[arm]) >= QUICK_FRAMES:
                    ok, m = fast_wave(list(p.fast[arm])[-QUICK_FRAMES:], QUICK_SHAKE, self.quick_noise, QUICK_FLIPS)
                    p.quick[arm] = p.quick[arm] + 1 if ok else 0
                    if ok:
                        self.best = {"netto": True, **m}
                    if p.quick[arm] >= QUICK_HOLD and not turned:
                        waved, self.waver = True, k
                if len(p.fast[arm]) == FAST_FRAMES:
                    ok, m = fast_wave(p.fast[arm])
                    p.held[arm] = p.held[arm] + 1 if ok else 0
                    if ok:
                        self.best = m
                    if p.held[arm] >= self.fast_hold and not waved and not turned:
                        waved, self.waver = True, k
                self.explain(p.raw[arm], k, s, e, w, size, now)
                if size < MIN_SIZE or k[[s, e, w], 2].min() < CONFIDENCE:
                    continue
                # mano piu' o meno all'altezza della spalla e sopra il gomito
                up = k[w, 1] < k[e, 1] - 0.4 * size and k[w, 1] < k[s, 1] + HAND_LOW * size
                self.raised |= bool(up)
                hist.append((now, bool(up), k[w, 0], k[e, 0], k[w, 1], size, (k[s, 1] - k[w, 1]) / size))
                rows = np.array([r[2:] for r in hist if r[1]])
                if not up or len(rows) < MIN_SAMPLES or len(rows) < 0.8 * len(hist):
                    continue
                # una sola misura per tutta la finestra: se cambiasse a ogni
                # fotogramma sembrerebbe muoversi anche chi e' fermo
                scale = np.median(rows[:, 3])
                hand, elbow, height = rows[:, :3].T / scale
                swing = max(SWING, SWING_PX / scale)
                # Il gesto deve vedersi sia rispetto al gomito sia da solo:
                # se trema solo il gomito, o si sposta tutto il corpo, non e' un saluto.
                n = min(reversals(hand - elbow, swing), reversals(hand, swing))
                m = {"cambi": n, "ampiezza": round(float(np.ptp(hand)), 2),
                     "gomito": round(float(elbow.std()), 2), "altezza": round(float(np.ptp(height)), 2)}
                if n and n >= (self.best or {}).get("cambi", 0) and "scosse" not in (self.best or {}):
                    self.best = m
                if n >= self.reversals and np.median(rows[:, 4]) > -HAND_MEDIAN \
                        and elbow.std() < STEADY * np.ptp(hand) \
                        and np.ptp(hand) > SIDEWAYS * np.ptp(height):
                    self.best = m
                    if not waved and not turned:
                        waved, self.waver = True, k
        if waved and now - self.last >= COOLDOWN:
            self.last = now
            for p in self.people:
                for h in (*p.arms.values(), *p.fast.values()):
                    h.clear()
                p.held, p.quick = dict.fromkeys(ARMS, 0), dict.fromkeys(ARMS, 0)
            return True
        return False

    def explain(self, raw, k, s, e, w, size, now):
        """Annota i movimenti che somigliano a un saluto ma non superano i filtri di base."""
        raw.append((now, k[w, 0] - k[e, 0], size, k[[s, e, w], 2].min(), (k[s, 1] - k[w, 1]) / size))
        while now - raw[0][0] > WINDOW:
            raw.popleft()
        if len(raw) < MIN_SAMPLES or now - self.noted < 2:
            return
        _, dx, sizes, conf, height = np.array(raw).T
        n = reversals(dx / np.median(sizes), SWING)
        if n >= REVERSALS:
            self.noted = now
            self.missed = {"cambi": n, "visibile": round(float(np.median(conf)), 2),
                           "sopra_spalla": round(float(np.median(height)), 2),
                           "braccio_px": round(float(np.median(sizes)))}


class PoseModel:
    def __init__(self, path, device):
        import openvino as ov
        core = ov.Core()
        model = core.read_model(path)
        conf = {"PERFORMANCE_HINT": "LATENCY"}
        if device == "CPU":
            conf["INFERENCE_NUM_THREADS"] = 2
        self.net = core.compile_model(model, device, conf)
        self.lock = threading.Lock()  # una telecamera alla volta

    def __call__(self, bgr):
        h, w = bgr.shape[:2]
        r = 640 / max(h, w)
        nh, nw = round(h * r), round(w * r)
        pad = np.full((640, 640, 3), 114, np.uint8)
        pad[:nh, :nw] = cv2.resize(bgr, (nw, nh))
        x = pad[..., ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255
        with self.lock:
            o = self.net(x)[0][0].T.copy()
        o = o[o[:, 4] > 0.5]
        if not len(o):
            return []
        boxes = np.concatenate([o[:, :2] - o[:, 2:4] / 2, o[:, 2:4]], 1)
        keep = cv2.dnn.NMSBoxes(boxes.tolist(), o[:, 4].tolist(), 0.5, 0.5)
        k = o[np.array(keep).flatten(), 5:].reshape(-1, 17, 3)
        k[..., :2] /= r
        return list(k)


def head_box(k, width, height):
    """Riquadro attorno alla testa, stretto per non prendere anche chi sta accanto."""
    left, right = k[5, :2], k[6, :2]
    shoulders = np.linalg.norm(left - right)
    seen = k[:5][k[:5, 2] > 0.5]
    if len(seen) >= 2:
        x, y = seen[:, :2].mean(0)
        half = max(0.6 * shoulders, 1.6 * np.ptp(seen[:, 0]))
    else:
        x, y = (left + right) / 2 - (0, 0.6 * shoulders)
        half = 0.8 * shoulders
    half = max(half, 30)
    x0, y0 = max(0, int(x - half)), max(0, int(y - half))
    x1, y1 = min(width, int(x + half)), min(height, int(y + half))
    return (x0, y0, x1, y1) if x1 - x0 > 20 and y1 - y0 > 20 else None


def likely(votes):
    """votes: (nome, punteggio). L'unico nome probabile, da confermare in altro modo."""
    names = {n for n, s in votes if s >= FACE_LIKELY}
    return names.pop() if len(names) == 1 else ""


def decide(votes):
    """Il nome solo se e' sicuro, altrimenti stringa vuota."""
    good = [s for _, s in votes if s >= FACE_LIKELY]
    return likely(votes) if good and (max(good) >= FACE_SURE or len(good) >= 2) else ""


def facing(votes, clear):
    """Chi gesticola a tavola muove la mano come chi saluta, ma non guarda la telecamera.

    clear: il gesto e' netto. Se non lo e', il viso deve essere riconosciuto con sicurezza."""
    return any(s >= (FACE_SEEN if clear else FACE_LIKELY) for _, s in votes)


async def ask_face(session, url, face):
    """Chiede a Frigate di chi e' il viso nel ritaglio. Nome vuoto se non trova un viso."""
    jpg = cv2.imencode(".jpg", face, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
    form = aiohttp.FormData()
    form.add_field("file", jpg.tobytes(), filename="volto.jpg", content_type="image/jpeg")
    async with session.post(f"{url}/api/faces/recognize", data=form) as r:
        d = await r.json()
    return d.get("face_name") or "", float(d.get("score") or 0)


async def identify(session, url, cam, model, waver, height):
    """Chiede a Frigate di chi e' il viso di chi ha appena salutato. waver: punti in un'immagine alta height."""
    start, votes = time.monotonic(), []
    pos = (waver[5, :2] + waver[6, :2]) / 2 / height
    reach = max(np.linalg.norm(waver[5, :2] - waver[6, :2]), 40) / height * 1.5
    while not decide(votes) and time.monotonic() - start < FACE_TIME:
        async with session.get(f"{url}/api/{cam}/latest.jpg", params={"h": "1080", "quality": "95"}) as r:
            r.raise_for_status()
            jpg = await r.read()
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            break
        h, w = img.shape[:2]
        near = [(np.linalg.norm((k[5, :2] + k[6, :2]) / 2 / h - pos), k) for k in await asyncio.to_thread(model, img)]
        dist, k = min(near, key=lambda n: n[0], default=(9, None))
        box = head_box(k, w, h) if dist < reach else None
        if box:
            pos = (k[5, :2] + k[6, :2]) / 2 / h
            votes.append(await ask_face(session, url, img[box[1]:box[3], box[0]:box[2]]))
        await asyncio.sleep(0.1)
    return decide(votes), votes


status_trace = {}  # telecamera -> ultimi movimenti delle braccia


async def watch(session, url, cam, model, on_wave, status, on_poses=None):
    """Guarda piano quando non c'e' nessuno, 5 volte al secondo quando c'e' qualcuno."""
    logic, loose, someone = WaveLogic(), WaveLogic(loose=True), -1e9
    trace = status_trace.setdefault(cam, deque(maxlen=TRACE))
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
                # solo coordinate di spalle, gomiti e polsi, mai immagini
                trace.append([time.strftime("%H:%M:%S"), round(start % 1000, 2),
                              [[[round(float(x)), round(float(y)), round(float(c) * 100)]
                                for x, y, c in k[5:11]] for k in poses]])
            logic.best = logic.missed = None
            if on_poses:
                on_poses(poses, img.shape[1], img.shape[0], start)
            clear = logic.update(poses, start)
            waved = loose.update(poses, start) or clear
            if logic.best:
                # Solo numeri, per tarare il gesto: nessuna immagine viene salvata.
                status["misure"] = ([{"ora": time.strftime("%H:%M:%S"), "saluto": waved, **logic.best}]
                                    + status.get("misure", []))[:40]
            if logic.missed:
                status["movimenti"] = ([{"ora": time.strftime("%H:%M:%S"), **logic.missed}]
                                       + status.get("movimenti", []))[:40]
            if waved:
                hour, name, maybe, greets = time.strftime("%H:%M:%S"), "", "", False
                try:
                    name, votes = await asyncio.wait_for(
                        identify(session, url, cam, model, (logic if clear else loose).waver, img.shape[0]), FACE_TIME + 1)
                    maybe, greets = likely(votes), facing(votes, clear)
                    status["volti"] = ([{"ora": hour, "nome": name, "saluto": greets, "netto": clear,
                                         "secondi": round(time.monotonic() - start, 1),
                                         "tentativi": votes}] + status.get("volti", []))[:20]
                except Exception as err:
                    status["volti"] = ([{"ora": hour, "errore": repr(err)}]
                                       + status.get("volti", []))[:20]
                if greets:
                    status["ultimo_saluto"] = hour
                    logic.last = loose.last = time.monotonic()
                    on_wave(cam, name, maybe, len(poses))
                else:
                    logic.last = loose.last = -1e9  # se poi guarda la telecamera vale subito
                    print("Gesto scartato, nessun viso verso la telecamera:", cam)
            status.update(ok=True, persone=len(poses), braccio_alzato=logic.raised,
                          ms=round((time.monotonic() - start) * 1000))
            period = 0.2 if start - someone < 10 else 1.0
        except Exception as err:
            status.update(ok=False, errore=str(err) or type(err).__name__)
            period = 5.0
        await asyncio.sleep(max(0.02, period - (time.monotonic() - start)))
