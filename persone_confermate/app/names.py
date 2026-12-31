"""Ricorda chi e' ogni persona seguita, anche quando non mostra piu' il viso.

RoomNames non dipende da rete o modello, cosi' si puo' provare da solo.
"""
import asyncio
import threading
import time

import cv2
import numpy as np

from logic import Room, covered, iou
from waves import FACE_LIKELY, ask_face

VOTES = 2          # riconoscimenti concordi per dare un nome
VOTE_LIFE = 60.0   # secondi di validita' di un riconoscimento
RECHECK = 10.0     # ogni quanto ricontrollare chi ha gia' un nome
LOOK_EVERY = 1.5   # secondi tra due ricerche di visi
EYES = 0.6         # fiducia minima di naso e occhi: sotto, il viso non si vede
HEARTBEAT = 20.0


class Group:
    """Persone che si sono coperte a vicenda: si sa chi sono, non chi e' chi."""
    def __init__(self, names, tracks):
        self.names, self.tracks, self.broken = set(names), set(tracks), False


class RoomNames:
    def __init__(self, room):
        self.room, self.lock = room, threading.RLock()
        self.names, self.votes, self.checked, self.groups = {}, {}, {}, []

    def update(self, boxes, now):
        with self.lock:
            before = {t.id: t for t in self.room.tracks}
            gone = {i for i, t in before.items() if now - t.seen > Room.LOST_AFTER}
            self.room.update(boxes, now)
            alive = {t.id: t for t in self.room.tracks}
            for i in list(before):
                if i not in alive:
                    self._drop(i)
                elif i in gone and alive[i].seen == now and not self.room._on_bed(alive[i].box):
                    # Ricomparsa dopo un buco, fuori dal letto: puo' essere entrato qualcun altro.
                    self._doubt(i)
            sure = [t for t in alive.values() if t.confirmed]
            for n, a in enumerate(sure):
                for b in sure[n + 1:]:
                    if iou(a.box, b.box) > 0.3 or max(covered(a.box, b.box), covered(b.box, a.box)) > 0.6:
                        self._mix(a.id, b.id)

    def _group(self, i):
        return next((g for g in self.groups if i in g.tracks), None)

    def _doubt(self, i):
        self.names.pop(i, None)
        self.votes.pop(i, None)
        if g := self._group(i):
            g.broken = True

    def _drop(self, i):
        for d in (self.names, self.votes, self.checked):
            d.pop(i, None)
        if g := self._group(i):
            g.tracks.discard(i)
            g.broken = True
            self._tidy()

    def _mix(self, a, b):
        ga, gb = self._group(a), self._group(b)
        if ga and ga is gb:
            return
        names, tracks, broken = set(), {a, b}, False
        for g in (ga, gb):
            if g:
                names |= g.names
                tracks |= g.tracks
                broken |= g.broken
                self.groups.remove(g)
        names |= {self.names.pop(i) for i in (a, b) if i in self.names}
        for i in (a, b):
            self.votes.pop(i, None)
        if names:
            g = Group(names, tracks)
            g.broken = broken
            self.groups.append(g)

    def _tidy(self):
        """Se nel gruppo restano una persona e un nome, il nome e' suo."""
        for g in list(self.groups):
            if len(g.tracks) == 1 and len(g.names) == 1 and not g.broken:
                self.names[next(iter(g.tracks))] = next(iter(g.names))
            elif g.tracks and g.names:
                continue
            self.groups.remove(g)

    def forget(self, name):
        """La persona e' stata riconosciuta altrove."""
        with self.lock:
            for i in [i for i, n in self.names.items() if n == name]:
                del self.names[i]
                self.votes.pop(i, None)
            for g in self.groups:
                g.names.discard(name)
            self._tidy()

    def at(self, point):
        """L'unica persona visibile in quel punto; se sono due non si sceglie."""
        x, y = point
        with self.lock:
            found = [t.id for t in self.room.visible
                     if t.box[0] - .01 <= x <= t.box[2] + .01 and t.box[1] - .03 <= y <= t.box[3] + .01]
        return found[0] if len(found) == 1 else None

    def due(self, i, now):
        return i not in self.names or now - self.checked.get(i, -1e9) >= RECHECK

    def look(self, now):
        with self.lock:
            return any(self.due(t.id, now) for t in self.room.visible)

    def sight(self, i, name, score, now):
        """Un riconoscimento del viso. Ritorna il nome quando viene assegnato."""
        with self.lock:
            if not any(t.id == i for t in self.room.tracks):
                return ""
            if not name or name == "unknown" or score < FACE_LIKELY:
                return ""
            self.checked[i] = now
            votes = [v for v in self.votes.get(i, []) if now - v[1] < VOTE_LIFE and v[0] == name]
            self.votes[i] = votes = votes + [(name, now)]
            if self.names.get(i, name) != name:
                self.names.pop(i)  # si contraddice: incerto finche' non si conferma
            if self.names.get(i) == name or len(votes) < VOTES:
                return ""
            if g := self._group(i):
                g.tracks.discard(i)
            self.forget(name)
            self.votes[i] = votes
            self.names[i] = name
            self._tidy()
            return name

    def summary(self):
        with self.lock:
            tracks = {t.id for t in self.room.tracks if t.confirmed}
            sure, maybe, unknown = set(self.names[i] for i in tracks if i in self.names), set(), 0
            unknown = sum(i not in self.names for i in tracks)
            for g in self.groups:
                n = len(g.tracks & tracks)
                if not g.broken and n >= len(g.names):
                    sure |= g.names
                    unknown -= len(g.names)
                else:
                    maybe |= g.names
            text = sorted(sure) + ([f"{unknown} senza nome"] if unknown else [])
            return {"testo": ", ".join(text) or "nessuno", "nomi": sorted(sure), "forse": sorted(maybe - sure),
                    "senza_nome": unknown, "totale": len(tracks)}


def pose_boxes(poses, width, height):
    """Riquadri dalle articolazioni visibili, in frazioni dell'immagine."""
    out = []
    for k in poses:
        p = k[k[:, 2] > 0.5][:, :2]
        if min(k[5, 2], k[6, 2]) > 0.4 and len(p) >= 4:
            (x1, y1), (x2, y2) = p.min(0), p.max(0)
            out.append((float(x1 / width), float(y1 / height), float(x2 / width), float(y2 / height)))
    return out


def upright_face(img, k):
    """Ritaglio della testa con gli occhi in orizzontale: chi e' sdraiato ha il viso di traverso."""
    face = k[:5][k[:5, 2] > 0.5][:, :2]
    center = face.mean(0)
    size = np.linalg.norm(face[:, None] - face[None], axis=2).max()
    half = int(max(0.6 * np.linalg.norm(k[5, :2] - k[6, :2]), 1.6 * size, 30))
    dx, dy = k[1, :2] - k[2, :2]  # dall'occhio destro al sinistro: a testa dritta punta a destra
    turn = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), float(np.degrees(np.arctan2(dy, dx))), 1)
    turn[:, 2] += half - center
    return cv2.warpAffine(img, turn, (2 * half, 2 * half), flags=cv2.INTER_CUBIC)


async def recognise(session, url, cam, model, names, status):
    """Una ricerca di visi per le persone senza nome o da ricontrollare. Ritorna i nomi appena assegnati."""
    async with session.get(f"{url}/api/{cam}/latest.jpg", params={"h": "1080", "quality": "95"}) as r:
        r.raise_for_status()
        jpg = await r.read()
    now = time.monotonic()
    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return []
    h, w = img.shape[:2]
    new = []
    for k in await asyncio.to_thread(model, img):
        if k[:3, 2].min() < EYES or min(k[5, 2], k[6, 2]) < 0.4:
            continue
        i = names.at((k[0, 0] / w, k[0, 1] / h))
        if i is None or not names.due(i, now):
            continue
        name, score = await ask_face(session, url, upright_face(img, k))
        status["prove"] = ([{"ora": time.strftime("%H:%M:%S"), "persona": i, "nome": name,
                             "punteggio": round(score, 2)}] + status.get("prove", []))[:30]
        if got := names.sight(i, name, score, now):
            new.append(got)
    return new


async def remember(session, url, cam, model, names, status, on_name, publish):
    """Cerca i visi solo quando serve e pubblica chi c'e'."""
    last, sent = None, -1e9
    while True:
        start = time.monotonic()
        try:
            if names.look(start):
                for n in await recognise(session, url, cam, model, names, status):
                    on_name(cam, n)
            status["errore"] = None
        except Exception as err:
            status["errore"] = str(err) or type(err).__name__
        who = names.summary()
        status.update(who)
        # Se la telecamera non risponde non si pubblica: il sensore scade da solo.
        if status["viva"]() and (who != last or start - sent > HEARTBEAT):
            publish(cam, who)
            last, sent = who, start
        await asyncio.sleep(max(0.1, LOOK_EVERY - (time.monotonic() - start)))
