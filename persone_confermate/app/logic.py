"""Decide quante persone ci sono: oggetti insegnati, inseguimento e memoria.

Nessuna dipendenza da rete o modello, cosi' si puo' provare da solo.
I riquadri sono (x1, y1, x2, y2) in frazioni dell'immagine.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def iou(a, b):
    i = inter(a, b)
    return i / (area(a) + area(b) - i + 1e-9)


def covered(a, b):
    """Quanta parte di a sta dentro b."""
    return inter(a, b) / (area(a) + 1e-9)


def center_dist(a, b):
    return float(np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2))


@dataclass
class Det:
    label: str
    score: float
    box: tuple


def merge_people(dets):
    """Un corpo solo puo' dare piu' riquadri: tiene il migliore."""
    out = []
    for d in sorted(dets, key=lambda d: -d.score):
        for k in out:
            inside = max(covered(d.box, k.box), covered(k.box, d.box))
            if iou(d.box, k.box) > 0.6 or (inside > 0.85 and d.score < 0.75):
                break
        else:
            out.append(d)
    return out


def patch(gray, box, size=48):
    """Impronta di una zona: i contorni, poco sensibili alla luce."""
    h, w = gray.shape
    x1, y1 = int(max(0, box[0]) * w), int(max(0, box[1]) * h)
    x2, y2 = int(min(1, box[2]) * w), int(min(1, box[3]) * h)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    p = cv2.resize(gray[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA)
    p = cv2.GaussianBlur(p, (5, 5), 0).astype(np.float32)
    g = np.stack([cv2.Sobel(p, cv2.CV_32F, 1, 0), cv2.Sobel(p, cv2.CV_32F, 0, 1)])
    n = np.linalg.norm(g)
    return None if n < 1e-3 else g / n


def similarity(a, b):
    return 0.0 if a is None or b is None else float((a * b).sum())


@dataclass
class Taught:
    """Oggetto insegnato (la stufa, una coperta...) con le sue impronte."""
    name: str
    box: tuple
    refs: list = field(default_factory=list)

    def unchanged(self, gray, need=0.8):
        now = patch(gray, self.box)
        return any(similarity(now, r) >= need for r in self.refs)


def explain_by_object(det, gray, taught):
    """Nome dell'oggetto se il riquadro e' un oggetto noto, altrimenti None.

    Non e' una zona cieca: se qualcuno si mette davanti l'aspetto cambia,
    l'oggetto non corrisponde piu' e la persona viene contata.
    """
    for t in taught:
        if iou(det.box, t.box) >= 0.45 and t.unchanged(gray):
            return t.name
    return None


@dataclass
class Track:
    id: int
    box: tuple
    seen: float
    hits: int = 1
    confirmed: bool = False
    hidden_since: float | None = None
    alone_since: float | None = None
    step: tuple = (0.0, 0.0)  # ultimo spostamento del centro


class Room:
    CONFIRM_HITS = 3      # fotogrammi per credere a una persona nuova
    LOST_AFTER = 4.0      # secondi senza vederla prima di decidere dov'e' finita
    HOLD_OFF_BED = 20.0   # sparita ma non a letto ne' alla porta
    WALKING = 0.06        # spostamento tra due fotogrammi di chi cammina
    HOLD_MAX = 10 * 3600  # limite per chi resta nascosto accanto a un altro

    def __init__(self, bed=None, exit_zone=None, hold_alone=600.0):
        self.bed, self.exit, self.hold_alone = bed, exit_zone, hold_alone
        self.tracks, self._next = [], 1
        self.left = 0  # quante persone sono uscite dalla porta

    def _on_bed(self, box):
        return self.bed is not None and covered(box, self.bed) > 0.4

    def _at_exit(self, box):
        """Vale anche se la porta e' un riquadro piccolo dentro quello della persona."""
        if self.exit is None or self._on_bed(box):
            return False
        return covered(box, self.exit) > 0.3 or covered(self.exit, box) > 0.4

    def _went_out(self, t):
        """Sparita sulla porta, oppure un passo prima mentre ci andava incontro."""
        if self._at_exit(t.box):
            return True
        dx, dy = t.step
        if np.hypot(dx, dy) < self.WALKING or self._on_bed(t.box):
            return False
        x1, y1, x2, y2 = t.box
        return any(self._at_exit((x1 + dx * k, y1 + dy * k, x2 + dx * k, y2 + dy * k)) for k in (0.5, 1.0, 1.5))

    def update(self, boxes, now):
        pairs = []
        for t in self.tracks:
            for i, b in enumerate(boxes):
                o, d = iou(t.box, b), center_dist(t.box, b)
                reach = 0.35 if t.hidden_since is not None else 0.2
                if o > 0.2 or d < reach:
                    # chi e' visibile ha la precedenza su chi e' nascosto
                    pairs.append((t.hidden_since is not None, not t.confirmed, d - o, t.id, i, t))
        used_t, used_b = set(), set()
        for *_, tid, i, t in sorted(pairs, key=lambda p: p[:5]):
            if tid in used_t or i in used_b:
                continue
            used_t.add(tid), used_b.add(i)
            old = t.box
            t.box, t.seen, t.hits = boxes[i], now, t.hits + 1
            t.step = tuple((t.box[a] + t.box[a + 2] - old[a] - old[a + 2]) / 2 for a in (0, 1))
            t.hidden_since = t.alone_since = None
            t.confirmed |= t.hits >= self.CONFIRM_HITS
        for i, b in enumerate(boxes):
            if i not in used_b:
                self.tracks.append(Track(self._next, b, now))
                self._next += 1
        self.tracks = [t for t in self.tracks if self._keep(t, now)]
        return self

    def _keep(self, t, now):
        gone = now - t.seen
        if gone == 0:
            return True
        if not t.confirmed:
            t.hits = max(0, t.hits - 1)
            return t.hits > 0
        if gone < self.LOST_AFTER:
            return True
        if t.hidden_since is None and self._went_out(t):
            self.left += 1
            return False
        t.hidden_since = t.hidden_since or t.seen
        if not self._on_bed(t.box):
            return gone < self.HOLD_OFF_BED
        # Sul letto: due persone abbracciate diventano un riquadro solo.
        # Finche' li' resta qualcuno visibile, l'altra e' ancora li'.
        beside = any(o is not t and o.confirmed and o.seen == now
                     and covered(t.box, o.box) > 0.25 for o in self.tracks)
        if beside:
            t.alone_since = None
            return gone < self.HOLD_MAX
        t.alone_since = t.alone_since or now
        return now - t.alone_since < self.hold_alone

    @property
    def visible(self):
        return [t for t in self.tracks if t.confirmed and t.hidden_since is None]

    @property
    def remembered(self):
        return [t for t in self.tracks if t.confirmed and t.hidden_since is not None]

    @property
    def count(self):
        return len(self.visible) + len(self.remembered)
