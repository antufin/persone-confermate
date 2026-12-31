"""Modello D-FINE (365 tipi di oggetti) con OpenVINO."""
import cv2
import numpy as np
import openvino as ov

from logic import Det, covered, iou, merge_people

PERSON = 1
OBJECTS = {29: "cuscino", 76: "letto", 176: "radiatore", 71: "peluche", 80: "specchio",
           38: "TV", 3: "sedia", 51: "divano", 13: "armadio", 111: "ventilatore",
           70: "asciugamano", 101: "appendiabiti", 84: "condizionatore", 7: "lampada",
           122: "comodino", 77: "rubinetto", 17: "quadro", 140: "gatto", 93: "cane"}
MIN_AREA = 0.008     # foto e statuette sono piu' piccole di una persona vera
DOUBT = 0.3


class Detector:
    def __init__(self, path, device="AUTO", threads=2):
        core = ov.Core()
        model = core.read_model(path)
        model.reshape({model.input(0): [1, 3, 640, 640]})
        order = {"AUTO": ["GPU", "CPU"], "GPU": ["GPU", "CPU"], "CPU": ["CPU"]}[device]
        for dev in order:
            try:
                conf = {"PERFORMANCE_HINT": "LATENCY"}
                if dev == "CPU":
                    conf["INFERENCE_NUM_THREADS"] = threads
                self.net = core.compile_model(model, dev, conf)
                self.device = dev
                self._run(np.zeros((64, 64, 3), np.uint8))
                break
            except Exception as err:
                print(f"{dev} non utilizzabile: {err}")
                if dev == order[-1]:
                    raise

    def _run(self, rgb):
        x = cv2.resize(rgb, (640, 640)).astype(np.float32).transpose(2, 0, 1)[None] / 255
        r = self.net(x)
        s = 1 / (1 + np.exp(-r["logits"][0]))
        c = r["pred_boxes"][0]
        return s, np.concatenate([c[:, :2] - c[:, 2:] / 2, c[:, :2] + c[:, 2:] / 2], 1)

    def detect(self, bgr, threshold=0.6):
        """Restituisce (persone, oggetti)."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        s, b = self._run(rgb)
        box = lambda i: tuple(float(v) for v in np.clip(b[i], 0, 1))
        big = lambda q: (q[2] - q[0]) * (q[3] - q[1]) >= MIN_AREA
        things = [Det(n, float(s[i, c]), box(i)) for c, n in OBJECTS.items()
                  for i in np.where(s[:, c] > 0.45)[0]]
        cand = [Det("persona", float(s[i, PERSON]), box(i)) for i in np.where(s[:, PERSON] > DOUBT)[0]]
        cand = merge_people([d for d in cand if big(d.box)])
        sure = [d for d in cand if d.score >= threshold]
        doubt = [d for d in cand if d.score < threshold]
        if doubt:
            # Chi e' sdraiato si riconosce meglio "in piedi": gira l'immagine
            # e accetta il dubbio solo se la vista girata e' netta e coincide.
            turned = self._rotated(rgb)
            for d in doubt:
                best = max((t.score for t in turned if iou(t.box, d.box) > 0.5), default=0)
                if best >= 0.75:
                    sure.append(Det("persona", best, d.box))
        people = [p for p in merge_people(sure)
                  if not any(o.label != "letto" and o.score > p.score and iou(o.box, p.box) > 0.7
                             for o in things)
                  # chi sta tutto dentro la TV o un quadro e' un'immagine
                  and not any(o.label in ("TV", "quadro") and covered(p.box, o.box) > 0.9 for o in things)]
        return people, things

    def _rotated(self, rgb):
        out = []
        for code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
            s, b = self._run(cv2.rotate(rgb, code))
            for i in np.where(s[:, PERSON] > 0.5)[0]:
                x1, y1, x2, y2 = (float(v) for v in np.clip(b[i], 0, 1))
                q = (y1, 1 - x2, y2, 1 - x1) if code == cv2.ROTATE_90_CLOCKWISE else (1 - y2, x1, 1 - y1, x2)
                out.append(Det("persona", float(s[i, PERSON]), q))
        return out
