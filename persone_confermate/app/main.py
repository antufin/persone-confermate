import asyncio
import json
import os
import time
from pathlib import Path

import aiohttp
import cv2
import numpy as np
import paho.mqtt.client as mqtt
from aiohttp import web

from detector import Detector
from logic import Room, Taught, explain_by_object, patch
from names import RoomNames, pose_boxes, remember
from waves import PoseModel, status_trace, watch

DATA = Path(os.environ.get("DATA_DIR", "/data"))
MODEL = os.environ.get("MODEL", "/model/model.onnx")
POSE = os.environ.get("POSE", "/model/pose.onnx")
INGRESS = "172.30.32.2"
MAX_REFS = 8


class App:
    def __init__(self, opt):
        self.opt = opt
        self.room = Room(hold_alone=opt["hold_alone_minutes"] * 60)
        self.taught = []
        self.load()
        self.frame = self.gray = None
        self.left = 0  # uscite gia' annunciate
        self.view = {"ok": False, "errore": "avvio in corso"}
        self.mqtt = None
        self.waves = {c: {"ok": False} for c in opt.get("wave_cameras", [])}
        # In questa stanza i nomi seguono il conteggio; nelle altre le persone viste per i saluti.
        self.people = RoomNames(self.room)
        self.names = {c: self.people if c == opt["camera"] else RoomNames(Room()) for c in self.waves}
        self.faces = {c: {"viva": (lambda c=c: self.waves[c]["ok"] and (c != opt["camera"] or self.view["ok"]))}
                      for c in self.waves}
        self.base = f"persone_confermate/{opt['camera']}"

    # --- quello che gli e' stato insegnato -------------------------------
    def load(self):
        f = DATA / "stanza.json"
        if f.exists():
            d = json.loads(f.read_text())
            self.room.bed = tuple(d["letto"]) if d.get("letto") else None
            self.room.exit = tuple(d["uscita"]) if d.get("uscita") else None
            self.taught = [Taught(o["nome"], tuple(o["box"]), [np.array(r, np.float32) for r in o["impronte"]])
                           for o in d.get("oggetti", [])]

    def save(self):
        d = {"letto": self.room.bed, "uscita": self.room.exit,
             "oggetti": [{"nome": t.name, "box": t.box, "impronte": [np.round(r, 4).tolist() for r in t.refs]}
                         for t in self.taught]}
        tmp = DATA / "stanza.tmp"
        tmp.write_text(json.dumps(d))
        tmp.replace(DATA / "stanza.json")

    def teach(self, kind, box, name=""):
        box = tuple(min(1.0, max(0.0, float(v))) for v in box)
        if len(box) != 4 or box[2] - box[0] < 0.01 or box[3] - box[1] < 0.01:
            raise ValueError("riquadro troppo piccolo")
        if kind == "letto":
            self.room.bed = box
        elif kind == "uscita":
            self.room.exit = box
        elif kind == "oggetto":
            name = name.strip()[:40]
            if not name:
                raise ValueError("manca il nome")
            if name.lower() in ("letto", "porta", "uscita"):
                raise ValueError("per il letto e la porta scegli il tipo giusto nel menu")
            if self.gray is None:
                raise ValueError("nessuna immagine")
            ref = patch(self.gray, box)
            if ref is None:
                raise ValueError("zona senza dettagli, ripeti piu' grande")
            self.taught.append(Taught(name, box, [ref]))
        else:
            raise ValueError("tipo sconosciuto")
        self.save()

    def refresh(self, i):
        """Aggiunge l'aspetto attuale (per esempio di notte)."""
        ref = patch(self.gray, self.taught[i].box) if self.gray is not None else None
        if ref is None:
            raise ValueError("nessuna immagine utile")
        self.taught[i].refs = (self.taught[i].refs + [ref])[-MAX_REFS:]
        self.save()

    # --- analisi ----------------------------------------------------------
    def analyse(self, det, jpg, now):
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("immagine illeggibile")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        people, things = det.detect(img, self.opt["threshold"])
        real, known = [], []
        for p in people:
            name = explain_by_object(p, gray, self.taught)
            (known.append({"nome": name, "box": p.box}) if name else real.append(p))
        self.people.update([p.box for p in real], now)
        self.frame, self.gray = jpg, gray
        self.view = {"ok": True, "totale": self.room.count, "visibili": len(self.room.visible),
                     "ricordate": len(self.room.remembered),
                     "persone": [{"score": round(p.score, 2), "box": p.box} for p in real],
                     "nascoste": [t.box for t in self.room.remembered],
                     "scambiati": known,
                     "cose": [{"nome": o.label, "box": o.box} for o in things],
                     "ora": time.strftime("%H:%M:%S")}

    async def loop(self, det):
        url = self.opt["frigate_url"].rstrip("/")
        cam = self.opt["camera"]
        checked = 0.0
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as s:
            while True:
                start = time.monotonic()
                try:
                    if start - checked > 20:
                        # Con la camera ferma Frigate ridarebbe un'immagine vecchia.
                        async with s.get(f"{url}/api/stats") as r:
                            r.raise_for_status()
                            if not (await r.json())["cameras"][cam]["camera_fps"]:
                                raise RuntimeError("telecamera senza immagini")
                        checked = start
                    async with s.get(f"{url}/api/{cam}/latest.jpg", params={"h": "1080", "quality": "90"}) as r:
                        r.raise_for_status()
                        jpg = await r.read()
                    await asyncio.to_thread(self.analyse, det, jpg, start)
                    self.publish()
                except Exception as err:
                    # Mai dire "0 persone" quando in realta' non si vede.
                    checked = 0.0
                    self.view = {"ok": False, "errore": str(err) or type(err).__name__}
                    self.publish()
                    print("Errore:", repr(err))
                    await asyncio.sleep(5)
                await asyncio.sleep(max(0.05, self.opt["interval"] - (time.monotonic() - start)))

    # --- MQTT ---------------------------------------------------------------
    def connect(self, svc):
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="persone_confermate")
        if svc.get("username"):
            c.username_pw_set(svc["username"], svc.get("password"))
        if svc.get("ssl"):
            c.tls_set()
        c.will_set(f"{self.base}/stato", "offline", retain=True)
        c.on_connect = lambda *_: self.discovery(c)
        c.connect_async(svc["host"], int(svc["port"]))
        c.loop_start()
        self.mqtt = c

    def discovery(self, c):
        cam = self.opt["camera"]
        dev = {"identifiers": [f"persone_confermate_{cam}"], "name": f"Persone confermate {cam.replace('_', ' ')}"}
        common = {"availability_topic": f"{self.base}/stato", "device": dev,
                  "state_topic": f"{self.base}/dati", "json_attributes_topic": f"{self.base}/dati"}
        c.publish(f"homeassistant/sensor/persone_confermate_{cam}/config", json.dumps({
            **common, "name": "Numero", "unique_id": f"persone_confermate_{cam}",
            "value_template": "{{ value_json.totale }}", "state_class": "measurement",
            "unit_of_measurement": "persone", "icon": "mdi:account-check"}), retain=True)
        c.publish(f"homeassistant/binary_sensor/persone_confermate_{cam}/config", json.dumps({
            **common, "name": "Presenza", "unique_id": f"persone_confermate_{cam}_presenza",
            "value_template": "{{ 'ON' if value_json.totale > 0 else 'OFF' }}",
            "device_class": "occupancy"}), retain=True)
        c.publish(f"homeassistant/event/persone_confermate_{cam}_uscita/config", json.dumps({
            "name": "Uscita", "unique_id": f"persone_confermate_{cam}_uscita",
            "default_entity_id": f"event.uscita_{cam}", "icon": "mdi:exit-run",
            "availability_topic": f"{self.base}/stato", "device": dev,
            "state_topic": f"{self.base}/uscite", "event_types": ["uscita"]}), retain=True)
        for w in self.waves:
            c.publish(f"homeassistant/event/persone_confermate_saluto_{w}/config", json.dumps({
                "name": "Saluto", "unique_id": f"persone_confermate_saluto_{w}",
                "default_entity_id": f"event.saluto_{w}", "icon": "mdi:hand-wave",
                "state_topic": f"persone_confermate/saluti/{w}", "event_types": ["saluto"],
                "device": {"identifiers": [f"persone_confermate_saluti_{w}"],
                           "name": f"Saluti {w.replace('_', ' ')}"}}), retain=True)

        for w in self.names:
            c.publish(f"homeassistant/sensor/persone_confermate_nomi_{w}/config", json.dumps({
                "name": "Chi c'è", "unique_id": f"persone_confermate_nomi_{w}",
                "default_entity_id": f"sensor.persone_riconosciute_{w}", "icon": "mdi:account-question",
                "state_topic": f"persone_confermate/nomi/{w}", "value_template": "{{ value_json.testo }}",
                "json_attributes_topic": f"persone_confermate/nomi/{w}", "expire_after": 60,
                "device": {"identifiers": [f"persone_confermate_saluti_{w}"],
                           "name": f"Saluti {w.replace('_', ' ')}"}}), retain=True)

    def poses(self, cam):
        """Fuori dalla stanza contata si seguono le persone trovate per i saluti."""
        if cam == self.opt["camera"]:
            return None
        return lambda poses, w, h, now: self.names[cam].update(pose_boxes(poses, w, h), now)

    def named(self, cam, name):
        for c, n in self.names.items():
            if c != cam:
                n.forget(name)  # non puo' essere in due stanze

    def who(self, cam, data):
        if self.mqtt:
            self.mqtt.publish(f"persone_confermate/nomi/{cam}", json.dumps(data))

    def waved(self, cam, name, maybe, people):
        print("Saluto visto:", cam)
        if self.mqtt:
            self.mqtt.publish(f"persone_confermate/saluti/{cam}", json.dumps({
                "event_type": "saluto", "volto": name, "forse": maybe, "persone": people}))

    def publish(self):
        if not self.mqtt:
            return
        v = self.view
        if self.room.left > self.left:
            self.left = self.room.left
            print("Uscita dalla porta")
            self.mqtt.publish(f"{self.base}/uscite", json.dumps({"event_type": "uscita", "restano": self.room.count}))
        if v["ok"]:
            data = {k: v[k] for k in ("totale", "visibili", "ricordate")}
            data["oggetti_riconosciuti"] = sorted({o["nome"] for o in v["scambiati"]})
            self.mqtt.publish(f"{self.base}/dati", json.dumps(data), retain=True)
        self.mqtt.publish(f"{self.base}/stato", "online" if v["ok"] else "offline", retain=True)

    # --- pagina -------------------------------------------------------------
    def web(self):
        @web.middleware
        async def only_ingress(req, handler):
            if req.remote != INGRESS and not os.environ.get("DEV"):
                raise web.HTTPForbidden()
            try:
                return await handler(req)
            except (ValueError, KeyError, IndexError, TypeError) as err:
                return web.json_response({"errore": str(err)}, status=400)

        async def index(_):
            return web.FileResponse(Path(__file__).with_name("index.html"))

        async def image(_):
            if self.frame is None:
                raise web.HTTPNotFound()
            return web.Response(body=self.frame, content_type="image/jpeg", headers={"Cache-Control": "no-store"})

        async def moves(_):
            return web.json_response({c: list(t) for c, t in status_trace.items()})

        async def state(_):
            return web.json_response({**self.view, "saluti": self.waves,
                                      "nomi": {c: {k: v for k, v in f.items() if k != "viva"} for c, f in self.faces.items()},
                                      "letto": self.room.bed, "uscita": self.room.exit, "oggetti": [
                {"nome": t.name, "box": t.box, "aspetti": len(t.refs),
                 "visto": self.gray is not None and t.unchanged(self.gray)} for t in self.taught]})

        async def teach(req):
            d = await req.json()
            self.teach(d["tipo"], d["box"], d.get("nome", ""))
            return web.json_response({"ok": True})

        async def refresh(req):
            self.refresh(int(req.match_info["i"]))
            return web.json_response({"ok": True})

        async def delete(req):
            self.taught.pop(int(req.match_info["i"]))
            self.save()
            return web.json_response({"ok": True})

        app = web.Application(middlewares=[only_ingress])
        app.add_routes([web.get("/", index), web.get("/immagine", image), web.get("/stato", state),
                        web.get("/movimenti", moves),
                        web.post("/insegna", teach), web.post("/aspetto/{i}", refresh),
                        web.delete("/oggetto/{i}", delete)])
        return app


async def main():
    opt = json.loads((DATA / "options.json").read_text())
    app = App(opt)
    runner = web.AppRunner(app.web())
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", 8099).start()
    if token := os.environ.get("SUPERVISOR_TOKEN"):
        async with aiohttp.ClientSession(headers={"Authorization": f"Bearer {token}"}) as s:
            async with s.get("http://supervisor/services/mqtt") as r:
                r.raise_for_status()
                app.connect((await r.json())["data"])
    det = await asyncio.to_thread(Detector, MODEL, opt["device"])
    print("Modello pronto su", det.device)
    if not app.waves:
        return await app.loop(det)
    pose = await asyncio.to_thread(PoseModel, POSE, det.device)
    print("Saluti attivi su", ", ".join(app.waves))
    url = opt["frigate_url"].rstrip("/")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as s:
        await asyncio.gather(app.loop(det), *(
            watch(s, url, c, pose, app.waved, st, app.poses(c)) for c, st in app.waves.items()), *(
            remember(s, url, c, pose, app.names[c], app.faces[c], app.named, app.who) for c in app.names))


if __name__ == "__main__":
    asyncio.run(main())
