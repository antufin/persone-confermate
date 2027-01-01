import asyncio, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "persone_confermate/app"))
import aiohttp, cv2
import numpy as np
from aiohttp import web
from aiohttp.test_utils import TestServer
from waves import WaveLogic, decide, facing, identify, likely, watch

def pose(wx, wy, x=500):
    k = np.zeros((17, 3)); k[:, 2] = .9
    k[5], k[7], k[9] = (x+40, 300, .9), (x+50, 370, .9), (x+50, 440, .9)
    k[6], k[8], k[10] = (x-40, 300, .9), (x-80, 350, .9), (x-80+wx, 350+wy, .9)
    return k
def run(f, sec=4, fps=5, seed=0, loose=False):
    g, w = np.random.default_rng(seed), WaveLogic(loose); n = 0
    for i in range(int(sec*fps)):
        t = i/fps; k = f(t); k[:, :2] += g.normal(0, 1.5, (17, 2)); n += w.update([k], t)
    return n
def test_waves_at_normal_speeds():
    for hz in (.7, 1, 1.5, 2):
        assert run(lambda t: pose(30*np.sin(2*np.pi*hz*t+.4), -70)) == 1, hz
def test_not_waves():
    assert run(lambda t: pose(0, -70)) == 0                                  # mano ferma
    assert run(lambda t: pose(30*np.sin(6*t), 60)) == 0                      # mescola in basso
    assert run(lambda t: pose(0, 70-140*min(t, 1))) == 0                     # prende da un pensile
    assert run(lambda t: pose(5*np.sin(9*t), -70)) == 0                      # beve, telefona
    assert run(lambda t: pose(0, -70, 300+80*t)) == 0                        # cammina
def test_cooldown():
    assert run(lambda t: pose(30*np.sin(7*t), -70), sec=15) == 1
    assert run(lambda t: pose(30*np.sin(7*t), -70), sec=27) == 2

def seated(jitter, conf, seed, hand=(-10, -45), move=None, sec=60):
    """Seduto con la mano vicino al viso: i punti stimati tremano."""
    g, w, n = np.random.default_rng(seed), WaveLogic(), 0
    for i in range(sec*5):
        t = i/5; dx, dy = move(t) if move else (0, 0)
        k = pose(hand[0]+dx, hand[1]+dy); k[:, :2] += g.normal(0, jitter, (17, 2)); k[:, 2] = conf
        n += w.update([k], t)
    return n
def test_seated_jitter_is_not_a_wave():
    for s in range(15):
        assert seated(9, .55, s) == 0            # braccia mezze nascoste
        assert seated(5, .9, s, (-10, -65)) == 0 # ben visibili, mano al viso
def test_eating_and_talking():
    for s in range(8):
        assert seated(3, .9, s, (0, 0), lambda t: (12*np.sin(3*t), -35-35*np.sin(3*t))) == 0
        assert seated(3, .9, s, (0, -40), lambda t: (18*np.sin(5*t), 8*np.sin(4*t))) == 0

def far(size_noise, elbow, hz, seed, amp=45):
    """Lontano dal bordo dell'immagine, con misura del braccio che oscilla."""
    g, w, n = np.random.default_rng(seed), WaveLogic(), 0
    for i in range(25):
        t = i/5; s = np.sin(2*np.pi*hz*t+.4); k = pose(amp*s, -70, 1000)
        k[8, 0] += elbow*s; k[10, 0] += elbow*s
        k[[5, 6], 1] += g.normal(0, size_noise); k[:, :2] += g.normal(0, 1.5, (17, 2))
        n += w.update([k], t)
    return n
def test_wave_with_whole_arm():
    for seed in range(5):
        for hz in (.8, 1.2, 1.8):
            assert far(4, 25, hz, seed) == 1
            assert far(4, 0, hz, seed) == 1
def test_body_sway_with_raised_hand():
    for seed in range(5):
        assert far(4, 40, 1, seed, amp=0) == 0

def test_low_wave_is_explained_but_not_accepted():
    w, seen = WaveLogic(), []
    for i in range(25):
        w.missed = None
        assert not w.update([pose(45*np.sin(6*i/5), -20)], i/5)
        seen.append(w.missed)
    assert any(seen)

def test_wave_with_hand_at_shoulder_height():
    # gomito 50 px sotto la spalla: con -50 la mano e' alla sua altezza
    for s in range(8):
        for hz in (.8, 1.2, 1.8):
            assert seated(3, .9, s, (0, -48), lambda t: (28*np.sin(2*np.pi*hz*t), 0), sec=4) == 1, (s, hz)

def test_fast_small_wave():
    # polso che salta da un lato all'altro: ampiezza piccola, circa 2,3 volte al secondo
    for s in range(10):
        big = lambda k: np.concatenate([k[:, :2] * 1.5, k[:, 2:]], 1)
        g, w, n = np.random.default_rng(s), WaveLogic(), 0
        for i in range(25):
            t = i/5; k = big(pose(5 + 11*np.sin(2*np.pi*2.3*t + s), -68))
            k[:, :2] += g.normal(0, 1.5, (17, 2)); n += w.update([k], t)
        assert n == 1, s
def test_raised_still_hand_is_not_a_fast_wave():
    for s in range(10):
        assert seated(3, .95, s, (10, -70)) == 0

def test_clear_wave_is_seen_within_two_seconds():
    for s in range(10):
        g, w = np.random.default_rng(s), WaveLogic()
        for i in range(25):
            k = pose(28*(-1)**(i//2), -70); k[:, :2] += g.normal(0, 1.5, (17, 2))
            if w.update([k], i/5):
                break
        assert i/5 <= 2, (s, i)
def test_waver_is_the_person_who_waves():
    w = WaveLogic()
    for i in range(25):
        if w.update([pose(0, -70, 300), pose(28*(-1)**(i//2), -70, 900)], i/5):
            break
    assert w.waver[5, 0] > 800

def test_name_needs_certainty():
    assert decide([]) == "" and decide([("A", .7)]) == "" and decide([("A", .85)]) == ""
    assert decide([("A", .95)]) == "A" and decide([("A", .85), ("A", .82)]) == "A"
    assert decide([("A", .95), ("B", .9)]) == ""

def test_likely_name_waits_for_confirmation():
    votes = [("", 0), ("Anna", .84), ("unknown", .6)]
    assert decide(votes) == "" and likely(votes) == "Anna"
    assert likely([("A", .84), ("B", .85)]) == "" and likely([("unknown", .7), ("A", .79)]) == ""

def test_identify_asks_only_about_the_waver():
    """Due persone: a Frigate arriva solo il viso di chi ha salutato."""
    async def go():
        frame = np.zeros((1080, 1920, 3), np.uint8); frame[:, :960] = 60; frame[:, 960:] = 200
        def person(x):
            k = pose(0, -70, x); k[:5, :2] = [(x, 220), (x+10, 210), (x-10, 210), (x+22, 215), (x-22, 215)]
            return k
        got = []
        async def latest(_): return web.Response(body=cv2.imencode(".jpg", frame)[1].tobytes())
        async def recognise(req):
            f = (await req.post())["file"].file.read()
            got.append(cv2.imdecode(np.frombuffer(f, np.uint8), 1).mean())
            return web.json_response({"success": True, "face_name": "A", "score": .95})
        app = web.Application(); app.add_routes([web.get("/api/c/latest.jpg", latest), web.post("/api/faces/recognize", recognise)])
        async with TestServer(app) as srv, aiohttp.ClientSession() as s:
            k = person(1400); k[:, :2] *= 720/1080
            r = await identify(s, str(srv.make_url("")).rstrip("/"), "c", lambda _: [person(500), person(1400)], k, 720)
        assert r[0] == "A" and len(got) == 1 and got[0] > 190, (r, got)
    asyncio.run(go())

def test_facing_the_camera():
    for clear in (True, False):
        assert facing([("Bruno", .97)], clear) and facing([("", 0), ("Anna", .84)], clear)
        assert not facing([("unknown", .12), ("", 0), ("unknown", .05)], clear) and not facing([], clear)
    assert facing([("unknown", .6)], True) and not facing([("unknown", .6)], False)

def slow_wave(w):
    """Saluto ampio con tutto il braccio, una volta e mezza, poi la mano si ferma."""
    n = 0
    for i in range(20):
        t = i/5; s = np.cos(2*np.pi*.75*min(t, 2.2)); k = pose(55*s, -80); k[8, 0] += 25*s; k[10, 0] += 25*s
        n += w.update([k], t)
    return n
def test_slow_wave_needs_a_sure_face():
    assert slow_wave(WaveLogic()) == 0 and slow_wave(WaveLogic(loose=True)) == 1
def test_not_waves_even_when_loose():
    for f in (lambda t: pose(0, -70), lambda t: pose(30*np.sin(6*t), 60), lambda t: pose(0, 70-140*min(t, 1)),
              lambda t: pose(5*np.sin(9*t), -70), lambda t: pose(0, -70, 300+80*t)):
        assert run(f, loose=True) == 0

def greetings(score, status=200):
    """Una persona saluta per 7 secondi davanti a un finto Frigate."""
    async def go():
        t0, seen, st = asyncio.get_running_loop().time(), [], {}
        frame = cv2.imencode(".jpg", np.zeros((720, 1280, 3), np.uint8))[1].tobytes()
        def model(_):
            import time
            k = pose(30*np.sin(2*np.pi*1.2*time.monotonic()), -70); k[:5, :2] = (500, 250); k[1, 0] = 520
            return [k]
        async def latest(_): return web.Response(body=frame)
        async def recognise(_): return web.json_response({"face_name": "A" if score > .8 else "unknown", "score": score}, status=status)
        app = web.Application(); app.add_routes([web.get("/api/c/latest.jpg", latest), web.post("/api/faces/recognize", recognise)])
        async with TestServer(app) as srv, aiohttp.ClientSession() as s:
            try:
                await asyncio.wait_for(watch(s, str(srv.make_url("")).rstrip("/"), "c", model, lambda *a: seen.append(a), st), 7)
            except asyncio.TimeoutError:
                pass
        return seen, st
    return asyncio.run(go())
def test_greets_only_who_looks_at_the_camera():
    seen, st = greetings(.95)
    assert len(seen) == 1 and seen[0][1] == "A" and "ultimo_saluto" in st
    seen, st = greetings(.12)
    assert not seen and "ultimo_saluto" not in st and st["volti"][0]["saluto"] is False

def behind(k):
    """La stessa persona vista di schiena: destra e sinistra si scambiano."""
    k = k.copy(); k[[5, 6, 7, 8, 9, 10]] = k[[6, 5, 8, 7, 10, 9]]
    return k
def test_gestures_from_behind_are_not_waves():
    for loose in (False, True):
        for hz in (.7, 1, 1.5, 2, 2.3):
            f = lambda t: pose(30*np.sin(2*np.pi*hz*t+.4), -70)
            assert run(f, loose=loose) == 1, hz
            assert run(lambda t: behind(f(t)), sec=20, loose=loose) == 0, hz
def test_turning_round_to_wave_counts():
    f = lambda t: pose(30*np.sin(2*np.pi*1.2*t), -70)
    assert run(lambda t: behind(f(t)) if t < 5 else f(t), sec=9) == 1
def test_swapped_shoulders_in_a_few_frames_do_not_hide_a_wave():
    def f(t):
        k = pose(30*np.sin(2*np.pi*1.2*t), -70)
        if round(t*5) % 5 == 0: k[[5, 6]] = k[[6, 5]]
        return k
    assert run(f, sec=6) == 1
