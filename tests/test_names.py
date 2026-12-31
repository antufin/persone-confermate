import asyncio, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "persone_confermate/app"))
import aiohttp, cv2, numpy as np
from aiohttp import web
from aiohttp.test_utils import TestServer
from logic import Room
from names import RoomNames, pose_boxes, recognise, upright_face

BED, DOOR = (.36, .26, .82, .88), (.0, .7, .1, 1)
A, B = (.2, .2, .3, .6), (.6, .2, .7, .6)
def feed(n, boxes, t, sec=5):
    for _ in range(sec): t += 1; n.update(boxes, t)
    return t
def name(n, box, who, t, times=2, score=.95):
    i = n.at(((box[0]+box[2])/2, box[1]+.02))
    return [n.sight(i, who, score, t+k/10) for k in range(times)][-1]
def start(*pairs, bed=None):
    n = RoomNames(Room(bed, None)); t = feed(n, [b for b, _ in pairs], 0)
    for b, who in pairs:
        if who: name(n, b, who, t)
    return n, t
def test_name_needs_two_agreeing_looks():
    n, t = start((A, None))
    assert name(n, A, "Bruno", t, 1) == "" and n.summary()["nomi"] == []
    assert name(n, A, "Anna", t, 1) == "" and name(n, A, "Bruno", t, 1) == ""   # discordi
    assert name(n, A, "Bruno", t, 1) == "Bruno" and n.summary()["testo"] == "Bruno"
def test_weak_or_unknown_faces_do_not_count():
    n, t = start((A, None))
    assert name(n, A, "Bruno", t, 5, .7) == "" and name(n, A, "unknown", t, 5) == "" and name(n, A, "", t, 5) == ""
    assert n.summary()["testo"] == "1 senza nome"
def test_name_stays_for_hours_without_face():
    n, t = start((A, "Bruno"), (B, None)); t = feed(n, [A, B], t, 7200)
    assert n.summary()["testo"] == "Bruno, 1 senza nome"
def test_name_follows_who_moves():
    n, t = start((A, "Bruno"), (B, "Anna"))
    for x in np.linspace(.2, .45, 10): t = feed(n, [(x, .2, x+.1, .6), B], t, 1)
    assert n.names[n.at((.5, .3))] == "Bruno"
def test_name_goes_away_with_the_person():
    n, t = start((A, "Bruno")); t = feed(n, [], t, 30); assert n.summary()["testo"] == "nessuno"
    t = feed(n, [A], t); assert n.summary()["testo"] == "1 senza nome"
def test_someone_else_reappears_in_the_same_place():
    n, t = start((A, "Bruno")); t = feed(n, [], t, 8); t = feed(n, [A], t); assert n.summary()["nomi"] == []
def test_short_miss_keeps_the_name():
    n, t = start((A, "Bruno")); t = feed(n, [], t, 3); feed(n, [A], t); assert n.summary()["nomi"] == ["Bruno"]
def test_hidden_in_bed_keeps_the_name():
    b = (.5, .4, .65, .7); n, t = start((b, "Bruno"), bed=BED); t = feed(n, [], t, 120)
    assert n.summary()["nomi"] == ["Bruno"]; feed(n, [b], t); assert n.summary()["nomi"] == ["Bruno"]
def cross():
    n, t = start((A, "Bruno"), (B, "Anna"))
    for x in (.3, .4, .5, .57, .58): t = feed(n, [(x, .2, x+.1, .6), B], t, 1)
    return n, feed(n, [A if False else (.45, .2, .55, .6), B], t, 5)
def test_crossing_keeps_who_is_there_but_not_which():
    n, t = cross()
    assert n.names == {} and n.summary()["nomi"] == ["Anna", "Bruno"] and n.summary()["senza_nome"] == 0
def test_one_face_after_crossing_settles_both():
    n, t = cross(); name(n, (.45, .2, .55, .6), "Anna", t)
    assert n.names[n.at((.5, .3))] == "Anna" and n.names[n.at((.65, .3))] == "Bruno"
def test_one_leaves_after_crossing():
    n, t = cross(); t = feed(n, [B], t, 30); s = n.summary()
    assert s["nomi"] == [] and s["forse"] == ["Anna", "Bruno"] and s["senza_nome"] == 1
def test_stranger_crossing_does_not_steal_the_name():
    n, t = start((A, "Bruno"), (B, None))
    for x in (.3, .4, .5, .57): t = feed(n, [(x, .2, x+.1, .6), B], t, 1)
    t = feed(n, [(.45, .2, .55, .6), B], t, 3); assert n.summary()["testo"] == "Bruno, 1 senza nome"
    t = feed(n, [B], t, 30); assert n.summary()["nomi"] == [] and n.summary()["forse"] == ["Bruno"]
def test_contradiction_makes_it_uncertain():
    n, t = start((A, "Bruno")); name(n, A, "Anna", t, 1); assert n.summary()["nomi"] == []
    name(n, A, "Anna", t, 1); assert n.summary()["nomi"] == ["Anna"]
def test_same_name_only_once_and_in_one_room():
    n, t = start((A, "Bruno"), (B, "Bruno")); assert n.summary()["testo"] == "Bruno, 1 senza nome"
    n.forget("Bruno"); assert n.summary()["senza_nome"] == 2
def test_overlapping_people_get_no_face_guess():
    n, t = start(((.2, .2, .4, .6), None), ((.3, .2, .5, .6), None)); assert n.at((.35, .3)) is None
def test_pose_boxes():
    k = np.zeros((17, 3)); k[:7] = [(100+i, 50+i, .9) for i in range(7)]
    assert pose_boxes([k], 1000, 500) == [(.1, .1, .106, .112)] and pose_boxes([np.zeros((17, 3))], 1000, 500) == []
def test_recognise_asks_only_for_visible_faces():
    async def go():
        def person(x, eyes):
            k = np.zeros((17, 3)); k[:, 2] = .9; k[:, 0] = x; k[:, 1] = 500
            k[:5, :2] = [(x, 220), (x+10, 210), (x-10, 210), (x+22, 215), (x-22, 215)]; k[5, :2] = x+40, 300; k[6, :2] = x-40, 300
            k[1:3, 2] = eyes; return k
        P, asked = [person(400, .9), person(1400, .2)], []
        n = RoomNames(Room()); [n.update(pose_boxes([person(400, .9), person(1400, .9)], 1920, 1080), t) for t in range(5)]
        async def latest(_): return web.Response(body=cv2.imencode(".jpg", np.zeros((1080, 1920, 3), np.uint8))[1].tobytes())
        async def rec(req): await req.post(); asked.append(1); return web.json_response({"face_name": "Bruno", "score": .97})
        app = web.Application(); app.add_routes([web.get("/api/c/latest.jpg", latest), web.post("/api/faces/recognize", rec)])
        async with TestServer(app) as srv, aiohttp.ClientSession() as s:
            u = str(srv.make_url("")).rstrip("/")
            got = [await recognise(s, u, "c", lambda _: P, n, {}) for _ in range(3)]
        assert got == [[], ["Bruno"], []] and len(asked) == 2 and n.summary()["testo"] == "Bruno, 1 senza nome"
    asyncio.run(go())
def test_face_is_turned_upright():
    """Occhi rossi sopra, bocca verde sotto, comunque sia girata la testa."""
    for deg in (0, 60, 90, 180, -90, -135):
        a = np.radians(deg); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); c = np.array([500, 400])
        p = lambda x, y: c + R @ (x, y)
        k = np.zeros((17, 3)); k[:, 2] = .9
        k[:7, :2] = [p(0, 5), p(15, -10), p(-15, -10), p(30, -5), p(-30, -5), p(60, 80), p(-60, 80)]
        img = np.zeros((800, 1000, 3), np.uint8)
        for q, col in ((p(15, -10), (0, 0, 255)), (p(-15, -10), (0, 0, 255)), (p(0, 30), (0, 255, 0))):
            cv2.circle(img, tuple(int(round(v)) for v in q), 5, col, -1)
        f = upright_face(img, k); red = np.argwhere(f[..., 2] > 200); green = np.argwhere(f[..., 1] > 200)
        assert np.ptp(red[:, 1]) > 30 and np.ptp(red[:, 0]) < 15 and green[:, 0].mean() > red[:, 0].mean() + 30, deg
