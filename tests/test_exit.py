import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "persone_confermate/app"))
from logic import Room

BED, DOOR = (.36, .26, .82, .88), (.07, .84, .26, 1)
def at(x, y, w=.12, h=.45):
    return (x - w/2, y - h/2, x + w/2, y + h/2)
def play(path, others=(), sec=1.5, after=20):
    r, t = Room(BED, DOOR), 0
    for b in path:
        r.update([b, *others], t); t += sec
    for _ in range(after):
        r.update(list(others), t); t += sec
    return r
def test_leaving_through_the_door():
    r = play([at(.32, .35), at(.3, .4), at(.27, .5), at(.23, .6), at(.18, .75)])
    assert r.left == 1 and r.count == 0
def test_fast_walker_lost_one_step_before_the_door():
    r = play([at(.34, .25), at(.33, .28), at(.31, .35), at(.25, .5)])
    assert r.left == 1 and r.count == 0
def test_someone_stays():
    r = play([at(.32, .35), at(.3, .4), at(.27, .5), at(.23, .6), at(.18, .75)], others=[at(.6, .5)])
    assert r.left == 1 and r.count == 1
def test_not_exits():
    assert play([at(.6, .5)] * 6).left == 0                                     # nascosto a letto
    assert play([at(.9, .5)] * 6).left == 0                                     # sparito altrove
    assert play([at(.2, .5), at(.25, .4), at(.33, .3), at(.5, .3)]).left == 0   # si allontana dalla porta
    assert play([at(.18, .75), at(.23, .6), at(.3, .4), at(.33, .3)]).left == 0 # entra
    assert play([at(.24, .4)] * 6).left == 0                                    # fermo vicino, coperto
def test_short_miss_at_the_door_is_not_an_exit():
    r = Room(BED, DOOR); b = at(.18, .75)
    for i, seen in enumerate([1, 1, 1, 1, 0, 0, 1, 1, 0, 1]):
        r.update([b] if seen else [], i * 1.5)
    assert r.left == 0 and r.count == 1
def test_exit_not_taught():
    r = Room(BED, None)
    for i in range(20):
        r.update([at(.18, .75)] if i < 5 else [], i * 1.5)
    assert r.left == 0
