import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "persone_confermate/app"))
import numpy as np
from waves import WaveLogic

def pose(wx, wy, x=500):
    k = np.zeros((17, 3)); k[:, 2] = .9
    k[5], k[7], k[9] = (x+40, 300, .9), (x+50, 370, .9), (x+50, 440, .9)
    k[6], k[8], k[10] = (x-40, 300, .9), (x-80, 350, .9), (x-80+wx, 350+wy, .9)
    return k
def run(f, sec=4, fps=5, seed=0):
    g, w = np.random.default_rng(seed), WaveLogic(); n = 0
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
