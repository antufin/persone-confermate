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
