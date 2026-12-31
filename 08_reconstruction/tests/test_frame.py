import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from from_report import frame


def test_camera_sees_house_and_far_winepress():
    P = np.array([(65, 65, 0), (85, 85, 3.5), (36, 78, 0)], float)
    e, c = map(np.array, frame(P))
    f = (c - e) / np.linalg.norm(c - e)
    h = np.cross(f, [0, 0, 1])
    h /= np.linalg.norm(h)
    q = P - e
    assert (np.abs(q @ h / (q @ f)) < np.tan(np.radians(20))).all() and e[1] > 85 and np.linalg.norm(c - e) < 120
