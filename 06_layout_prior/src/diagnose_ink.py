"""כמה קיר יש בנתונים וכמה המודל מצייר: בודק אם multi מצייר יותר מדי קירות, ואם זה בא מאחד המקורות."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from multi_data import pool
from period_data import shivta, tiles
X, Y, _ = pool(300, 0)
for y, n in ((1, 'roman'), (2, 'byz'), (3, 'islamic'), (0, 'generic')):
    A = X[Y == y]; print(n, 'wall/region', round(float((A[:, 0].sum((1, 2)) / A[:, 1].sum((1, 2))).mean()), 3), 'region m2', round(float(A[:, 1].sum((1, 2)).mean()) / 16), 'wall outside region', round(float((A[:, 0] & ~A[:, 1]).mean()), 5))
A = shivta(True)[0]; print('shivta', round(float((A[:, 0].sum((1, 2)) / A[:, 1].sum((1, 2))).mean()), 3))
