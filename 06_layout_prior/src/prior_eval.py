"""מדדים להשלמה, ושני baselines: בלי השלמה, ושליפת התוכנית הדומה ביותר מסט האימון.

מודדים רק את שכבת ההשלמה: מה שנוסף מחוץ למה שנראה, בתוך האזור שבו מותר להשלים
(השטח פחות מה שידוע שלם). לכל מחלקה, מצטברים על כל סט הבדיקה (micro):
  recall   - איזה חלק מהאמת החבויה הושלם
  precision- איזה חלק מההשלמה נכון (1 פחות חלק ההמצאה)
  iou      - חפיפה בין ההשלמה לאמת החבויה
  invented - איזה חלק מהשטח שבאמת ריק במחלקה הזו התמלא (כמו HAR)
"""

from __future__ import annotations

import numpy as np
import torch

from prior_data import CHANNELS


class CompletionScore:
    def __init__(self):
        k = len(CHANNELS)
        self.tp, self.fp, self.fn, self.empty = (np.zeros(k, dtype=np.int64) for _ in range(4))

    def add(self, pred: np.ndarray, target: np.ndarray, visible: np.ndarray, region: np.ndarray):
        """pred/target/visible: (4,G,G) bool; region: (G,G) bool."""
        r = region[None] & ~visible
        p, t = pred & r, target & r
        self.tp += (p & t).sum((1, 2))
        self.fp += (p & ~t).sum((1, 2))
        self.fn += (~p & t).sum((1, 2))
        self.empty += (r & ~t).sum((1, 2))

    def table(self) -> dict:
        out = {}
        for i, c in enumerate(CHANNELS):
            tp, fp, fn, em = (int(v[i]) for v in (self.tp, self.fp, self.fn, self.empty))
            out[c] = {
                "recall": tp / (tp + fn) if tp + fn else None,
                "precision": tp / (tp + fp) if tp + fp else None,
                "iou": tp / (tp + fp + fn) if tp + fp + fn else None,
                "invented": fp / em if em else None,
                "hidden_px": tp + fn,
            }
        return out


class NearestPlan:
    """שליפה: התוכנית המלאה מסט האימון (כולל 8 סימטריות) שהכי דומה לקלט.

    הדמיון, ועוד Dice של מסכת השטח כדי שגודל האתר יתאים:
      window  - Dice בין הקלט לבין המועמד בתוך החלון (שם הקלט שלם).
      dropout - מדד Tversky (alpha=0.3, beta=0.7): מועמד נענש קצת על עודף, כי חלק מהאלמנטים
                הוסתרו מהקלט, ויותר על פיקסלים גלויים שהוא לא מכסה.
    """

    def __init__(self, train_full: np.ndarray, train_area: np.ndarray, device: str = "cpu"):
        from prior_data import dihedral
        cands = np.concatenate([dihedral(train_full, k) for k in range(8)])     # (8N,4,G,G)
        areas = np.concatenate([dihedral(train_area, k) for k in range(8)])     # (8N,G,G)
        flat, aflat = cands.reshape(len(cands), -1), areas.reshape(len(areas), -1)
        self.full = torch.from_numpy(flat.astype(np.float16)).to(device)
        self.area = torch.from_numpy(aflat.astype(np.float16)).to(device)
        self.full_sum = torch.from_numpy(flat.sum(1).astype(np.float32)).to(device)
        self.area_sum = torch.from_numpy(aflat.sum(1).astype(np.float32)).to(device)
        self.cands = cands
        self.device = device

    @torch.no_grad()
    def __call__(self, visible: np.ndarray, known: np.ndarray, area: np.ndarray, mode: str) -> np.ndarray:
        v = torch.from_numpy(visible.reshape(-1).astype(np.float16)).to(self.device)
        inter = (self.full @ v).float()          # visible כבר אפס מחוץ לחלון
        vs = float(v.float().sum())
        if mode == "window":
            kn = torch.from_numpy(np.broadcast_to(known, visible.shape).reshape(-1).astype(np.float16)).to(self.device)
            csum = (self.full @ kn).float()      # פיקסלי המועמד בתוך החלון
            score = 2 * inter / (csum + vs + 1e-6)
        else:
            score = inter / (inter + 0.3 * (self.full_sum - inter) + 0.7 * (vs - inter) + 1e-6)
        a = torch.from_numpy(area.reshape(-1).astype(np.float16)).to(self.device)
        adice = 2 * (self.area @ a).float() / (self.area_sum + float(area.sum()) + 1e-6)
        best = int(torch.argmax(score + adice))
        return self.cands[best]
