"""התיאור של המבחן הראשי מחושב מהזרועות שרצו. מודל השפה צריך Ollama, ובלעדיו שאר הפקודות ממשיכות."""

import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def test_a_method_that_did_not_run_is_left_out(tmp_path, monkeypatch):
    import describe_dig as B, eval_dig as E

    t = np.zeros((3, 128, 128), bool)
    t[0, 40:80, 40:42] = t[0, 40:80, 78:80] = t[0, 40:42, 40:80] = t[0, 78:80, 40:80] = True
    t[1, 40:80, 40:80] = True
    c = np.stack([t[0] & (np.arange(128) < 60), np.broadcast_to(np.arange(128) < 60, (128, 128)), t[0] & False])
    S = [("a", 1), ("b", 2), ("c", 3), ("d", 4)]
    monkeypatch.setattr(E, "W", tmp_path)
    monkeypatch.setattr(E, "O", tmp_path)
    monkeypatch.setattr(E.G, "SITES", [s for s, _ in S])
    monkeypatch.setattr(E, "sites", lambda: ((s, g, t[None], ["1"], [(0, c)] * 3, None) for s, g in S))
    for s, _ in S:
        for a, p in (("extend", c), ("regress", t)):
            np.savez(tmp_path / f"{a}_{s}.npz", P=np.packbits(np.stack([p[None]] * 3), axis=-1))
    np.savez(tmp_path / "llm_a.npz", P=np.packbits(np.stack([t[None]] * 3), axis=-1))  # התחיל, ולא סיים את כל האתרים
    assert E.ran() == ["extend", "regress"]
    B.main()
    o = json.loads((tmp_path / "describe.json").read_text())
    assert list(o) == ["truth", "extend", "regress"]
    assert o["truth"]["f1"] == o["regress"]["f1"] == 1 and o["extend"]["recall"] < 0.5
