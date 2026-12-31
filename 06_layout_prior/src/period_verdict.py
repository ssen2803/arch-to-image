"""הפסיקה של results/period_v1/criteria.md, מתוך שני קובצי results.json."""

import json
from pathlib import Path
import numpy as np

O = Path(__file__).resolve().parents[1] / "results/period_v1"


def per(rows, key):
    d = {}
    [d.setdefault(r["id"], []).append(r[key]) for r in rows if r.get(key) is not None]
    return {k: float(np.mean(v)) for k, v in d.items()}


def main():
    A, B = (json.loads((O / a / "results.json").read_text(encoding="utf-8")) for a in ("period", "generic"))
    rng = np.random.default_rng(0)
    out = {"steps": [A["steps"], B["steps"]]}

    def diff(s, k):
        a, b = per(A["rows"][s], k), per(B["rows"][s], k)
        ks = sorted(set(a) & set(b))
        d = np.array([a[i] - b[i] for i in ks])
        bs = d[rng.integers(len(d), size=(10000, len(d)))].mean(1)
        return dict(
            period=np.mean([a[i] for i in ks]),
            generic=np.mean([b[i] for i in ks]),
            diff=d.mean(),
            lo=np.quantile(bs, 0.05),
            hi=np.quantile(bs, 0.95),
            n=len(ks),
            wins=int((d > 0).sum()),
        )

    p1, p2, p4 = diff("shivta_hold", "f1"), diff("umm_el_jimal", "f1"), diff("shivta_hold", "court_iou")
    p3 = float(np.mean(list(per(A["rows"]["shivta_hold"], "agree_prec").values())))
    out.update(
        P1=dict(p1, ok=bool(p1["diff"] >= 0.03 and p1["lo"] > 0)),
        P2=dict(p2, ok=bool(p2["diff"] > 0)),
        P3=dict(value=p3, ok=p3 >= 0.70),
        P4=dict(p4, ok=bool(p4["diff"] > 0)),
    )
    out["VERDICT"] = out["P1"]["ok"] and out["P2"]["ok"]
    s = json.dumps(out, indent=1, default=float)
    (O / "verdict.json").write_text(s, encoding="utf-8")
    print(s)


if __name__ == "__main__":
    main()
