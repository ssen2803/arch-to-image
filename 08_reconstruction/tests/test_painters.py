"""ההשוואה בין שני מודלי הציור: אותו קלט לשניהם, שופטים שלא יודעים מה מצייר כל תמונה, וכלל החלטה שלא נותן יתרון לחדש."""

import json, sys
from pathlib import Path
import numpy as np, pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import painters as P, scene as sc

ALL = [P.tag(v) for v in P.VIEWS + P.MORE]


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "O", tmp_path)
    for k in ALL:
        (tmp_path / k).mkdir()
        Image.new("RGB", (96, 64), (200, 190, 170)).save(tmp_path / k / "rgb.png")
        np.savez(
            tmp_path / k / "shot.npz",
            depth=np.ones((64, 96)),
            mat=np.full((64, 96), sc.WALL),
            normal=np.ones((64, 96, 3)),
        )
        P.write(tmp_path / k / "say.json", ["an ancient farm", "Byzantine"])
    return tmp_path


def test_the_freest_painting_that_keeps_the_building_is_chosen():
    K = {0.5: [0.98, 0.97], 0.6: [0.95, 0.91], 0.7: [0.97, 0.7]}
    assert P.choose(K) == 0.6 and P.choose({**K, 0.7: [0.92, 0.9]}) == 0.7
    bad = {s: [0.5, 0.5] for s in K}
    assert P.choose(bad) is None and P.choose(bad, low=0.5) == 0.5


def test_both_painters_get_the_same_picture_and_words(out, monkeypatch):
    import fidelity, paint_view

    got = {}
    monkeypatch.setattr(P, "painter", lambda who: who)
    monkeypatch.setattr(fidelity, "kept", lambda o, im, a: 0.95)
    monkeypatch.setattr(
        paint_view,
        "tiled",
        lambda p, im, Z, f, s, seed, scale, mat=None: (
            got.setdefault(p, []).append((im.tobytes(), Z.tobytes(), f(mat), s, seed)) or im
        ),
    )
    [P.base(w) for w in P.WHO]
    assert (
        got["sd15"] == got["xl"]
        and len(got["xl"]) == len(P.VIEWS) * len(P.STEPS)
        and "Byzantine limestone houses" in got["xl"][0][2]
    )
    P.base("xl")
    assert len(got["xl"]) == len(P.VIEWS) * len(P.STEPS)  # מה שצויר לא מצויר שוב


def test_a_judge_cannot_tell_which_painter_made_which_picture(out):
    for k in ALL:
        Image.new("RGB", (96, 64), "red").save(out / k / "sd15_whole.png")
        Image.new("RGB", (96, 64), "blue").save(out / k / "xl_whole.png")
    P.pairs()
    key = json.loads((out / "key.json").read_text(encoding="utf-8"))
    assert (
        len(key) == P.JUDGES * 6
        and all({q["A"], q["B"]} == set(P.WHO) for q in key.values())
        and 3 < sum(q["A"] == "xl" for q in key.values()) < 15
    )
    for j in range(1, P.JUDGES + 1):
        assert {f.name for f in (out / f"judge_{j}").iterdir()} == {
            f"{i}_{n}.jpg" for i in range(1, 7) for n in ("model", "A", "B")
        } and {key[f"{j}/{i}"]["view"] for i in range(1, 7)} == set(ALL)
        for i in range(1, 7):
            red = np.asarray(Image.open(out / f"judge_{j}/{i}_A.jpg"))[0, 0, 0] > 128
            assert red == (key[f"{j}/{i}"]["A"] == "sd15")


def test_the_new_painter_must_win_clearly():
    key = {f"{j}/{i}": dict(view=v, A="sd15", B="xl") for j in (1, 2, 3) for i, v in enumerate(ALL)}
    took = dict(sd15=[6.0] * 6, xl=[12.0] * 6)
    s = dict(sd15=0.5, xl=0.6)

    def go(n, changed=lambda k: "neither", **more):
        V = {k: dict(nicer="B" if i < n else "same", changed=changed(k)) for i, k in enumerate(key)}
        return P.verdict(key, V, **{"took": took, "strength": s, **more})

    assert go(12)["painter"] == "xl" and go(11)["painter"] == "sd15" and go(11)["nicer"] == dict(sd15=0, xl=11, same=7)
    assert (
        go(18, took=dict(took, xl=[12.0] * 5 + [15.1]))["painter"] == "sd15"
        and go(18, took=dict(took, xl=[12.0] * 5))["pass"]["P-1"] is False
        and go(18, strength=dict(sd15=0.5, xl=None))["painter"] == "sd15"
    )
    q = go(18, lambda k: "B" if k in ("1/0", "2/0") else "neither")
    assert q["changed_views"] == dict(sd15=0, xl=1) and q["painter"] == "sd15"
    q = go(18, lambda k: "B" if k == "1/0" else "neither")
    assert q["painter"] == "xl"  # רוב הקולות, ולא קול אחד


def test_the_right_file_is_loaded_when_two_have_the_same_name():
    """גם בשלב 03 יש fidelity.py. ב-29.12 הוא נטען במקום זה שכאן, והציור נעצר."""
    import subprocess

    r = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, 'src'); import paint_view, paint_xl; from fidelity import kept",
        ],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr[-300:]
