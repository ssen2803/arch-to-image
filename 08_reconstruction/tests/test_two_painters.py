"""שני מודלי הציור: אחד אחד על הכרטיס, ומי מצייר מה."""

import sys, types
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import paint_view as pv


def test_only_one_painter_is_loaded_at_a_time(monkeypatch):
    import paint

    made = []
    alive = lambda: [q for q in made if q() is not None]
    import weakref

    class Pipe:
        pass

    def pipe(who):
        def f():
            assert not alive(), "שני מודלים טעונים יחד"
            p = Pipe()
            p.who = who
            made.append(weakref.ref(p))
            return p

        return f

    monkeypatch.setattr(paint, "pipe", pipe("sd15"))
    monkeypatch.setitem(sys.modules, "paint_xl", types.SimpleNamespace(pipe=pipe("xl")))
    P = pv.Painters()
    assert (
        [P.get(w).who for w in ("xl", "sd15", "sd15", "xl")] == ["xl", "sd15", "sd15", "xl"]
        and len(made) == 3
        and len(alive()) == 1
    )


def test_the_choice_is_one_of_the_two():
    assert pv.PAINTER in ("sd15", "xl") and 0.3 <= pv.STRENGTH <= 0.7
