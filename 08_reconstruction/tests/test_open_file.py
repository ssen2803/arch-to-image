"""פתיחה של דו"חות: Word, ‏PDF וטקסט. ה-PDF נבנה כאן ביד, כדי לדעת בדיוק מה כתוב בו."""

import json, subprocess, sys, zipfile
from pathlib import Path
import pytest

R = Path(__file__).parents[1]
sys.path.insert(0, str(R / "src"))
import open_file as o

NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"'


def word(p, body):
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(
            "word/document.xml",
            f'<?xml version="1.0" encoding="UTF-8"?><w:document {NS}><w:body>{body}</w:body></w:document>',
        )
    return p


def make_pdf(p, pages):
    """pages: לכל עמוד רשימה של (x, y, גודל, טקסט) או ('image', x, y, w, h) או ('lines', n)."""
    esc = lambda t: t.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
    n = len(pages)
    O = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        4: b"<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceGray /BitsPerComponent 8 /Length 4 >>\nstream\n\x00\xff\xff\x00\nendstream",
    }
    O[2] = f"<< /Type /Pages /Count {n} /Kids [{' '.join(f'{5 + 2 * i} 0 R' for i in range(n))}] >>".encode()
    for i, L in enumerate(pages):
        c = []
        for q in L:
            if q[0] == "image":
                c.append(f"q {q[3]} 0 0 {q[4]} {q[1]} {q[2]} cm /I Do Q")
            elif q[0] == "lines":
                c += [f"{50 + k} 300 m {50 + k} 400 l S" for k in range(q[1])]
            else:
                c.append(f"BT /F {q[2]} Tf {q[0]} {q[1]} Td ({esc(q[3])}) Tj ET")
        s = "\n".join(c).encode("latin-1")
        O[5 + 2 * i] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents {6 + 2 * i} 0 R /Resources << /Font << /F 3 0 R >> /XObject << /I 4 0 R >> >> >>".encode()
        )
        O[6 + 2 * i] = f"<< /Length {len(s)} >>\nstream\n".encode() + s + b"\nendstream"
    b = b"%PDF-1.4\n"
    at = {}
    for k in sorted(O):
        at[k] = len(b)
        b += f"{k} 0 obj\n".encode() + O[k] + b"\nendobj\n"
    x = len(b)
    b += (
        f"xref\n0 {len(O) + 1}\n0000000000 65535 f \n".encode()
        + b"".join(f"{at[k]:010d} 00000 n \n".encode() for k in sorted(O))
        + f"trailer << /Size {len(O) + 1} /Root 1 0 R >>\nstartxref\n{x}\n%%EOF".encode()
    )
    p.write_bytes(b)
    return p


def body(lines, top=760):
    return [(60, top - 14 * i, 10, t) for i, t in enumerate(lines)]


TEXT = [
    "The building was exposed in Area A, on the northern slope of the hill, below the",
    "modern road. Its outer walls are built of large fieldstones and were preserved to a",
    "height of three courses. The building measures 12.0 x 9.5 m and had at least four rec-",
    "tangular rooms around a courtyard paved with flagstones.",
    "A press was found in Room 3.",
]


def test_word_file_keeps_the_order_and_skips_copies_and_deleted_text(tmp_path):
    p = lambda t: f"<w:p><w:r><w:t>{t}</w:t></w:r></w:p>"
    f = word(
        tmp_path / "a.docx",
        p("First paragraph.")
        + "<w:tbl><w:tr><w:tc>"
        + p("Room 1")
        + "</w:tc><w:tc>"
        + p("4.0 x 3.0 m")
        + '</w:tc></w:tr></w:tbl><w:p><w:r><w:t xml:space="preserve">The wall </w:t></w:r><w:del><w:r><w:delText>was</w:delText></w:r></w:del><w:r><w:t>is</w:t><w:tab/><w:t>wide.</w:t></w:r></w:p>'
        + '<w:p><w:r><mc:AlternateContent><mc:Choice Requires="wps"><w:txbxContent>'
        + p("Fig. 1. A box.")
        + "</w:txbxContent></mc:Choice><mc:Fallback><w:txbxContent>"
        + p("Fig. 1. A box.")
        + "</w:txbxContent></mc:Fallback></mc:AlternateContent></w:r><w:r><w:t>Last.</w:t></w:r></w:p>"
        + p("בניין ביזנטי."),
    )
    assert o.docx(f).split("\n") == [
        "First paragraph.",
        "Room 1",
        "4.0 x 3.0 m",
        "The wall is wide.",
        "Last.",
        "Fig. 1. A box.",
        "בניין ביזנטי.",
    ]


def test_a_word_file_that_unpacks_to_a_huge_one_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(o, "XML", 1000)
    with pytest.raises(ValueError):
        o.docx(word(tmp_path / "a.docx", "<w:p/>" * 1000))


def test_a_transparent_background_is_paper_and_a_phone_picture_is_turned():
    """קו שחור על רקע שקוף נשאר קו על לבן. צילום ששמור על צידו עם סימון כיוון מסתובב."""
    from PIL import Image

    im = Image.new("RGBA", (60, 40), (0, 0, 0, 0))
    im.paste((0, 0, 0, 255), (10, 10, 50, 14))
    f = o.flat(im)
    assert f.mode == "RGB" and f.getpixel((2, 2)) == (255, 255, 255) and f.getpixel((20, 12)) == (0, 0, 0)
    q = Image.new("RGB", (60, 40), "white")
    e = q.getexif()
    e[274] = 6
    import io

    b = io.BytesIO()
    q.save(b, "JPEG", exif=e)
    assert o.flat(Image.open(b)).size == (40, 60)


def test_pdf_text_is_joined_into_paragraphs(tmp_path):
    head, foot = (60, 805, 8, "Journal of Invented Excavations 12"), lambda n: (290, 30, 8, str(n))
    P = [
        [head, *body(TEXT), foot(1)],
        [
            head,
            *body(["The second season began in the spring."]),
            ("image", 60, 300, 400, 380),
            (60, 280, 9, "Fig. 2. The building, looking"),
            (60, 268, 9, "north, and its plan."),
            foot(2),
        ],
        [head, *body(["Coins of the sixth century were found on the floor."]), foot(3)],
    ]
    d = tmp_path / "out"
    d.mkdir()
    q = o.pdf(make_pdf(tmp_path / "a.pdf", P), d)
    L = q["text"].split("\n")
    assert (
        L[0].startswith("The building was exposed")
        and L[0].endswith("paved with flagstones.")
        and "four rectangular rooms" in L[0]
        and L[1] == "A press was found in Room 3."
        and "Journal" not in q["text"]
        and "\n2\n" not in q["text"]
    )
    assert (
        q["pages"] == 3
        and q["plan"] == 2
        and not q["scanned"]
        and q["pictures"][1] == [pytest.approx([60 / 595, 1 - 680 / 842, 460 / 595, 1 - 300 / 842], abs=0.01)]
        and q["pictures"][0] == []
        and all((d / f"t_{i}.png").exists() for i in (1, 2, 3))
    )
    from PIL import Image

    o.page(tmp_path / "a.pdf", d, 2)
    assert Image.open(d / "p_2.png").size == (2480, 3509) or abs(Image.open(d / "p_2.png").size[1] - 3508) <= 2


def test_scanned_pdf_is_recognised_and_a_plan_drawn_in_lines_too(tmp_path):
    q = o.pdf(make_pdf(tmp_path / "a.pdf", [[("image", 0, 0, 595, 842)]] * 2), tmp_path)
    assert q["scanned"] and q["text"] == "" and q["plan"] is None
    q = o.pdf(
        make_pdf(tmp_path / "b.pdf", [body(TEXT), [("lines", 200), (60, 280, 9, "Plan 1. The remains.")]]), tmp_path
    )
    assert q["plan"] == 2 and q["pictures"] == [[], []]


def test_a_drawing_is_preferred_to_a_photograph_and_a_scanned_title_page_is_not_a_plan(tmp_path):
    from PIL import Image, ImageDraw

    w = Image.new("RGB", (200, 300), "white")
    d = ImageDraw.Draw(w)
    [d.rectangle((20, 20 + 40 * i, 180, 24 + 40 * i), fill="black") for i in range(6)]
    assert o.drawn(w, [0, 0, 1, 1]) and not o.drawn(Image.new("RGB", (200, 300), (150, 120, 60)), [0, 0, 1, 1])
    q = o.pdf(
        make_pdf(
            tmp_path / "a.pdf",
            [
                [("image", 0, 0, 595, 842), (60, 700, 20, "Ancient Architecture")],
                [(60, 700, 10, "List of figures"), (60, 680, 10, "Fig. 1. Plan of the house")],
            ],
        ),
        tmp_path,
    )
    assert q["plan"] is None


@pytest.mark.parametrize(
    "seen, read",
    [
        ("('מ L244; 5.0 × 4.0) יחרזמ-ןופצה רדחה לא", "אל החדר הצפון-מזרחי (L244; 5.0 × 4.0 מ')"),
        ("רפחנ )L161) ול םורדמ", "מדרום לו (L161) נחפר"),
        (".(2 רויא) 'מ 9.4 × 12.5 ןה הנבמה תודימ", "מידות המבנה הן 12.5 × 9.4 מ' (איור 2)."),
        ("'מ 0.75 ובחור (W12) יברעמה ריקה", "הקיר המערבי (W12) רוחבו 0.75 מ'"),
        (".(םיכבדנ 3–2) 1.2 הבוגל", "לגובה 1.2 (2–3 נדבכים)."),
        ("25% ךרעב", "בערך 25%"),
        ("14-12 דומעב", "בעמוד 14-12"),
        ("Late Roman C הרדסהמ םילכ", "כלים מהסדרה Late Roman C"),
        ("ןושאר רדח (א", "א) חדר ראשון"),
        ('ח"ודה', 'הדו"ח'),
    ],
)
def test_a_hebrew_line_is_put_in_reading_order(seen, read):
    assert o.logical(seen) == read


def test_spaces_that_lie_on_a_letter_are_not_spaces():
    """כך Word שומר 'לסה"נ. שלם': אחרי הגרש ואחרי הנקודה יש רווח שיושב על האות השכנה, והרווח האמיתי הוא המרחק."""
    q = [
        (422, 429, "ס", 11),
        (415, 422, "ה", 11),
        (414.9, 418.2, " ", 11),
        (410.6, 414.8, '"', 11),
        (410.7, 414, " ", 11),
        (406.5, 410.7, "נ", 11),
        (403.1, 406.5, ".", 11),
        (394, 400, "ש", 11),
        (388, 394, "ל", 11),
        (381, 388, "ם", 11),
    ]
    assert o.line(q) == 'סה"נ. שלם'


class Page:
    """עמוד לבדיקה במקום הספרייה: כל שורה היא (טקסט כפי שהוא נראה, משמאל לימין, האם היא כתובה לאורך העמוד)."""

    def __init__(self, rows, code=lambda u: u):
        self.c = [
            (
                c,
                (10 * i, 100 - 20 * k, 10 * i + 10, 110 - 20 * k)
                if not up
                else (20 * k, 10 * i, 20 * k + 10, 10 * i + 10),
            )
            for k, (t, up) in enumerate(rows)
            for i, c in enumerate([*map(code, t), "\n"])
        ]

    raw = property(lambda self: self)

    def count_chars(self):
        return len(self.c)

    def get_charbox(self, i, loose=False):
        return self.c[i][1]


@pytest.fixture
def seen(monkeypatch):
    import pypdfium2.raw as raw

    monkeypatch.setattr(raw, "FPDFText_GetUnicode", lambda t, i: ord(t.c[i][0]))
    return lambda p: o.hebrew_page(p, "".join(c for c, _ in p.c)).strip().split("\n")


def test_old_hebrew_fonts_are_read(seen):
    assert seen(
        Page(
            [(".(L161) רדחה", False), ("4 רויא", False)],
            lambda u: bytes(u, "cp1255").decode("cp1252") if "א" <= u <= "ת" else u,
        )
    ) == ["החדר (L161).", "איור 4"]


def test_english_lines_and_text_along_the_page_keep_their_order(seen):
    assert seen(Page([("The room (L161) of the house", False), (".(L161) רדחה", False)])) == [
        "The room (L161) of the house",
        "החדר (L161).",
    ]  # עמוד דו-לשוני
    assert seen(Page([("החדר הגדול", True), (".(L161) רדחה", False)])) == ["החדר הגדול", "החדר (L161)."] and seen(
        Page([("Un café à Orléans", False)])
    ) == ["Un café à Orléans"]


def test_hebrew_pdf_from_a_browser_keeps_loci_numbers_and_brackets(tmp_path):
    q = o.pdf(R / "reports/demo_dig_he.pdf", tmp_path)
    T = " ".join(q["text"].split())
    assert (
        " ".join((R / "examples/dig_he/report_1.txt").read_text(encoding="utf-8").split()) in T
        and "12.5 × 9.4 מ' (איור 2). הקיר המערבי (W12) רוחבו 0.75 מ', והוא נשמר לגובה 1.2 מ' (2–3 נדבכים). בחצר (L105) נמצאה גת; קוטר הבור 1.8 מ'."
        in T
        and q["plan"] == 1
        and len(q["pictures"][0]) == 1
    )


def test_a_narrow_column_beside_a_figure_is_joined_too():
    full = "The church stands near the eastern wall of the town and was built of large basalt blocks."
    t = o.clean(
        [
            "\n".join(
                [full] * 12
                + [
                    "The arches rest upon",
                    "engaged columns on either",
                    "side of the apse.",
                    "Fig. 3. The apse",
                    "Room 1 Good",
                ]
            )
        ]
    )
    L = t.split("\n")
    assert "The arches rest upon engaged columns on either side of the apse." in t and L[-2:] == [
        "Fig. 3. The apse",
        "Room 1 Good",
    ]


def test_references_are_left_out_only_at_the_end():
    t = "The wall was built of stone. " * 20
    assert (
        o.books(t + "\nReferences\nSmith 1990.") == (t.rstrip(), True)
        and o.books("References\nare given below.\n" + t) == ("References\nare given below.\n" + t, False)
        and o.books(t + "\nהפניות\nכהן 1990")[1]
    )


@pytest.mark.parametrize("code", ["utf-8", "utf-8-sig", "utf-16", "cp1255"])
def test_text_files_in_common_encodings(tmp_path, code):
    t = "נחשף קיר של בניין ביזנטי."
    (tmp_path / "a.txt").write_bytes(t.encode(code))
    assert o.plain(tmp_path / "a.txt") == t


def test_it_runs_as_a_separate_process(tmp_path):
    f = make_pdf(tmp_path / "a.pdf", [body(TEXT)])
    go = lambda *a: (
        subprocess.run(
            [sys.executable, "-I", "-X", "utf8", str(R / "src/open_file.py"), *map(str, a)], capture_output=True
        ).returncode
    )
    assert (
        go(f, tmp_path) == 0
        and "flagstones" in json.loads((tmp_path / "text.json").read_text(encoding="utf-8"))["text"]
        and go(f, tmp_path, "--page", 1) == 0
        and (tmp_path / "p_1.png").exists()
    )
    (tmp_path / "b.pdf").write_bytes(b"not a pdf")
    assert go(tmp_path / "b.pdf", tmp_path) != 0


def test_the_example_pdf_gives_the_same_text_as_the_example(tmp_path):
    """PDF שנוצר בדפדפן, עם גופנים מוטמעים. הטקסט שלו הוא הטקסט של examples/dig, והתוכנית בעמוד 2."""
    q = o.pdf(R / "reports/demo_dig.pdf", tmp_path)
    assert (
        " ".join((R / "examples/dig/report_1.txt").read_text(encoding="utf-8").split()) in " ".join(q["text"].split())
        and q["plan"] == 2
        and len(q["pictures"][1]) == 1
        and q["cut"]
        and "Everything in this report" not in q["text"]
    )


def test_pictures_inside_a_word_file_can_be_chosen_as_the_plan(tmp_path):
    import io
    from PIL import Image

    def png(size, mode="L"):
        b = io.BytesIO()
        Image.new(mode, size, 0).save(b, "PNG")
        return b.getvalue()

    f = word(tmp_path / "a.docx", "<w:p><w:r><w:t>One wall.</w:t></w:r></w:p>")
    with zipfile.ZipFile(f, "a") as z:
        [
            z.writestr(f"word/media/{n}", b)
            for n, b in (
                ("image10.png", png((900, 600))),
                ("image2.png", png((700, 500), "RGBA")),
                ("image1.png", png((40, 40))),
                ("image3.emf", b"x"),
                ("image4.png", b"broken"),
            )
        ]
    q = o.media(f, tmp_path)
    assert (
        (q["shown"], q["plan"], q["unit"]) == (2, None, "picture")
        and Image.open(tmp_path / "p_1.png").size == (700, 500)
        and Image.open(tmp_path / "p_2.png").size == (900, 600)
        and Image.open(tmp_path / "p_1.png").getpixel((5, 5)) == (255, 255, 255)
        and Image.open(tmp_path / "t_2.png").size[0] == o.THUMB
    )
    assert o.media(word(tmp_path / "b.docx", "<w:p/>"), tmp_path) == {}
