"""על מעבד עם ליבות מהירות וליבות חסכוניות, Windows הריץ את לולאת האימון על החסכוניות, וכרטיס המסך עבד רק ב-44%.
כאן התהליך עובר לליבות המהירות (91%). תהליכי העזר שמכינים אצוות עוברים לחסכוניות, כדי לא להתחרות בו."""

import ctypes, sys


def cores():
    """(מסכת הליבות המהירות, מסכת כל השאר). כשכל הליבות זהות, שתי המסכות הן כל הליבות."""
    k = ctypes.WinDLL("kernel32")
    n = ctypes.c_ulong(0)
    k.GetSystemCpuSetInformation(None, 0, ctypes.byref(n), None, 0)
    b = ctypes.create_string_buffer(n.value)
    if not k.GetSystemCpuSetInformation(b, n, ctypes.byref(n), None, 0):
        return 0, 0
    c = [(b.raw[i + 14], b.raw[i + 18]) for i in range(0, n.value, int.from_bytes(b.raw[:4], "little"))]
    top = max(e for _, e in c)
    a = sum(1 << i for i, e in c if e == top)
    z = sum(1 << i for i, e in c if e < top)
    return a, z or a


def fast(helper=False):
    """קוראים פעם אחת בתחילת תהליך. לא עושה דבר במערכת אחרת או כשאין הבדל בין הליבות."""
    if sys.platform != "win32":
        return 0
    k = ctypes.WinDLL("kernel32")
    me = ctypes.c_void_p(-1)
    m = cores()[helper]
    if m:
        k.SetProcessAffinityMask(me, ctypes.c_size_t(m))
        s = (ctypes.c_uint32 * 3)(1, 1, 0)
        k.SetProcessInformation(me, 4, s, 12)  # 4: חיסכון באנרגיה, כאן כבוי
    return m
