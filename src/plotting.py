"""Figure writer for a toy illustration on synthetic data.

Uses matplotlib (Agg backend) when it is installed. If it is missing or fails,
a small pure standard library PNG writer draws a plainer version of the same
figure, so the demo still runs on a bare Python 3 with no installs.
"""

import struct
import zlib

W, H = 900, 600
STYLES = [("-", "o", "black"), ("--", "s", "white"), (":", "^", "black")]


def save_figure(path, panels, title):
    """Write the figure to path. Returns a short name of the backend used."""
    try:
        _save_matplotlib(path, panels, title)
        return "matplotlib"
    except Exception as err:  # matplotlib missing or broken, use the fallback
        _save_plain_png(path, panels, title)
        return "built in PNG writer (matplotlib unavailable, %s)" % type(err).__name__


def _save_matplotlib(path, panels, title):
    """Black and white friendly two panel figure, 900x600 px at dpi 120."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(panels), figsize=(7.5, 5.0), dpi=120)
    for ax, pan in zip(axes, panels):
        for k, (label, xs, ys) in enumerate(pan["series"]):
            ls, mk, face = STYLES[k % len(STYLES)]
            ax.plot(xs, ys, color="black", linestyle=ls, marker=mk, markersize=5,
                    markerfacecolor=face, label=label)
        ax.set_xticks(pan["xticks"][0])
        ax.set_xticklabels(pan["xticks"][1])
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel(pan["xlabel"], fontsize=8)
        ax.set_ylabel(pan["ylabel"], fontsize=8)
        ax.set_title(pan["title"], fontsize=9)
        ax.grid(True, color="0.85", linewidth=0.6)
        ax.legend(fontsize=7, frameon=False, loc="best")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=120)
    plt.close(fig)


# 3x5 bitmap font for the fallback figure, rows top to bottom, "1" = ink.
FONT = {
    "A": "010101111101101", "B": "110101110101110", "C": "011100100100011",
    "D": "110101101101110", "E": "111100110100111", "F": "111100110100100",
    "G": "011100101101011", "H": "101101111101101", "I": "111010010010111",
    "J": "001001001101010", "K": "101101110101101", "L": "100100100100111",
    "M": "101111111101101", "N": "110101101101101", "O": "010101101101010",
    "P": "110101110100100", "Q": "010101101110011", "R": "110101110101101",
    "S": "011100010001110", "T": "111010010010010", "U": "101101101101111",
    "V": "101101101101010", "W": "101101111111101", "X": "101101010101101",
    "Y": "101101010010010", "Z": "111001010100111",
    "0": "111101101101111", "1": "010110010010111", "2": "110001010100111",
    "3": "110001010001110", "4": "101101111001001", "5": "111100110001110",
    "6": "011100111101111", "7": "111001010010010", "8": "111101111101111",
    "9": "111101111001110", ".": "000000000000010", ",": "000000000010100",
    "/": "001001010100100", "-": "000000111000000", "(": "010100100100010",
    ")": "010001001001010",
}


def _put(px, x, y):
    """Set one pixel to black if it is inside the canvas."""
    if 0 <= x < W and 0 <= y < H:
        px[y * W + x] = 0


def _solid(n):
    return True


def _dashed(n):
    return (n // 7) % 2 == 0


def _dotted(n):
    return (n // 2) % 2 == 0


PATTERNS = [_solid, _dashed, _dotted]


def _line(px, x0, y0, x1, y1, pattern):
    """Bresenham line, two pixels thick, with an on and off pattern."""
    dx, dy = abs(x1 - x0), -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    n = 0
    while True:
        if pattern(n):
            _put(px, x0, y0)
            _put(px, x0, y0 + 1)
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy
        n += 1


def _text(px, x, y, s, scale):
    """Draw text in the 3x5 font (upper case only, unknown characters are blank)."""
    for ch in s.upper():
        bits = FONT.get(ch)
        if bits:
            for r in range(5):
                for c in range(3):
                    if bits[r * 3 + c] == "1":
                        for a in range(scale):
                            for b in range(scale):
                                _put(px, x + c * scale + a, y + r * scale + b)
        x += 4 * scale


def _marker(px, cx, cy, k):
    """Filled square, hollow square or plus sign, by series index."""
    for a in range(-3, 4):
        for b in range(-3, 4):
            edge = max(abs(a), abs(b)) == 3
            kind = k % 3
            if kind == 0 or (kind == 1 and edge) or (kind == 2 and (a == 0 or b == 0)):
                _put(px, cx + a, cy + b)


def _write_png(path, px):
    """Write an 8 bit grayscale PNG using only zlib and struct."""
    raw = b"".join(b"\x00" + bytes(px[y * W:(y + 1) * W]) for y in range(H))

    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", W, H, 8, 0, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", ihdr))
        f.write(chunk(b"IDAT", zlib.compress(raw, 9)))
        f.write(chunk(b"IEND", b""))


def _save_plain_png(path, panels, title):
    """Plain version of the same figure, drawn pixel by pixel (900x600)."""
    px = bytearray([255]) * (W * H)
    _text(px, 30, 24, title, 2)
    top, bottom, width, left0, gap = 110, 420, 360, 90, 80
    for i, pan in enumerate(panels):
        x0 = left0 + i * (width + gap)
        xs_all = [x for _, xs, _ in pan["series"] for x in xs] + list(pan["xticks"][0])
        lo, hi = min(xs_all), max(xs_all)
        span = float(hi - lo) or 1.0

        def to_px(x, y, x0=x0, lo=lo, span=span):
            y = min(max(y, 0.0), 1.02)
            return (int(round(x0 + 12 + (x - lo) / span * (width - 24))),
                    int(round(bottom - y / 1.02 * (bottom - top))))

        box = ((x0, top, x0 + width, top), (x0, bottom, x0 + width, bottom),
               (x0, top, x0, bottom), (x0 + width, top, x0 + width, bottom))
        for ax, ay, bx, by in box:
            _line(px, ax, ay, bx, by, _solid)
        for v, lab in ((0.0, "0"), (0.5, "0.5"), (1.0, "1")):
            _, py = to_px(lo, v)
            _line(px, x0 - 5, py, x0, py, _solid)
            _text(px, x0 - 10 - 8 * len(lab), py - 5, lab, 2)
        for x, lab in zip(pan["xticks"][0], pan["xticks"][1]):
            qx, _ = to_px(x, 0.0)
            _line(px, qx, bottom, qx, bottom + 5, _solid)
            _text(px, qx - 4 * len(lab), bottom + 10, lab, 2)
        _text(px, x0, top - 50, pan["title"], 2)
        _text(px, x0, top - 24, pan["ylabel"], 2)
        _text(px, x0, bottom + 32, pan["xlabel"], 2)
        for k, (label, xs, ys) in enumerate(pan["series"]):
            pts = [to_px(x, y) for x, y in zip(xs, ys)]
            pat = PATTERNS[k % len(PATTERNS)]
            for (ax, ay), (bx, by) in zip(pts, pts[1:]):
                _line(px, ax, ay, bx, by, pat)
            for qx, qy in pts:
                _marker(px, qx, qy, k)
            ly = bottom + 62 + 18 * k
            _line(px, x0, ly, x0 + 30, ly, pat)
            _marker(px, x0 + 15, ly, k)
            _text(px, x0 + 40, ly - 5, label, 2)
    _write_png(path, px)
