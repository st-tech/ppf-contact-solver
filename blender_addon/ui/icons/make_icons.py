# File: make_icons.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Draws the Tailor icon set procedurally into ``png/``.

Run ``python3 make_icons.py`` (needs Pillow; the add-on does not) to rewrite
``png/<name>.png`` (64 px) and ``png/<name>@32.png`` (32 px, drawn at that size
so strokes stay crisp). ``--sheet <file>`` writes a contact sheet on dark and
light backgrounds at 1x and 2x. ``--out <dir>`` writes elsewhere (the test uses
it to check the committed PNGs are the generator's output).

Style: bold strokes with round caps on a 64-unit grid, one dark outline around
every glyph so it reads on dark and light themes, palette A orange, B blue,
neutral grey, and green, amber and red for status.
"""

import argparse
import math
import os

from PIL import Image, ImageDraw

ICON_DIR = os.path.dirname(os.path.abspath(__file__))

NAMES = (
    "tailor_mode", "sew", "seam", "run_a", "run_b", "reverse", "swap",
    "notch", "notch_auto", "ease_uniform", "ease_middle", "ease_start",
    "ease_end", "stride", "find_seams", "bring_together", "undo", "clear",
    "leave", "tie", "gap_close", "gap_far", "warn", "ok", "eye_on", "eye_off",
    "trash", "select", "rename", "rebuild", "firm_edge", "fasten", "fasten_bend", "topstitch", "bar_tack", "buttonhole", "turned_edge", "allowance", "tack", "piece", "pair", "ease_matched",
    "ease_ok", "ease_heavy", "ease_mismatch", "group_add", "help", "finished",
    "fold", "fold_flip", "fold_pose", "pleat", "make_cloth", "make_body", "fabric", "check", "arrange", "weld", "weld_closed", "bend_one", "hold", "slides",
    "start_here", "first_start", "sew_first",
)

A = (242, 140, 40)
B = (43, 168, 224)
N = (208, 212, 216)
W = (250, 251, 252)
DARK = (27, 31, 36)
GOOD = (76, 196, 104)
WARN = (242, 180, 49)
BAD = (229, 72, 77)
HELD = (184, 128, 255)
MUTE = (120, 128, 138)

SS = 8
OUTLINE = 1.7


class Glyph:
    """Collects primitives in 64-unit coordinates; draws outlines, then fills."""

    def __init__(self):
        self.ops = []

    def line(self, pts, col, w=4.0):
        self.ops.append(("line", list(pts), col, w))

    def poly(self, pts, col):
        self.ops.append(("poly", list(pts), col, 0))

    def disc(self, c, r, col):
        self.ops.append(("disc", c, col, r))

    def ring(self, c, r, col, w=4.0):
        self.ops.append(("ring", c, col, (r, w)))

    def rect(self, x0, y0, x1, y1, col, r=4.0):
        self.ops.append(("rect", (x0, y0, x1, y1), col, r))

    def arrow(self, p0, p1, col, w=4.0, head=9.0):
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        d = math.hypot(dx, dy)
        ux, uy = dx / d, dy / d
        base = (p1[0] - ux * head, p1[1] - uy * head)
        self.line([p0, base], col, w)
        nx, ny = -uy, ux
        k = head * 0.75
        self.poly([p1, (base[0] + nx * k, base[1] + ny * k),
                   (base[0] - nx * k, base[1] - ny * k)], col)

    def letter(self, ch, c, col, h=14.0, w=3.2):
        x, y = c[0] - h * 0.3, c[1] - h / 2
        s = h / 10.0
        if ch == "A":
            paths = [[(0, 10), (5, 0), (10, 10)], [(2.2, 6.5), (7.8, 6.5)]]
        else:
            paths = [[(0, 0), (0, 10)],
                     [(0, 0), (6, 0), (8, 1.8), (8, 3.4), (6, 5), (0, 5)],
                     [(6, 5), (8.4, 6.6), (8.4, 8.4), (6, 10), (0, 10)]]
        for p in paths:
            self.line([(x + a * s * 0.8, y + b * s) for a, b in p], col, w)

    def render(self, size):
        scale = size * SS / 64.0
        im = Image.new("RGBA", (size * SS, size * SS), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)

        def P(p):
            return (p[0] * scale, p[1] * scale)

        def stroke(pts, col, w):
            pts = [P(p) for p in pts]
            wd = max(1, round(w * scale))
            d.line(pts, fill=col, width=wd, joint="curve")
            for p in pts:
                r = wd / 2.0
                d.ellipse((p[0] - r, p[1] - r, p[0] + r, p[1] + r), fill=col)

        for outline in (True, False):
            grow = OUTLINE * 2 if outline else 0
            for kind, g, col, v in self.ops:
                color = (*(DARK if outline else col), 255)
                if kind == "line":
                    stroke(g, color, v + grow)
                elif kind == "poly":
                    d.polygon([P(p) for p in g], fill=color)
                    if outline:
                        stroke(g + [g[0]], color, grow)
                elif kind == "disc":
                    r = (v + grow / 2) * scale
                    c = P(g)
                    d.ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), fill=color)
                elif kind == "ring":
                    r, w = v
                    c = P(g)
                    ro = (r + (w + grow) / 2) * scale
                    d.ellipse((c[0] - ro, c[1] - ro, c[0] + ro, c[1] + ro),
                              outline=color, width=max(1, round((w + grow) * scale)))
                elif kind == "rect":
                    x0, y0, x1, y1 = g
                    e = grow / 2
                    d.rounded_rectangle(
                        (P((x0 - e, y0 - e)), P((x1 + e, y1 + e))),
                        radius=(v + e) * scale, fill=color)
        return im.resize((size, size), Image.LANCZOS)


def bez(p0, p1, p2, p3, n=16):
    out = []
    for i in range(n + 1):
        t = i / n
        u = 1 - t
        out.append((u**3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t**3 * p3[0],
                    u**3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t**3 * p3[1]))
    return out


def arc(c, r, a0, a1, n=24):
    """Points of an arc, degrees, y down, angle measured clockwise on screen."""
    return [(c[0] + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
             c[1] + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def pleats(g, xs, y, col, h=13.0, hw=4.6, w=3.8):
    for x in xs:
        g.line([(x - hw, y), (x, y - h), (x + hw, y)], col, w)


def ease(xs, tone=A):
    g = Glyph()
    g.line([(6, 48), (58, 48)], B, 4.6)
    g.line([(6, 28), (58, 28)], N, 4.6)
    pleats(g, xs, 28, tone)
    return g


def graded(heights, tone=A):
    """Pleats whose heights follow ``heights``: where the ease gathers."""
    g = Glyph()
    g.line([(6, 50), (58, 50)], B, 4.6)
    g.line([(6, 30), (58, 30)], N, 4.6)
    xs = [10 + i * (44.0 / (len(heights) - 1)) for i in range(len(heights))]
    for x, h in zip(xs, heights):
        if h > 0:
            pleats(g, [x], 30, tone, h=h, hw=4.2)
    return g


def plus(g):
    """The green badge of a button that adds something."""
    g.disc((49, 48), 13, GOOD)
    g.line([(49, 41), (49, 55)], W, 4.6)
    g.line([(42, 48), (56, 48)], W, 4.6)


def drawn(name):
    g = Glyph()
    if name == "tailor_mode":
        g.line(bez((14, 44), (6, 30), (24, 26), (34, 38), 16) + bez((34, 38), (42, 48), (54, 42), (52, 30), 16)[1:], A, 3.6)
        g.line([(10, 54), (46, 10)], N, 4.6)
        g.ring((43, 14), 2.6, DARK, 2.4)
        g.disc((44, 13), 1.6, N)
        g.poly([(6, 58), (10, 50), (14, 54)], N)
    elif name == "sew":
        g.line([(10, 6), (10, 46)], A, 5)
        g.line([(54, 6), (54, 46)], B, 5)
        g.line([(10, 10), (54, 22), (10, 34), (54, 46)], W, 3.4)
        for y in (10, 34):
            g.disc((10, y), 3.2, W)
        for y in (22, 46):
            g.disc((54, y), 3.2, W)
        g.line(bez((54, 46), (50, 62), (22, 62), (24, 52), 14) + bez((24, 52), (26, 46), (34, 48), (32, 54), 10)[1:], W, 3.4)
    elif name == "seam":
        g.line([(6, 14), (58, 14)], A, 3.4)
        g.line([(6, 50), (58, 50)], B, 3.4)
        g.line([(10, 17), (21, 47), (32, 17), (43, 47), (54, 17)], N, 3.6)
    elif name in ("run_a", "run_b"):
        col, ch = (A, "A") if name == "run_a" else (B, "B")
        g.line([(6, 52), (16, 40), (30, 46), (42, 32)], col, 5)
        for p in ((6, 52), (16, 40), (30, 46), (42, 32)):
            g.disc(p, 3.6, W)
        g.disc((44, 18), 14, col)
        g.letter(ch, (44, 18), DARK, 15, 3.4)
    elif name == "reverse":
        g.line([(14, 50), (14, 30)] + arc((30, 30), 16, 180, 360, 20) + [(46, 36)], N, 5)
        g.arrow((46, 30), (46, 54), N, 5, 11)
        g.disc((14, 50), 4.5, A)
    elif name == "swap":
        g.arrow((8, 22), (56, 22), A, 6, 13)
        g.arrow((56, 44), (8, 44), B, 6, 13)
    elif name in ("notch", "notch_auto"):
        g.line([(6, 42), (22, 42)], N, 5)
        g.line([(42, 42), (58, 42)], N, 5)
        g.poly([(20, 42), (32, 16), (44, 42)], W)
        g.line([(22, 42), (42, 42)], N, 5)
        if name == "notch_auto":
            c = (49, 14)
            g.poly([(c[0], c[1] - 10), (c[0] + 3, c[1] - 3), (c[0] + 10, c[1]),
                    (c[0] + 3, c[1] + 3), (c[0], c[1] + 10), (c[0] - 3, c[1] + 3),
                    (c[0] - 10, c[1]), (c[0] - 3, c[1] - 3)], WARN)
    elif name == "ease_uniform":
        g = ease((14, 26, 38, 50))
    elif name == "ease_middle":
        g = ease((24, 32, 40))
    elif name == "ease_start":
        g = graded((22, 17, 12, 7, 0))
    elif name == "ease_end":
        g = graded((0, 7, 12, 17, 22))
    elif name == "stride":
        for x in (8, 24, 40):
            g.line([(x, 20), (x + 10, 20)], N, 5)
        g.line([(8, 46), (56, 46)], A, 3.4)
        g.line([(8, 38), (8, 54)], A, 3.4)
        g.line([(56, 38), (56, 54)], A, 3.4)
        g.arrow((32, 46), (56, 46), A, 3.4, 8)
        g.arrow((32, 46), (8, 46), A, 3.4, 8)
    elif name == "check":
        g.line([(38, 38), (57, 57)], N, 7)
        g.ring((27, 27), 19, N, 5)
        g.line([(18, 28), (25, 35), (37, 20)], GOOD, 6)
    elif name == "find_seams":
        g.line([(36, 36), (56, 56)], N, 7)
        g.ring((26, 26), 17, N, 5)
        g.line([(14, 29), (20, 21), (26, 29), (32, 21), (38, 29)], A, 3.2)
    elif name == "finished":
        g.poly([(22, 8), (42, 8), (58, 20), (50, 32), (46, 28), (46, 56), (18, 56), (18, 28), (14, 32), (6, 20)], B)
        g.poly([(24, 8), (40, 8), (32, 24)], W)
        g.line([(32, 26), (32, 54)], A, 4)
    elif name in ("fold", "fold_flip", "fold_pose"):
        # A lies flat, B turns up about the seam between them.
        seam = (28, 46)
        g.line([(5, 46), seam], A, 6)
        if name == "fold":
            g.line([seam, (44, 14)], B, 6)
            g.line(arc(seam, 26, 0, -38), W, 3.6)
            g.poly([(43, 21), (56, 27), (45, 35)], W)
        elif name == "fold_flip":
            seam = (28, 32)
            g = Glyph()
            g.line([(4, 32), seam], A, 6)
            g.line([seam, (40, 9)], B, 5)
            g.line([seam, (40, 55)], MUTE, 5)
            g.arrow((54, 32), (54, 13), W, 4, 9)
            g.arrow((54, 32), (54, 51), W, 4, 9)
        else:
            g.line([seam, (40, 14)], B, 6)
            g.line(arc((28, 46), 17, 0, -58), N, 3.4)
            g.poly([(46, 38), (46, 60), (62, 49)], WARN)
        g.disc(seam, 3.6, W)
    elif name == "pleat":
        # A band, and below it cloth that runs forward, back and forward.
        g.line([(4, 14), (60, 14)], B, 6)
        g.line([(6, 30), (44, 30), (22, 42), (58, 42)], A, 5)
        g.line([(18, 45), (18, 56)], MUTE, 4)
        g.line([(48, 45), (48, 56)], MUTE, 4)
    elif name == "bring_together":
        g.rect(4, 14, 22, 50, A, 4)
        g.rect(42, 14, 60, 50, B, 4)
        g.arrow((24, 32), (32, 32), W, 4, 8)
        g.arrow((40, 32), (32, 32), W, 4, 8)
    elif name == "arrange":
        g.disc((32, 32), 9, N)
        g.line(arc((32, 32), 22, 115, 245, 24), A, 8)
        g.line(arc((32, 32), 22, -65, 65, 24), B, 8)
    elif name == "undo":
        g.line(arc((34, 36), 18, 200, 450, 28), N, 6)
        g.poly([(8, 14), (10, 36), (30, 28)], N)
    elif name == "clear":
        g.line([(14, 14), (50, 50)], BAD, 7)
        g.line([(50, 14), (14, 50)], BAD, 7)
    elif name == "leave":
        g.line([(30, 8), (10, 8), (10, 56), (30, 56)], N, 5)
        g.arrow((24, 32), (56, 32), A, 6, 13)
    elif name == "tie":
        g.disc((8, 32), 4.5, A)
        g.disc((56, 32), 4.5, B)
        g.line([(12, 32), (52, 32)], N, 3.6)
        g.line([(22, 20), (42, 44)], W, 5)
        g.line([(42, 20), (22, 44)], W, 5)
    elif name == "gap_close":
        g.rect(4, 14, 38, 50, BAD, 5)
        g.rect(26, 14, 60, 50, BAD, 5)
        g.rect(26, 14, 38, 50, (142, 40, 46), 0)
    elif name == "gap_far":
        g.rect(2, 16, 20, 48, WARN, 4)
        g.rect(44, 16, 62, 48, WARN, 4)
        g.arrow((32, 32), (40, 32), N, 3.4, 7)
        g.arrow((32, 32), (24, 32), N, 3.4, 7)
    elif name == "warn":
        g.poly([(32, 6), (60, 54), (4, 54)], WARN)
        g.line([(32, 22), (32, 38)], DARK, 5.4)
        g.disc((32, 47), 3.2, DARK)
    elif name == "ok":
        g.disc((32, 32), 25, GOOD)
        g.line([(20, 33), (29, 43), (45, 22)], W, 6)
    elif name in ("eye_on", "eye_off"):
        lens = bez((4, 32), (16, 12), (48, 12), (60, 32)) + bez((60, 32), (48, 52), (16, 52), (4, 32))[1:]
        g.line(lens, N, 4.4)
        g.disc((32, 32), 9, N if name == "eye_on" else MUTE)
        g.disc((32, 32), 4, DARK)
        if name == "eye_off":
            g.line([(10, 56), (54, 8)], BAD, 6)
    elif name == "trash":
        g.line([(8, 16), (56, 16)], N, 5)
        g.line([(24, 16), (24, 9), (40, 9), (40, 16)], N, 4)
        g.poly([(13, 22), (51, 22), (46, 56), (18, 56)], N)
        for x in (24, 32, 40):
            g.line([(x, 28), (x, 50)], MUTE, 3)
    elif name == "select":
        g.line([(6, 52), (14, 40), (26, 46), (36, 32)], A, 5)
        for p in ((6, 52), (14, 40), (26, 46), (36, 32)):
            g.disc(p, 3.4, W)
        g.poly([(32, 6), (32, 38), (40, 31), (46, 44), (51, 42), (45, 29), (55, 28)], W)
    elif name == "rename":
        g.poly([(10, 54), (12, 42), (44, 10), (54, 20), (22, 52)], WARN)
        g.line([(42, 12), (52, 22)], A, 4)
        g.poly([(10, 54), (12, 42), (22, 52)], N)
    elif name == "rebuild":
        g.line(arc((32, 32), 22, 200, 340, 18), N, 5)
        g.poly([(54, 12), (58, 32), (40, 26)], N)
        g.line(arc((32, 32), 22, 20, 160, 18), N, 5)
        g.poly([(10, 52), (6, 32), (24, 38)], N)
        g.line([(20, 38), (26, 26), (32, 38), (38, 26), (44, 38)], A, 3.4)
    elif name == "firm_edge":
        g.rect(6, 34, 58, 56, N, 4.4)
        g.line([(6, 28), (58, 28)], A, 6)
        g.line(bez((8, 14), (18, 2), (22, 26), (32, 14)) + bez((32, 14), (42, 2), (46, 26), (56, 14))[1:], MUTE, 4)
    elif name in ("fasten", "fasten_bend"):
        bend = name == "fasten_bend"
        g.line(bez((4, 54), (20, 40), (44, 40), (60, 54)) if bend else [(4, 56), (60, 56)], N, 5)
        if bend:
            g.line(bez((8, 38), (22, 22), (42, 22), (56, 38)), A, 9)
        else:
            g.poly(arc((32, 28), 21, 0, 360, 36), A)
            for x in (25, 39):
                for y in (21, 35):
                    g.poly(arc((x, y), 3, 0, 360, 12), DARK)
    elif name == "topstitch":
        g.line([(4, 18), (60, 18)], N, 5)
        for x in (6, 26, 46):
            g.line([(x, 40), (x + 12, 40)], A, 7)
    elif name == "bar_tack":
        g.line([(4, 32), (60, 32)], N, 5)
        g.line([(14 + 6 * k, 46 if k % 2 else 18) for k in range(7)], A, 5)
    elif name == "buttonhole":
        for k in range(6):
            g.line([(24 + 7 * k, 17), (24 + 7 * k, 27)], N, 4)
            g.line([(24 + 7 * k, 37), (24 + 7 * k, 47)], N, 4)
        g.line([(14, 32), (56, 32)], A, 5)
        g.line(arc((12, 32), 7, 0, 360, 16), A, 4)
    elif name == "turned_edge":
        g.line([(60, 20), (20, 20)] + arc((20, 32), 12, 270, 90, 12) + [(20, 44), (42, 44)], N, 6)
        g.line([(42, 36), (42, 52)], A, 5)
    elif name == "allowance":
        # Two pieces meet at the seam, each folded back on itself below it.
        g.line([(4, 22), (30, 22), (30, 40), (12, 40)], A, 5)
        g.line([(60, 22), (34, 22), (34, 40), (52, 40)], B, 5)
        g.line([(32, 12), (32, 24)], W, 3.6)
    elif name == "tack":
        g.line([(4, 22), (60, 22)], N, 5)
        g.line([(4, 44), (60, 44)], N, 5)
        for x in (24, 32, 40):
            g.line([(x, 12), (x, 54)], A, 4)
    elif name == "piece":
        g.line(bez((12, 8), (22, 8), (24, 24), (32, 24)) + bez((32, 24), (40, 24), (42, 8), (52, 8))[1:]
               + [(52, 56), (12, 56), (12, 8)], N, 4.4)
        g.poly([(14, 10), (21, 10), (30, 22), (34, 22), (43, 10), (50, 10), (50, 54), (14, 54)], N)
        g.arrow((32, 48), (32, 30), MUTE, 3, 7)
    elif name == "weld":
        g.rect(4, 14, 32, 50, A, 4)
        g.rect(32, 14, 60, 50, B, 4)
        for y in (10, 21, 32, 43, 54):
            g.disc((32, y), 6, W)
    elif name == "weld_closed":
        # The seam on the left closes into the weld on the right.
        g.line([(6, 6), (32, 32)], A, 5)
        g.line([(6, 58), (32, 32)], B, 5)
        for x in (13, 21):
            g.line([(x, x), (x, 64 - x)], N, 3)
        for x in (32, 44, 56):
            g.disc((x, 32), 6, W)
    elif name == "bend_one":
        # The two pieces bend over the seam in one round curve.
        over = bez((6, 52), (12, 8), (52, 8), (58, 52), 24)
        g.line(over[:13], A, 7)
        g.line(over[12:], B, 7)
        g.disc(over[12], 7, W)
    elif name == "pair":
        g.rect(2, 12, 24, 52, A, 4)
        g.rect(40, 12, 62, 52, B, 4)
        g.line([(20, 24), (28, 40), (36, 24), (44, 40)], W, 3.6)
    elif name in ("ease_matched", "ease_ok", "ease_heavy", "ease_mismatch"):
        col = {"ease_matched": GOOD, "ease_ok": GOOD, "ease_heavy": WARN, "ease_mismatch": BAD}[name]
        if name == "ease_mismatch":
            g.line([(6, 26), (28, 26)], col, 5)
            g.line([(6, 46), (58, 46)], N, 5)
            g.line([(44, 6), (56, 26)], col, 6)
            g.line([(56, 6), (44, 26)], col, 6)
        else:
            g.line([(6, 46), (58, 46)], N, 5)
            if name == "ease_matched":
                g.line([(6, 26), (58, 26)], col, 5)
            else:
                n = 2 if name == "ease_ok" else 4
                h = 7 if name == "ease_ok" else 14
                pts = [(6, 26)]
                span = 52.0 / n
                for i in range(n):
                    x = 6 + span * i
                    pts += [(x + span * 0.25, 26 - h), (x + span * 0.75, 26 - h), (x + span, 26)]
                g.line(pts, col, 4.4)
    elif name == "group_add":
        g.rect(4, 22, 36, 56, N, 4)
        g.rect(14, 8, 46, 42, MUTE, 4)
        g.rect(14, 22, 36, 42, W, 0)
        g.disc((48, 46), 13, GOOD)
        g.line([(48, 39), (48, 53)], W, 4.6)
        g.line([(41, 46), (55, 46)], W, 4.6)
    elif name == "make_cloth":
        g.poly([(20, 8), (26, 14), (38, 14), (44, 8), (61, 20), (54, 33), (48, 29), (48, 57), (16, 57), (16, 29),
                (10, 33), (3, 20)], W)
        g.line(bez((21, 9), (25, 20), (39, 20), (43, 9)), MUTE, 3.4)
        plus(g)
    elif name == "fabric":
        # A swatch cut with pinking shears, and its weave.
        edge = [(8 + 8 * i, 8 if i % 2 else 13) for i in range(7)]
        side = [(56 if i % 2 else 51, 8 + 8 * i) for i in range(7)]
        ring = edge[:-1] + side[1:] + [(64 - x, 64 - y) for x, y in edge][1:-1] + [(64 - x, 64 - y) for x, y in side][1:]
        g.poly(ring, W)
        for k in (22, 32, 42):
            g.line([(k, 17), (k, 47)], MUTE, 3)
            g.line([(17, k), (47, k)], MUTE, 3)
    elif name in ("hold", "slides"):
        # The waist: the sides of a body, and the band that is held on it, or
        # one that has gone down with arrows after it.
        for side in (-1, 1):
            g.line(bez((32 + side * 24, 6), (32 + side * 10, 18), (32 + side * 10, 28), (32 + side * 26, 58)), N, 5)
        if name == "hold":
            g.line([(13, 25), (51, 25)], HELD, 11)
        else:
            g.line([(11, 46), (53, 46)], WARN, 9)
            g.arrow((32, 10), (32, 34), W, 4, 9)
    elif name == "sew_first":
        # The two edges draw together; the clock over them says for how long.
        g.line([(6, 60), (6, 36)], A, 5)
        g.line([(58, 60), (58, 36)], B, 5)
        g.arrow((13, 48), (27, 48), A, 4, 9)
        g.arrow((51, 48), (37, 48), B, 4, 9)
        g.ring((32, 17), 13, W, 4.5)
        g.line([(32, 10), (32, 17), (38, 20)], W, 4)
    elif name == "make_body":
        g.disc((27, 12), 8.5, W)
        g.line([(27, 30), (27, 38)], W, 18)
        g.line([(15, 28), (9, 44)], W, 6.5)
        g.line([(39, 28), (45, 44)], W, 6.5)
        g.line([(22, 40), (21, 58)], W, 7.5)
        g.line([(32, 40), (33, 58)], W, 7.5)
        plus(g)
    elif name in ("start_here", "first_start"):
        # A cloth that hangs from two points, as solved, with the play mark of
        # the next solve; or the flat piece it was, with the arrow back.
        if name == "start_here":
            g.line([(8, 8), (56, 8)], N, 4)
            g.poly([(10, 11), (54, 11), (50, 30), (55, 50), (43, 44), (32, 52), (21, 44), (9, 50), (14, 30)], A)
            g.disc((44, 44), 15, GOOD)
            g.poly([(39, 35), (39, 53), (54, 44)], W)
        else:
            g.rect(20, 6, 58, 40, A, 4)
            g.line(arc((26, 40), 16, 20, 200, 24), N, 6)
            g.poly([(1, 38), (19, 38), (10, 22)], N)
    elif name == "help":
        g.disc((32, 32), 26, B)
        g.line(arc((32, 26), 9, 190, 400, 16) + [(32, 38)], W, 5.4)
        g.disc((32, 49), 3.4, W)
    else:
        raise KeyError(name)
    return g


def render_all(out):
    os.makedirs(out, exist_ok=True)
    for name in NAMES:
        g = drawn(name)
        g.render(64).save(os.path.join(out, name + ".png"))
        g.render(32).save(os.path.join(out, name + "@32.png"))


def contact_sheet(path, folder):
    cols = 8
    rows = (len(NAMES) + cols - 1) // cols
    pad = 12
    sections = []
    for bg in ((43, 46, 52), (222, 224, 227)):
        for scale, suffix in ((1, "@32.png"), (2, ".png")):
            cell = (32 * scale + pad * 2)
            sheet = Image.new("RGBA", (cols * cell, rows * cell), (*bg, 255))
            for i, name in enumerate(NAMES):
                im = Image.open(os.path.join(folder, name + suffix)).convert("RGBA")
                sheet.alpha_composite(im, ((i % cols) * cell + pad, (i // cols) * cell + pad))
            sections.append(sheet)
    width = max(t.width for t in sections)
    out = Image.new("RGBA", (width, sum(t.height for t in sections)), (128, 128, 128, 255))
    y = 0
    for t in sections:
        out.alpha_composite(t, (0, y))
        y += t.height
    out.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ICON_DIR, "png"))
    ap.add_argument("--sheet")
    args = ap.parse_args()
    render_all(args.out)
    if args.sheet:
        os.makedirs(os.path.dirname(args.sheet), exist_ok=True)
        contact_sheet(args.sheet, args.out)


if __name__ == "__main__":
    main()
