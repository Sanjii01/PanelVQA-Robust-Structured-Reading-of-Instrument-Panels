"""
PanelVQA dataset generator
==========================

Procedurally renders synthetic instrument-panel images and emits an objective
ground-truth *trace* for every panel. The trace (not any LLM) is the single
source of truth from which all question/answer pairs are derived, so every label
is exact and reproducible.

A panel is a grid of *elements*, each of a known type:

  - gauge   : circular analog dial with a needle, labeled numeric scale, and a
              red (alarm) zone near the high end. value -> needle angle via a
              fixed geometric convention (start 225 deg, 270 deg clockwise sweep).
  - display : multi-digit 7-segment numeric display (red / green / amber).
  - ledrow  : a labeled row of indicator LEDs, each off / red / green / amber.
  - switch  : a 3-position toggle (up / mid / down) with a label.

Each element carries a unique NAME drawn from a fixed vocabulary so questions
that reference an element by name are unambiguous.

Domain-shift (OOD) variants are applied as post-render image transforms:
  clean, blur, glare, lowlight              (in-distribution: train + public)
  perspective, novel_palette, novel_layout  (held-out OOD: private only)

Everything is seeded. Re-running with the same seed reproduces the dataset
byte-for-identically (modulo PNG encoder determinism).

Usage:
    python generate_dataset.py --out raw --n_train 600 --n_test 600 --seed 7
"""
import argparse
import json
import math
import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

# --------------------------------------------------------------------------- #
# constants / vocab
# --------------------------------------------------------------------------- #
W, H = 640, 480
GAUGE_START_DEG = 225.0          # value=vmin sits here (lower-left)
GAUGE_SWEEP_DEG = 270.0          # clockwise sweep to value=vmax (lower-right)

GAUGE_NAMES   = ["PSI", "TEMP", "RPM", "VOLT", "FLOW", "FUEL", "OIL", "AMP"]
DISPLAY_NAMES = ["ALT", "SPD", "HDG", "QNH", "TRK", "ETA"]
LED_NAMES     = ["WARN", "STAT", "PWR", "AUX", "SYS", "NAV"]
SWITCH_NAMES  = ["MAIN", "PUMP", "VALVE", "GEAR", "LOCK", "MODE"]

LED_COLORS = {
    "off":   (40, 42, 46),
    "red":   (230, 50, 45),
    "green": (50, 215, 90),
    "amber": (240, 175, 30),
}
SEG_COLORS = {
    "red":   (235, 60, 50),
    "green": (60, 220, 95),
    "amber": (245, 180, 35),
}

# in-distribution panel palette (background, frame, ink)
PALETTE_ID = [
    {"bg": (52, 56, 62),  "frame": (90, 96, 104), "ink": (225, 228, 232)},
    {"bg": (44, 48, 54),  "frame": (78, 84, 92),  "ink": (220, 224, 230)},
    {"bg": (60, 62, 66),  "frame": (98, 102, 110), "ink": (232, 234, 238)},
]
# held-out palette (only in private OOD novel_palette group)
PALETTE_OOD = [
    {"bg": (28, 40, 60),  "frame": (70, 110, 150), "ink": (210, 230, 245)},
    {"bg": (60, 50, 40),  "frame": (150, 120, 80), "ink": (245, 235, 210)},
]

# 7-segment truth table: segments a,b,c,d,e,f,g
SEVEN_SEG = {
    "0": (1, 1, 1, 1, 1, 1, 0), "1": (0, 1, 1, 0, 0, 0, 0),
    "2": (1, 1, 0, 1, 1, 0, 1), "3": (1, 1, 1, 1, 0, 0, 1),
    "4": (0, 1, 1, 0, 0, 1, 1), "5": (1, 0, 1, 1, 0, 1, 1),
    "6": (1, 0, 1, 1, 1, 1, 1), "7": (1, 1, 1, 0, 0, 0, 0),
    "8": (1, 1, 1, 1, 1, 1, 1), "9": (1, 1, 1, 1, 0, 1, 1),
}


def _font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


# --------------------------------------------------------------------------- #
# element renderers -> return trace dict
# --------------------------------------------------------------------------- #
def draw_gauge(draw, box, rng, name, ink):
    """box = (x0,y0,x1,y1). Returns trace dict."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - 4
    r = min(x1 - x0, y1 - y0) / 2 - 14

    # numeric range (incl. negative-min ranges -> harder to read off the dial)
    vmin, vmax = rng.choice([(0, 10), (0, 50), (0, 80), (0, 100), (0, 120),
                             (0, 200), (0, 8000), (-50, 50), (-20, 20),
                             (-100, 0), (-40, 40)])
    redzone_frac = rng.choice([0.72, 0.78, 0.84])
    value = round(rng.uniform(vmin + 0.04 * (vmax - vmin), vmax - 0.02 * (vmax - vmin)), 2)

    # dial face
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=ink, width=3)

    def ang_of(v):
        frac = (v - vmin) / (vmax - vmin)
        return math.radians(GAUGE_START_DEG - GAUGE_SWEEP_DEG * frac)

    # red alarm arc near top of range (PIL arc uses screen-degrees, 0=east, CW)
    a_red = GAUGE_START_DEG - GAUGE_SWEEP_DEG * redzone_frac
    a_end = GAUGE_START_DEG - GAUGE_SWEEP_DEG
    # PIL arc: positive angles go clockwise from 3 o'clock in screen coords ->
    # screen angle = -math_angle. start/end must be ascending clockwise.
    draw.arc([cx - r + 2, cy - r + 2, cx + r - 2, cy + r - 2],
             start=-a_red, end=-a_end, fill=(210, 60, 55), width=5)

    # ticks + labels (major every 1/5 of range)
    fnt = _font(12)
    for i in range(6):
        v = vmin + (vmax - vmin) * i / 5
        a = ang_of(v)
        ca, sa = math.cos(a), math.sin(a)
        draw.line([cx + (r - 9) * ca, cy - (r - 9) * sa,
                   cx + r * ca, cy - r * sa], fill=ink, width=2)
        lx, ly = cx + (r - 22) * ca, cy - (r - 22) * sa
        lbl = str(int(v))
        tb = draw.textbbox((0, 0), lbl, font=fnt)
        draw.text((lx - (tb[2] - tb[0]) / 2, ly - (tb[3] - tb[1]) / 2),
                  lbl, fill=ink, font=fnt)

    # needle
    a = ang_of(value)
    ca, sa = math.cos(a), math.sin(a)
    draw.line([cx, cy, cx + (r - 6) * ca, cy - (r - 6) * sa],
              fill=(235, 80, 70), width=3)
    draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=ink)

    # name label
    fnt2 = _font(14)
    tb = draw.textbbox((0, 0), name, font=fnt2)
    draw.text((cx - (tb[2] - tb[0]) / 2, y1 - 16), name, fill=ink, font=fnt2)

    return {
        "type": "gauge", "name": name, "value": value,
        "vmin": vmin, "vmax": vmax,
        "redzone_value": round(vmin + (vmax - vmin) * redzone_frac, 2),
        "in_redzone": bool(value >= vmin + (vmax - vmin) * redzone_frac),
        "bbox": [int(x0), int(y0), int(x1), int(y1)],
    }


def _draw_digit(draw, x, y, w, h, segs, color, t):
    """7-seg digit; segs = (a,b,c,d,e,f,g). t = segment thickness."""
    a, b, c, d, e, f, g = segs
    on = color
    seg_defs = {
        "a": (a, [x, y, x + w, y]),
        "b": (b, [x + w, y, x + w, y + h / 2]),
        "c": (c, [x + w, y + h / 2, x + w, y + h]),
        "d": (d, [x, y + h, x + w, y + h]),
        "e": (e, [x, y + h / 2, x, y + h]),
        "f": (f, [x, y, x, y + h / 2]),
        "g": (g, [x, y + h / 2, x + w, y + h / 2]),
    }
    for state, pts in seg_defs.values():
        if state:
            draw.line(pts, fill=on, width=t)


# fixed 7-segment display geometry (shared with the reference reader)
DGW, DH, GAP, SEG_T, BEZEL_M = 26, 64, 14, 4, 10
PITCH = DGW + GAP


def draw_display(draw, box, rng, name, ink):
    x0, y0, x1, y1 = box
    color_name = rng.choice(["red", "green", "amber"])
    # clamp digit count to what fits the (possibly small, dense) element box
    max_fit = int((x1 - x0 - 2 * BEZEL_M + GAP) / PITCH)
    ndig = min(rng.choice([2, 3, 4]), max(2, max_fit))
    value = rng.randint(0, 10 ** ndig - 1)
    s = str(value).zfill(ndig)

    total_w = ndig * DGW + (ndig - 1) * GAP
    # bezel sized to fit the digit block tightly with a fixed margin, so the
    # reader can recover ndig from the bezel width. centered in the element box.
    bez_w = total_w + 2 * BEZEL_M
    bez_h = DH + 2 * BEZEL_M
    bcx = (x0 + x1) / 2
    bez_top = y0 + 24
    bx0, bx1 = bcx - bez_w / 2, bcx + bez_w / 2
    by0, by1 = bez_top, bez_top + bez_h
    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=6,
                           fill=(18, 18, 20), outline=ink, width=2)

    gx = bx0 + BEZEL_M
    gy = by0 + BEZEL_M
    for ch in s:
        _draw_digit(draw, gx, gy, DGW, DH, SEVEN_SEG[ch],
                    SEG_COLORS[color_name], SEG_T)
        gx += PITCH

    fnt = _font(13)
    draw.text((x0 + 8, y0 + 4), name, fill=ink, font=fnt)
    return {
        "type": "display", "name": name, "value": int(value),
        "ndigits": ndig, "color": color_name,
        "bbox": [int(x0), int(y0), int(x1), int(y1)],
    }


def draw_ledrow(draw, box, rng, name, ink):
    x0, y0, x1, y1 = box
    k = rng.choice([3, 4, 5, 6, 7])
    states = [rng.choice(["off", "off", "red", "green", "amber"]) for _ in range(k)]
    fnt = _font(13)
    draw.text((x0 + 6, y0 + 4), name, fill=ink, font=fnt)
    cy = (y0 + y1) / 2 + 10
    span = x1 - x0 - 24
    step = span / max(1, k)
    rad = min(12, step / 2 - 4)
    centers = []
    for i, st in enumerate(states):
        cxp = x0 + 14 + step * (i + 0.5)
        col = LED_COLORS[st]
        draw.ellipse([cxp - rad, cy - rad, cxp + rad, cy + rad],
                     fill=col, outline=ink, width=2)
        if st != "off":  # glow
            draw.ellipse([cxp - rad - 2, cy - rad - 2, cxp + rad + 2, cy + rad + 2],
                         outline=col, width=1)
        centers.append([int(cxp), int(cy)])
    return {
        "type": "ledrow", "name": name, "states": states,
        "count_lit": int(sum(1 for s in states if s != "off")),
        "bbox": [int(x0), int(y0), int(x1), int(y1)],
    }


def draw_switch(draw, box, rng, name, ink):
    x0, y0, x1, y1 = box
    pos = rng.choice(["up", "mid", "down"])
    cx = (x0 + x1) / 2
    track_top = y0 + 22
    track_bot = y1 - 22
    draw.rounded_rectangle([cx - 12, track_top, cx + 12, track_bot],
                           radius=10, fill=(30, 32, 36), outline=ink, width=2)
    if pos == "up":
        hy = track_top + 14
    elif pos == "mid":
        hy = (track_top + track_bot) / 2
    else:
        hy = track_bot - 14
    draw.rounded_rectangle([cx - 14, hy - 11, cx + 14, hy + 11],
                           radius=6, fill=(180, 184, 190), outline=ink, width=2)
    fnt = _font(13)
    tb = draw.textbbox((0, 0), name, font=fnt)
    draw.text((cx - (tb[2] - tb[0]) / 2, y1 - 16), name, fill=ink, font=fnt)
    return {
        "type": "switch", "name": name, "position": pos,
        "bbox": [int(x0), int(y0), int(x1), int(y1)],
    }


# --------------------------------------------------------------------------- #
# panel composition
# --------------------------------------------------------------------------- #
DRAWERS = {"gauge": draw_gauge, "display": draw_display,
           "ledrow": draw_ledrow, "switch": draw_switch}
NAME_POOL = {"gauge": GAUGE_NAMES, "display": DISPLAY_NAMES,
             "ledrow": LED_NAMES, "switch": SWITCH_NAMES}


def make_layout(rng, novel_layout):
    """Return list of (slot_box, type). Guarantees coverage of all 4 types."""
    if novel_layout:
        cols, rows = rng.choice([(4, 3), (5, 2)])   # very dense, held-out
    else:
        cols, rows = rng.choice([(3, 2), (3, 3), (4, 2)])
    margin = 16
    cw = (W - 2 * margin) / cols
    ch = (H - 2 * margin) / rows
    slots = []
    for r in range(rows):
        for c in range(cols):
            x0 = margin + c * cw + 6
            y0 = margin + r * ch + 6
            slots.append((x0, y0, x0 + cw - 12, y0 + ch - 12))
    rng.shuffle(slots)

    needed = ["gauge", "display", "ledrow", "switch"]
    types = list(needed)
    while len(types) < len(slots):
        types.append(rng.choice(["gauge", "gauge", "display", "ledrow", "switch"]))
    rng.shuffle(types)
    # ensure all 4 present (shuffle may have dropped if slots < 4)
    types = types[:len(slots)]
    for t in needed:
        if t not in types:
            types[rng.randrange(len(types))] = t
    return list(zip(slots, types))


def render_panel(seed, ood_axis):
    """Render one panel. Returns (PIL.Image, trace dict)."""
    rng = random.Random(seed)
    novel_layout = (ood_axis == "novel_layout")
    if ood_axis == "novel_palette":
        pal = rng.choice(PALETTE_OOD)
    else:
        pal = rng.choice(PALETTE_ID)

    img = Image.new("RGB", (W, H), pal["bg"])
    draw = ImageDraw.Draw(img)
    draw.rectangle([2, 2, W - 3, H - 3], outline=pal["frame"], width=4)

    layout = make_layout(rng, novel_layout)
    used_names = set()
    elements = []
    for box, typ in layout:
        pool = [n for n in NAME_POOL[typ] if n not in used_names]
        if not pool:
            continue
        name = rng.choice(pool)
        used_names.add(name)
        tr = DRAWERS[typ](draw, box, rng, name, pal["ink"])
        elements.append(tr)

    trace = {"seed": seed, "ood_axis": ood_axis, "elements": elements}
    img = apply_ood(img, ood_axis, rng)
    return img, trace


# --------------------------------------------------------------------------- #
# OOD image transforms
# --------------------------------------------------------------------------- #
def apply_ood(img, axis, rng):
    if axis in ("clean", "novel_palette", "novel_layout"):
        return img
    if axis == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.4, 2.8)))
    if axis == "glare":
        return _add_glare(img, rng)
    if axis == "lowlight":
        return _lowlight(img, rng)
    if axis == "perspective":
        return _perspective(img, rng)
    if axis == "occlusion":
        return _occlude(img, rng)
    if axis == "noise":
        return _noise(img, rng)
    if axis == "compression":
        return _compress(img, rng)
    return img


def _occlude(img, rng):
    """Opaque bars / smudges partially covering elements (held-out)."""
    arr = np.asarray(img).copy()
    h, w = arr.shape[:2]
    for _ in range(rng.randint(2, 4)):
        bw = rng.randint(int(0.12 * w), int(0.28 * w))
        bh = rng.randint(int(0.10 * h), int(0.24 * h))
        x = rng.randint(0, w - bw)
        y = rng.randint(0, h - bh)
        shade = rng.randint(20, 70)
        arr[y:y + bh, x:x + bw] = shade
    return Image.fromarray(arr)


def _noise(img, rng):
    """Heavy sensor noise + speckle."""
    arr = np.asarray(img).astype(np.float32)
    g = np.random.default_rng(rng.randint(0, 1 << 30))
    arr += g.normal(0, rng.uniform(22, 38), arr.shape)
    sp = g.random(arr.shape[:2])
    arr[sp < 0.02] = 0
    arr[sp > 0.98] = 255
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _compress(img, rng):
    """Blocky low-resolution / compression artefacts (held-out)."""
    import cv2
    arr = np.asarray(img)
    h, w = arr.shape[:2]
    f = rng.uniform(0.28, 0.42)
    small = cv2.resize(arr, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    back = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    return Image.fromarray(back)


def _add_glare(img, rng):
    arr = np.asarray(img).astype(np.float32)
    h, w = arr.shape[:2]
    cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
    yy, xx = np.mgrid[0:h, 0:w]
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    sigma = rng.uniform(80, 150)
    glow = np.exp(-d2 / (2 * sigma ** 2))[..., None]
    arr = arr + glow * rng.uniform(140, 210)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _lowlight(img, rng):
    arr = np.asarray(img).astype(np.float32)
    arr *= rng.uniform(0.30, 0.5)
    arr += np.random.default_rng(rng.randint(0, 1 << 30)).normal(
        0, rng.uniform(4, 10), arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _perspective(img, rng):
    import cv2
    arr = np.asarray(img)
    h, w = arr.shape[:2]
    m = rng.uniform(0.06, 0.13)
    dx, dy = m * w, m * h
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([
        [rng.uniform(0, dx), rng.uniform(0, dy)],
        [w - rng.uniform(0, dx), rng.uniform(0, dy)],
        [w - rng.uniform(0, dx), h - rng.uniform(0, dy)],
        [rng.uniform(0, dx), h - rng.uniform(0, dy)]])
    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(arr, M, (w, h), borderValue=(30, 32, 36))
    return Image.fromarray(out)


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
# split -> list of (ood_axis, weight)
# in-distribution axes (seen in train + public): clean, blur, glare, lowlight, noise
TRAIN_AXES = [("clean", 4), ("blur", 2), ("glare", 2), ("lowlight", 2),
              ("noise", 2)]
PUBLIC_AXES = [("clean", 3), ("blur", 2), ("glare", 2), ("lowlight", 2),
               ("noise", 2)]
# private is dominated by HELD-OUT OOD (occlusion, compression, perspective,
# novel_palette, novel_layout) -> caps achievable score
PRIVATE_AXES = [("clean", 2), ("blur", 1), ("glare", 2), ("lowlight", 2),
                ("noise", 1), ("occlusion", 4), ("compression", 4),
                ("perspective", 3), ("novel_palette", 3), ("novel_layout", 3)]


def _weighted_axes(rng, axes, n):
    pool = []
    for a, w in axes:
        pool += [a] * w
    return [rng.choice(pool) for _ in range(n)]


def generate(out, n_train, n_test, seed):
    rng = random.Random(seed)
    os.makedirs(out, exist_ok=True)
    img_dir = os.path.join(out, "images")
    os.makedirs(img_dir, exist_ok=True)

    traces = []
    sid = 0

    def emit(split, axis):
        nonlocal sid
        s = seed * 100003 + sid
        img, tr = render_panel(s, axis)
        image_id = f"panel_{sid:05d}"
        img.save(os.path.join(img_dir, image_id + ".png"))
        tr["image_id"] = image_id
        tr["split"] = split
        traces.append(tr)
        sid += 1

    for ax in _weighted_axes(rng, TRAIN_AXES, n_train):
        emit("train", ax)
    # test: half public-eligible, half private-only; private gets the OOD axes
    n_pub = n_test // 2
    n_prv = n_test - n_pub
    for ax in _weighted_axes(rng, PUBLIC_AXES, n_pub):
        emit("public", ax)
    for ax in _weighted_axes(rng, PRIVATE_AXES, n_prv):
        emit("private", ax)

    with open(os.path.join(out, "traces.json"), "w") as f:
        json.dump(traces, f)
    print(f"rendered {len(traces)} panels -> {img_dir}")
    print("split counts:",
          {s: sum(1 for t in traces if t['split'] == s)
           for s in ("train", "public", "private")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="raw")
    ap.add_argument("--n_train", type=int, default=600)
    ap.add_argument("--n_test", type=int, default=600)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    generate(a.out, a.n_train, a.n_test, a.seed)
