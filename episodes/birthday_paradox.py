"""Episode: The birthday paradox. 23 people, and two probably share a birthday. (narrated, ~45 s, vertical, 3D)

The math (365 equally likely birthdays, no Feb 29):
- n people make n(n-1)/2 pairs: 23 people -> 253 pairs.
- Nobody matches with probability 365/365 * 364/365 * ... * (365-n+1)/365
  (each newcomer has to dodge every day already taken). For n = 23 that's 49.3%, so a match is 50.7%.
- 22 people -> 47.6%, 23 -> 50.7%: 23 is the first room size past a coin flip.
  50 people -> 97.0%, 70 people -> 99.9%.
- Real people: Abraham Lincoln and Charles Darwin were both born on February 12, 1809.

The room on screen is one real random draw (SEED), picked so it has exactly one shared birthday and the
match arrives with the last person. The spoken percentages are the exact formula, not the sample.

Render:  ./make.sh birthday_paradox silent    (no audio, no credits, 720p)
         ./make.sh birthday_paradox           (ElevenLabs, 1080x1920)
"""
import sys
from pathlib import Path

import numpy as np
from manim import *
from manim.mobject.geometry.boolean_ops import Intersection

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reelearn.scene import EpisodeScene  # noqa: E402
from reelearn.style import *  # noqa: E402,F403

# ================================================================ the math
YEAR = 365
N = 23
SEED = 11
BDAYS = np.random.default_rng(SEED).integers(0, YEAR, N)
LEVEL = np.array([(BDAYS[:k] == BDAYS[k]).sum() for k in range(N)])    # stack height under person k
PAIRS = [(i, j) for j in range(N) for i in range(j)]                     # (earlier, later)
MATCH = next((i, j) for i, j in PAIRS if BDAYS[i] == BDAYS[j])


def p_any(n):
    return 1 - np.prod([(YEAR - k) / YEAR for k in range(int(n))])


assert next(n for n in range(1, 100) if p_any(n) >= 0.5) == N
assert len(PAIRS) == 253 and round(100 * (1 - p_any(N))) == 49 and round(100 * p_any(N)) == 51
assert round(100 * p_any(50)) == 97 and round(100 * p_any(70), 1) == 99.9
assert len(set(BDAYS)) == N - 1 and MATCH[1] == N - 1, "sample room should have one match, made by the last person"

# ================================================================ layout
CAMERA = dict(phi=50 * DEGREES, theta=-90 * DEGREES, zoom=1.04, frame_center=OUT * 1.25)
R_IN, R_OUT = 2.38, 2.88               # day ring
R_MID = (R_IN + R_OUT) / 2
R_LABEL = 3.12
R_CROWD = 1.72                         # people stand in a circle, so every pair line is visible
BLOCK_H = 0.13
CHEST = 0.42                           # pair lines run chest to chest (world height above the feet)
STATS_Y = 2.85
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_LEN = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
MONTH_OF = np.repeat(np.arange(12), MONTH_LEN)
GOLD = EMPH
TEAL = PALETTE[1]

SKIN = ["#F6D5BC", "#E9B892", "#C98E66", "#9A6440", "#6B4329"]
HAIR = ["#2A1A10", "#5B3920", "#A35A2C", "#E2B969", "#141414", "#C9C9D6"]
SHIRT = PALETTE + ["#F472B6", "#34D399", "#60A5FA", "#F59E0B", "#E879F9", "#F87171"]


def day_angle(d):
    """Jan 1 at the far side (top of screen), running clockwise."""
    return PI / 2 - TAU * (d + 0.5) / YEAR


def on_ring(d, r=R_MID, z=0.0):
    a = day_angle(d)
    return np.array([r * np.cos(a), r * np.sin(a), z])


def day_name(d):
    m = MONTH_OF[d]
    return f"{MONTHS[m]} {d - sum(MONTH_LEN[:m]) + 1}"


# Spots: evenly around a circle, filled in random order.
_a = PI / 2 + TAU * np.arange(N) / N
def _spot_order():
    """Random spot per person, except the matching pair stands on opposite sides (their gold line crosses the room)."""
    spot = list(np.random.default_rng(4).permutation(N))
    for person, want in ((MATCH[0], 0), (MATCH[1], N // 2)):
        other = spot.index(want)
        spot[person], spot[other] = spot[other], spot[person]
    return spot


SPOTS = np.c_[R_CROWD * np.cos(_a), R_CROWD * np.sin(_a), np.zeros(N)][_spot_order()]


# ================================================================ drawing helpers
class _DepthRef:
    """Stand-in z_index_group: sorts a billboarded drawing by where its feet touch the floor."""

    def __init__(self, mob):
        self.mob = mob

    def get_center(self):
        return self.mob.foot()


class Person(VGroup):
    """Flat cartoon person (bust + head + hairstyle), drawn upright with the feet at the local origin.

    Billboarded in 3D, and depth-sorted with the 3D blocks and tiles by its foot point."""

    def __init__(self, rng=None, skin=None, hair=None, shirt=None, style=None, scale=1.0):
        super().__init__()
        rng = rng or np.random.default_rng(0)
        skin = skin or SKIN[rng.integers(len(SKIN))]
        hair = hair or HAIR[rng.integers(len(HAIR))]
        self.shirt = shirt or SHIRT[rng.integers(len(SHIRT))]
        style = style or rng.choice(["short", "short", "long", "bun", "curly", "bald", "cap"])
        hy, hr = 0.27, 0.075                                  # head centre / radius
        back, front = VGroup(), VGroup()
        if style == "long":
            back.add(RoundedRectangle(width=0.19, height=0.2, corner_radius=0.08).move_to([0, 0.235, 0]))
        cap = Sector(radius=hr * 1.12, angle=PI * 1.05, start_angle=-0.025 * PI).move_arc_center_to([0, hy, 0])
        if style in ("short", "long", "bun"):
            front.add(cap)
        if style == "bun":
            front.add(Circle(radius=0.036).move_to([0, hy + hr + 0.02, 0]))
        if style == "curly":
            front.add(*[Circle(radius=0.04).move_to([0.072 * np.cos(a), hy + 0.072 * np.sin(a), 0])
                        for a in np.linspace(0.15, PI - 0.15, 6)])
        back.set_fill(hair, 1).set_stroke(width=0)
        front.set_fill(hair, 1).set_stroke(width=0)
        torso = RoundedRectangle(width=0.27, height=0.2, corner_radius=0.09).move_to([0, 0.1, 0])
        torso.set_fill(self.shirt, 1).set_stroke(width=0)
        head = Circle(radius=hr).move_to([0, hy, 0]).set_fill(skin, 1).set_stroke(width=0)
        self.add(back, torso, head, front)
        if style == "cap":
            hat = Sector(radius=hr * 1.1, angle=PI, start_angle=0).move_arc_center_to([0, hy + 0.012, 0])
            brim = RoundedRectangle(width=0.13, height=0.025, corner_radius=0.012).move_to([0.06, hy + 0.012, 0])
            self.add(VGroup(hat, brim).set_fill(self.shirt, 1).set_stroke(BG_TOP, 1, 0.6))
        self.scale(scale, about_point=ORIGIN)

    def foot(self):
        return self.get_critical_point(DOWN)

    def place(self, p):
        """Stand at floor point p (local up becomes world +y; billboarding turns it to face the camera)."""
        return self.shift(np.asarray(p) - self.foot())

    def sort_in_3d(self):
        ref = _DepthRef(self)
        for m in self.family_members_with_points():
            m.shade_in_3d = True
            m.z_index_group = ref
        return self


def day_tile(d):
    tile = AnnularSector(inner_radius=R_IN, outer_radius=R_OUT, angle=-TAU / YEAR * 0.86,
                         start_angle=day_angle(d) + TAU / YEAR * 0.43)
    color = (PALETTE[4] if MONTH_OF[d] % 2 == 0 else PALETTE[2])
    tile.set_fill(color, 0.32).set_stroke(width=0)
    tile.shade_in_3d = True
    return tile


def block(k):
    w, d, h = R_OUT - R_IN - 0.06, TAU * R_MID / YEAR * 0.9, BLOCK_H
    b = Prism(dimensions=[w, d, h * 0.92]).rotate(day_angle(BDAYS[k]), axis=OUT)
    b.move_to(on_ring(BDAYS[k], z=h * (LEVEL[k] + 0.5)))
    return b


def floor_disk():
    disk = Circle(radius=R_IN - 0.08).set_fill("#2A2F6B", 0.35).set_stroke(FAINT, 2, 0.8)
    far = Point(IN * 100)                                         # always painted first (furthest back)
    for m in disk.family_members_with_points():
        m.shade_in_3d = True
        m.z_index_group = far
    return disk


def arc3d(a, b, height=0.9, color=FG, width=4):
    a, b = np.asarray(a), np.asarray(b)
    curve = ParametricFunction(lambda t: a + (b - a) * t + OUT * height * 4 * t * (1 - t), t_range=[0, 1])
    return DashedVMobject(curve.set_stroke(color, width), num_dashes=22)


class Counter(VGroup):
    """Integer readout built from prebuilt glyphs whose opacity is toggled (safe as a fixed-in-frame overlay:
    the family never changes)."""

    def __init__(self, digits=3, size=46, color=FG, suffix=""):
        super().__init__()
        self.slots = [VGroup(*[T(str(i), size=size, color=color) for i in range(10)]) for _ in range(digits)]
        self.cell = max(g.width for g in self.slots[0]) * 1.02
        self.suffix = T(suffix, size=size * 0.62, color=color) if suffix else VGroup()
        self.add(*self.slots, self.suffix)
        self.anchor = np.zeros(3)
        self.value = None
        self.set_value(0)

    def move_to(self, point, **kw):
        self.anchor = np.asarray(point, dtype=float)
        v, self.value = self.value, None
        self.set_value(v or 0)
        return self

    def set_value(self, v):
        v = int(v)
        if v == self.value:
            return self
        self.value = v
        s = str(v)
        total = len(s) * self.cell + (self.suffix.width + 0.04 if len(self.suffix) else 0)
        x0 = self.anchor[0] - total / 2 + self.cell / 2
        for i, slot in enumerate(self.slots):
            for dgt, g in enumerate(slot):
                show = i < len(s) and int(s[i]) == dgt
                g.set_opacity(1 if show else 0)
                if show:
                    g.move_to([x0 + i * self.cell, self.anchor[1], 0])
        if len(self.suffix):
            self.suffix.next_to([x0 + (len(s) - 0.5) * self.cell, self.anchor[1], 0], RIGHT, buff=0.04)
            self.suffix.align_to(self.slots[0][0], DOWN)
        return self


def stat_tile(title, counter, color=FG, x=0.0):
    box = RoundedRectangle(width=2.05, height=1.18, corner_radius=0.22,
                           stroke_color=color if color != FG else FAINT, stroke_width=2.5,
                           fill_color=BG_TOP, fill_opacity=0.75).move_to([x, STATS_Y, 0])
    head = T(title, size=21, color=MUTED, weight="MEDIUM").move_to([x, STATS_Y + 0.33, 0])
    counter.move_to([x, STATS_Y - 0.13, 0])
    return VGroup(box, head, counter)


def frac(num, den, size=40, color=FG):
    a, b = T(num, size=size, color=color), T(den, size=size, color=color)
    bar = Line(LEFT, RIGHT, stroke_width=3.5, color=color).set_width(max(a.width, b.width) + 0.12)
    return VGroup(a, bar, b).arrange(DOWN, buff=0.09)


# ---------------------------------------------------------------- real people (portrait cameos)
def lincoln():
    skin, dark = "#E2B48F", "#1B1512"
    g = VGroup()
    coat = RoundedRectangle(width=1.7, height=1.0, corner_radius=0.42).move_to([0, -1.15, 0])
    coat.set_fill("#22222C", 1).set_stroke(width=0)
    shirt = Polygon([-0.26, -0.66, 0], [0.26, -0.66, 0], [0, -1.25, 0]).set_fill("#F1EEE6", 1).set_stroke(width=0)
    bow = VGroup(Polygon([0, -0.74, 0], [-0.2, -0.64, 0], [-0.2, -0.86, 0]),
                 Polygon([0, -0.74, 0], [0.2, -0.64, 0], [0.2, -0.86, 0])).set_fill(dark, 1).set_stroke(width=0)
    ears = VGroup(*[Ellipse(width=0.16, height=0.3).move_to([s * 0.44, 0.02, 0]) for s in (-1, 1)])
    ears.set_fill("#D3A27C", 1).set_stroke(width=0)
    face = Ellipse(width=0.86, height=1.12).move_to([0, 0.0, 0]).set_fill(skin, 1).set_stroke(width=0)
    beard_back = Ellipse(width=0.96, height=1.24).move_to([0, -0.1, 0]).set_fill(dark, 1).set_stroke(width=0)
    # chin-curtain beard: the bottom of the face, no moustache
    chin = Intersection(face.copy(), Rectangle(width=2, height=1).move_to([0, -0.69, 0]))
    chin.set_fill(dark, 1).set_stroke(dark, 2)
    hair = VGroup(*[Ellipse(width=0.22, height=0.34).move_to([s * 0.38, 0.28, 0]) for s in (-1, 1)])
    hair.set_fill(dark, 1).set_stroke(width=0)
    eyes = VGroup(*[Dot([s * 0.17, 0.12, 0], radius=0.045, color=dark) for s in (-1, 1)])
    brows = VGroup(*[Line([s * 0.08, 0.24, 0], [s * 0.27, 0.22, 0], stroke_width=7, color=dark) for s in (-1, 1)])
    nose = Line([0.02, 0.1, 0], [0.05, -0.08, 0], stroke_width=4, color="#B07F5E")
    mouth = Line([-0.1, -0.2, 0], [0.1, -0.2, 0], stroke_width=4, color="#8C4F3A")
    mole = Dot([0.2, -0.13, 0], radius=0.026, color="#7A4A34")
    hat_top = Rectangle(width=0.86, height=1.1).move_to([0, 0.98, 0]).set_fill(dark, 1).set_stroke(width=0)
    band = Rectangle(width=0.86, height=0.14).move_to([0, 0.52, 0]).set_fill("#3A3540", 1).set_stroke(width=0)
    brim = RoundedRectangle(width=1.34, height=0.13, corner_radius=0.06).move_to([0, 0.42, 0])
    brim.set_fill(dark, 1).set_stroke(width=0)
    g.add(coat, shirt, bow, beard_back, ears, face, chin, hair, eyes, brows, nose, mouth, mole, hat_top, band, brim)
    return g


def darwin():
    skin, white, dark = "#EBC3A3", "#ECE9E2", "#3A2E28"
    g = VGroup()
    coat = RoundedRectangle(width=1.7, height=1.0, corner_radius=0.42).move_to([0, -1.15, 0])
    coat.set_fill("#3B2F2A", 1).set_stroke(width=0)
    lapels = VGroup(Polygon([-0.4, -0.66, 0], [-0.05, -0.66, 0], [-0.25, -1.3, 0]),
                    Polygon([0.4, -0.66, 0], [0.05, -0.66, 0], [0.25, -1.3, 0])).set_fill("#2A211D", 1).set_stroke(width=0)
    ears = VGroup(*[Ellipse(width=0.16, height=0.3).move_to([s * 0.45, 0.02, 0]) for s in (-1, 1)])
    ears.set_fill("#DDAE8C", 1).set_stroke(width=0)
    face = Ellipse(width=0.9, height=1.16).move_to([0, 0.06, 0]).set_fill(skin, 1).set_stroke(width=0)
    tufts = VGroup(*[Ellipse(width=0.3, height=0.42).move_to([s * 0.43, 0.22, 0]) for s in (-1, 1)])
    tufts.set_fill(white, 1).set_stroke(width=0)
    beard = VGroup(
        Ellipse(width=1.02, height=1.5).move_to([0, -0.62, 0]),
        Ellipse(width=0.7, height=0.5).move_to([0, -1.25, 0]),
    ).set_fill(white, 1).set_stroke(width=0)
    strands = VGroup(*[ArcBetweenPoints([x, -0.3, 0], [x * 0.7, -1.35, 0], angle=0.4 * np.sign(x or 1),
                                        stroke_width=2.5, color="#BDB8AE") for x in (-0.3, -0.12, 0.08, 0.26)])
    tache = VGroup(*[Ellipse(width=0.34, height=0.16).move_to([s * 0.14, -0.22, 0]).rotate(-s * 0.25)
                     for s in (-1, 1)]).set_fill(white, 1).set_stroke(width=0)
    brows = VGroup(*[Ellipse(width=0.3, height=0.13).move_to([s * 0.18, 0.2, 0]).rotate(s * 0.2)
                     for s in (-1, 1)]).set_fill(white, 1).set_stroke(width=0)
    eyes = VGroup(*[Dot([s * 0.17, 0.08, 0], radius=0.04, color=dark) for s in (-1, 1)])
    nose = ArcBetweenPoints([0.02, 0.08, 0], [0.06, -0.1, 0], angle=-1, stroke_width=4, color="#B88566")
    shine = Ellipse(width=0.3, height=0.12).move_to([-0.12, 0.5, 0]).set_fill(FG, 0.25).set_stroke(width=0)
    g.add(coat, lapels, ears, face, shine, tufts, beard, strands, tache, brows, eyes, nose)
    return g


def calendar_page():
    page = RoundedRectangle(width=1.3, height=1.5, corner_radius=0.14).set_fill("#FBF7EE", 1).set_stroke(width=0)
    head = RoundedRectangle(width=1.3, height=0.42, corner_radius=0.14).set_fill(PALETTE[0], 1).set_stroke(width=0)
    head.align_to(page, UP)
    head_fix = Rectangle(width=1.3, height=0.16).set_fill(PALETTE[0], 1).set_stroke(width=0)
    head_fix.align_to(head, DOWN)
    month = T("Feb", size=30, color=FG).move_to(head)
    day = T("12", size=72, color="#1B1E45").move_to(page).shift(DOWN * 0.12)
    rings = VGroup(*[Circle(radius=0.05).set_fill("#9AA0C8", 1).set_stroke(width=0).move_to(
        page.get_top() + RIGHT * x) for x in (-0.35, 0.35)])
    year = T("1809", size=26, color=FG, weight="MEDIUM").next_to(page, DOWN, buff=0.18)
    return VGroup(page, head, head_fix, month, day, rings, year)


def confetti(n=70, seed=3):
    rng = np.random.default_rng(seed)
    bits = VGroup()
    for _ in range(n):
        r = Rectangle(width=0.09, height=0.16).set_fill(rng.choice(PALETTE + [GOLD]), 1).set_stroke(width=0)
        r.move_to([rng.uniform(-3.4, 3.4), rng.uniform(1.2, 3.4), 0]).rotate(rng.uniform(0, PI))
        r.vel = np.array([rng.uniform(-0.3, 0.3), -rng.uniform(1.6, 3.0), 0])
        r.spin = rng.uniform(-4, 4)
        bits.add(r)

    def fall(m, dt):
        for b in m:
            b.shift(b.vel * dt).rotate(b.spin * dt)
    bits.add_updater(fall)
    return bits


# ================================================================ scene
class BirthdayParadox(EpisodeScene):
    def construct(self):
        self.set_camera_orientation(**CAMERA)
        self.begin_camera_sway(amplitude=11 * DEGREES, period=16)

        # ---------- the room: floor, day ring, month names
        disk = floor_disk()
        tiles = VGroup(*[day_tile(d) for d in range(YEAR)])
        month_names = VGroup()
        for m in range(12):
            mid = sum(MONTH_LEN[:m]) + MONTH_LEN[m] / 2 - 0.5
            month_names.add(T(MONTHS[m], size=20, color=MUTED, weight="MEDIUM").move_to(on_ring(mid, R_LABEL)))
        m_day = BDAYS[MATCH[0]]
        star = Star(n=8, outer_radius=0.32, inner_radius=0.14).set_fill(GOLD, 1).set_stroke(FG, 1.5)
        star.move_to(on_ring(m_day, R_MID, 0.75))

        # ---------- people, birthday blocks and pair lines, all driven by one tracker (n people in the room)
        rng = np.random.default_rng(5)
        people = [Person(rng, scale=2.1).place(SPOTS[k]).sort_in_3d() for k in range(N)]
        blocks = [block(k).set_fill(people[k].shirt, 1).set_stroke(FG, 0.5, 0.25) for k in range(N)]
        chest = [SPOTS[k] + OUT * CHEST for k in range(N)]
        lines = {(i, j): Line(chest[i], chest[j], stroke_width=1.6, color=MUTED) for i, j in PAIRS}
        match_line = Line(chest[MATCH[0]], chest[MATCH[1]], stroke_width=7, color=GOLD)
        self.add(disk, tiles, *people, *blocks, *lines.values(), match_line)
        self.billboard(*month_names, star)
        for p in people:
            self.add_fixed_orientation_mobjects(p, center_func=p.foot)

        n_in = ValueTracker(0)
        pair_vis = ValueTracker(0)                 # 0 in the hook, 1 once we start counting pairs
        state = {}
        DROP = 0.6
        stats = dict(people=Counter(2), pairs=Counter(3), odds=Counter(2, color=GOLD, suffix="%"))

        def alpha(k, n):
            return round(float(np.clip(n - k, 0, 1)), 2)

        def drive(_m):
            n, pv = n_in.get_value(), round(pair_vis.get_value(), 2)
            for k in range(N):
                a = alpha(k, n)
                prev = state.get(k, 1.0)
                if a != prev:
                    state[k] = a
                    people[k].set_opacity(a)
                    blocks[k].set_fill(opacity=a).set_stroke(opacity=0.25 * a)
                    blocks[k].shift(OUT * DROP * (prev - a))          # blocks drop onto their day
                    people[k].shift(UP * 0.3 * (prev - a))            # people step in from behind
            for (i, j), ln in lines.items():
                key = ("l", i, j)
                a = round(alpha(j, n) * pv * 0.4, 2)
                if state.get(key) != a:
                    state[key] = a
                    ln.set_stroke(opacity=a)
            a = alpha(MATCH[1], n)
            if state.get("m") != a:
                state["m"] = a
                match_line.set_stroke(opacity=a)
                star.set_opacity(a)
            shown = int(n + 1e-6)
            stats["people"].set_value(shown)
            stats["pairs"].set_value(shown * (shown - 1) // 2)
            stats["odds"].set_value(round(100 * p_any(shown)))

        driver = Mobject()
        driver.add_updater(drive)
        self.add(driver)
        drive(driver)

        tiles_row = VGroup(
            stat_tile("People", stats["people"], x=-2.25),
            stat_tile("Pairs", stats["pairs"], x=0.0),
            stat_tile("Match Odds", stats["odds"], color=GOLD, x=2.25),
        )
        self.overlay(tiles_row)

        # 1. hook: the real room fills to 23 and two people collide on the same day
        with self.narrate("Put just *23* people in a room. Odds are, two share a *birthday.*") as t:
            budget = t.get_remaining_duration()
            self.play(n_in.animate.set_value(N), run_time=budget * 0.7, rate_func=rate_functions.ease_in_quad)
            self.play(Flash(star.get_center(), color=GOLD, line_length=0.35, flash_radius=0.45),
                      *self.label_anims(f"Match · {day_name(m_day)}", color=GOLD, stroke=GOLD),
                      run_time=min(0.6, t.get_remaining_duration()))

        # 2. rewind
        with self.narrate("Most people guess you'd need *183.* Not even close.") as t:
            budget = t.get_remaining_duration()
            self.play(n_in.animate.set_value(0), *self.label_anims(None), run_time=min(1.3, budget * 0.5))

        # 3. pairs
        with self.narrate("The trick: don't count people. Count *pairs.*") as t:
            budget = t.get_remaining_duration()
            pair_vis.set_value(1)
            self.play(n_in.animate.set_value(2), run_time=budget * 0.45, rate_func=linear)
            self.play(lines[(0, 1)].animate.set_stroke(width=5, opacity=1), *self.label_anims("1 Pair"),
                      run_time=budget * 0.25)
            self.play(lines[(0, 1)].animate.set_stroke(width=1.6, opacity=0.4), run_time=budget * 0.15)

        # 4. each newcomer meets everyone already inside
        with self.narrate("Each newcomer could match *everyone* already inside.") as t:
            budget = t.get_remaining_duration()
            for n in range(3, 7):
                self.play(n_in.animate.set_value(n), *self.label_anims(f"{n * (n - 1) // 2} Pairs"),
                          run_time=budget * 0.8 / 4, rate_func=linear)

        # 5. 23 people, 253 pairs
        with self.narrate("So 23 people make *253* pairs. That's *253* chances.") as t:
            budget = t.get_remaining_duration()
            self.play(FadeIn(tiles_row), *self.label_anims(None), run_time=0.4)
            self.play(n_in.animate.set_value(N), run_time=budget * 0.6, rate_func=rate_functions.ease_in_out_sine)
            self.play(*self.label_anims("253 Pairs", color=TEAL, stroke=TEAL),
                      tiles_row[1].animate(rate_func=there_and_back).scale(1.12), run_time=min(0.6, budget * 0.2))

        # 6-7. nobody matching: each person dodges every taken day
        times = lambda: T("×", size=30, color=MUTED)  # noqa: E731
        num = VGroup(T("365", size=30), times(), T("364", size=30), times(), T("363", size=30), times(),
                     T("⋯", size=30, color=MUTED), times(), T("343", size=30)).arrange(RIGHT, buff=0.12)
        bar = Line(LEFT, RIGHT, stroke_width=3.5, color=FG).set_width(num.width + 0.1)
        den = T("365", size=30)
        den.add(T("23", size=22, color=GOLD).next_to(den, UR, buff=0.03).shift(DOWN * 0.12))
        fraction = VGroup(num, bar, den).arrange(DOWN, buff=0.1)
        result = T("= 49%", size=40, color=PALETTE[0])
        formula = fraction.move_to([0, STATS_Y, 0])
        self.overlay(formula, result)
        self.remove(formula, result)
        with self.narrate("For *nobody* to match, each person must dodge every day already taken.") as t:
            budget = t.get_remaining_duration()
            self.play(FadeOut(tiles_row), *self.label_anims("No Match", color=PALETTE[0], stroke=PALETTE[0]), run_time=0.4)
            self.play(LaggedStart(*[FadeIn(m, shift=LEFT * 0.15) for m in num], lag_ratio=0.3),
                      LaggedStart(*[b.animate(rate_func=there_and_back).shift(OUT * 0.35) for b in blocks],
                                  lag_ratio=0.12), run_time=budget * 0.75)

        with self.narrate("Multiply those odds, and *no match* is only *49%.*") as t:
            budget = t.get_remaining_duration()
            self.play(Create(bar), FadeIn(den, shift=UP * 0.15), run_time=budget * 0.35)
            self.play(formula.animate.shift(LEFT * (result.width + 0.2) / 2), run_time=0.3)
            result.next_to(formula, RIGHT, buff=0.2)            # formula + result centred on x = 0
            self.play(FadeIn(result, scale=1.3), *self.label_anims("No Match · 49%", color=PALETTE[0],
                                                                    stroke=PALETTE[0]), run_time=budget * 0.25)

        # 8. so a match is 51%
        with self.narrate("So it's *51%* that two people share a *birthday.*") as t:
            budget = t.get_remaining_duration()
            self.play(FadeOut(formula), FadeOut(result), FadeIn(tiles_row), run_time=0.4)
            self.play(tiles_row[2].animate(rate_func=there_and_back).scale(1.15),
                      match_line.animate(rate_func=there_and_back).set_stroke(width=12),
                      Flash(star.get_center(), color=GOLD, line_length=0.35, flash_radius=0.45),
                      *self.label_anims(f"Match · {day_name(m_day)}", color=GOLD, stroke=GOLD),
                      run_time=min(0.9, budget * 0.5))

        # 9. the curve
        chart = self.build_chart()
        axes, curve, marks, title_c = chart
        with self.narrate("At *50* people, it's *97%.* At *70,* it's *99.9%.*") as t:
            budget = t.get_remaining_duration()
            room = Group(disk, tiles, *people, *blocks, *lines.values(), match_line, month_names, star)
            self.play(FadeOut(room), FadeOut(tiles_row), *self.label_anims(None), run_time=0.5)
            driver.clear_updaters()
            self.remove(driver)
            self.play(FadeIn(axes), FadeIn(title_c), FadeIn(marks[0]), run_time=0.4)
            self.play(Create(curve), run_time=budget * 0.35)
            self.play(LaggedStart(FadeIn(marks[1], scale=0.5), FadeIn(marks[2], scale=0.5), lag_ratio=0.6),
                      run_time=min(budget * 0.35, t.get_remaining_duration()))

        # 10. real birthday twins: Lincoln and Darwin
        lin = lincoln().scale(1.22).move_to([-2.2, -0.3, 0])
        dar = darwin().scale(1.22).move_to([2.2, 0, 0]).align_to(lin, DOWN)
        cal = calendar_page().scale(1.1).move_to([0, -0.1, 0])
        names = VGroup(T("Abraham Lincoln", size=28, color=FG, weight="MEDIUM").next_to(lin, DOWN, buff=0.25),
                       T("Charles Darwin", size=28, color=FG, weight="MEDIUM").next_to(dar, DOWN, buff=0.25))
        hat = Triangle().stretch_to_fit_width(0.45).stretch_to_fit_height(0.6).set_fill(PALETTE[2], 1)
        hat.set_stroke(width=0).next_to(dar, UP, buff=-0.12)
        hats = VGroup(hat, Circle(radius=0.07).set_fill(GOLD, 1).set_stroke(width=0).move_to(hat.get_top()))
        cameo = Group(lin, dar, cal, names, hats)
        self.overlay(*cameo)
        self.remove(*cameo)
        with self.narrate("Real-life proof? *Lincoln* and *Darwin* were born the *same day:* "
                          "February 12th, 1809.") as t:
            budget = t.get_remaining_duration()
            self.play(FadeOut(chart), run_time=0.4)
            self.play(LaggedStart(DrawBorderThenFill(lin), DrawBorderThenFill(dar), lag_ratio=0.35),
                      FadeIn(names, shift=UP * 0.15), run_time=budget * 0.35)
            self.play(FadeIn(cal, shift=DOWN * 0.4, scale=0.6), run_time=budget * 0.2)
            self.play(Indicate(cal[4], color=PALETTE[0], scale_factor=1.25), run_time=budget * 0.2)

        # 11. outro
        bits = confetti()
        self.overlay(bits)
        self.remove(bits)
        with self.narrate("Follow for more math that breaks your *intuition.*") as t:
            self.play(FadeIn(hats, shift=DOWN * 0.3), FadeIn(bits), run_time=0.5)
            self.wait(max(0.1, t.get_remaining_duration()))
        self.wait(0.6)

    # ------------------------------------------------------------ helpers
    def build_chart(self):
        x0, x1, y0, y1, nmax = -2.6, 2.9, -2.9, 1.6, 80
        X = lambda n: x0 + (x1 - x0) * n / nmax  # noqa: E731
        Y = lambda p: y0 + (y1 - y0) * p  # noqa: E731
        axes = VGroup(
            Line([x0, y0, 0], [x1, y0, 0], color=MUTED, stroke_width=3),
            Line([x0, y0, 0], [x0, y1, 0], color=MUTED, stroke_width=3),
            DashedLine([x0, Y(0.5), 0], [x1, Y(0.5), 0], color=FAINT, stroke_width=3, dash_length=0.1),
            T("50%", size=22, color=MUTED, weight="MEDIUM").next_to([x0, Y(0.5), 0], LEFT, buff=0.1),
            T("100%", size=22, color=MUTED, weight="MEDIUM").next_to([x0, Y(1), 0], LEFT, buff=0.1),
            *[T(str(n), size=22, color=MUTED, weight="MEDIUM").next_to([X(n), y0, 0], DOWN, buff=0.12)
              for n in (0, 20, 40, 60, 80)],
            T("People in the Room", size=24, color=MUTED, weight="MEDIUM").move_to([(x0 + x1) / 2, y0 - 0.75, 0]),
        )
        curve = VMobject().set_points_smoothly([[X(n), Y(p_any(n)), 0] for n in range(0, nmax + 1)])
        curve.set_stroke(TEAL, 6)

        def mark(n, text, color, side):
            p = p_any(n)
            dot = Dot([X(n), Y(p), 0], radius=0.1, color=color)
            drop = DashedLine([X(n), Y(p), 0], [X(n), y0, 0], color=color, stroke_width=3, dash_length=0.08)
            lab = T(text, size=34, color=color).next_to(dot, side, buff=0.15)
            return VGroup(drop, dot, lab)

        marks = VGroup(mark(23, "23 → 51%", GOLD, RIGHT),
                       mark(50, "97%", FG, DR),
                       mark(70, "99.9%", FG, UP))
        title_c = T("Chance Two Share a Birthday", size=28, color=FG, weight="MEDIUM").move_to([0, 2.75, 0])
        chart = VGroup(axes, curve, marks, title_c)
        self.overlay(chart)
        self.remove(chart)
        return chart
