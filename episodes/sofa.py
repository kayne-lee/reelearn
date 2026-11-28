"""Episode: The moving sofa problem, 58 years to find the biggest couch that turns a corner.  (narrated, ~55 s, 3D)

Facts (checked Nov 2026):
- Leo Moser posed it formally in 1966 (SIAM Review, Problem 66-11).
- Hammersley, 1968: the "telephone" sofa, area pi/2 + 2/pi ~ 2.2074.
- Gerver, 1992: a sofa bounded by 18 curve sections, area ~ 2.2195.
- Jineon Baek, Nov 2024: 119-page arXiv preprint (2411.19826) proving Gerver's sofa is optimal.
  Still a preprint under peer review; not yet published in a journal.

Everything on screen is computed. A sofa is the set of points that stay inside the L-shaped hallway at every
angle of the turn, for a chosen motion x(t). The square, half disk and Hammersley shapes come from their exact
motions. The "Gerver" shape comes from a motion we optimized numerically (run this file directly to redo it);
it lands within ~0.5% of Gerver's 2.2195 and looks the same.

Render:  ./make.sh sofa silent    (no audio, no credits, 720p)
         ./make.sh sofa           (ElevenLabs, 1080x1920)
"""
import sys
from pathlib import Path

import numpy as np
from manim import *
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reelearn.scene import EpisodeScene  # noqa: E402
from reelearn.style import *  # noqa: E402,F403

# ================================================================ the math: hallway, motions, sofas
# Hallway coordinates: L = {x <= 1, 0 <= y <= 1} U {0 <= x <= 1, y >= 0}. Width 1, inner corner at (0, 1).
# A motion rotates the sofa CCW by t in [0, pi/2] and translates it by x(t), with x(0) = 0.
HALF_PI = np.pi / 2
R_HAM = 2 / np.pi                      # Hammersley's bite radius


def rot(t):
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def motion_half_disk(t):
    """Spin about the inner corner."""
    c0 = np.array([0.0, 1.0])
    return c0 - rot(t) @ c0


def motion_hammersley(t):
    """Turn about the bite's center, which rides a circle of radius 2/pi around the inner corner."""
    b0 = np.array([-R_HAM, 1.0])
    return np.array([0.0, 1.0]) + R_HAM * np.array([-np.cos(t), np.sin(t)]) - rot(t) @ b0


# Optimized motion (knots of a correction to the half-disk spin). Found by maximizing area with optimize_gerver().
GERVER_DX = [-0.0068, -0.017, -0.0267, -0.0353, -0.0435, -0.0527, -0.0553, -0.0529, -0.0472, -0.0386, -0.0228, 0.0004]
GERVER_DY = [0.1633, 0.3177, 0.4609, 0.5884, 0.7026, 0.8013, 0.8799, 0.9479, 1.0044, 1.0477, 1.0757, 1.0963]


def spline_motion(dx, dy):
    knots = np.linspace(0, HALF_PI, len(dx) + 1)
    fx, fy = CubicSpline(knots, np.r_[0, dx]), CubicSpline(knots, np.r_[0, dy])
    return lambda t: np.array([np.sin(t) + fx(t), 1 - np.cos(t) + fy(t)])


motion_gerver = spline_motion(GERVER_DX, GERVER_DY)

GRID_H, X_RANGE = 0.004, (-3.0, 1.0)


def sofa_mask(motion, n_angles=361, h=GRID_H, upto=None):
    """Boolean grid over the horizontal strip: True where a point survives every angle in [0, upto]."""
    xs = np.arange(*X_RANGE, h) + h / 2
    ys = np.arange(0, 1, h) + h / 2
    X, Y = np.meshgrid(xs, ys)
    ok = X <= 1
    ts = np.linspace(0, HALF_PI if upto is None else upto, n_angles)
    for t in ts:
        a, b = motion(t)
        c, s = np.cos(t), np.sin(t)
        qx, qy = c * X - s * Y + a, s * X + c * Y + b
        ok &= ((qy >= 0) & (qy <= 1) & (qx <= 1)) | ((qx >= 0) & (qx <= 1) & (qy >= 0))
    if upto is None:                   # must also slide away up the vertical leg
        a, _ = motion(HALF_PI)
        ok &= (a - Y >= 0) & (a - Y <= 1)
    return ok, xs, ys


def mask_outline(ok, xs, ys, keep=110):
    """Boundary polygon of a mask whose columns are single intervals (true for these sofas)."""
    cols = np.where(ok.any(axis=0))[0]
    top, bot = [], []
    for j in cols:
        rows = np.where(ok[:, j])[0]
        assert rows[-1] - rows[0] + 1 - len(rows) <= 2, "sofa column is not one interval"
        top.append((xs[j], ys[rows[-1]]))
        bot.append((xs[j], ys[rows[0]]))
    pts = np.array(top + bot[::-1])
    idx = np.linspace(0, len(pts) - 1, keep).astype(int)
    return pts[np.unique(idx)]


def mask_area(ok):
    return ok.sum() * GRID_H ** 2


HAM_MASK = sofa_mask(motion_hammersley)
GER_MASK = sofa_mask(motion_gerver)
HAM_AREA, GER_AREA = mask_area(HAM_MASK[0]), mask_area(GER_MASK[0])
assert abs(HAM_AREA - (np.pi / 2 + 2 / np.pi)) < 0.01, HAM_AREA      # 2.2074
assert 2.20 < GER_AREA < 2.2195 + 0.01, GER_AREA                      # Gerver: 2.2195
HAM_PTS = mask_outline(*HAM_MASK)
GER_PTS = mask_outline(*GER_MASK)


def optimize_gerver(knots=12):
    """Maximize sofa area over smooth motions (Powell on a coarse grid). Prints new GERVER_DX / GERVER_DY."""
    from scipy.optimize import minimize

    def area(p):
        return -mask_area(sofa_mask(spline_motion(p[:knots], p[knots:]), n_angles=121, h=0.006)[0]) \
            * (GRID_H / 0.006) ** -2

    r = minimize(area, np.r_[GERVER_DX, GERVER_DY], method="Powell", options=dict(maxfev=3000, xtol=1e-4))
    print("GERVER_DX =", np.round(r.x[:knots], 4).tolist())
    print("GERVER_DY =", np.round(r.x[knots:], 4).tolist())


# ================================================================ scene geometry
S = 1.45                                    # hallway units -> scene units
H_LEFT, V_TOP = -3.4, 3.9                   # visible hallway extent (hallway units)
OFF = np.array([-(H_LEFT + 1) / 2 * S, -V_TOP / 2 * S + 0.2, 0])
CAMERA = dict(phi=44 * DEGREES, theta=-90 * DEGREES, zoom=1.0, frame_center=OUT * 1.6)   # higher z = scene sits lower
WALL_H, SOFA_H = 0.45, 0.28
SLIDE = 2.6                                 # hallway units slid in before / out after the turn
SOFA_COLOR = PALETTE[0]
GERVER_COLOR = PALETTE[0]


def to_scene(p, z=0.0):
    return np.array([p[0] * S, p[1] * S, 0]) + OFF + OUT * z


def wall(p, q):
    a, b = to_scene(p), to_scene(q)
    face = Polygon(a, b, b + OUT * WALL_H, a + OUT * WALL_H, stroke_width=0, fill_color=FAINT, fill_opacity=0.55)
    edge = Line(a + OUT * WALL_H, b + OUT * WALL_H, color=MUTED, stroke_width=3)
    return VGroup(face, edge)


def hallway():
    floor = VGroup(
        Polygon(*[to_scene(p) for p in [(H_LEFT, 0), (1, 0), (1, 1), (H_LEFT, 1)]]),
        Polygon(*[to_scene(p) for p in [(0, 1), (1, 1), (1, V_TOP), (0, V_TOP)]]),
    ).set_style(fill_color="#1C1F4A", fill_opacity=0.9, stroke_width=0)
    walls = VGroup(wall((H_LEFT, 0), (1, 0)), wall((1, 0), (1, V_TOP)),
                   wall((H_LEFT, 1), (0, 1)), wall((0, 1), (0, V_TOP)))
    return VGroup(floor, walls)


def slab(pts, color, height=SOFA_H, sides=True):
    """Extruded polygon in scene space (pts in hallway coords, at the motion's t = 0 pose)."""
    base = [to_scene(p) for p in pts]
    top = Polygon(*[b + OUT * height for b in base], fill_color=color, fill_opacity=0.95,
                  stroke_color=WHITE, stroke_width=1.5, stroke_opacity=0.6)
    parts = [Polygon(*base, fill_color=color, fill_opacity=0.5, stroke_width=0)]
    if sides:
        dark = interpolate_color(ManimColor(color), ManimColor(BG_TOP), 0.45)
        for a, b in zip(base, base[1:] + base[:1]):
            parts.append(Polygon(a, b, b + OUT * height, a + OUT * height, fill_color=dark, fill_opacity=0.95,
                                 stroke_width=0))
    return VGroup(*parts, top)


def arc_pts(center, r, a0, a1, n=24):
    return [np.array(center) + r * np.array([np.cos(a), np.sin(a)]) for a in np.linspace(a0, a1, n)]


SQUARE_PTS = [(0, 0), (1, 0), (1, 1), (0, 1)]
HALF_DISK_PTS = arc_pts((0, 1), 1, PI, 2 * PI, 48)                   # lower half disk at the inner corner
QUARTER_L = [(0, 1)] + arc_pts((0, 1), 1, PI, 1.5 * PI, 24)
QUARTER_R = [(0, 1)] + arc_pts((0, 1), 1, 1.5 * PI, 2 * PI, 24)


def pose(s, motion):
    """Phase s in [0, 3]: slide in (0-1), turn (1-2), slide out (2-3). Returns (angle, translation) in hallway units.
    motion=None means no turn at all (the square just slides in, then up)."""
    spin = HALF_PI if motion is not None else 0.0
    move = motion or (lambda t: np.zeros(2))
    if s <= 1:
        return 0.0, np.array([-SLIDE * (1 - s), 0.0])
    if s <= 2:
        return spin * (s - 1), move(spin * (s - 1))
    return spin, move(spin) + np.array([0.0, SLIDE * (s - 2)])


def mover(base, motion, s):
    """Mobject that follows the motion as tracker s goes 0 -> 3."""
    pivot = to_scene((0, 0))

    def place(m):
        ang, x = pose(s.get_value(), motion)
        m.become(base.copy().rotate(ang, axis=OUT, about_point=pivot).shift(np.array([x[0] * S, x[1] * S, 0])))
    m = base.copy()
    place(m)
    m.add_updater(place)
    return m


# ================================================================ carving visual (2D overlay)
CARVE_W = 6.4
CARVE_SCALE = CARVE_W / (X_RANGE[1] - X_RANGE[0])
CARVE_CENTER = np.array([0, -0.4, 0])


def carve_xy(p):
    cx = (X_RANGE[0] + X_RANGE[1]) / 2
    return CARVE_CENTER + np.array([(p[0] - cx) * CARVE_SCALE, (p[1] - 0.5) * CARVE_SCALE, 0])


def carve_image(upto):
    final = upto >= HALF_PI
    ok, _, _ = sofa_mask(motion_gerver, n_angles=max(2, int(181 * upto / HALF_PI)), h=0.01,
                         upto=None if final else upto)
    rgba = np.zeros(ok.shape + (4,), np.uint8)
    rgba[ok] = [255, 209, 102, 235]                    # EMPH: survives so far
    rgba[~ok] = [75, 79, 122, 70]                      # FAINT: carved away
    img = ImageMobject(rgba[::-1]).set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    img.height = CARVE_SCALE * 1.0
    img.width = CARVE_W
    return img.move_to(carve_xy(((X_RANGE[0] + X_RANGE[1]) / 2, 0.5)))


def carve_walls(t):
    """The hallway's walls at angle t, seen from the sofa's frame."""
    a = motion_gerver(t)
    inv = rot(-t)
    to_sofa = lambda q: inv @ (np.array(q, float) - a)
    segs = [((-5, 0), (1, 0)), ((1, 0), (1, 5)), ((-5, 1), (0, 1)), ((0, 1), (0, 5))]
    lines = VGroup()
    for p, q in segs:
        P, Q = to_sofa(p), to_sofa(q)
        n = 80
        pts = [P + (Q - P) * k / n for k in range(n + 1)]
        pts = [carve_xy(z) for z in pts if X_RANGE[0] - 0.2 <= z[0] <= X_RANGE[1] + 0.2 and -0.9 <= z[1] <= 1.9]
        if len(pts) > 1:
            lines.add(VMobject(color=PALETTE[1], stroke_width=4).set_points_as_corners(pts))
    return lines


# ================================================================ scene
class Sofa(EpisodeScene):
    def construct(self):
        self.set_camera_orientation(**CAMERA)
        hall = hallway()
        self.add(hall)
        self.begin_camera_sway(amplitude=8 * DEGREES, period=14)

        def pinned(*mobs):
            self.overlay(*mobs)
            for m in mobs:
                self.remove(m)
            return mobs

        def run(shape_pts, motion, color, budget, start=0.0, end=3.0):
            s = ValueTracker(start)
            m = mover(slab(shape_pts, color), motion, s)
            self.add(m)
            self.play(s.animate.set_value(end), run_time=budget, rate_func=linear)
            m.clear_updaters()
            return m

        # ------------------------------------------------------------ 1. hook: the record sofa makes the turn
        with self.narrate("Mathematicians spent *58 years* on one question: "
                          "what's the *biggest couch* that fits around a corner?") as t:
            self.set_label("The Moving Sofa Problem", color=EMPH, stroke=EMPH, run_time=0.2)
            hook = run(GER_PTS, motion_gerver, GERVER_COLOR, t.get_remaining_duration() - 0.4, start=0.75, end=2.4)
            self.play(FadeOut(hook), run_time=0.4)

        # ------------------------------------------------------------ 2. rules
        w_arrow = DoubleArrow(to_scene((-2.2, 0.03), 0.05), to_scene((-2.2, 0.97), 0.05), buff=0, color=EMPH,
                              stroke_width=8, tip_length=0.3, max_tip_length_to_length_ratio=0.4)
        w_tag = T("1", size=56, color=EMPH)
        self.billboard(w_tag.move_to(to_scene((-1.85, 0.5), 0.35)))
        self.remove(w_tag)
        with self.narrate("The hallway is *one* unit wide, with a *right-angle* turn. "
                          "Slide and rotate any shape you want.") as t:
            self.play(GrowFromCenter(w_arrow), FadeIn(w_tag), *self.label_anims("Width 1 · One Turn"), run_time=0.6)
            self.play(*[Indicate(wl, color=EMPH, scale_factor=1.02) for wl in hall[1]],
                      run_time=min(1.4, t.get_remaining_duration()))
            self.play(FadeOut(w_arrow), FadeOut(w_tag), run_time=0.3)

        # ------------------------------------------------------------ 3. square and half disk
        with self.narrate("A *square* fits. Area: *one.*") as t:
            self.play(*self.label_anims("Square · 1.00", color=PALETTE[4], stroke=PALETTE[4]), run_time=0.3)
            sq = run(SQUARE_PTS, None, PALETTE[4], t.get_remaining_duration(), start=0.3, end=2.6)
        self.play(FadeOut(sq), run_time=0.3)

        with self.narrate("A *half circle* can spin right in the corner: *1.57.*") as t:
            self.play(*self.label_anims("Half Circle · 1.57", color=PALETTE[1], stroke=PALETTE[1]), run_time=0.3)
            hd = run(HALF_DISK_PTS, motion_half_disk, PALETTE[1], t.get_remaining_duration(), start=0.6, end=2.0)

        # ------------------------------------------------------------ 4. Hammersley: split, push apart, bite
        shift_l = np.array([-2 * R_HAM * S, 0, 0])
        q_l, q_r = slab(QUARTER_L, PALETTE[1]), slab(QUARTER_R, PALETTE[1])
        ham = slab(HAM_PTS, PALETTE[2])
        bite = Circle(radius=R_HAM * S, color=EMPH, stroke_width=5).move_to(to_scene((-R_HAM, 1), SOFA_H + 0.01))
        with self.narrate("In 1968, Hammersley split it, pushed the halves apart, and carved a *bite.* "
                          "*2.2074.*") as t:
            budget = t.get_remaining_duration()
            self.play(FadeOut(hd), FadeIn(q_l), FadeIn(q_r), run_time=0.3)
            self.play(q_l.animate.shift(shift_l), run_time=budget * 0.18)
            fill = slab([(-2 * R_HAM, 0), (0, 0), (0, 1), (-2 * R_HAM, 1)], PALETTE[1])
            self.play(FadeIn(fill), run_time=budget * 0.12)
            self.play(Create(bite), run_time=budget * 0.15)
            self.play(FadeOut(q_l), FadeOut(q_r), FadeOut(fill), FadeIn(ham), FadeOut(bite),
                      *self.label_anims(f"Hammersley · {np.pi / 2 + 2 / np.pi:.4f}", color=PALETTE[2],
                                        stroke=PALETTE[2]), run_time=budget * 0.15)
            self.remove(ham)
            ham_end = run(HAM_PTS, motion_hammersley, PALETTE[2], max(0.6, t.get_remaining_duration()),
                          start=1.0, end=2.0)

        # ------------------------------------------------------------ 5. the trick: carve with every angle
        stages = [0.0, 0.15, 0.35, 0.6, 0.85, 1.1, 1.35, HALF_PI]
        images = [carve_image(max(u, 1e-3)) for u in stages]
        walls = [carve_walls(u) for u in stages]
        for im, wl in zip(images, walls):
            pinned(im, wl)
        with self.narrate("Here's the trick: a sofa is whatever survives *every angle* of the turn.") as t:
            self.play(FadeOut(ham_end), FadeOut(hall), *self.label_anims("Carving The Sofa", color=EMPH, stroke=EMPH),
                      FadeIn(images[0]), FadeIn(walls[0]), run_time=0.5)
            per = max(0.2, (t.get_remaining_duration() - 0.2) / (len(stages) - 1))
            for k in range(1, len(stages)):
                self.play(FadeOut(images[k - 1]), FadeIn(images[k]), FadeOut(walls[k - 1]), FadeIn(walls[k]),
                          run_time=per)
        self.play(FadeOut(walls[-1]), run_time=0.3)

        # ------------------------------------------------------------ 6. Gerver
        with self.narrate("In 1992, Joseph Gerver tuned the turn perfectly: "
                          "*eighteen* curved pieces. *2.2195.*") as t:
            self.play(FadeOut(images[-1]), FadeIn(hall),
                      *self.label_anims("Gerver · 2.2195", color=GERVER_COLOR, stroke=GERVER_COLOR), run_time=0.6)
            ger = run(GER_PTS, motion_gerver, GERVER_COLOR, max(0.8, t.get_remaining_duration()), start=0.4, end=2.0)

        with self.narrate("For *32 years,* nobody could beat it, or prove it was the *best.*") as t:
            self.play(*self.label_anims("Best Known · Unproven", color=MUTED, stroke=FAINT), run_time=0.4)
            self.play(Wiggle(ger, scale_value=1.04), run_time=min(1.2, t.get_remaining_duration()))

        # ------------------------------------------------------------ 7. Baek's proof
        with self.narrate("Then in 2024, Jineon Baek posted a *119-page* proof: Gerver's sofa is *optimal.*") as t:
            budget = t.get_remaining_duration()
            self.wait(budget * 0.5)
            self.play(Flash(ger.get_center(), color=EMPH, flash_radius=1.6, line_length=0.5),
                      ger.animate.set_color(EMPH),
                      *self.label_anims("Proof Claimed · 2024", color=EMPH, stroke=EMPH), run_time=0.8)

        with self.narrate("It's still in *peer review.* Its cousin, the *piano mover's problem,* "
                          "is how robots plan their moves.") as t:
            budget = t.get_remaining_duration()
            self.play(*self.label_anims("Under Peer Review", color=PALETTE[2], stroke=PALETTE[2]),
                      run_time=0.4)
            s = ValueTracker(2.0)
            fin = mover(slab(GER_PTS, EMPH), motion_gerver, s)
            self.remove(ger)
            self.add(fin)
            self.play(s.animate.set_value(3.0), run_time=max(0.8, budget * 0.6), rate_func=smooth)
            fin.clear_updaters()

        # ------------------------------------------------------------ 8. outro
        with self.narrate("Follow for more math, made *simple.*"):
            self.play(*self.label_anims(None), run_time=0.4)
        self.wait(0.5)


if __name__ == "__main__":
    optimize_gerver()
