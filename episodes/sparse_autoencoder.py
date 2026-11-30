"""Episode: one neuron, four meanings. How a sparse autoencoder pulls them apart.  (narrated, ~50 s, vertical, 3D)

Interview question (Anthropic): a one-layer transformer with a 512-neuron MLP. One neuron fires on academic
citations, English dialogue, HTTP requests and Korean text. How do you find units that each mean one thing?
Answer: train a sparse autoencoder on the MLP activations, with many more latents than neurons. This is the setup
of Anthropic's "Towards Monosemanticity" (2023), whose main run used 4,096 latents on the 512 neurons.

Truthful visuals: the superposition scene is a real toy model (3 "neurons", 6 sparse features packed into it), and
the decoder directions you watch lock onto the features come from a real sparse autoencoder trained below with
numpy (snapshots of its actual training run). The check scene shows the two standard checks as a procedure.

Render:  ./make.sh sparse_autoencoder silent    (no audio, no credits, 720p)
         ./make.sh sparse_autoencoder           (ElevenLabs, 1080x1920)
"""
import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reelearn.scene import EpisodeScene  # noqa: E402
from reelearn.style import *  # noqa: E402,F403

# ================================================================ toy model: 6 sparse features in 3 neurons
NAMES = ["Citations", "Dialogue", "HTTP", "Korean", "DNA", "Base64"]
COLORS = [PALETTE[0], PALETTE[1], PALETTE[4], PALETTE[3], PALETTE[2], "#F472B6"]
P_ON, LO, HI = 0.08, 0.5, 1.5        # each feature is on 8% of the time, with strength 0.5..1.5


def feature_directions():
    """6 maximally spread directions (icosahedron axes), rotated so neuron 1 (x) reads exactly the first four."""
    phi = (1 + 5 ** 0.5) / 2
    base = np.array([[0, 1, phi], [0, 1, -phi], [1, phi, 0], [-1, phi, 0], [phi, 0, 1], [phi, 0, -1]], float)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    rng, best = np.random.default_rng(0), None
    for _ in range(4000):
        a, b, c, d = (q := rng.normal(size=4)) / np.linalg.norm(q)
        R = np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
                      [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                      [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])
        F = base @ R.T
        F *= np.sign(F[:, :1] + 1e-9)
        x = np.sort(F[:, 0])[::-1]
        score = x[3] - max(abs(x[4]), abs(x[5]))
        if best is None or score > best[0]:
            best = (score, F)
    F = best[1]
    return F[np.argsort(-F[:, 0])]


F = feature_directions()
assert (F[:4, 0] > 0.45).all() and (np.abs(F[4:, 0]) < 0.05).all()   # neuron 1 mixes 4 features, ignores 2


def sample(rng, n):
    a = (rng.random((n, len(F))) < P_ON) * rng.uniform(LO, HI, (n, len(F)))
    return a, a @ F


def train_sae(m=6, steps=8000, lam=0.5, lr=3e-3, seed=0, n_snaps=90):
    """A real sparse autoencoder: f = ReLU(W_e(x - b_d) + b_e), x_hat = W_d f + b_d,
    loss = |x - x_hat|^2 + lam * sum_i f_i |W_d[:, i]|.  Adam, plain numpy. Returns decoder-direction snapshots."""
    rng = np.random.default_rng(seed)
    d = F.shape[1]
    Wd = rng.normal(size=(d, m)); Wd /= np.linalg.norm(Wd, axis=0)
    params = [Wd, Wd.T.copy(), np.zeros(m), np.zeros(d)]
    mom = [np.zeros_like(p) for p in params]; var = [np.zeros_like(p) for p in params]
    at = set(np.unique(np.geomspace(1, steps, n_snaps).astype(int)))
    snaps = [Wd / np.linalg.norm(Wd, axis=0)]
    for t in range(1, steps + 1):
        Wd, We, be, bd = params
        _, X = sample(rng, 512)
        pre = (X - bd) @ We.T + be
        f = np.maximum(pre, 0)
        nrm = np.linalg.norm(Wd, axis=0)
        g = 2 * (f @ Wd.T + bd - X) / len(X)
        gpre = (g @ Wd + lam * nrm / len(X)) * (pre > 0)
        grads = [g.T @ f + lam * (f.sum(0) / len(X)) * Wd / nrm, gpre.T @ (X - bd), gpre.sum(0),
                 g.sum(0) - (gpre @ We).sum(0)]
        step = lr * min(1, 2 * (1 - t / steps))
        for i, gr in enumerate(grads):
            mom[i] = 0.9 * mom[i] + 0.1 * gr
            var[i] = 0.999 * var[i] + 0.001 * gr ** 2
            params[i] -= step * (mom[i] / (1 - 0.9 ** t)) / (np.sqrt(var[i] / (1 - 0.999 ** t)) + 1e-8)
        if t in at:
            snaps.append(params[0] / np.linalg.norm(params[0], axis=0))
    return snaps


SNAPS = train_sae()
COS = F @ SNAPS[-1]                          # feature x latent
MATCH = COS.argmax(0)                        # which feature each latent learned
assert sorted(MATCH) == list(range(6)) and COS.max(0).min() > 0.97, "SAE did not recover every feature"

CLOUD = sample(np.random.default_rng(3), 900)[1]
CLOUD = CLOUD[np.linalg.norm(CLOUD, axis=1) > 0.3][:180]

# ================================================================ layout
L = 2.9                                      # feature arrow length (scene units)
CLOUD_SCALE = L / HI
CAMERA = dict(phi=68 * DEGREES, theta=-50 * DEGREES, zoom=1.0, frame_center=OUT * 0.3)
ORBIT_RATE = 0.1
TOY_VIEW = dict(phi=75 * DEGREES, theta=-50 * DEGREES)  # best label separation over a sweep of camera angles
MONO = "Menlo"
HANGUL = "Apple SD Gothic Neo"

HOOK_CHIPS = [   # (text, font, color, start position): fly into the neuron from frame 0
    ("(Smith et al., 2019)", FONT, COLORS[0], (-1.3, 3.0)),
    ('"Where were you?" she said.', FONT, COLORS[1], (0.9, -3.0)),
    ("GET /index.html HTTP/1.1", MONO, COLORS[2], (-0.9, -2.1)),
    ("안녕하세요, 반갑습니다", HANGUL, COLORS[3], (1.4, 2.1)),
]


def chip(text, font, color, size=30):
    t = Text(text, font=font, font_size=size, color=color, weight="MEDIUM")
    box = RoundedRectangle(corner_radius=0.16, width=t.width + 0.4, height=t.height + 0.3, stroke_color=color,
                           stroke_width=2.5, fill_color=interpolate_color(ManimColor(BG_TOP), ManimColor(color), 0.15),
                           fill_opacity=0.95)
    return VGroup(box, t.move_to(box))


def neuron():
    core = Sphere(radius=0.62, resolution=(16, 16)).set_color(FG)
    halo1 = Sphere(radius=0.95, resolution=(14, 14)).set_color(FG).set_opacity(0.16)
    halo2 = Sphere(radius=1.35, resolution=(12, 12)).set_color(FG).set_opacity(0.06)
    return VGroup(core, halo1, halo2)


def lattice(n, step, z):
    xs = (np.arange(n) - (n - 1) / 2) * step
    return [np.array([x, y, z]) for y in xs for x in xs]


# ================================================================ scene
class SparseAutoencoder(EpisodeScene):
    def toy_center(self, drop=0.05):
        """Camera target that centers the toy model's projected bounding box (labels included) on screen,
        then lowers it a little so the top label clears the captions."""
        pts = np.array([L * 1.22 * f for f in F] + [3.45 * v for v in (RIGHT, UP, OUT)] + [ORIGIN])
        R = rotation_matrix(-TOY_VIEW["phi"], RIGHT) @ rotation_matrix(-TOY_VIEW["theta"] - PI / 2, OUT)
        P = pts @ R.T
        c = (P.min(0) + P.max(0)) / 2
        return R.T @ np.array([c[0], c[1] + drop, 0])

    def construct(self):
        self.set_camera_orientation(**CAMERA)
        self.begin_ambient_camera_rotation(rate=ORBIT_RATE)

        def pinned(*mobs):
            self.overlay(*mobs)
            for m in mobs:
                self.remove(m)
            return mobs

        # ------------------------------------------------------------ 1. hook: four kinds of text hit one neuron
        cell = neuron()
        chips = [chip(s, f, c).move_to([x, y, 0]) for s, f, c, (x, y) in HOOK_CHIPS]
        self.add(cell)
        self.overlay(*chips)                                  # on screen from frame 0

        def hit(k):
            ring = Circle(radius=0.6, color=COLORS[k], stroke_width=6)
            pinned(ring)
            return Succession(
                chips[k].animate(rate_func=rate_functions.ease_in_quad).move_to(ORIGIN).scale(0.15).set_opacity(0),
                AnimationGroup(FadeIn(ring, run_time=0.01),
                               ring.animate.scale(3.2).set_stroke(opacity=0),
                               cell[0].animate.set_color(COLORS[k]), cell[1].animate.set_color(COLORS[k])))

        with self.narrate("Can you answer this *Anthropic* interview question?") as t:
            self.set_label("Interview Question", color=EMPH, stroke=EMPH, run_time=0.2)
            self.play(LaggedStart(*[hit(k) for k in range(4)], lag_ratio=0.45),
                      run_time=max(1.6, t.get_remaining_duration() - 0.1))

        # ------------------------------------------------------------ 2. tangled: four orbits around one cell
        tilts = [(0, RIGHT), (PI / 2.6, RIGHT), (PI / 2.6, UP), (PI / 2.2, RIGHT + UP)]
        rings = VGroup(*[Circle(radius=1.8, color=COLORS[k], stroke_width=3, stroke_opacity=0.8)
                         .rotate(a, axis) for k, (a, axis) in enumerate(tilts)])
        clock = ValueTracker(0)
        electrons = VGroup(*[Dot3D(radius=0.11, color=COLORS[k], resolution=(6, 6)) for k in range(4)])
        for k, e in enumerate(electrons):
            e.add_updater(lambda m, k=k: m.move_to(rings[k].point_from_proportion(
                (clock.get_value() * (0.35 + 0.08 * k) + k / 4) % 1)))
        clock.add_updater(lambda m, dt: m.increment_value(dt))
        self.add(clock)
        with self.narrate("One neuron fires for citations, dialogue, HTTP requests, and *Korean.* "
                          "How do you find units that each mean *one* thing?") as t:
            budget = t.get_remaining_duration()
            self.play(*self.label_anims("Neuron · 1 of 512 · Polysemantic", color=EMPH, stroke=EMPH), run_time=0.3)
            for k in range(4):
                self.play(Create(rings[k]), FadeIn(electrons[k]),
                          cell[0].animate.set_color(COLORS[k]), run_time=budget * 0.12)
            self.play(cell[0].animate.set_color(interpolate_color(ManimColor(COLORS[0]), ManimColor(COLORS[2]), 0.5)),
                      run_time=max(0.3, t.get_remaining_duration()))

        # ------------------------------------------------------------ 3. the answer: a sparse autoencoder
        ins = lattice(4, 0.36, -2.3)
        mids = lattice(10, 0.36, 0.0)
        outs = lattice(4, 0.36, 2.3)
        dots_in = VGroup(*[Dot3D(p, radius=0.07, color=MUTED, resolution=(5, 5)) for p in ins])
        dots_mid = VGroup(*[Dot3D(p, radius=0.06, color=FAINT, resolution=(5, 5)) for p in mids])
        dots_out = VGroup(*[Dot3D(p, radius=0.07, color=MUTED, resolution=(5, 5)) for p in outs])

        def frustum(a, b):
            ca = [a[0], a[3], a[-1], a[-4]]
            cb = [b[0], b[9], b[-1], b[-10]] if len(b) == 100 else [b[0], b[3], b[-1], b[-4]]
            return VGroup(*[Line(p, q, color=FAINT, stroke_width=2, stroke_opacity=0.8) for p, q in zip(ca, cb)])

        wires = VGroup(frustum(ins, mids), frustum(outs, mids))
        rng = np.random.default_rng(7)
        active = [12, 47, 83]
        act_colors = [COLORS[3], COLORS[0], COLORS[2]]

        def flow(src, dst, color):
            p = Dot3D(src, radius=0.07, color=color, resolution=(5, 5))
            return Succession(FadeIn(p, run_time=0.05), p.animate(rate_func=rate_functions.ease_in_out_sine)
                              .move_to(dst), FadeOut(p, run_time=0.1))

        with self.narrate("The answer: train a *sparse autoencoder* on the MLP activations.") as t:
            budget = t.get_remaining_duration()
            for e in electrons:
                e.clear_updaters()
            self.play(FadeOut(cell), FadeOut(rings), FadeOut(electrons),
                      *self.label_anims("Sparse Autoencoder", color=EMPH, stroke=EMPH), run_time=0.5)
            self.play(LaggedStart(FadeIn(dots_in, shift=OUT * 0.3), Create(wires[0]),
                                  LaggedStart(*[FadeIn(d, scale=0.3) for d in dots_mid], lag_ratio=0.01),
                                  Create(wires[1]), FadeIn(dots_out, shift=IN * 0.3), lag_ratio=0.35),
                      run_time=max(1.0, budget * 0.8 - 0.5))
            self.wait(max(0, t.get_remaining_duration()))

        with self.narrate("Way *more* latents than neurons, but only a *few* allowed to light up.") as t:
            budget = t.get_remaining_duration()
            self.play(*self.label_anims("512 Neurons → 4,096 Latents"), run_time=0.3)
            waves = []
            for j, c in zip(active, act_colors):
                waves += [flow(ins[i], mids[j], c) for i in rng.choice(16, 3, replace=False)]
            self.play(LaggedStart(*waves, lag_ratio=0.12), run_time=budget * 0.4)
            self.play(*[dots_mid[j].animate.scale(2.6).set_color(c) for j, c in zip(active, act_colors)],
                      run_time=budget * 0.15)
            outs_flow = [flow(mids[j], outs[i], c) for j, c in zip(active, act_colors)
                         for i in rng.choice(16, 3, replace=False)]
            self.play(LaggedStart(*outs_flow, lag_ratio=0.1), run_time=max(0.5, t.get_remaining_duration() - 0.1))

        # ------------------------------------------------------------ 4. why: superposition in a toy model
        axes = VGroup(*[DashedLine(-3.0 * v, 3.0 * v, color=MUTED, stroke_width=2, dash_length=0.12)
                        for v in (RIGHT, UP, OUT)])
        ax_labels = [T("Neuron 1", size=24, color=MUTED, weight="MEDIUM").move_to(3.45 * RIGHT)]  # the one we follow
        arrows = VGroup(*[Arrow3D(ORIGIN, L * F[k], color=COLORS[k], thickness=0.025, height=0.28,
                                  base_radius=0.09, resolution=8) for k in range(6)])
        names = [T(NAMES[k], size=26, color=COLORS[k]).move_to(L * F[k] * 1.22) for k in range(6)]

        with self.narrate("Why it works: the model knows more *features* than it has neurons.") as t:
            budget = t.get_remaining_duration()
            self.stop_ambient_camera_rotation()
            self.move_camera(**TOY_VIEW, frame_center=self.toy_center(), run_time=0.6,
                             added_anims=[FadeOut(dots_in), FadeOut(dots_mid), FadeOut(dots_out), FadeOut(wires),
                                          *self.label_anims("Toy Model · 3 Neurons, 6 Features")])
            self.begin_camera_sway(amplitude=5 * DEGREES, period=14)
            self.billboard(*ax_labels)
            for m in ax_labels:
                self.remove(m)
            self.play(Create(axes), *[FadeIn(m) for m in ax_labels], run_time=budget * 0.3)
            self.billboard(*names)
            for m in names:
                self.remove(m)
            self.play(LaggedStart(*[AnimationGroup(GrowFromPoint(arrows[k], ORIGIN), FadeIn(names[k]))
                                    for k in range(6)], lag_ratio=0.3),
                      run_time=max(0.8, t.get_remaining_duration() - 0.1))

        # projections of the four mixed features onto neuron 1
        proj = VGroup(*[DashedLine(L * F[k], L * F[k, 0] * RIGHT, color=COLORS[k], stroke_width=3, dash_length=0.08)
                        for k in range(4)])
        marks = VGroup(*[Dot3D(L * F[k, 0] * RIGHT, radius=0.09 + 0.05 * (k % 2), color=COLORS[k],
                               resolution=(6, 6)).set_opacity(0.9 - 0.3 * (k % 2)) for k in range(4)])
        with self.narrate("So it packs them into *overlapping* directions. Each neuron reads a *blend.*") as t:
            budget = t.get_remaining_duration()
            self.play(axes[0].animate.set_stroke(color=EMPH, width=4),
                      ax_labels[0].animate.set_color(EMPH),
                      *self.label_anims("Neuron 1 Reads 4 Features", color=EMPH, stroke=EMPH),
                      *[arrows[k].animate.set_opacity(0.25) for k in (4, 5)],
                      *[names[k].animate.set_opacity(0.3) for k in (4, 5)], run_time=budget * 0.3)
            self.play(LaggedStart(*[AnimationGroup(Create(proj[k]), FadeIn(marks[k], scale=0.3))
                                    for k in range(4)], lag_ratio=0.35),
                      run_time=max(0.6, t.get_remaining_duration() - 0.1))

        # sparse data lies along the feature rays
        cloud = VGroup(*[Dot3D(p * CLOUD_SCALE, radius=0.045, color=FG, resolution=(4, 4)) for p in CLOUD])
        with self.narrate("But real features are *rare.* Only a few are on at once.") as t:
            budget = t.get_remaining_duration()
            self.play(FadeOut(proj), FadeOut(marks), axes[0].animate.set_stroke(color=MUTED, width=2),
                      ax_labels[0].animate.set_color(MUTED),
                      *[arrows[k].animate.set_opacity(0.35) for k in range(6)],
                      *[names[k].animate.set_opacity(1) for k in range(6)],
                      *self.label_anims("Real Data · Spikes Along Features"), run_time=budget * 0.25)
            self.play(LaggedStart(*[FadeIn(d, scale=0.2) for d in cloud], lag_ratio=0.01),
                      run_time=max(0.6, t.get_remaining_duration() - 0.1))

        # ------------------------------------------------------------ 5. real training: latents lock onto features
        step = ValueTracker(0)

        def decoder_lines():
            s = step.get_value()
            i = min(int(s), len(SNAPS) - 2)
            w = s - i
            D = (1 - w) * SNAPS[i] + w * SNAPS[i + 1]
            D = D / np.linalg.norm(D, axis=0)
            group = VGroup()
            for j in range(D.shape[1]):
                c = F[MATCH[j]] @ D[:, j]
                color = interpolate_color(ManimColor(FG), ManimColor(COLORS[MATCH[j]]), np.clip((c - 0.6) / 0.38, 0, 1))
                group.add(Line(ORIGIN, D[:, j] * L * 1.08, color=color, stroke_width=7))
                group.add(Dot3D(D[:, j] * L * 1.08, radius=0.1, color=color, resolution=(6, 6)))
            return group

        lines = always_redraw(decoder_lines)
        with self.narrate("The autoencoder's penalty keeps most latents at *zero,* so to rebuild the data, "
                          "each one has to lock onto *one* feature.") as t:
            self.play(FadeIn(lines), cloud.animate.set_opacity(0.35),
                      *self.label_anims("Real Training Run · 6 Latents"), run_time=0.5)
            self.play(step.animate.set_value(len(SNAPS) - 1), rate_func=rate_functions.ease_in_out_sine,
                      run_time=max(1.0, t.get_remaining_duration() - 0.6))
            self.play(*self.label_anims("Every Latent = One Feature", color=PALETTE[1], stroke=PALETTE[1]),
                      run_time=0.3)

        # ------------------------------------------------------------ 6. check it (2D)
        rows_data = [(1.00, "안녕하세요, 반갑습니다"), (0.72, "서울에서 만나요"), (0.46, "감사합니다"),
                     (0.22, "한국어"), (0.0, "Hello, how are you?")]
        rows = VGroup()
        for s, text in rows_data:
            track = RoundedRectangle(corner_radius=0.08, width=1.6, height=0.22, stroke_width=0,
                                     fill_color=FAINT, fill_opacity=0.6)
            bar = RoundedRectangle(corner_radius=0.08, width=max(0.02, 1.6 * s), height=0.22, stroke_width=0,
                                   fill_color=COLORS[3], fill_opacity=1).align_to(track, LEFT)
            font = HANGUL if s > 0 else FONT
            label = Text(text, font=font, font_size=28, color=FG if s > 0 else MUTED, weight="MEDIUM")
            row = VGroup(VGroup(track, bar), label).arrange(RIGHT, buff=0.35)
            rows.add(row)
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.42).move_to([SAFE_CENTER_X, -0.6, 0])
        head = T("Korean latent: what makes it fire?", size=26, color=MUTED, weight="MEDIUM")
        head.next_to(rows, UP, buff=0.55)
        cross = Cross(rows[-1][0], stroke_color=COLORS[0], stroke_width=5).scale(0.7)
        pinned(head, *rows, cross)

        with self.narrate("Then *check* it. Read its examples at *every* strength, not just the top ones.") as t:
            budget = t.get_remaining_duration()
            self.camera.theta_tracker.clear_updaters()
            self.play(FadeOut(lines), FadeOut(cloud), FadeOut(arrows), FadeOut(axes),
                      *[FadeOut(m) for m in names + ax_labels],
                      *self.label_anims("Check 1 · Every Strength", color=COLORS[3], stroke=COLORS[3]),
                      run_time=0.5)
            self.remove(lines)
            self.play(FadeIn(head, shift=DOWN * 0.2), run_time=0.3)
            self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.3) for r in rows], lag_ratio=0.35),
                      run_time=budget * 0.55)
            self.play(Create(cross), run_time=max(0.3, t.get_remaining_duration() - 0.1))

        # steering: clamp the latent high
        track = Line(LEFT * 2.2, RIGHT * 2.2, color=FAINT, stroke_width=10).move_to([SAFE_CENTER_X, 1.2, 0])
        fill = Line(track.get_start(), track.get_start() + RIGHT * 0.01, color=COLORS[3], stroke_width=10)
        knob = Circle(radius=0.22, color=FG, fill_color=COLORS[3], fill_opacity=1, stroke_width=4).move_to(track.get_start())
        slider_label = T("Korean latent", size=26, color=MUTED, weight="MEDIUM").next_to(track, UP, buff=0.45)
        prompt = Text("The weather today is", font=FONT, font_size=34, color=FG, weight="MEDIUM")
        reply = Text("오늘 날씨가 정말 좋네요", font=HANGUL, font_size=34, color=COLORS[3], weight="BOLD")
        out_box = RoundedRectangle(corner_radius=0.2, width=6.4, height=2.2, stroke_color=FAINT, stroke_width=2.5,
                                   fill_color="#0E1236", fill_opacity=0.95).move_to([SAFE_CENTER_X, -1.7, 0])
        VGroup(prompt, reply).arrange(DOWN, buff=0.3).move_to(out_box)
        out_head = T("Model output", size=22, color=MUTED, weight="MEDIUM").next_to(out_box, UP, buff=0.2)\
            .align_to(out_box, LEFT).shift(RIGHT * 0.2)
        pinned(track, fill, knob, slider_label, out_box, out_head, prompt, reply)
        fill.add_updater(lambda m: m.put_start_and_end_on(track.get_start(), knob.get_center() + RIGHT * 0.001))

        with self.narrate("Then *crank it up.* The model should start writing *Korean.*") as t:
            budget = t.get_remaining_duration()
            self.play(FadeOut(head), FadeOut(rows), FadeOut(cross),
                      *self.label_anims("Check 2 · Steer It", color=COLORS[3], stroke=COLORS[3]), run_time=0.4)
            self.play(FadeIn(track), FadeIn(fill), FadeIn(knob), FadeIn(slider_label),
                      FadeIn(out_box), FadeIn(out_head), FadeIn(prompt), run_time=0.4)
            self.play(knob.animate.move_to(track.get_end()), rate_func=rate_functions.ease_in_out_cubic,
                      run_time=budget * 0.35)
            self.play(AddTextLetterByLetter(reply), run_time=max(0.5, t.get_remaining_duration() - 0.1))

        # ------------------------------------------------------------ 7. outro
        with self.narrate("Follow for more AI interview questions, explained in *under a minute.*") as t:
            self.play(*self.label_anims(None), run_time=0.3)
        self.wait(0.5)
