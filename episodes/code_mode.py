"""Episode: Cloudflare's Code Mode, an entire API in ~1,000 tokens.  (narrated, ~50 s, vertical, 3D)

Facts (Cloudflare blog, checked Nov 2026):
- "Code Mode: the better way to use MCP" (2025-09-26): MCP tools become a TypeScript API; the model writes code
  that calls them inside a throwaway V8 isolate (no internet, no filesystem; API keys stay outside the sandbox).
  Argument: models have seen far more real code than tool-call examples (stated as a hypothesis, not measured),
  and chained calls pass results inside the code instead of back through the model.
- "Code Mode: give agents an entire API in 1,000 tokens" (2026-02-20): the Cloudflare API (2,500+ endpoints)
  exposed through two tools, search() and execute(), in ~1,000 tokens. One tool per endpoint would take
  1.17 million tokens (measured with tiktoken). A 99.9% cut in input tokens.

Everything drawn to scale: each tile is 1,000 tokens, so the full stack is 1,170 tiles, and the context window
box holds 200 of them (a 200K-token window). The round-trip counts come from the call diagrams themselves.

Render:  ./make.sh code_mode silent    (no audio, no credits, 720p)
         ./make.sh code_mode           (ElevenLabs, 1080x1920)
"""
import sys
from pathlib import Path

import numpy as np
from manim import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reelearn.scene import EpisodeScene  # noqa: E402
from reelearn.style import *  # noqa: E402,F403

# ================================================================ the numbers (Cloudflare's measurements)
TOKENS_PER_TILE = 1_000
NATIVE_TOKENS = 1_170_000           # one MCP tool per endpoint
CODE_MODE_TOKENS = 1_000            # search() + execute()
CONTEXT_TOKENS = 200_000            # a common context window size, for scale
N_TILES = NATIVE_TOKENS // TOKENS_PER_TILE
N_FIT = CONTEXT_TOKENS // TOKENS_PER_TILE
SAVED = 1 - CODE_MODE_TOKENS / NATIVE_TOKENS
assert (N_TILES, N_FIT) == (1170, 200) and round(SAVED * 100, 1) == 99.9

# ================================================================ token stack layout
COLS, ROWS = 13, 9                  # 117 tiles per layer
LAYERS = -(-N_TILES // (COLS * ROWS))
assert COLS * ROWS * LAYERS >= N_TILES and LAYERS == 10
TILE, GAP, LAYER_H = 0.26, 0.06, 0.3
FIT_LAYERS = N_FIT / (COLS * ROWS)  # 1.71 layers fit in the context window
FIT_COLOR, OVER_COLOR, CODE_COLOR = PALETTE[1], PALETTE[0], EMPH
CAMERA = dict(phi=66 * DEGREES, theta=-58 * DEGREES, zoom=1.0, frame_center=OUT * 1.7)
ORBIT_RATE = 0.1


def tile_pos(k):
    layer, r = divmod(k, COLS * ROWS)
    row, col = divmod(r, COLS)
    step = TILE + GAP
    return np.array([(col - (COLS - 1) / 2) * step, (row - (ROWS - 1) / 2) * step, layer * LAYER_H])


def tile(k, color):
    return Square(side_length=TILE, stroke_width=0, fill_color=color, fill_opacity=0.92).move_to(tile_pos(k))


def context_box():
    """Wireframe box sized to hold exactly N_FIT tiles."""
    step = TILE + GAP
    w, d, h = COLS * step, ROWS * step, FIT_LAYERS * LAYER_H
    z0 = -LAYER_H / 2
    corners = [np.array([sx * w / 2, sy * d / 2, z]) for z in (z0, z0 + h) for sx, sy in
               ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    return VGroup(*[DashedLine(corners[a], corners[b], color=FG, stroke_width=3, dash_length=0.1) for a, b in edges])


# ================================================================ 2D overlays: code panel and call diagrams
MONO = "Menlo"
CODE_LINES = [
    ("// execute()", MUTED),
    ("async () => {", FG),
    ("  const zones = await", FG),
    ("    cloudflare.request({", FG),
    ('      method: "GET",', PALETTE[1]),
    ('      path: "/zones" });', PALETTE[1]),
    ("  return zones.result.length;", FG),
    ("}", FG),
]


def code_panel():
    lines = VGroup(*[Text(s.lstrip(" "), font=MONO, font_size=30, color=c) for s, c in CODE_LINES])
    lines.arrange(DOWN, aligned_edge=LEFT, buff=0.14)
    char_w = Text("M" * 20, font=MONO, font_size=30).width / 20
    for line, (s, _) in zip(lines, CODE_LINES):          # Text drops leading spaces: indent by hand
        line.shift(RIGHT * char_w * (len(s) - len(s.lstrip(" "))))
    box = RoundedRectangle(corner_radius=0.2, width=lines.width + 0.6, height=lines.height + 0.6,
                           stroke_color=FAINT, stroke_width=2.5, fill_color="#0E1236", fill_opacity=0.95)
    return VGroup(box, lines.move_to(box)).move_to([SAFE_CENTER_X, -0.5, 0])


DIAG_Y_MODEL, DIAG_Y_CALLS = 1.6, -1.6
CALL_XS = [-2.2, 0.0, 2.2]


def node(label, pos, color, w=1.6):
    t = T(label, size=26, color=color, weight="MEDIUM")
    box = RoundedRectangle(corner_radius=0.18, width=max(w, t.width + 0.4), height=0.7, stroke_color=color,
                           stroke_width=3, fill_color=interpolate_color(ManimColor(BG_TOP), ManimColor(color), 0.15),
                           fill_opacity=0.95)
    return VGroup(box, t.move_to(box)).move_to(pos)


def tool_call_route():
    """Classic MCP: model -> call -> model -> call -> ... every result passes back through the model."""
    model = np.array([0, DIAG_Y_MODEL, 0])
    route = [model]
    for x in CALL_XS:
        route += [np.array([x, DIAG_Y_CALLS, 0]), model]
    return route


def code_route():
    """Code Mode: model -> sandbox runs all calls in a row -> model once."""
    model = np.array([0, DIAG_Y_MODEL, 0])
    return [model, *[np.array([x, DIAG_Y_CALLS, 0]) for x in CALL_XS], model]


def trips_through_model(route):
    return sum(1 for p in route[1:] if p[1] == DIAG_Y_MODEL)


TRIPS_TOOL, TRIPS_CODE = trips_through_model(tool_call_route()), trips_through_model(code_route())
assert (TRIPS_TOOL, TRIPS_CODE) == (3, 1)


def route_path(route, color):
    return VMobject(color=color, stroke_width=4).set_points_as_corners(route)


# ================================================================ scene
class CodeMode(EpisodeScene):
    def construct(self):
        self.set_camera_orientation(**CAMERA)
        self.begin_ambient_camera_rotation(rate=ORBIT_RATE)

        tiles = VGroup(*[tile(k, FIT_COLOR if k < N_FIT else OVER_COLOR) for k in range(N_TILES)])
        layers = [VGroup(*tiles[i:i + COLS * ROWS]) for i in range(0, N_TILES, COLS * ROWS)]
        box = context_box()
        one = Square(side_length=TILE * 1.6, stroke_width=2, stroke_color=WHITE, fill_color=CODE_COLOR,
                     fill_opacity=1).move_to(ORIGIN)

        def pinned(*mobs):
            self.overlay(*mobs)
            for m in mobs:
                self.remove(m)
            return mobs

        # ------------------------------------------------------------ 1. hook: the whole stack collapses to one tile
        self.add(tiles, box)                               # on screen from frame 0
        with self.narrate("Cloudflare fit its *entire* API, 2,500 endpoints, into about *a thousand* tokens.") as t:
            self.set_label("1,170,000 Tokens", color=OVER_COLOR, stroke=OVER_COLOR, run_time=0.2)
            self.wait(max(0, t.get_remaining_duration() * 0.35))
            self.play(*[tl.animate.move_to(ORIGIN).set_opacity(0) for tl in tiles], FadeIn(one, scale=0.2),
                      FadeOut(box), *self.label_anims("~1,000 Tokens", color=CODE_COLOR, stroke=CODE_COLOR),
                      run_time=max(0.8, t.get_remaining_duration() - 0.2), rate_func=rate_functions.ease_in_cubic)

        # rewind: rebuild the stack for real
        tiles = VGroup(*[tile(k, FIT_COLOR if k < N_FIT else OVER_COLOR) for k in range(N_TILES)])
        layers = [VGroup(*tiles[i:i + COLS * ROWS]) for i in range(0, N_TILES, COLS * ROWS)]
        fit_layers, over_layers = layers[:2], layers[2:]

        # ------------------------------------------------------------ 2. MCP stuffs every tool into context
        with self.narrate("Normally, every *MCP tool* gets described inside the AI's *context window.*") as t:
            self.play(FadeOut(one), Create(box), *self.label_anims("1 Tile = 1,000 Tokens"), run_time=0.6)
            self.play(LaggedStart(*[FadeIn(l, shift=IN * 0.4) for l in fit_layers], lag_ratio=0.5),
                      *self.label_anims("Context Window: 200K", color=FIT_COLOR, stroke=FIT_COLOR),
                      run_time=max(0.8, t.get_remaining_duration()))

        # ------------------------------------------------------------ 3. overflow
        with self.narrate("For Cloudflare's API, that's *1.17 million* tokens. "
                          "Way past what most models can even read.") as t:
            self.play(LaggedStart(*[FadeIn(l, shift=IN * 0.4) for l in over_layers], lag_ratio=0.35),
                      *self.label_anims("1.17M Tokens · Overflow", color=OVER_COLOR, stroke=OVER_COLOR),
                      run_time=t.get_remaining_duration() * 0.75)
            self.play(box.animate.set_color(OVER_COLOR), run_time=0.4)

        # ------------------------------------------------------------ 4. Code Mode: two tools
        one = Square(side_length=TILE * 1.6, stroke_width=2, stroke_color=WHITE, fill_color=CODE_COLOR,
                     fill_opacity=1).move_to(ORIGIN)
        tools = VGroup(badge("search()", size=30, color=CODE_COLOR, stroke=CODE_COLOR),
                       badge("execute()", size=30, color=CODE_COLOR, stroke=CODE_COLOR)).arrange(RIGHT, buff=0.4)
        tools.move_to([SAFE_CENTER_X, -2.2, 0])
        pinned(tools)
        with self.narrate("Code Mode flips it. The AI gets just *two* tools: *search,* and *execute.*") as t:
            budget = t.get_remaining_duration()
            self.play(*[tl.animate.move_to(ORIGIN).set_opacity(0) for tl in tiles], FadeOut(box),
                      FadeIn(one, scale=0.2), *self.label_anims("~1,000 Tokens", color=CODE_COLOR, stroke=CODE_COLOR),
                      run_time=budget * 0.45, rate_func=rate_functions.ease_in_cubic)
            self.remove(tiles)
            self.play(LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in tools], lag_ratio=0.5),
                      run_time=max(0.6, t.get_remaining_duration()))

        # ------------------------------------------------------------ 5. it writes code
        panel = code_panel()
        pinned(panel)
        with self.narrate("It *writes code* to search the API, then runs code that *calls* it.") as t:
            self.play(FadeOut(tools), FadeOut(one), FadeIn(panel[0]),
                      *self.label_anims("Code, Not Tool Calls", color=CODE_COLOR, stroke=CODE_COLOR), run_time=0.5)
            self.play(LaggedStart(*[AddTextLetterByLetter(l, time_per_char=0.01) for l in panel[1]], lag_ratio=0.6),
                      run_time=max(1.0, t.get_remaining_duration()))

        with self.narrate("Cloudflare's bet: models have read *mountains* of real code, "
                          "but very few *made-up* tool calls.") as t:
            self.play(Indicate(panel[1], color=PALETTE[1], scale_factor=1.04),
                      *self.label_anims("Models Know Code"), run_time=min(1.2, t.get_remaining_duration()))

        # ------------------------------------------------------------ 6. chaining: round trips through the model
        model = node("AI Model", [0, DIAG_Y_MODEL, 0], EMPH, w=2.4)
        calls = VGroup(*[node(f"Call {k + 1}", [x, DIAG_Y_CALLS, 0], PALETTE[4]) for k, x in enumerate(CALL_XS)])
        p_tool = route_path(tool_call_route(), OVER_COLOR)
        sandbox = RoundedRectangle(corner_radius=0.25, width=6.8, height=1.3, stroke_color=CODE_COLOR,
                                   stroke_width=3, fill_opacity=0).move_to([0, DIAG_Y_CALLS, 0])
        sb_tag = T("Sandbox", size=24, color=CODE_COLOR, weight="MEDIUM").next_to(sandbox, DOWN, buff=0.12)
        p_code = route_path(code_route(), CODE_COLOR)
        pinned(model, calls, p_tool, sandbox, sb_tag, p_code)
        with self.narrate("With tool calls, every result goes *back* through the model.") as t:
            self.play(FadeOut(panel), FadeIn(model), FadeIn(calls), run_time=0.5)
            self.play(Create(p_tool), *self.label_anims(f"{TRIPS_TOOL} Trips Through The Model", color=OVER_COLOR,
                                                        stroke=OVER_COLOR),
                      run_time=max(0.8, t.get_remaining_duration()), rate_func=linear)

        with self.narrate("In code, results flow *straight* to the next call.") as t:
            self.play(FadeOut(p_tool), FadeIn(sandbox), FadeIn(sb_tag), run_time=0.4)
            self.play(Create(p_code), *self.label_anims(f"{TRIPS_CODE} Trip Through The Model", color=CODE_COLOR,
                                                        stroke=CODE_COLOR),
                      run_time=max(0.8, t.get_remaining_duration()), rate_func=linear)

        # ------------------------------------------------------------ 7. the sandbox
        rules = VGroup(*[badge(s, size=30, color=FG, stroke=FAINT) for s in ("No Files", "No Secrets", "No Internet")])
        rules.arrange(DOWN, buff=0.3).move_to([SAFE_CENTER_X, -0.3, 0])
        cage = RoundedRectangle(corner_radius=0.3, width=rules.width + 1.2, height=rules.height + 1.0,
                                stroke_color=CODE_COLOR, stroke_width=4).move_to(rules)
        cage_tag = T("Throwaway V8 Isolate", size=26, color=CODE_COLOR, weight="MEDIUM").next_to(cage, UP, buff=0.15)
        pinned(rules, cage, cage_tag)
        with self.narrate("That code runs in a throwaway *sandbox:* no files, no secrets, "
                          "and no internet by default.") as t:
            self.play(*[FadeOut(m) for m in (model, calls, p_code, sandbox, sb_tag)],
                      Create(cage), FadeIn(cage_tag), *self.label_anims("Safe By Default"), run_time=0.6)
            self.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.3) for r in rules], lag_ratio=0.6),
                      run_time=max(0.8, t.get_remaining_duration()))

        # ------------------------------------------------------------ 8. the payoff, to scale again
        tiles = VGroup(*[tile(k, OVER_COLOR) for k in range(N_TILES)]).set_opacity(0.35)
        one = Square(side_length=TILE * 1.6, stroke_width=2, stroke_color=WHITE, fill_color=CODE_COLOR,
                     fill_opacity=1).move_to(np.array([0, 0, LAYERS * LAYER_H + 0.4]))
        with self.narrate("The result: *99.9 percent* fewer input tokens.") as t:
            self.play(*[FadeOut(m) for m in (rules, cage, cage_tag)], FadeIn(tiles), run_time=0.6)
            self.play(FadeIn(one, scale=3), *self.label_anims(f"{NATIVE_TOKENS:,} → ~{CODE_MODE_TOKENS:,}",
                                                               color=CODE_COLOR, stroke=CODE_COLOR),
                      run_time=0.6)
            self.play(Flash(one.get_center(), color=CODE_COLOR, flash_radius=0.5, line_length=0.3), run_time=0.5)
            self.play(tiles.animate.set_opacity(0.12), run_time=max(0.4, t.get_remaining_duration()))

        # ------------------------------------------------------------ 9. outro
        with self.narrate("Follow for more software engineering, made *simple.*"):
            self.play(*self.label_anims(None), run_time=0.4)
        self.wait(0.5)
