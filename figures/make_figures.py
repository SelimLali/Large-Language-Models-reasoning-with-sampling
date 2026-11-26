"""Figures for this repository, drawn from their formulas (standard library only).

power_sampling_sharpening.svg: a base distribution p over reasoning paths and the power distribution
p^alpha (alpha = 4) targeted by power sampling, both normalised to the same area.

power_sampling_blockwise_mh.svg: blockwise Metropolis-Hastings power sampling, as implemented in
scripts/generate_math500.py (power_sampling_blockwise_mh):
  1. extend the completion by B tokens sampled from the base model at temperature 1/alpha (the proposal);
  2. N_MCMC times: pick a random completion token t, resample every token after it with the proposal, and
     accept with the Metropolis-Hastings probability for the target p^alpha, otherwise keep the current text;
  3. keep the result and extend by the next block, until the completion reaches its length limit.
  The prompt is never resampled.

Usage: python3 make_figures.py [output_folder]   (default: the folder of this script)"""
import math
import os
import sys

FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"


def sharpening_svg():
    W, H = 600, 360
    X0, X1 = 36, 564          # plot area, x
    BASE = 300                # baseline y
    TOP = 70                  # highest point of the tallest curve
    ALPHA = 4.0
    COMP = [(0.30, -1.65, 0.55), (0.45, 0.0, 0.48), (0.25, 1.75, 0.55)]   # weight, mean, sd

    def p(x):
        return sum(w / (s * math.sqrt(2 * math.pi)) * math.exp(-0.5 * ((x - m) / s) ** 2) for w, m, s in COMP)

    xs = [-3.6 + 7.2 * i / 400 for i in range(401)]
    dx = xs[1] - xs[0]
    base = [p(x) for x in xs]
    power = [v ** ALPHA for v in base]
    za, zb = sum(base) * dx, sum(power) * dx
    base = [v / za for v in base]
    power = [v / zb for v in power]
    peak = max(max(base), max(power))
    X = lambda x: X0 + (x - xs[0]) / (xs[-1] - xs[0]) * (X1 - X0)
    Y = lambda v: BASE - v / peak * (BASE - TOP)

    def area(vals):
        pts = " ".join("%.1f,%.1f" % (X(x), Y(v)) for x, v in zip(xs, vals))
        return "M %.1f,%d L %s L %.1f,%d Z" % (X(xs[0]), BASE, pts, X(xs[-1]), BASE)

    def line(vals):
        return "M " + " L ".join("%.1f,%.1f" % (X(x), Y(v)) for x, v in zip(xs, vals))

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img">
<title>Power sampling sharpens the base distribution</title>
<desc>A base model distribution p over reasoning paths, in grey, and the power distribution p to the power 4, in red, which concentrates the probability mass on the highest-likelihood paths.</desc>
<rect width="{W}" height="{H}" fill="#ffffff"/>
<path d="{area(base)}" fill="#94a3b8" fill-opacity="0.45"/>
<path d="{line(base)}" fill="none" stroke="#64748b" stroke-width="2"/>
<path d="{area(power)}" fill="#8c1515" fill-opacity="0.30"/>
<path d="{line(power)}" fill="none" stroke="#8c1515" stroke-width="2.4"/>
<line x1="{X0 - 6}" y1="{BASE}" x2="{X1 + 6}" y2="{BASE}" stroke="#1a1a1a" stroke-width="1.6"/>
<text x="{(X0 + X1) / 2}" y="{BASE + 30}" text-anchor="middle" font-family="{FONT}" font-size="17" fill="#555555">reasoning paths</text>
<g font-family="{FONT}" font-size="17" fill="#1a1a1a">
  <rect x="{X0}" y="22" width="22" height="14" rx="3" fill="#94a3b8" fill-opacity="0.6" stroke="#64748b"/>
  <text x="{X0 + 32}" y="34">base model <tspan font-style="italic">p</tspan></text>
  <rect x="{X0 + 210}" y="22" width="22" height="14" rx="3" fill="#8c1515" fill-opacity="0.35" stroke="#8c1515"/>
  <text x="{X0 + 242}" y="34">power sampling <tspan font-style="italic">p</tspan><tspan dy="-7" font-size="12" font-style="italic">&#945;</tspan><tspan dy="7">, &#945; = 4</tspan></text>
</g>
</svg>
"""


def blockwise_mh_svg():
    W, H = 600, 360
    INK, TEXT, MUTED = "#1a1a1a", "#555555", "#64748b"
    GREY_F, GREY_S = "#e2e8f0", "#64748b"
    RED, RED_F = "#8c1515", "#f3dede"
    # block geometry (right column): prompt box, then completion blocks of B tokens
    X0, PW, BW, GAP, BH = 286, 58, 56, 5, 32
    ROWS = [46, 158, 270]                    # top y of the block row of each step

    def bx(i):
        """left x of completion block i (0-based)"""
        return X0 + PW + GAP + i * (BW + GAP)

    def rect(x, y, w, fill, stroke, dash=False, label=None, label_fill=TEXT, width=1.5):
        d = ' stroke-dasharray="5 4"' if dash else ""
        s = '<rect x="%.1f" y="%d" width="%.1f" height="%d" rx="5" fill="%s" stroke="%s" stroke-width="%s"%s/>' % (x, y, w, BH, fill, stroke, width, d)
        if label:
            s += '<text x="%.1f" y="%d" text-anchor="middle" font-size="12.5" fill="%s">%s</text>' % (x + w / 2, y + BH / 2 + 4.5, label_fill, label)
        return s

    def prompt(y):
        return rect(X0, y, PW, "#ffffff", "#94a3b8", label="prompt", label_fill=MUTED)

    def step(n, y, title, lines):
        cy = y + BH / 2 - 2
        s = '<circle cx="30" cy="%.1f" r="13" fill="%s"/>' % (cy, RED)
        s += '<text x="30" y="%.1f" text-anchor="middle" font-size="14" font-weight="700" fill="#ffffff">%d</text>' % (cy + 5, n)
        s += '<text x="52" y="%.1f" font-size="17" font-weight="700" fill="%s">%s</text>' % (cy + 6, INK, title)
        for k, line in enumerate(lines):
            s += '<text x="52" y="%.1f" font-size="13" fill="%s">%s</text>' % (cy + 27 + 17 * k, TEXT, line)
        return s

    SUB_MCMC = '<tspan dy="4" font-size="11">MCMC</tspan>'
    parts = ['<rect width="%d" height="%d" fill="#ffffff"/>' % (W, H)]

    # 1. extend
    y = ROWS[0]
    parts.append(step(1, y, "Extend", ["sample B more tokens from the",
                                       "base model at temperature 1/&#945;"]))
    parts.append(prompt(y))
    parts.append(rect(bx(0), y, BW, GREY_F, GREY_S))
    parts.append(rect(bx(1), y, BW, GREY_F, GREY_S))
    parts.append(rect(bx(2), y, BW, RED_F, RED, dash=True, label="new", label_fill=RED, width=1.7))

    # 2. refine x N_MCMC
    y = ROWS[1]
    parts.append(step(2, y, "Refine &#215; N" + SUB_MCMC, ["resample after a random token t,",
                                                         "accept with the Metropolis&#8211;Hastings",
                                                         'probability for p<tspan dy="-6" font-size="9.5">&#945;</tspan><tspan dy="6">, else keep</tspan>']))
    parts.append(prompt(y))
    for i in range(3):
        parts.append(rect(bx(i), y, BW, GREY_F, GREY_S))
    tx = bx(1) + 0.4 * BW
    x_end = bx(2) + BW
    parts.append('<rect x="%.1f" y="%d" width="%.1f" height="%d" rx="4" fill="%s" fill-opacity="0.22" stroke="%s" stroke-width="1.7"/>'
                 % (tx, y - 5, x_end - tx + 5, BH + 10, RED, RED))
    parts.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-width="1.8"/>' % (tx, y - 13, tx, y + BH + 13, RED))
    parts.append('<text x="%.1f" y="%d" text-anchor="middle" font-size="14" font-style="italic" fill="%s">t</text>' % (tx, y - 18, RED))
    parts.append('<text x="%.1f" y="%d" text-anchor="middle" font-size="12.5" fill="%s">resampled</text>' % ((tx + x_end) / 2 + 2, y + BH + 27, RED))
    # loop arrow on the right of the row
    lx = x_end + 18
    parts.append('<path d="M %.1f %d C %.1f %d, %.1f %d, %.1f %d" fill="none" stroke="%s" stroke-width="1.8" marker-end="url(#arrow)"/>'
                 % (lx - 6, y + BH + 4, lx + 26, y + BH + 4, lx + 26, y - 4, lx - 4, y - 4, MUTED))
    parts.append('<text x="%.1f" y="%d" text-anchor="middle" font-size="12.5" fill="%s">&#215; N%s</text>' % (lx + 12, y - 14, MUTED, SUB_MCMC))

    # 3. repeat: the refined text is kept and the next block is proposed
    y = ROWS[2]
    parts.append(step(3, y, "Repeat", ["keep the result, add the next",
                                       "block, until the length limit"]))
    parts.append(prompt(y))
    parts.append(rect(bx(0), y, BW, GREY_F, GREY_S))
    parts.append(rect(bx(1), y, BW, GREY_F, GREY_S))
    parts.append('<rect x="%.1f" y="%d" width="%.1f" height="%d" fill="%s"/>' % (tx, y + 1, bx(1) + BW - tx - 1, BH - 2, RED_F))
    parts.append(rect(bx(2), y, BW, RED_F, GREY_S))
    parts.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-width="1.2" stroke-dasharray="3 3"/>' % (tx, y + 3, tx, y + BH - 3, RED))
    nx = bx(3)
    parts.append(rect(nx, y, BW * 0.62, RED_F, RED, dash=True, label="next", label_fill=RED, width=1.7))
    parts.append('<text x="%.1f" y="%d" font-size="16" fill="%s">&#8230;</text>' % (nx + BW * 0.62 + 7, y + BH / 2 + 5, MUTED))

    # arrows between the rows, centred under the first completion block
    cx = bx(0) + BW / 2
    for a, b in ((ROWS[0] + BH + 10, ROWS[1] - 26), (ROWS[1] + BH + 36, ROWS[2] - 10)):
        parts.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="%s" stroke-width="1.7" marker-end="url(#arrow)"/>' % (cx, a, cx, b, MUTED))

    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" height="%d" role="img" font-family="%s">
<title>Blockwise Metropolis&#8211;Hastings power sampling</title>
<desc>The completion is generated block by block after the prompt. 1: the next block of B tokens is sampled from the base model at temperature one over alpha. 2: N_MCMC times, every token after a random token t is resampled and the new text is accepted with the Metropolis&#8211;Hastings probability for the power distribution, otherwise the current text is kept. 3: the result is kept and the next block is added, until the length limit.</desc>
<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0.8 L10 5 L0 9.2 z" fill="%s"/></marker></defs>
%s
</svg>
""" % (W, H, W, H, FONT, MUTED, "\n".join(parts))


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    for name, make in (("power_sampling_sharpening.svg", sharpening_svg),
                       ("power_sampling_blockwise_mh.svg", blockwise_mh_svg)):
        path = os.path.join(out_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(make())
        print("written", path)


if __name__ == "__main__":
    main()
