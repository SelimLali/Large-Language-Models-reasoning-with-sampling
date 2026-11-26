"""Figures for this repository, drawn from their formulas (standard library only).

power_sampling_sharpening.svg: a base distribution p over reasoning paths and the power distribution
p^alpha (alpha = 4) targeted by power sampling, both normalised to the same area.

Usage: python3 make_figures.py [output_folder]   (default: the folder of this script)"""
import math
import os
import sys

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


FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img">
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
out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
path = os.path.join(out_dir, "power_sampling_sharpening.svg")
with open(path, "w", encoding="utf-8") as f:
    f.write(svg)
print("written", path)
