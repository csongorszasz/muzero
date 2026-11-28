"""Render the <tex> elements of an SVG template with LaTeX and inline them as vector paths.

A placeholder looks like
    <tex x="202" y="287" size="16" anchor="middle" fill="#f0883e">$p^0\\;v^0$</tex>
- x, y: anchor point; y is the baseline
- size: pixel height of 10pt type (the snippet is typeset at 10pt and scaled by size/10)
- anchor: start | middle | end
- fill: colour of the glyphs; stroke: outline width in TeX points that thickens the glyphs (default 0.22)
The content is LaTeX in text mode (sans-serif text, Computer Modern math). XML entities (&amp;, &lt;, &gt;) are unescaped.

All snippets are typeset in one LaTeX run (preview package, one page per snippet) and converted with
`dvisvgm --no-fonts`, so the output SVG contains only paths and does not depend on installed fonts.

usage: python docs/img/src/build_tex_svg.py docs/img/src/muzero_training.svg docs/img/muzero_training.svg
requires: latex (amsmath, helvet, preview), dvisvgm
"""
import html
import re
import subprocess
import sys
import tempfile
from pathlib import Path

PREAMBLE = r"""\documentclass[10pt]{article}
\usepackage{amsmath}
\usepackage[T1]{fontenc}
\usepackage[scaled=0.92]{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage[active,tightpage]{preview}
\begin{document}
"""
TEX = re.compile(r"<tex\s+([^>]*)>(.*?)</tex>", re.S)
ATTR = re.compile(r'(\w+)="([^"]*)"')


def render(snippets):
    """Returns per snippet (min_x, width, inner_svg) in TeX bp units, baseline at y = 0."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        body = "".join(f"\\begin{{preview}}\\mbox{{{s}}}\\end{{preview}}\n" for s in snippets)  # \\mbox: never line-break
        (d / "m.tex").write_text(PREAMBLE + body + "\\end{document}\n")
        r = subprocess.run(["latex", "-interaction=nonstopmode", "-halt-on-error", "m.tex"], cwd=d, capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit("latex failed:\n" + "\n".join(l for l in r.stdout.splitlines() if l.startswith("!") or "l." in l))
        subprocess.run(["dvisvgm", "--no-fonts", "--bbox=preview", "--page=1-", "-o", "p-%p.svg", "m.dvi"],
                       cwd=d, capture_output=True, check=True)
        pages = sorted(d.glob("p-*.svg"), key=lambda p: int(p.stem.split("-")[1]))
        out = []
        for i, p in enumerate(pages):
            svg = p.read_text()
            vb = [float(v) for v in re.search(r"viewBox='([^']*)'", svg).group(1).split()]
            inner = svg[svg.index(">", svg.index("<svg")) + 1: svg.rindex("</svg>")]
            inner = re.sub(r"id='([^']*)'", rf"id='t{i}-\1'", inner)
            inner = re.sub(r"href='#([^']*)'", rf"href='#t{i}-\1'", inner)
            out.append((vb[0], vb[2], inner.strip()))
        return out


def main(template, output):
    src = Path(template).read_text()
    found = list(TEX.finditer(src))
    rendered = render([html.unescape(m.group(2).strip()) for m in found])
    parts, last = [], 0
    for m, (min_x, width, inner) in zip(found, rendered):
        a = dict(ATTR.findall(m.group(1)))
        s = float(a.get("size", 13)) / 10.0
        x, y = float(a["x"]), float(a["y"])
        left = {"start": x, "middle": x - s * width / 2, "end": x - s * width}[a.get("anchor", "start")]
        parts.append(src[last:m.start()])
        col = a.get("fill", "#848d97")
        # a thin outline in the glyph colour thickens Computer Modern's hairlines, which are faint at small sizes
        parts.append(f'<g transform="translate({left - s * min_x:.2f},{y:.2f}) scale({s:.4f})" fill="{col}" '
                     f'stroke="{col}" stroke-width="{a.get("stroke", "0.22")}" stroke-linejoin="round">{inner}</g>')
        last = m.end()
    parts.append(src[last:])
    Path(output).write_text("".join(parts))
    print(f"wrote {output}: {len(found)} LaTeX snippets")


if __name__ == "__main__":
    main(*sys.argv[1:3])
