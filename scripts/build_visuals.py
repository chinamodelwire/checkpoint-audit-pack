#!/usr/bin/env python3
"""build_visuals.py v0.2: writes the two text-only SVG visuals (390 px wide, mobile first).
Usage: python3 scripts/build_visuals.py OUTDIR"""
import os, sys
from xml.sax.saxutils import escape

FONT = "system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif"
INK, MUTED, CARD, EDGE = "#1A1A1F", "#3F3F4A", "#F4F4F6", "#B8B8C4"
BLUE, ORANGE, GREY = "#D6E4F7", "#F8DFBE", "#EDEDF1"


def t(x, y, s, size=14, weight="normal", fill=INK, anchor="start"):
    return (f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}">{escape(s)}</text>')


def svg(h, title, desc, body):
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 390 {h}" width="390" height="{h}" role="img" aria-labelledby="t d">\n'
            f'<title id="t">{escape(title)}</title>\n<desc id="d">{escape(desc)}</desc>\n'
            f'<rect width="390" height="{h}" fill="#FFFFFF"/>\n' + "\n".join(body) + "\n</svg>\n")


def card(y, big, lines, dashed=False):
    h = 78 + 18 * (len(lines) - 1) + 14
    dash = ' stroke-dasharray="6 4"' if dashed else ""
    out = [f'<rect x="24" y="{y}" width="342" height="{h}" rx="10" fill="{CARD}" stroke="{EDGE}"{dash}/>',
           t(40, y + 36, big, 28, "bold")]
    out += [t(40, y + 60 + 18 * i, s, 14, fill=MUTED) for i, s in enumerate(lines)]
    return out, y + h


def visual1():
    body = [t(24, 34, "Four numbers, one checkpoint", 19, "bold"),
            t(24, 56, "Qwen4-35B-A3B · revision c93e56b", 13, fill=MUTED)]
    y = 72
    spec = [("35B / 3B active", ["The name. Main model: 35B total,", "3B active."], False),
            ("57B", ["Parameters in safetensors on Hugging Face.", "The card also describes a 20B-parameter", "n-gram embedding and a 2B MTP module."], False),
            ("114 GB", ["Repository size across 33 shards.", "Index total_size: 113,646,523,896 bytes."], False),
            ("VRAM: Unknown", ["Depends on runtime, quant, context length", "and hardware. None of the three numbers", "above is it."], True)]
    for i, (big, lines, dashed) in enumerate(spec):
        c, end = card(y, big, lines, dashed)
        body += c
        if i < 3:
            body.append(t(195, end + 28, "≠", 24, "bold", MUTED, "middle"))
            y = end + 40
    body += [t(24, end + 28, "Checked Dec 16, 2026 · Not run locally.", 13, fill=MUTED),
             t(24, end + 46, "Sources: model card, file page, index file.", 13, fill=MUTED)]
    return svg(end + 62, "Four numbers, one checkpoint",
               "Four stacked panels: 35B with 3B active, 57B safetensors parameters, 114 GB repository, and VRAM unknown, separated by not-equal signs.", body)


def visual2():
    body = [t(24, 34, "Where the pieces sit", 19, "bold"),
            t(24, 56, "Qwen4-35B-A3B index · revision c93e56b", 13, fill=MUTED)]
    for n in range(1, 34):
        r, c = divmod(n - 1, 11)
        x, y = 25 + c * 31, 80 + r * 32
        fill = BLUE if n <= 11 else ORANGE if n >= 31 else GREY
        body.append(f'<rect x="{x}" y="{y}" width="29" height="28" rx="4" fill="{fill}" stroke="{EDGE}"/>')
        body.append(t(x + 14.5, y + 19, str(n), 11, anchor="middle"))
    legend = [(BLUE, 204, ["Blue, files 1–11: hold the 128 n-gram", "embedding internal shards."]),
              (ORANGE, 252, ["Orange, files 31–33: hold all 31 mtp.*", "tensors and also main-model tensors."]),
              (GREY, 300, ["Grey: not mapped in this pack."])]
    for fill, y, lines in legend:
        body.append(f'<rect x="24" y="{y - 12}" width="14" height="14" rx="3" fill="{fill}" stroke="{EDGE}"/>')
        body += [t(46, y + 18 * i, s) for i, s in enumerate(lines)]
    body.append(f'<rect x="24" y="320" width="342" height="1" fill="{EDGE}"/>')
    body.append(t(24, 350, "What it means", 16, "bold"))
    lines = ["Skipping files 31–33 would skip more", "than MTP. Per the index, lm_head and", "embedding keys sit in file 32; several", "layer 0/1 keys sit in files 31–33.",
             "", "Key-to-file mapping only. Runtime", "behavior: Unknown."]
    for i, s in enumerate(lines):
        if s:
            body.append(t(24, 374 + 18 * i, s))
    body += [t(24, 522, "Checked Dec 16, 2026 · Not run locally.", 13, fill=MUTED),
             t(24, 540, "Source: model.safetensors.index.json.", 13, fill=MUTED)]
    return svg(560, "Where the pieces sit",
               "Thirty-three shard cells in three rows. Files 1 to 11 are blue (n-gram embedding), files 31 to 33 are orange (MTP and main-model tensors), the rest grey.", body)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "visuals"
    os.makedirs(out, exist_ok=True)
    for name, fn in (("visual1_four_numbers.svg", visual1), ("visual2_where_pieces_sit.svg", visual2)):
        with open(os.path.join(out, name), "w", encoding="utf-8") as f:
            f.write(fn())
        print("wrote", os.path.join(out, name))
