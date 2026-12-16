#!/usr/bin/env python3
"""check_visuals.py v0.2: static mobile checks for the SVG visuals. It does not render anything.
Usage: python3 scripts/check_visuals.py [VISUALS_DIR]"""
import glob, os, re, sys
import xml.etree.ElementTree as ET

NS = "{http://www.w3.org/2000/svg}"
DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "visuals")


def lum(hexc):
    r, g, b = [int(hexc[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    f = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def contrast(a, b):
    la, lb = sorted((lum(a), lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


errors, files = [], sorted(glob.glob(os.path.join(DIR, "*.svg")))
if not files:
    errors.append("no SVG files found")
for path in files:
    name = os.path.basename(path)
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as e:
        errors.append(f"{name}: not well-formed XML: {e}")
        continue
    vb = [float(x) for x in root.attrib.get("viewBox", "0 0 0 0").split()]
    if vb[2] != 390:
        errors.append(f"{name}: viewBox width {vb[2]} is not 390")
    bgs = {r.attrib["fill"] for r in root.iter(NS + "rect") if r.attrib.get("fill", "").startswith("#")}
    texts = list(root.iter(NS + "text"))
    if not texts:
        errors.append(f"{name}: no text elements")
    if not root.findall(NS + "title") or not root.findall(NS + "desc"):
        errors.append(f"{name}: missing title or desc for accessibility")
    for t in texts:
        s = "".join(t.itertext())
        size = float(t.attrib["font-size"])
        x, y = float(t.attrib["x"]), float(t.attrib["y"])
        bold = t.attrib.get("font-weight") == "bold"
        width = len(s) * size * (0.62 if bold else 0.55)
        anchor = t.attrib.get("text-anchor", "start")
        left, right = (x, x + width) if anchor == "start" else (x - width / 2, x + width / 2)
        if size < (11 if len(s) <= 2 else 13):
            errors.append(f"{name}: text '{s[:24]}' font-size {size} is too small")
        if right > 366 or left < 0:
            errors.append(f"{name}: text '{s[:24]}' may overflow (estimated right edge {right:.0f} px)")
        if y > vb[3]:
            errors.append(f"{name}: text '{s[:24]}' is below the viewBox")
        low = min(contrast(t.attrib["fill"], b) for b in bgs)
        if low < 4.5:
            errors.append(f"{name}: text '{s[:24]}' contrast {low:.2f} is below 4.5")
    print(f"{name}: {len(texts)} text elements, viewBox {int(vb[2])}x{int(vb[3])}, backgrounds {len(bgs)}")
if errors:
    print(f"VISUAL CHECK FAILED: {len(errors)} problem(s)")
    for e in errors:
        print("  " + e)
    sys.exit(1)
print(f"VISUAL CHECK OK: {len(files)} file(s)")
