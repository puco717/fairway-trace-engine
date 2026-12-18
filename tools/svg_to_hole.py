"""Parse a public ariad.golf yardage-book SVG into a generic hole-data JSON (geometry only;
the map is redrawn in our own style by fairway/hole_map.py). Coordinates are converted to
yards in a hole frame: origin = tee marker, +y = downrange along tee->green-centre, +x = right.
Classification is by the SVG's fill colours (documented below)."""
import json, math, re, sys

FILLS = {"#bcdb83": "green", "#cfe1a5": "fairway", "#a9d4e4": "water", "#f3e8cf": "bunker"}
STROKE_LINES = {"#dce2cd": "contour_minor", "#cdd5ba": "contour_major"}


def subpaths(d):
    out = []
    for sp in re.split(r"(?=M)", d):
        pts = [(float(a), float(b)) for a, b in re.findall(r"(-?[\d.]+)[ ,](-?[\d.]+)", sp)]
        if len(pts) >= 3:
            out.append(pts)
    return out


def main(svg_path, out_path, meta):
    s = open(svg_path).read()
    attrs = lambda t: dict(re.findall(r'([\w-]+)="([^"]*)"', t))
    # scale bar "50 YDS": path M30 1770L30 1780L401.3 1780L401.3 1770
    bar = re.search(r'd="M(-?[\d.]+) [\d.]+L[\d.]+ [\d.]+L(-?[\d.]+) [\d.]+L[\d.]+ [\d.]+"[^>]*/>\s*<text[^>]*>50 YDS', s)
    u_per_yd = (float(bar.group(2)) - float(bar.group(1))) / 50.0
    tee = re.search(r'<rect x="([\d.]+)" y="([\d.]+)" width="30" height="24"', s)
    tee = (float(tee.group(1)) + 15, float(tee.group(2)) + 12)
    pin = re.search(r'<path d="M([\d.]+) ([\d.]+)L[\d.]+ [\d.]+"[^>]*/><path d="M[^"]*" fill="#e2661c"', s)   # flagstick base
    pin = (float(pin.group(1)), float(pin.group(2)))
    ax = (pin[0] - tee[0], pin[1] - tee[1]); L = math.hypot(*ax); fwd = (ax[0] / L, ax[1] / L)
    right = (-fwd[1], fwd[0])          # SVG y is down; for fwd=(0,-1) this gives (1,0) = +x right

    def to_yd(p):
        d = (p[0] - tee[0], p[1] - tee[1])
        return [round((d[0] * right[0] + d[1] * right[1]) / u_per_yd, 2),
                round((d[0] * fwd[0] + d[1] * fwd[1]) / u_per_yd, 2)]

    feats = []
    for m in re.finditer(r"<path([^>]*)/?>", s):
        a = attrs(m.group(1)); f = a.get("fill"); st = a.get("stroke")
        kind = FILLS.get(f) or (STROKE_LINES.get(st) if f == "none" else None)
        if not kind:
            continue
        for sp in subpaths(a["d"]):
            feats.append(dict(kind=kind, closed=kind in FILLS.values(), pts=[to_yd(p) for p in sp]))
    # drop duplicate green outline (same path drawn twice for a halo)
    uniq, seen = [], set()
    for f_ in feats:
        key = (f_["kind"], tuple(map(tuple, f_["pts"][:3])))
        if key not in seen:
            seen.add(key); uniq.append(f_)
    dots = []
    for m in re.finditer(r'<circle cx="([\d.]+)" cy="([\d.]+)" r="5.5"[^>]*/><text[^>]*>(\d+)</text><text[^>]*>(\d+)</text>', s):
        dots.append(dict(xy=to_yd((float(m.group(1)), float(m.group(2)))), from_tee_yd=int(m.group(3)), to_green_yd=int(m.group(4))))
    elev = re.search(r">DOWN (\d+) FT<", s)
    data = dict(meta, units="yards; origin tee marker, +y downrange (tee->green centre), +x right",
                svg_units_per_yard=round(u_per_yd, 4), tee=[0.0, 0.0], green_center=to_yd(pin),
                tee_to_green_yd=round(L / u_per_yd, 1), elevation_change_ft=-int(elev.group(1)) if elev else None,
                features=uniq, yardage_dots=dots)
    json.dump(data, open(out_path, "w"), indent=1)
    print("features", {k: sum(1 for f_ in uniq if f_["kind"] == k) for k in set(f_["kind"] for f_ in uniq)},
          "scale", u_per_yd, "tee->green", L / u_per_yd, "dots", dots)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], json.loads(sys.argv[3]) if len(sys.argv) > 3 else {})
