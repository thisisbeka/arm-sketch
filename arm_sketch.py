"""Forward and inverse kinematics for an ideal planar two-link revolute arm."""
import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Point:
    x: float
    y: float


@dataclass(frozen=True)
class Pose:
    shoulder_deg: float
    elbow_deg: float
    elbow: Point
    tool: Point


@dataclass(frozen=True)
class Solution:
    links_mm: tuple[float, float]
    target: Point
    status: str
    poses: list[Pose]


def validate(a, b):
    if not (1e-3 <= a <= 1e6 and 1e-3 <= b <= 1e6):
        raise ValueError("длина каждого звена от 0.001 до 1000000 мм")


def principal(angle):
    """Choose a representative in (-180, 180]."""
    reduced = math.remainder(angle, 360)
    return 180.0 if reduced == -180 else reduced or 0.0


def forward(a, b, shoulder, elbow):
    validate(a, b)
    if not all(math.isfinite(v) for v in (shoulder, elbow)):
        raise ValueError("нужны конечные углы")
    q1, q2 = principal(shoulder), principal(elbow)
    start = math.radians(q1)
    end = math.radians(q1 + q2)
    joint = Point(a * math.cos(start), a * math.sin(start))
    tool = Point(joint.x + b * math.cos(end), joint.y + b * math.sin(end))
    return Pose(q1, q2, joint, tool)


def inverse(a, b, x, y):
    validate(a, b)
    if not all(math.isfinite(v) for v in (x, y)):
        raise ValueError("координаты цели должны быть конечными")
    radius = math.hypot(x, y)
    inner, outer = abs(a - b), a + b
    tol = 16 * math.ulp(outer)
    if radius < inner - tol or radius > outer + tol:
        raise ValueError(f"цель вне рабочей зоны {inner:g}…{outer:g} мм")
    target = Point(x, y)
    direction = math.atan2(y, x)
    if radius <= tol and a == b:
        return Solution((a, b), target, "infinite", [forward(a, b, 0, 180)])
    if abs(radius - outer) <= tol:
        angles = [0.0]
    elif abs(radius - inner) <= tol:
        angles = [math.pi]
    else:
        # Half-angle form avoids subtracting nearly equal squares near a singularity.
        half_sin = math.sqrt((outer - radius) * (outer + radius))
        half_cos = math.sqrt((radius - inner) * (radius + inner))
        q = 2 * math.atan2(half_sin, half_cos)
        angles = [q, -q]

    poses = []
    for q in angles:
        if q == math.pi:
            offset = math.pi if b > a else 0
        elif a == b:
            offset = q / 2
        else:
            offset = math.atan2(b * math.sin(q), a + b * math.cos(q))
        poses.append(forward(a, b, math.degrees(direction - offset), math.degrees(q)))
    return Solution((a, b), target, "two" if len(poses) == 2 else "singular", poses)


LABELS = {
    "two": "Два решения",
    "singular": "Одно решение на границе",
    "infinite": "Бесконечно много решений",
    "forward": "Прямая задача",
}
PALETTE = ("#1d56bf", "#d15522")


def brief(value):
    return f"{value:.5g}" if abs(value) > 1e-9 else "0"


def render(result):
    a, b = result.links_mm
    radius = a + b
    inner = abs(a - b)
    bounds = f"{brief(inner)} … {brief(radius)} мм"
    cx, cy, scale = 275, 270, 210 / radius

    def xy(point):
        return cx + point.x * scale, cy - point.y * scale

    tx, ty = xy(result.target)
    svg = [f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 540" width="1040" height="540">
<title>Arm Sketch • {LABELS[result.status]}</title>
<rect width="1040" height="540" rx="20" fill="#fbf9f5"/>
<rect x="545" width="495" height="540" rx="20" fill="#142a38"/>
<circle cx="{cx}" cy="{cy}" r="210" fill="#dcece6" stroke="#689688" stroke-width="1.5"/>
<circle cx="{cx}" cy="{cy}" r="{inner*scale:.3f}" fill="#fbf9f5" stroke="#689688" stroke-dasharray="4 4"/>
<g stroke="#86a1a5" stroke-dasharray="4 6">
<path d="M40 270H510 M275 38V502"/>
<circle cx="275" cy="270" r="105" fill="none"/>
</g>
<g font-family="sans-serif" fill="#153446" font-size="17">
<text x="506" y="258">X</text><text x="285" y="39">Y</text>
<text x="34" y="40" font-size="14" letter-spacing="2">ARM SKETCH</text>"""]
    for pose, color in zip(result.poses, PALETTE):
        ex, ey = xy(pose.elbow)
        svg.append(f'<path d="M275 270L{ex:.3f} {ey:.3f}L{tx:.3f} {ty:.3f}" '
                   f'fill="none" stroke="{color}" stroke-width="8" stroke-linecap="round"/>'
                   f'<circle cx="{ex:.3f}" cy="{ey:.3f}" r="8" fill="white" '
                   f'stroke="{color}" stroke-width="4"/>')
    svg.append(f"""<circle cx="275" cy="270" r="10" stroke="white" stroke-width="2" fill="#142a38"/>
<circle cx="{tx:.3f}" cy="{ty:.3f}" r="8" fill="#fff" stroke="#142a38" stroke-width="4"/>
<path d="M{tx-14:.3f} {ty:.3f}h28M{tx:.3f} {ty-14:.3f}v28" stroke="#142a38" stroke-width="2"/>
<text x="34" y="513" font-size="16">Рабочая зона   ·   {bounds}</text>
<g fill="#f2f6f9">
<text x="580" y="60" font-size="25" font-weight="bold">{LABELS[result.status]}</text>
<text x="580" y="111" fill="#9ccfc5">Звенья</text>
<text x="714" y="111">{brief(a)} мм   +   {brief(b)} мм</text>
<text x="580" y="150" fill="#9ccfc5">Цель X, Y</text>
<text x="714" y="150">{brief(result.target.x)}, {brief(result.target.y)} мм</text>
<path d="M580 190H996M580 420H996" stroke="#456171"/>
<text x="650" y="233" fill="#9ccfc5">Плечо θ₁</text>
<text x="825" y="233" fill="#9ccfc5">Локоть θ₂</text>""")
    for i, pose in enumerate(result.poses):
        y = 292 + i * 72
        svg.append(f'<circle cx="596" cy="{y-8}" r="11" fill="{PALETTE[i]}" stroke="#fff"/>'
                   f'<text x="650" y="{y}" font-size="26">{pose.shoulder_deg:.2f}°</text>'
                   f'<text x="825" y="{y}" font-size="26">{pose.elbow_deg:.2f}°</text>')
    note = "Показан один пример при θ₁ = 0°." if result.status == "infinite" else "Угол локтя отсчитывается от первого звена."
    svg.append(f'<text x="580" y="475" font-size="16" fill="#bccecf">{note}</text></g></g></svg>')
    return "\n".join(svg)


def main():
    parser = argparse.ArgumentParser(description="Двухзвенный плоский манипулятор")
    parser.add_argument("--links", type=float, nargs=2, required=True, metavar=("A", "B"),
                        help="длины звеньев в мм")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--target", type=float, nargs=2, metavar=("X", "Y"), help="цель в мм")
    mode.add_argument("--angles", type=float, nargs=2, metavar=("Q1", "Q2"), help="углы в градусах")
    parser.add_argument("--svg", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    try:
        if args.svg and args.json and args.svg.resolve() == args.json.resolve():
            raise ValueError("для отчётов нужны разные пути")
        if args.angles:
            pose = forward(*args.links, *args.angles)
            result = Solution(tuple(args.links), pose.tool, "forward", [pose])
        else:
            result = inverse(*args.links, *args.target)
        print(f"{LABELS[result.status]} · X {result.target.x:.3f} мм · Y {result.target.y:.3f} мм")
        if result.status == "infinite":
            print("Выбран пример с нулевым углом плеча")
        for i, pose in enumerate(result.poses, 1):
            print(f"{i}   θ₁ {pose.shoulder_deg:8.3f}°   θ₂ {pose.elbow_deg:8.3f}°"
                  f"   локоть ({pose.elbow.x:.3f}, {pose.elbow.y:.3f}) мм")
        if args.svg:
            args.svg.write_text(render(result), encoding="utf-8")
        if args.json:
            args.json.write_text(json.dumps(asdict(result), indent=2, allow_nan=False) + "\n",
                                 encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
