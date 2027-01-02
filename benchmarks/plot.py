"""Draw the paired comparison from the published counts using only the standard library."""

import argparse
import csv
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
LEARNERS = [
    ("transformer", "Transformer"),
    ("moe_total", "MoE, total"),
    ("moe_active", "MoE, active"),
    ("mono", "Single operator"),
    ("ssm", "SSM"),
]
BUDGETS = [("size", "Parameters", "#86ede0"), ("work", "Forward work", "#ff9969")]


def rows(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["memory"] == "own"]


def chart():
    scores = {(r["budget"], r["operator"]): r for r in rows("operators.csv")}
    pairs = {(r["budget"], r["other"]): r for r in rows("contrasts.csv")}
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 490" width="860" height="490" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">IPOM minus each alternative in percentage points</title>',
        '<desc id="desc">Own memory. Each circle matches parameter counts and each square '
        "matches forward work. The bars are corrected paired bootstrap intervals. "
        "The sign changes with the budget for the Transformer and both expert models.</desc>",
        '<rect width="860" height="490" rx="16" fill="#0b2029"/>',
        '<g fill="#f0faf7" font-family="Segoe UI,Arial,sans-serif">',
        '<text x="26" y="38" font-size="23" font-weight="600">Complete cases</text>',
        '<text x="26" y="65" font-size="17" fill="#b7cdd1">IPOM difference in percentage points</text>',
    ]
    for j, (_, name, color) in enumerate(BUDGETS):
        x = 514 + j * 155
        svg.append(
            f'<circle cx="{x}" cy="40" r="6" fill="{color}"/>'
            if not j
            else f'<rect x="{x - 6}" y="34" width="12" height="12" fill="{color}"/>'
        )
        svg.append(f'<text x="{x + 14}" y="46" font-size="17">{name}</text>')

    def position(value):
        if not -10 <= value <= 70:
            raise ValueError("Effect outside the plotted range")
        return 260 + value * 7

    for tick in range(-10, 71, 10):
        x = position(tick)
        weight = "#b7cdd1" if tick == 0 else "#28434c"
        text = f"{tick:+d}".replace("-", "\N{MINUS SIGN}") if tick else "0"
        svg.extend(
            [
                f'<path d="M{x} 111V469" stroke="{weight}" stroke-width="1.5"/>',
                f'<text x="{x}" y="99" font-size="16" fill="#b7cdd1" text-anchor="middle">{text}</text>',
            ]
        )
    for i, (other, label) in enumerate(LEARNERS):
        y = 146 + 72 * i
        svg.extend(
            [
                f'<path d="M26 {y - 36}H834" stroke="#28434c"/>',
                f'<text x="26" y="{y + 6}" font-size="18">{label}</text>',
            ]
        )
        for j, (budget, _, color) in enumerate(BUDGETS):
            cy = y - 13 + 26 * j
            pair = pairs[budget, other]
            left, right = scores[budget, "ipom"], scores[budget, other]
            diff = int(left["complete"]) - int(right["complete"])
            if diff != int(pair["difference"]) or left["cases"] != right["cases"]:
                raise ValueError(f"Inconsistent contrast for {other} under {budget}")
            scale = 100 / int(left["cases"])
            lo, point, hi = (int(pair[k]) * scale for k in ("low", "difference", "high"))
            x1, x, x2 = map(position, (lo, point, hi))
            svg.append(
                f'<path d="M{x1:.2f} {cy}H{x2:.2f}M{x1:.2f} {cy - 5}v10M{x2:.2f} {cy - 5}v10" '
                f'fill="none" stroke="{color}" stroke-width="2.5"/>'
            )
            svg.append(
                f'<circle cx="{x:.2f}" cy="{cy}" r="5.5" fill="{color}"/>'
                if not j
                else f'<rect x="{x - 5:.2f}" y="{cy - 5}" width="10" height="10" fill="{color}"/>'
            )
            value = f"{point:+.2f}".replace("-", "\N{MINUS SIGN}")
            svg.append(
                f'<text x="834" y="{cy + 6}" text-anchor="end" fill="{color}" font-size="17" '
                f'font-weight="600">{value}</text>'
            )
    svg.extend(["</g>", "</svg>"])
    return "\n".join(svg) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write a fresh SVG instead of checking the figure")
    args = parser.parse_args()
    figure = chart()
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as output:
            output.write(figure)
    elif figure != (RESULTS / "comparison.svg").read_text(encoding="utf-8"):
        raise SystemExit("The comparison figure does not match the published counts")
    else:
        print("Verified the paired comparison figure")


if __name__ == "__main__":
    main()
