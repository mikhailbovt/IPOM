"""Rebuild the compact public tables from finished runs. No training or network access."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from io import StringIO
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = ("ipom", "mono", "transformer", "moe_total", "moe_active", "ssm")


def require(ok, issue):
    if not ok:
        raise ValueError(issue)


def read(path):
    return json.loads(path.read_bytes())


def comparison(root):
    run = read(root / "RESULT.json")
    stats = read(root / "statistics/primary.json")
    geometry = read(root / "logs/budget.out")
    exam = read(root / "evaluation/recount.out")
    require(geometry["passed"] and run["models"] == 384, "Incomplete comparison")
    require(stats == run["contrasts"] and len(stats) == 20, "Expected 20 paired estimates")
    require(exam["checked"] == 1284 and run["separation"]["overlap"] == 0, "Check controls")
    rows = defaultdict(dict)
    for item in exam["panels"]:
        key = (item["series"], item["mode"], item["method"])
        unit = (item["group"], item["family"])
        require(unit not in rows[key], f"Repeated panel {key}, {unit}")
        rows[key][unit] = (item["complete"], item["cases"])

    outcomes, budgets, effects = [], [], []
    require(len(rows) == 44, "Missing methods or ablations")
    totals = {}
    for (series, mode, method), panels in sorted(rows.items()):
        starts = sorted({g for g, _ in panels})
        require(len(starts) == (1 if mode == "fixed" else 32), "Start count")
        require(len(panels) == len(starts) * 3, "Family panels")
        for g in starts:
            a, b, all_cases = [panels[g, d] for d in (0, 1, -1)]
            require(a[1] == b[1] == 512 and all_cases == (a[0] + b[0], 1024), "Family sum")
        first, second = [sum(panels[g, d][0] for g in starts) for d in (0, 1)]
        total = 1024 * len(starts)
        totals[series, mode, method] = (first, second)
        outcomes.append(
            dict(
                budget=series,
                memory=mode,
                operator=method,
                starts=len(starts),
                family_a=first,
                family_b=second,
                complete=first + second,
                cases=total,
                percent=f"{100 * (first + second) / total:.4f}",
            )
        )
    require(sum(row["cases"] for row in outcomes) == run["measurements"], "Case total")

    for series in ("size", "work"):
        trials = geometry["results"][series]
        require(tuple(x["method"] for x in trials) == METHODS, "Operator order")
        for trial in trials:
            budgets.append(
                dict(
                    budget=series,
                    operator=trial["method"],
                    width=trial["width"],
                    parameters=trial["size"],
                    active=trial["active"],
                    forward=trial["forward"],
                    backward=trial["backward"],
                )
            )
    for key, pair in sorted(stats.items()):
        series, mode, method = key.split("/")
        delta = [
            x - y
            for x, y in zip(totals[series, mode, "ipom"], totals[series, mode, method], strict=True)
        ]
        require(delta == pair["families"] and sum(delta) == pair["total"], f"Unpaired effect {key}")
        low, high = pair["interval"]
        effects.append(
            dict(
                budget=series,
                memory=mode,
                other=method,
                difference=pair["total"],
                family_a=delta[0],
                family_b=delta[1],
                low=low,
                high=high,
                sign_flips=pair["extreme"],
                direction=pair["direction"],
            )
        )
    return {"operators": outcomes, "budgets": budgets, "contrasts": effects}


def lifetime(root):
    run = read(root / "RESULT.json")
    primary = read(root / "analysis/primary.out")
    cross = read(root / "analysis/independent.out")
    histories = read(root / "lifetimes/receipt.json")["result"]["rows"]
    variants = read(root / "analysis/checks.out")
    require(
        run["profile"] == "full" and len(histories) == len(variants) == run["lives"] == 128,
        "Expected the full cohort",
    )
    require(primary["passed"] == cross["passed"] == run["passed"], "Independent verdict")
    require(
        primary["count"] == run["episodes"] and primary["starts"] == run["perfect"], "Episode count"
    )
    probes = defaultdict(list)
    choices = defaultdict(list)
    for history, actions, decision in zip(histories, variants, primary["cases"], strict=True):
        require(history["name"] == actions["name"] == decision["life"], "Mixed owners")
        require(len(history["slices"]) == 9 and len(actions["scenes"]) == 5, "Incomplete history")
        for row in history["slices"]:
            probes[row["day"]].append(row)
        for i, scene in enumerate(actions["scenes"]):
            require(
                scene["key"] == ("firstCycle", "secondCycle", "interrupt", "novel", "later")[i],
                "Unexpected decision phase",
            )
            for method, choice in scene["methods"].items():
                costs = scene["physical"]
                require(choice["cost"] == costs[choice["index"]], "Choice cost")
                choices[i < 2, method].append(choice["cost"] - min(costs))

    ages, policies, effects = [], [], []
    for day, group in sorted(probes.items()):
        require(
            len(group) == 128 and all(q["live"]["count"] == 32 + day * 128 for q in group),
            "Event count",
        )
        n = sum(q["probes"] for q in group)
        positive = sum(q["positive"] for q in group)
        ages.append(
            dict(
                day=day,
                events_per_owner=32 + day * 128,
                questions=n,
                answerable=positive,
                require_refusal=n - positive,
                exact=sum(q["complete"]["both"] for q in group),
                hot_only_exact=sum(q["complete"]["hot"] for q in group),
                active_bytes=max(q["live"]["active"] for q in group),
                evidence_bytes=max(q["live"]["evidence"] for q in group),
            )
        )
    require(sum(r["questions"] for r in ages) == run["questions"], "Question count")
    require(
        len(choices) == 36
        and sum(choices[k, "real"].count(0) for k in (True, False)) == run["minimum"],
        "Decision count",
    )
    for (diagnostic, method), regrets in sorted(choices.items()):
        require(len(regrets) == (256 if diagnostic else 384), "Missing choice")
        policies.append(
            dict(
                scenes="diagnostic" if diagnostic else "ordinary",
                method=method,
                optimal=regrets.count(0),
                decisions=len(regrets),
                worst_regret=f"{max(regrets):.9f}",
            )
        )
    for method, row in sorted(primary["stats"].items()):
        effects.append(
            dict(
                control=method,
                mean=f"{row['mean']:.9f}",
                threshold=row["threshold"],
                positive_starts=row["positive"],
                starts=len(row["j"]),
                low=f"{row['ci'][0]:.9f}",
                high=f"{row['ci'][1]:.9f}",
                passed=row["passed"],
            )
        )
    require(len(ages) == 9 and len(effects) == 11, "Age or control count")
    return {"ages": ages, "choices": policies, "effects": effects}


def render(rows):
    text = StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("lifetime", "comparison"))
    parser.add_argument("run", type=Path, help="Directory containing RESULT.json")
    parser.add_argument(
        "--out", type=Path, help="Write tables to a new directory instead of comparing"
    )
    args = parser.parse_args()
    generate = lifetime if args.profile == "lifetime" else comparison
    tables = generate(args.run)
    if args.out:
        args.out.mkdir(exist_ok=False)
    for name, rows in tables.items():
        path = (args.out or HERE / "results") / (name + ".csv")
        text = render(rows)
        if args.out:
            with path.open("x", encoding="utf8", newline="") as output:
                output.write(text)
        else:
            require(text == path.read_text(encoding="utf8"), f"Different results in {name}.csv")
        print(f"{name}.csv  {len(rows)} rows  {'written' if args.out else 'matched'}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        sys.exit(str(e))
