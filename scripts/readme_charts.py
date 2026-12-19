"""
readme_charts.py
================
Renders the README charts from end-to-end eval reports as plain SVG, in a
light and a dark variant (README.md picks one with <picture>).

    python scripts/readme_charts.py            # -> docs/images/*.svg

No plotting library: the charts are simple bars, and hand-written SVG keeps
them crisp on GitHub and keeps matplotlib out of requirements.txt.

The milestone table below names the reports each bar comes from, so a chart
is always a measured result. The baseline is given as rescored: its report
was written before the scorer read uncapped rows, which failed two correct
answers over 50 rows.
"""
from __future__ import annotations

import glob
import json
import statistics
from collections import defaultdict
from html import escape
from pathlib import Path

OUT = Path("docs/images")

THEMES = {
    "light": {"bg": "#ffffff", "fg": "#1f2328", "muted": "#59636e",
              "grid": "#d1d9e0", "bar": "#8250df", "alt": "#0969da",
              "weak": "#bf8700"},
    "dark": {"bg": "#0d1117", "fg": "#e6edf3", "muted": "#9198a1",
             "grid": "#3d444d", "bar": "#a371f7", "alt": "#4493f8",
             "weak": "#d29922"},
}

#: (label, report label, override) - override is (passed, total) when the
#: stored report predates a scorer fix.
MILESTONES = [
    ("Baseline", "mellum-baseline", (23, 30)),
    ("Prompt + vocabulary", "mellum-fixes", None),
    ("Structural fixes", "mellum-structural", None),
    ("Linker selection", "linker-oldex", None),
]

#: Capability tags worth showing, in display order.
TAGS = [("single_table", "Single table"), ("junction", "Many-to-many joins"),
        ("fuzzy_text", "Free-text matching"), ("soft_delete", "Soft-delete filters"),
        ("numeric_text", "Numbers stored as text"), ("sales_pipeline", "Sales pipeline"),
        ("safety", "Refusing writes / secrets"), ("followup", "Follow-up questions"),
        ("group_by", "Group-by breakdowns"), ("pipeline_stage", "Recruiting stages")]


def load(label: str) -> dict:
    paths = sorted(glob.glob(f"artifacts/eval/e2e-{label}-*.json"))
    if not paths:
        raise SystemExit(f"no report for {label!r} in artifacts/eval/")
    return json.loads(Path(paths[-1]).read_text(encoding="utf-8"))


def accuracy(report: dict) -> tuple[int, int]:
    """Passes and cases, averaged over repeat rounds."""
    rounds: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for record in report["records"]:
        rounds[record.get("round", 0)][0] += record["passed"]
        rounds[record.get("round", 0)][1] += 1
    passed = sum(r[0] for r in rounds.values()) / len(rounds)
    total = sum(r[1] for r in rounds.values()) / len(rounds)
    return round(passed), round(total)


def svg(width: int, height: int, theme: dict, body: list[str]) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}" '
            'font-family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif">'
            f'<rect width="100%" height="100%" rx="8" fill="{theme["bg"]}"/>'
            + "".join(body) + "</svg>")


def text(x, y, value, theme, size=13, color="fg", anchor="start", weight=400):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{theme[color]}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(value))}</text>')


def progress_chart(theme: dict) -> str:
    """Vertical bars: accuracy at each milestone."""
    rows = []
    for label, report, override in MILESTONES:
        passed, total = override or accuracy(load(report))
        rows.append((label, passed, total))
    width, height, top, base = 640, 300, 56, 240
    body = [text(24, 32, "End-to-end accuracy, Mellum 12B", theme, 16, weight=600)]
    for pct in (0, 50, 100):
        y = base - (base - top) * pct / 100
        body.append(f'<line x1="48" x2="{width - 24}" y1="{y}" y2="{y}" '
                    f'stroke="{theme["grid"]}" stroke-dasharray="3 3"/>')
        body.append(text(40, y + 4, f"{pct}%", theme, 11, "muted", "end"))
    slot = (width - 72) / len(rows)
    for i, (label, passed, total) in enumerate(rows):
        pct = 100 * passed / total
        x = 48 + i * slot + slot * 0.2
        h = (base - top) * pct / 100
        color = theme["bar"] if i == len(rows) - 1 else theme["alt"]
        body.append(f'<rect x="{x:.1f}" y="{base - h:.1f}" width="{slot * 0.6:.1f}" '
                    f'height="{h:.1f}" rx="4" fill="{color}"/>')
        cx = x + slot * 0.3
        body.append(text(cx, base - h - 8, f"{pct:.0f}%", theme, 13, anchor="middle", weight=600))
        body.append(text(cx, base + 18, label, theme, 12, anchor="middle"))
        body.append(text(cx, base + 34, f"{passed}/{total} cases", theme, 11, "muted", "middle"))
    return svg(width, height, theme, body)


def model_chart(theme: dict) -> str:
    """Grouped horizontal bars: two models on accuracy, first try, latency."""
    models = [("Mellum 12B (MLX, Mac mini)", load("linker-oldex"), theme["bar"]),
              ("Qwen3-8B (vLLM, RunPod)", load("qwen3-8b-runpod"), theme["alt"])]
    metrics = []
    for name, report, color in models:
        records = report["records"]
        passed, total = accuracy(report)
        first = sum(1 for r in records if r.get("first_try")) / len(records)
        latency = statistics.median(r["llm_ms"] / 1000 for r in records if r.get("llm_ms"))
        metrics.append((name, color, 100 * passed / total, 100 * first, latency))

    # Each group's heading sits on its own line above its bars, so a long
    # heading cannot run into them.
    width, height, left = 640, 330, 24
    span = width - left - 80
    body = [text(24, 32, "Same pipeline, two models (36 cases x 2 rounds)", theme, 16, weight=600)]
    groups = [("Accuracy", 2, "%", 100), ("Right first try", 3, "%", 100),
              ("Median model time (lower is better)", 4, " s", 30)]
    y = 58
    for title, index, unit, scale in groups:
        body.append(text(left, y + 12, title, theme, 13, weight=600))
        for row, (name, color, *values) in enumerate(metrics):
            value = values[index - 2]
            w = span * min(value / scale, 1)
            yy = y + 18 + row * 22
            body.append(f'<rect x="{left}" y="{yy}" width="{w:.1f}" height="16" rx="3" fill="{color}"/>')
            body.append(text(left + w + 8, yy + 13, f"{value:.0f}{unit}", theme, 12))
        y += 80
    for i, (name, color, *_values) in enumerate(metrics):
        x = 24 + i * 300
        body.append(f'<rect x="{x}" y="{height - 30}" width="12" height="12" rx="2" fill="{color}"/>')
        body.append(text(x + 18, height - 20, name, theme, 12, "muted"))
    return svg(width, height, theme, body)


def capability_chart(theme: dict) -> str:
    """Horizontal bars: pass rate per capability tag, best configuration."""
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for record in load("linker-oldex")["records"]:
        for tag in record["tags"]:
            counts[tag][0] += record["passed"]
            counts[tag][1] += 1
    rows = [(label, *counts[tag]) for tag, label in TAGS if counts[tag][1]]
    width, left, row_h = 640, 200, 26
    height = 64 + row_h * len(rows) + 16
    span = width - left - 70
    body = [text(24, 32, "Pass rate by capability (best configuration)", theme, 16, weight=600)]
    for i, (label, passed, total) in enumerate(rows):
        y = 52 + i * row_h
        pct = passed / total
        color = theme["bar"] if pct >= 0.99 else theme["alt"] if pct >= 0.7 else theme["weak"]
        body.append(text(left - 10, y + 15, label, theme, 12, anchor="end"))
        body.append(f'<rect x="{left}" y="{y + 3}" width="{span}" height="16" rx="3" fill="{theme["grid"]}" opacity="0.5"/>')
        body.append(f'<rect x="{left}" y="{y + 3}" width="{span * pct:.1f}" height="16" rx="3" fill="{color}"/>')
        body.append(text(left + span + 8, y + 16, f"{100 * pct:.0f}%", theme, 12))
    return svg(width, height, theme, body)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, chart in (("eval-progress", progress_chart),
                        ("model-comparison", model_chart),
                        ("capabilities", capability_chart)):
        for mode, theme in THEMES.items():
            path = OUT / f"{name}-{mode}.svg"
            path.write_text(chart(theme), encoding="utf-8")
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
