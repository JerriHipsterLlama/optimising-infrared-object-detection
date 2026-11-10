"""Plot completed Faster R-CNN filterwise screening curves."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Single-layer screening results.csv")
    parser.add_argument("--output-dir", type=Path, help="Defaults to a plots directory beside the CSV")
    parser.add_argument("--grid-interval", type=int, default=8, help="Filters between dashed vertical markers (default: 8)")
    parser.add_argument("--x-axis", choices=("remaining", "removed"), default="remaining", help="Filter count shown on the x-axis (default: remaining)")
    args = parser.parse_args()
    if args.grid_interval <= 0:
        parser.error("--grid-interval must be a positive integer")

    with args.results.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    baseline = next(row for row in rows if row["stage"] == "baseline" and row["status"] == "completed")
    output_dir = args.output_dir or args.results.parent / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    layers: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        if row["stage"] == "single_layer" and row["status"] == "completed":
            layers.setdefault(row["layer"], []).append(row)

    measurements = (
        ("map50_95", "mAP50–95", "Accuracy"),
        ("recall", "Recall", "Recall"),
        ("latency_mean_ms", "Mean inference latency (ms)", "Latency"),
    )
    for layer, completed in layers.items():
        completed.sort(key=lambda row: int(row["filter_rank"]))
        ranks = [int(row["filter_rank"]) for row in completed]
        filters_before = int(completed[0]["filters_before"])
        x_values = (
            [filters_before, *(int(row["filters_remaining"]) for row in completed)]
            if args.x_axis == "remaining" else [0, *ranks]
        )
        marker_positions = [
            filters_before - step if args.x_axis == "remaining" else step
            for step in range(args.grid_interval, ranks[-1] + 1, args.grid_interval)
        ]
        figure, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, layout="constrained")
        for axis, (field, ylabel, label) in zip(axes, measurements):
            baseline_value = float(baseline[field])
            values = [baseline_value, *(float(row[field]) for row in completed)]
            axis.plot(x_values, values, color="#1764a8", linewidth=1.7, label=label)
            axis.axhline(baseline_value, color="#b44630", linestyle="--", linewidth=1.2, label="Baseline")
            if field in {"map50_95", "recall"}:
                axis.axhline(baseline_value - 0.02, color="#b08019", linestyle=":", linewidth=1.2, label="Baseline − 0.02")
            axis.set_ylabel(ylabel)
            axis.grid(True, axis="y", which="major", color="#c7d1da", alpha=0.8)
            for position in marker_positions:
                axis.axvline(position, color="#8999a8", linestyle=(0, (4, 4)), linewidth=1, alpha=0.8, zorder=0)
            axis.legend(loc="best", fontsize=8)

        if args.x_axis == "remaining":
            last_tick = math.floor(x_values[-1] / args.grid_interval) * args.grid_interval
            ticks = list(range(last_tick, filters_before + 1, args.grid_interval))
            if filters_before not in ticks:
                ticks.append(filters_before)
            axes[-1].set_xticks(ticks)
            axes[-1].set_xlim(filters_before, last_tick)
            axes[-1].set_xlabel("Filters remaining in this layer")
        else:
            last_tick = math.ceil(ranks[-1] / args.grid_interval) * args.grid_interval
            axes[-1].set_xticks(range(0, last_tick + 1, args.grid_interval))
            axes[-1].set_xlim(0, last_tick)
            axes[-1].set_xlabel("Filters removed from this layer")
        figure.suptitle(f"Jetson Orin Nano · {layer}\n{len(completed)} completed measurements; PyTorch FP32", fontsize=12)
        path = output_dir / (layer.replace(".", "_") + ".png")
        figure.savefig(path, dpi=150)
        plt.close(figure)
        print(path)


if __name__ == "__main__":
    main()
