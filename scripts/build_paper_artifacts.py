#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import fnmatch
import json
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]


def _matches(name: str, pattern: str) -> bool:
    if "(" in pattern:
        return re.fullmatch(pattern.replace("*", ".*"), name) is not None
    return fnmatch.fnmatch(name, pattern)


def _runs(output_root: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for metrics_path in sorted(output_root.rglob("metrics.json")):
        config_path = metrics_path.with_name("config.json")
        if not config_path.exists():
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        records.append(
            {
                "name": config["name"],
                "section": config["paper_section"],
                "seed": config["seed"],
                "directory": metrics_path.parent,
                **metrics,
            }
        )
    return records


def _write_table(path: Path, records: list[dict[str, object]]) -> None:
    columns = [
        "name", "section", "seed", "relative_l1", "relative_l2",
        "relative_linf", "elapsed_seconds",
    ]
    with path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for record in records:
        lines.append("| " + " | ".join(str(record.get(column, "")) for column in columns) + " |")
    path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _metric_figure(path: Path, records: list[dict[str, object]]) -> bool:
    usable = [record for record in records if "relative_l2" in record]
    if not usable:
        return False
    fig, axis = plt.subplots(figsize=(max(6.0, 0.35 * len(usable)), 4.2))
    axis.bar(range(len(usable)), [float(record["relative_l2"]) for record in usable])
    axis.set_yscale("log")
    axis.set_ylabel("Relative L2 error")
    axis.set_xticks(
        range(len(usable)),
        [str(record["name"]) for record in usable],
        rotation=75,
        ha="right",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


def _solution_figure(path: Path, records: list[dict[str, object]]) -> bool:
    for record in records:
        directory = Path(record["directory"])
        prediction_2d = directory / "prediction_2d.npz"
        if prediction_2d.exists():
            raw = np.load(prediction_2d)
            values = raw["solution"]
            count = len(values)
            fig, axes = plt.subplots(1, count, figsize=(3.2 * count, 3.0), squeeze=False)
            for index, axis in enumerate(axes[0]):
                extent = (raw["x"][0], raw["x"][-1], raw["y"][0], raw["y"][-1])
                image = axis.imshow(
                    values[index].T, origin="lower", extent=extent
                )
                axis.set_title(f"t={raw['t'][index]:.2g}")
                fig.colorbar(image, ax=axis, shrink=0.75)
            fig.tight_layout()
            fig.savefig(path, dpi=200)
            plt.close(fig)
            return True
        prediction = directory / "prediction.npy"
        if prediction.exists():
            values = np.load(prediction)
            fig, axis = plt.subplots(figsize=(6.4, 4.2))
            image = axis.imshow(values[..., 0], origin="lower", aspect="auto")
            axis.set_xlabel("time index")
            axis.set_ylabel("space index")
            axis.set_title(str(record["name"]))
            fig.colorbar(image, ax=axis, label="prediction")
            fig.tight_layout()
            fig.savefig(path, dpi=200)
            plt.close(fig)
            return True
    return _metric_figure(path, records)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build Tables 1-8 and Figures 1-11 from run outputs."
    )
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--destination", default="paper_artifacts")
    parser.add_argument("--manifest", default="configs/paper_artifacts.yaml")
    args = parser.parse_args()

    records = _runs(ROOT / args.outputs)
    manifest = yaml.safe_load((ROOT / args.manifest).read_text(encoding="utf-8"))
    destination = ROOT / args.destination
    destination.mkdir(parents=True, exist_ok=True)
    missing: list[str] = []
    for name, pattern in manifest["tables"].items():
        selected = [record for record in records if _matches(str(record["name"]), pattern)]
        _write_table(destination / name, selected)
        if not selected:
            missing.append(name)
    for name, pattern in manifest["figures"].items():
        selected = [record for record in records if _matches(str(record["name"]), pattern)]
        if not _solution_figure(destination / f"{name}.png", selected):
            missing.append(name)
    (destination / "missing.txt").write_text(
        "\n".join(missing) + ("\n" if missing else ""), encoding="utf-8"
    )
    print(f"Found {len(records)} runs; missing inputs for {len(missing)} artifacts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
