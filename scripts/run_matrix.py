#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hcpinns.config import load_config  # noqa: E402
from hcpinns.experiments import (  # noqa: E402
    ablation_configs,
    comparison_configs,
    sensitivity_configs,
    sweep_configs,
)
from hcpinns.training import RuntimeOptions, Trainer, resolve_device, save_result  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Expand and run a configured experiment matrix.")
    parser.add_argument("kind", choices=("ablation", "sweep", "sensitivity", "comparison"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--modes", default="1,2,4,8,16,24,32")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(ROOT / args.config)
    builders = {
        "ablation": lambda: ablation_configs(config),
        "sweep": lambda: sweep_configs(config),
        "sensitivity": lambda: sensitivity_configs(
            config, tuple(int(value) for value in args.modes.split(","))
        ),
        "comparison": lambda: comparison_configs(config),
    }
    variants = builders[args.kind]()
    for variant in variants:
        variant.validate()
        print(variant.name)
    if args.dry_run:
        print(f"Planned {len(variants)} run(s).")
        return 0

    device = resolve_device(args.device)
    options = RuntimeOptions()
    if args.smoke:
        options = RuntimeOptions(adam_steps=1, lbfgs_steps=0, interior_points=8, log_every=1)
    output_root = ROOT / args.output_dir / args.kind
    for variant in variants:
        result = Trainer(variant, device, options).train()
        save_result(output_root / variant.name, variant, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
