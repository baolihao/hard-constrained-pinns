#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from hcpinns.config import load_config  # noqa: E402
from hcpinns.data import analytic_reference, load_reference  # noqa: E402
from hcpinns.training import (  # noqa: E402
    RuntimeOptions,
    Trainer,
    predict_2d_grid,
    predict_reference_grid,
    resolve_device,
    save_result,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a paper-aligned hard-constrained PINN experiment."
    )
    parser.add_argument("--config", required=True, help="Path to an experiment YAML file")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument("--output-dir", help="Defaults to outputs/<experiment name>")
    parser.add_argument("--smoke", action="store_true", help="Run a tiny structural test")
    parser.add_argument("--validate-only", action="store_true", help="Validate config and exit")
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Load generated reference data and compute errors after training",
    )
    parser.add_argument("--checkpoint", help="Warm-start or evaluate a saved model.pt")
    parser.add_argument("--evaluate-only", action="store_true", help="Skip optimization")
    parser.add_argument("--grid-size", type=int, default=201, help="2D prediction grid size")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(ROOT / args.config)
    reference = None
    if args.evaluate:
        reference = analytic_reference(config)
        if reference is None and config.reference is not None:
            reference = load_reference(config, ROOT)
    print(f"Config: {config.name} (paper Section {config.paper_section})")
    if reference is not None:
        print(
            f"Reference: {reference.source} | shape={reference.values.shape} | "
            f"verified={reference.verified}"
        )
    if args.validate_only:
        return 0
    if args.evaluate_only and not args.checkpoint:
        raise ValueError("--evaluate-only requires --checkpoint")

    options = RuntimeOptions()
    if args.smoke:
        options = RuntimeOptions(
            adam_steps=2,
            lbfgs_steps=1,
            interior_points=32,
            log_every=1,
        )
    if args.evaluate_only:
        options = RuntimeOptions(adam_steps=0, lbfgs_steps=0, interior_points=1)
    device = resolve_device(args.device)
    print(f"Device: {device}")
    trainer = Trainer(config, device, options)
    if args.checkpoint:
        trainer.load_checkpoint(
            ROOT / args.checkpoint, strict_weights=not args.evaluate_only
        )
    result = trainer.train()
    prediction = None
    if reference is not None:
        prediction = predict_reference_grid(config, result.model, reference, device)
    output_dir = Path(args.output_dir) if args.output_dir else ROOT / "outputs" / config.name
    metrics = save_result(
        output_dir,
        config,
        result,
        prediction=prediction,
        reference=reference,
    )
    if config.domain.is_2d:
        times = np.linspace(config.domain.t_min, config.domain.t_max, 5)
        x, y, t, values = predict_2d_grid(
            config, result.model, device, times=times, grid_size=args.grid_size
        )
        np.savez_compressed(Path(output_dir) / "prediction_2d.npz", x=x, y=y, t=t, solution=values)
    print(f"Saved: {output_dir}")
    for key, value in metrics.items():
        print(f"{key}: {value:.6e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
