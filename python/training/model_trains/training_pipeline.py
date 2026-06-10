import argparse
import json
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def run_command(cmd, dry_run=False):
    printable = " ".join(shlex.quote(str(c)) for c in cmd)
    print(f"\n[CMD] {printable}")
    if dry_run:
        return 0
    result = subprocess.run(cmd)
    return result.returncode


def build_benchmark_cmd(args, out_dir):
    cmd = [
        sys.executable,
        "benchmark_models.py",
        "--pt-path",
        args.pt_path,
        "--models",
        *args.models,
        "--epochs",
        str(args.benchmark_epochs),
        "--batch-size",
        str(args.batch_size),
        "--lr",
        str(args.lr),
        "--patience",
        str(args.patience),
        "--min-delta",
        str(args.min_delta),
        "--num-runs",
        str(args.num_runs),
        "--seed",
        str(args.seed),
        "--seed-step",
        str(args.seed_step),
        "--save-json",
        str(out_dir / "benchmark_results.json"),
    ]
    if args.weights_only:
        cmd.append("--weights-only")
    cmd.extend(["--weight-decay", str(args.weight_decay), "--max-grad-norm", str(args.max_grad_norm)])
    return cmd


def build_tune_cmd(args, out_dir):
    cmd = [
        sys.executable,
        "tune_models.py",
        "--pt-path",
        args.pt_path,
        "--models",
        *args.models,
        "--trials",
        str(args.tune_trials),
        "--epochs",
        str(args.tune_epochs),
        "--num-runs",
        str(args.tune_num_runs),
        "--seed",
        str(args.seed),
        "--seed-step",
        str(args.seed_step),
        "--save-json",
        str(out_dir / "tuning_results.json"),
    ]
    if args.weights_only:
        cmd.append("--weights-only")
    cmd.extend(["--max-grad-norm", str(args.max_grad_norm)])
    return cmd


def build_ensemble_cmd(args, out_dir):
    cmd = [
        sys.executable,
        "ensemble_models.py",
        "--pt-path",
        args.pt_path,
        "--models",
        *args.models,
        "--epochs",
        str(args.ensemble_epochs),
        "--batch-size",
        str(args.batch_size),
        "--lr",
        str(args.lr),
        "--patience",
        str(args.patience),
        "--min-delta",
        str(args.min_delta),
        "--num-runs",
        str(args.num_runs),
        "--seed",
        str(args.seed),
        "--seed-step",
        str(args.seed_step),
        "--top-k",
        str(args.ensemble_top_k),
        "--weight-step",
        str(args.ensemble_weight_step),
        "--save-json",
        str(out_dir / "ensemble_results.json"),
    ]
    if (out_dir / "tuning_results.json").exists() or args.stage == "all":
        cmd.extend(["--tuning-json", str(out_dir / "tuning_results.json")])
    if args.weights_only:
        cmd.append("--weights-only")
    cmd.extend([
        "--weight-decay",
        str(args.weight_decay),
        "--ensemble-ratio",
        str(args.ensemble_ratio),
    ])
    return cmd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pt-path", type=str, required=True, help="Path to final/ folder or pdbbind_refined_dataset.pt")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gat", "gcn", "sage", "gin", "sage_plus", "gin_plus", "egnn"],
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["benchmark", "tune", "ensemble", "all"],
        help="Which stage to run.",
    )
    parser.add_argument("--output-dir", type=str, default="runs")
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--dry-run", action="store_true")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed-step", type=int, default=17)

    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--weights-only", action="store_true")
    parser.add_argument("--num-runs", type=int, default=3)

    parser.add_argument("--benchmark-epochs", type=int, default=1000)
    parser.add_argument("--tune-trials", type=int, default=20)
    parser.add_argument("--tune-epochs", type=int, default=300)
    parser.add_argument("--tune-num-runs", type=int, default=2)
    parser.add_argument("--ensemble-epochs", type=int, default=400)
    parser.add_argument("--ensemble-top-k", type=int, default=3)
    parser.add_argument("--ensemble-weight-step", type=float, default=0.1)
    parser.add_argument("--ensemble-ratio", type=float, default=0.1)
    args = parser.parse_args()

    run_name = args.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    stages = []
    if args.stage == "all":
        stages = ["benchmark", "tune", "ensemble"]
    else:
        stages = [args.stage]

    commands = []
    for stage in stages:
        if stage == "benchmark":
            commands.append(("benchmark", build_benchmark_cmd(args, out_dir)))
        elif stage == "tune":
            commands.append(("tune", build_tune_cmd(args, out_dir)))
        elif stage == "ensemble":
            commands.append(("ensemble", build_ensemble_cmd(args, out_dir)))

    manifest = {
        "created_at": datetime.now().isoformat(),
        "pt_path": args.pt_path,
        "models": args.models,
        "stage": args.stage,
        "commands": {name: cmd for name, cmd in commands},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Run folder: {out_dir}")

    for stage_name, cmd in commands:
        print(f"\n=== Stage: {stage_name.upper()} ===")
        code = run_command(cmd, dry_run=args.dry_run)
        if code != 0:
            raise RuntimeError(f"{stage_name} stage failed with exit code {code}")

    print("\nPipeline completed.")


if __name__ == "__main__":
    main()

