"""CLI for verifying, evaluating and regenerating the archived panels."""
import argparse
from pathlib import Path
from .dataset import ROOT, panels, verify


def main():
    parser = argparse.ArgumentParser(prog="python -m EverywherePP")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Check all 7000 images and labels offline")
    from evaluation.run import add_arguments, run as evaluate_panel
    evaluate = commands.add_parser("evaluate", help="Score saved images on the selected targets")
    add_arguments(evaluate)
    generate = commands.add_parser("generate", help="Recreate one panel with the archived settings")
    generate.add_argument("--method", type=str.lower, choices=["idaa", "cfm"], required=True)
    generate.add_argument("--variant", choices=["base", "everywhere", "everywhere++"], required=True)
    generate.add_argument("--output", type=Path, default=ROOT / "reproduced")
    generate.add_argument("--rankings", type=Path, help="Optional complete replacement ranking cache")
    generate.add_argument("--batches", type=int, help="Limit generation to the first 1 to 200 batches")
    args = parser.parse_args()
    if args.command == "verify":
        verify()
    elif args.command == "evaluate":
        evaluate_panel(args)
    else:
        if args.batches is not None and not 1 <= args.batches <= 200:
            parser.error("--batches must be between 1 and 200")
        from .benchmark import generate as run
        variant = {"base": "native", "everywhere": "everywhere", "everywhere++": "lgc"}[args.variant]
        panel, = [key for key, cfg in panels().items()
                  if cfg["method"] == args.method and cfg["variant"] == variant]
        run(panel, args.output, args.batches, args.rankings)


if __name__ == "__main__":
    main()
