from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
os.environ.setdefault("MPLBACKEND", "Agg")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline import run_mode  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Guidehouse district grid exceedance relief model from the "
            "command line."
        )
    )
    parser.add_argument(
        "--mode",
        choices=[
            "base",
            "economic-sensitivity",
            "technical-sensitivity",
            "technical-sensitivity-general",
            "technical-sensitivity-technology-specific",
            "all",
        ],
        default="base",
        help="Pipeline mode to run.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Optional future config file path. Current model assumptions are "
            "read from src/config.py; this argument is accepted for CLI "
            "compatibility and checked for existence when supplied."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="Directory where result and figure folders are written.",
    )
    parser.add_argument(
        "--area-code",
        default=None,
        help=(
            "CBS buurt/wijk/gemeente code to model, for example BU19631000. "
            "If omitted, SELECTED_AREA_CODE from src/config.py is used."
        ),
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip figure generation. This is currently the default for robust CLI runs.",
    )
    parser.add_argument(
        "--with-plots",
        action="store_true",
        help=(
            "Try to generate figures during the CLI run. Numerical outputs are "
            "always generated; use this only in an environment where Matplotlib "
            "saves figures reliably."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.config is not None:
        config_path = args.config
        if not config_path.is_absolute():
            config_path = PROJECT_ROOT / config_path
        if not config_path.exists():
            print(f"Config file not found: {config_path}", file=sys.stderr)
            return 2
        print(
            "Note: model parameters are currently read from src/config.py. "
            f"Config file accepted but not applied yet: {config_path}"
        )

    try:
        run_mode(
            mode=args.mode,
            output_dir=args.output_dir,
            no_plots=(args.no_plots or not args.with_plots),
            area_code=args.area_code,
        )
    except Exception as exc:
        print(f"\nPipeline failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
