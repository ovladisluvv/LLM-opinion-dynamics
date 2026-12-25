"""Run the three coursework graphs serially, pausing at the first failed run."""
import argparse
from pathlib import Path

from experiments import run_experiment


CONFIGS = [Path("config/coursework") / f"{graph}.yaml" for graph in ("full", "sparse", "groups")]


def run_series(resume_from: Path | None = None):
    start = 0
    if resume_from is not None:
        matches = [i for i, config in enumerate(CONFIGS) if (resume_from / config.name).is_file()]
        if len(matches) != 1:
            raise ValueError("Expected a checkpoint directory for exactly one coursework graph")
        start = matches[0]

    for config in CONFIGS[start:]:
        outcome = run_experiment(config, resume_from=resume_from)
        if outcome.failed_runs:
            raise SystemExit(f"Paused. Resume with: python -m experiments.run_coursework "
                             f"--resume-from {outcome.experiment_dir}")
        resume_from = None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-from", type=Path, help="Last interrupted graph directory")
    args = parser.parse_args()
    run_series(args.resume_from)
