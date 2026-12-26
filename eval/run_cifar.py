"""Real cifar artifact checking/scoring; use --help for commands."""
from pathlib import Path
import sys

# Direct script execution also works before installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from corva.tasks.cli import main

if __name__ == "__main__":
    raise SystemExit(main("cifar"))
