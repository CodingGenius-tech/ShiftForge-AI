"""Convenience wrapper for the PACS ResNet-18 LODO runner."""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.pacs_resnet18_lodo import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
