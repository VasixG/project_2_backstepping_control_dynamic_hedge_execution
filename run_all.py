from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cli import all_experiments  # noqa: E402


def main() -> None:
    all_experiments()


if __name__ == "__main__":
    main()

