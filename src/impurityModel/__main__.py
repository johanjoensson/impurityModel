"""``python -m impurityModel`` entry point; delegates to the umbrella CLI."""

import sys

from impurityModel.scripts.cli import program

if __name__ == "__main__":
    sys.exit(program())
