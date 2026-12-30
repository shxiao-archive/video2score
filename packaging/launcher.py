"""Entry point for video2score (used by PyInstaller): launches the local web UI."""

import sys

from video2score.app.server import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
