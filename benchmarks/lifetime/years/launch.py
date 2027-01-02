"""The workers are invoked under -I -S, with explicitly sealed directories only."""

import runpy
import sys
from pathlib import Path

folder = Path(sys.argv[3])
assert sys.flags.isolated and folder.resolve() == Path(__file__).resolve().parent
# With -S, make the selected environment available before any worker imports PyTorch.
sys.path[:0] = [sys.argv[1], str(folder)]
runpy.run_path(str(folder / "course.py"), run_name="__main__")
