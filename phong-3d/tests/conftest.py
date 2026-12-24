import pathlib
import sys

here = pathlib.Path(__file__).resolve()
sys.path[:0] = [str(here.parents[1]), str(here.parents[2] / "do-sau")]
