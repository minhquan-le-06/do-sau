"""How well does one photo of a room turn into a 3D room with real lengths, and what goes wrong? See README.md.

What turned out well lives in the app next door (projects/do-sau) and is measured from there."""
import importlib.util
import pathlib
import sys

if not importlib.util.find_spec("do_sau"):
    sys.path.append(str(pathlib.Path(__file__).resolve().parents[2] / "do-sau"))
