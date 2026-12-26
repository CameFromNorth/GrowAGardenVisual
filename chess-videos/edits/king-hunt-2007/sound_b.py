"""Sound of the second cut: sound.py with plan_b.py.   sound_b.py | sound_b.py finals"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_b                                         # noqa: E402,F401   puts plan_b in the place of plan

runpy.run_path(str(Path(__file__).resolve().parent / "sound.py"), run_name="__main__")
