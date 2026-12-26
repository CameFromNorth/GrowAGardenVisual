"""Bishop sprites for the flat board, photographed like the rest of the set (edits/queen-for-king/photo.py), from this film's bishop.
Runs in build/edits/photo_set/venv"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "edits/queen-for-king"))
import photo                                            # noqa: E402
import shots                                            # noqa: E402

photo.BUILD = ROOT / "build/edits/immortal-walk"
shots.KINDS = ["bishop"]
photo.sprites()
