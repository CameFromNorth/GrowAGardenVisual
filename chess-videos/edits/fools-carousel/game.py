"""The PGN as a plain list of moves for the renderer: build/edits/fools-carousel/game.json"""
import json

import plan as P

if __name__ == "__main__":
    json.dump(P.game()[0], open(P.BUILD / "game.json", "w"))
