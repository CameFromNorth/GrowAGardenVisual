# three-gifts-2013

Levon Aronian - Viswanathan Anand, Wijk aan Zee, 15 January 2013, 15...Bc5 to the resignation after 23...Be3. 30.9 s. Made after `king-hunt-2015` (same look and code; other game, lines and song).

- The film starts with the bishop in the air; it lands on c5 0.14 s after the start. All 17 plies to 23...Be3 are shown, none is left out. 24.Bxe3 Qxh3+ 25.Kg1 Qh2# is marked "not played"
  (4.7 s, 4 of 21 landings); then the board goes back to the final position for "white resigned."
- Red squares: the offers (c5, e5), the four black pieces that can be taken (c5, e5, g4, f8, lit one by one), the squares round the king that Black's pieces look at (h3, h2, g1, g2),
  the diagonal of the pin (b7 to g2), at the end the three offers c5, e5, e3.
- The last frames fly back to c5, the close-up of the first frame.
- Song: Stress Relief (sped up), one uncut stretch, 152.18 to 183.11 s, the real end of the song (the file ends at 183.136 s), one constant gain. The band breaks off twice for 1.55 s
  (film 3.2 and 6.3 s, about 5 dB down): in the first break the light goes out before 16...Nde5, in the second the four squares are counted. White's king falls as the band stops (29.65 s), the last chord rings out.

    plan.py   the film as data      beats.py   measures the beats      board.py draw.py film.py render.py   picture      sound.py   sound
    check.py  moves, claims, beats, captions; "final": also the finished files

    mkdir -p build/edits/three-gifts-2013; ln -sfn ../queen-for-king/sprites build/edits/three-gifts-2013/sprites
    .venv/bin/python edits/three-gifts-2013/check.py
    .venv/bin/python edits/three-gifts-2013/render.py --workers 1
    .venv/bin/python edits/three-gifts-2013/sound.py finals
    .venv/bin/python edits/three-gifts-2013/check.py final

## Claims

| line | source |
|---|---|
| moves, date 2013.01.15, Wijk aan Zee, 0-1 | lichess masters database, https://explorer.lichess.ovh/masters/pgn/IHRez3l8; from 15...Bc5 on equal to a copy written from memory beforehand (check.py) |
| "where a pawn can take it." | 16.dxc5 is legal |
| "white left it alone. so he offered a knight." | 16.Be2; after 16...Nde5 17.fxe5 is legal (17.dxe5 is not: the pawn is pinned) |
| "four black pieces can be taken." | after 16...Nde5: dxc5, fxe5, Bxg4, Nxf8 are legal; no other black piece can be taken (the pawn b5 can, it is not counted) |
| "black took one back", "a rook too" | 18...Nxg4 takes the bishop, 19.Nxf8 the rook |
| "black did not take back", "he let it wait", "then he took it" | 19...f5 although Kxf8 and Qxf8 were legal; 20...Qf6; 21...Qxg6 takes that knight |
| "four black pieces aim at one king." | queen h5, knight g4, bishop d4, bishop b7 attack h3, h2, g1, g2; the king is on h1 |
| "he is behind on material." | before 23...Be3 rook for bishop, 30 : 28 points, pawns level |
| "if white's bishop takes it: mate", "the g-pawn is pinned" | 24.Bxe3 Qxh3+: 25.gxh3 is not legal, 25.Kg1 is the only move, 25...Qh2#. (The queen can take too: 24.Qxe3 Nxe3 is no mate but -9.8, so the card names the bishop) |
| "every other move loses too" | Stockfish, all 36 legal moves: the best (24.Nd5) is -7.9, 31 are mated by force. An engine verdict |
| "16...Nde5!!" | Stockfish's first choice (-2.1; next 16...Bxd4+ -1.3, depth 25). "!!" by several annotators (search summary of chess.com and gameknot pages on "Anand's Immortal"; pages not opened) |
| "23...Be3!" | Stockfish -7.9; "!" in the same summary |
| "white resigned." | score 0-1, no mate on the board, White to move; search summaries (ChessBase, chess.com) say Aronian resigned after 23...Be3 |
