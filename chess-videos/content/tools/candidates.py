# Candidate items: positions given as FEN or as (PGN prefix, ply count). Moves in SAN (input only);
# analyze.py converts to UCI and regenerates SAN with python-chess.
import replay_test  # noqa: provides games dict
G = replay_test.games

C = []
def add(**kw): C.append(kw)

add(slug="reti-etudu", category="endgame-study", orientation="white",
    fen="7K/8/k1P5/7p/8/8/8/8 w - - 0 1", claim="White draws",
    main="Kg7 h4 Kf6 Kb6 Ke5 Kxc6 Kf4", think=0,
    sides=[(0, "why not chase the pawn straight down the h-file", "Kh7 h4 Kg6 h3 Kf5 h2"),
           (0, "why not push our own pawn", "c7 Kb7 Kg7 h4 Kf6 h3"),
           (3, "Black runs with the pawn instead of Kb6", "h3 Ke7 h2 c7 Kb7 Kd7 h1=Q c8=Q+"),
           (5, "Black races the pawn instead of taking c6", "h3 Kd6 h2 c7 Kb7 Kd7 h1=Q c8=Q+")])

add(slug="saavedra", category="endgame-study", orientation="white",
    fen="8/8/1KP5/3r4/8/8/8/k7 w - - 0 1", claim="White wins",
    main="c7 Rd6+ Kb5 Rd5+ Kb4 Rd4+ Kb3 Rd3+ Kc2 Rd4 c8=R Ra4 Kb3", think=10,
    sides=[(10, "natural promotion to a queen", "c8=Q Rc4+ Qxc4"),
           (2, "approach the rook with Kc5", "Kc5 Rd1"),
           (11, "Black tries the same stalemate trick", "Rc4+ Rxc4")])

add(slug="lucena-kopru", category="theoretical-endgame", orientation="white",
    fen="1K6/1P1k4/8/8/8/8/r7/2R5 w - - 0 1", claim="White wins",
    main="Rd1+ Ke7 Rd4 Ra1 Kc7 Rc1+ Kb6 Rb1+ Kc6 Rc1+ Kb5 Rb1+ Rb4", think=2,
    sides=[(1, "Black king stays near with Ke6", "Ke6 Kc7"),
           (2, "walk out before building the bridge", "Kc7 Rc2+ Kb6 Rb2+ Kc6 Rc2+ Kb5 Rb2+")])

add(slug="piyon-yarmasi", category="endgame-study", orientation="white",
    fen="6k1/ppp5/8/PPP5/8/8/8/6K1 w - - 0 1", claim="White wins",
    main="b6 axb6 c6 bxc6 a6 Kf7 a7 Ke7 a8=Q", think=0,
    sides=[(1, "other capture", "cxb6 a6 bxa6 c6"),
           (0, "slow approach", "a6 bxa6 c6 Kf7")])

add(slug="philidor-mirasi", category="mating-pattern", orientation="white",
    fen="r6k/6pp/1q6/6N1/2Q5/8/5PPP/6K1 w - - 0 1", claim="mate in 4",
    main="Nf7+ Kg8 Nh6+ Kh8 Qg8+ Rxg8 Nf7#", think=4,
    sides=[(3, "king goes to f8", "Kf8 Qf7#"),
           (0, "queen check first", "Qg8+ Kxg8")])

add(slug="anastasia-mati", category="mating-pattern", orientation="white",
    fen="q4rk1/5ppp/8/3N3Q/8/4R3/5PPP/6K1 w - - 0 1", claim="mate in 3",
    main="Ne7+ Kh8 Qxh7+ Kxh7 Rh3#", think=2,
    sides=[(0, "queen sacrifice first", "Qxh7+ Kxh7 Rh3+ Kg6")])

add(slug="pat-kurtulusu", category="defensive-miracle", orientation="black",
    fen="7k/1q5p/4Q2P/8/8/8/6PP/5R1K b - - 0 1", claim="Black draws",
    main="Qxg2+ Kxg2", think=0,
    sides=[(0, "defend f7/g8 with the queen", "Qf7 Rxf7 Kg8 Qe8#"),
           (0, "block on g7", "Qg7 Qc8+ Qg8 Qc3+ Qg7 Qxg7#"),
           (0, "guard the back rank", "Qb8 Qf6+ Kg8 Qg7#")])

add(slug="opera-oyunu", category="famous-game-combination", orientation="white",
    game="opera", ply=24, claim="White wins (game ended in mate)",
    main="Rxd7 Rxd7 Rd1 Qe6 Bxd7+ Nxd7 Qb8+ Nxb8 Rd8#", think=6,
    sides=[(1, "other recapture", "Nxd7 Bxe7 Bxe7")])

add(slug="lasker-thomas", category="famous-game-combination", orientation="white",
    game="lasker_thomas", ply=20, claim="forced mate (game: mate in 8; engine shows a mate in 7 exists)",
    main="Qxh7+ Kxh7 Nxf6+ Kh6 Neg4+ Kg5 h4+ Kf4 g3+ Kf3 Be2+ Kg2 Rh2+ Kg1 Kd2#", think=0,
    sides=[(3, "king goes back to h8", "Kh8 Ng6#"),
           (2, "wrong knight check Ng5+", "Ng5+"),
           (14, "castling also mates", "O-O-O#")])

add(slug="lasker-bauer", category="famous-game-combination", orientation="white",
    game="lasker_bauer", ply=28, claim="wins material",
    main="Bxh7+ Kxh7 Qxh5+ Kg8 Bxg7 Kxg7 Qg4+ Kh7 Rf3 e5 Rh3+ Qh6 Rxh6+ Kxh6 Qd7", think=4,
    sides=[(5, "decline the second bishop", "f5 Rf3")])

add(slug="torre-degirmen", category="famous-game-combination", orientation="white",
    game="torre_lasker", ply=48, claim="White wins material (winning ending)",
    main="Bf6 Qxh5 Rxg7+ Kh8 Rxf7+ Kg8 Rg7+ Kh8 Rxb7+ Kg8 Rg7+ Kh8 Rg5+ Kh7 Rxh5 Kg6 Rh3 Kxf6 Rxh6+", think=0,
    sides=[(1, "Black declines the queen trade", "Qd7 Qxh6")])

add(slug="marshall-qg3", category="famous-game-combination", orientation="black",
    game="levitsky_marshall", ply=45, claim="Black wins",
    main="Qg3", think=0,
    sides=[(1, "take with h-pawn", "hxg3 Ne2#"),
           (1, "take with f-pawn", "fxg3 Ne2+ Kh1 Rxf1#"),
           (1, "take with queen", "Qxg3 Ne2+ Kh1 Nxg3+")])

add(slug="yuzyilin-oyunu", category="famous-game-combination", orientation="black",
    game="byrne_fischer", ply=33, claim="Black wins",
    main="Be6 Bxb6 Bxc4+ Kg1 Ne2+ Kf1 Nxd4+ Kg1 Ne2+ Kf1 Nc3+ Kg1 axb6", think=0,
    sides=[(1, "decline the queen", "Bxe6 Qb5+ Kg1 Ne2+ Kf1 Ng3+ Kg1 Qf1+ Rxf1 Ne2#")])

add(slug="boden-mati", category="famous-game-combination", orientation="black",
    game="schulder_boden", ply=27, claim="mate in 2",
    main="Qxc3+ bxc3 Ba3#", think=0, sides=[])

add(slug="legal-tuzagi", category="opening-trap", orientation="white",
    game="legal", ply=8, claim="White wins material (mate if Black takes the queen)",
    main="Nxe5 Bxd1 Bxf7+ Ke7 Nd5#", think=0,
    sides=[(1, "correct reply", "dxe5 Qxg4"),])

add(slug="fil-tuzagi-elephant", category="opening-trap", orientation="black",
    game="elephant", ply=11, claim="Black wins a piece",
    main="Nxd5 Bxd8 Bb4+ Qd2 Bxd2+ Kxd2 Kxd8", think=0,
    sides=[(1, "White retreats the bishop instead", "Bd2"),
           (2, "why not take the bishop at once", "Kxd8")])

add(slug="lasker-tuzagi-albin", category="opening-trap", orientation="black",
    game="lasker_trap", ply=7, claim="trap: Black wins material if White plays 6.Bxb4? (objectively equal)",
    main="Bb4+ Bd2 dxe3 Bxb4 exf2+ Ke2 fxg1=N+", think=6,
    sides=[(5, "king takes the pawn", "Kxf2 Qxd1"),
           (3, "White's correct recapture", "fxe3"),
           (6, "promote to queen", "fxg1=Q Qxd8+"),
           (7, "take the knight", "Rxg1 Bg4+")])

add(slug="nuh-un-gemisi", category="opening-trap", orientation="black",
    game="noah", ply=15, claim="Black wins a piece",
    main="c5 Qd5 Be6 Qc6+ Bd7 Qd5 c4", think=0,
    sides=[(2, "why not c4 at once", "c4 Qxa8"),
           (1, "queen retreats to c3", "Qc3 c4")])

add(slug="blackburne-silin", category="opening-trap", orientation="black",
    game="blackburne", ply=7, claim="trap: Black wins if White grabs f7 (objectively ~equal)",
    main="Qg5 Nxf7 Qxg2 Rf1 Qxe4+ Be2 Nf3#", think=0,
    sides=[(1, "White ignores the bait and castles", "O-O"),
           (5, "White blocks with the queen", "Qe2 Nxe2")])

add(slug="englund-tuzagi", category="opening-trap", orientation="black",
    game="englund", ply=11, claim="Black wins a rook or mates",
    main="Bb4 Qd2 Bxc3 Qxc3 Qc1#", think=0,
    sides=[(1, "White's best: Bd2", "Bd2 Qxa1"),
           (3, "recapture with the knight", "Nxc3 Qxa1+")])

add(slug="sibirya-tuzagi", category="opening-trap", orientation="black",
    game="siberian", ply=17, claim="Black mates or wins the queen",
    main="Nd4 Nxd4 Qh2#", think=0,
    sides=[(1, "save the queen", "Qd1 Nxf3+ Qxf3 Qh2#")])

add(slug="halosar-tuzagi", category="opening-trap", orientation="white",
    game="halosar", ply=14, claim="White wins (mate if Black takes the queen)",
    main="Nb5 Bxf3 Nxc7#", think=0,
    sides=[(1, "Black takes the knight", "Qxb5 Bxb5+"),
           (1, "Black saves the c7-pawn with Na6", "Na6 Qxb7")])

add(slug="kieninger-tuzagi", category="opening-trap", orientation="black",
    game="kieninger", ply=13, claim="trap: mate if White takes the bishop (objectively equal)",
    main="Ngxe5 axb4 Nd3#", think=0,
    sides=[(1, "White's correct reply", "Nxe5 Nxe5")])

add(slug="olta-tuzagi", category="opening-trap", orientation="black",
    game="fishing", ply=11, claim="Black wins (mating attack)",
    main="hxg4 Nh2 Qh4", think=0,
    sides=[(1, "knight takes e5 instead", "Nxe5 Qh4"),
           (1, "knight retreats to e1", "Ne1 Qh4 f3 g3")])
