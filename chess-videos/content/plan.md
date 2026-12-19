# Chess Shorts – content plan (verified)

All positions/moves validated with python-chess; engine checks with Stockfish 17 (see `tools/analysis.json`, `tools/verify_output.txt`).

| # | slug | title | category | claim | plies | key move unique? | aha |
|---|---|---|---|---|---|---|---|
| 1 | reti-etudu | İmkânsız Görünen Beraberlik: Réti Etüdü | endgame-study | White draws | 7 | yes (Kg7: +0.00; 2nd best c7 #-17) | A king walking diagonally chases two goals at once: it runs after the h-pawn while drifting toward its own pawn. |
| 2 | saavedra | Vezir Değil, Kale! Saavedra Pozisyonu | endgame-study | White wins | 13 | no (c8=R: #9; 2nd best Kc3 #29 is also decisive) | Promoting to a queen allows stalemate; promoting to a rook avoids stalemate and creates a double threat. |
| 3 | piyon-yarmasi | Üç Piyona Karşı Üç Piyon: Yarma Taktiği | endgame-study | White wins | 9 | yes (b6: +54.03; 2nd best Kf2 +0.00) | Sacrifice two pawns in the middle to clear a path for the third: b6! and c6/a6. |
| 4 | pat-kurtulusu | Kaybedilmiş Oyundan Pat Kurtuluşu | defensive-miracle | Black draws | 2 | yes (Qxg2+: +0.00; 2nd best Qg7 #-3) | If our king has no legal moves, giving away our last active piece can force a stalemate. |
| 5 | opera-oyunu | Morphy'nin Opera Oyunu: Son Darbe | famous-game-combination | White wins (game ended in mate) | 9 | yes (Qb8+: #2; only mating move; 2nd best Qc3 +4.09) | Sacrifice material to keep the pins alive; finish with a queen sacrifice and a rook mate. |
| 6 | lasker-thomas | Şah Avı: Lasker–Thomas 1912 | famous-game-combination | forced mate (game: mate in 8; engine shows a mate in 7 exists) | 15 | yes (Qxh7+: #8; only mating move; 2nd best Nxf6+ +0.59) | A queen sacrifice drags the king out; consecutive checks walk it all the way across the board to be mated. |
| 7 | philidor-mirasi | Philidor'un Mirası: Boğmaca Mat | mating-pattern | mate in 4 | 7 | no (Qg8+: #2; 2nd best Nf7+ #4 is also decisive) | Double check forces the king into the corner, a queen sacrifice blocks it in with its own rook: smothered mate. |
| 8 | marshall-qg3 | Altın Yağmuru: Marshall'ın Vezir Hamlesi | famous-game-combination | Black wins | 1 | no (Qg3: +5.25; 2nd best Qa3 +4.86) | A queen can be offered on a square where every capture loses: each recapture opens a different mate or fork. |
| 9 | legal-tuzagi | Vezirini Ver, Mat Et: Légal Tuzağı | opening-trap | White wins material (mate if Black takes the queen) | 5 | yes (Nxe5: +2.13; 2nd best d4 +1.23) | A pin on the queen is only a 'relative' pin: ignore it and the minor pieces mate. |
| 10 | yuzyilin-oyunu | Yüzyılın Oyunu: 13 Yaşındaki Fischer'in Vezir Fedası | famous-game-combination | Black wins | 13 | yes (Be6: +2.15; 2nd best Nb5 -0.89) | Giving up the queen for a windmill of discovered and knight checks wins far more material. |
| 11 | lucena-kopru | Kale Oyunsonunun Sırrı: Lucena Köprüsü | theoretical-endgame | White wins | 13 | no (Rd4: #29; 2nd best Rb1 +80.53 is also decisive) | Build a bridge: put the rook on the 4th rank so it can block the checks. |
| 12 | fil-tuzagi-elephant | Fil Tuzağı: Piyon Kapan Atı Yakalamak | opening-trap | Black wins a piece | 7 | yes (Nxd5: +4.11; 2nd best h6 -1.02) | A pin against the queen is not absolute: give the queen, check, and win it back with interest. |
| 13 | anastasia-mati | Anastasya Matı: Atla Kalenin Ortaklığı | mating-pattern | mate in 3 | 5 | no (Qxh7+: #2; 2nd best h4 +5.07 is also decisive) | Knight on e7 locks g6/g8; queen sacrifice drags the king to h7 for a rook mate on the h-file. |
| 14 | boden-mati | Boden Matı: İki Fil Çapraz Ateş | famous-game-combination | mate in 2 | 3 | yes (Qxc3+: #2; only mating move; 2nd best Ba3 -0.76) | Two bishops on crossing diagonals mate a castled-long king once a sacrifice opens b2. |
| 15 | torre-degirmen | Değirmen: Torre–Lasker 1925 | famous-game-combination | White wins material (winning ending) | 19 | yes (Bf6: +4.76; 2nd best a4 +0.00) | Discovered checks with a rook and bishop act like a windmill: every swing grabs a piece. |
| 16 | lasker-tuzagi-albin | Ata Terfi! Albin'de Lasker Tuzağı | opening-trap | trap: Black wins material if White plays 6.Bxb4? (objectively equal) | 7 | yes (fxg1=N+: +6.28; 2nd best Qh4 +0.90) | Promoting to a knight with check keeps the initiative; a queen promotion would let White win our queen. |
| 17 | sibirya-tuzagi | Sibirya Tuzağı: Tek Atla Mat | opening-trap | Black mates or wins the queen | 3 | yes (Nd4: +3.11; 2nd best h5 -0.10) | Two threats at once: the queen is attacked and h2 is mate. |
| 18 | nuh-un-gemisi | Nuh'un Gemisi: Hapsolan Fil | opening-trap | Black wins a piece | 7 | yes (c5: +2.99; 2nd best Nf6 +0.06) | Pawns on a6-b5-c4 build a cage around the bishop on b3. |
| 19 | blackburne-silin | Blackburne Şilin Tuzağı | opening-trap | trap: Black wins if White grabs f7 (objectively ~equal) | 7 | no (Qg5: +0.62; trap position: 2nd best Qe7 -0.54 keeps a similar eval; the move only sets the trap) | Greed punished: g2 and e4 fall and the knight mates on f3. |
| 20 | halosar-tuzagi | Halosar Tuzağı: c7'de Mat | opening-trap | White wins (mate if Black takes the queen) | 3 | yes (Nb5: +3.59; 2nd best Qg3 -2.14) | Ignore the attacked queen when a knight check mates: the d-file rook covers d7/d8. |
| 21 | lasker-bauer | Çifte Fil Fedası: Lasker–Bauer 1889 | famous-game-combination | wins material | 15 | yes (Bxg7: +5.35; 2nd best Rf3 -2.22) | Two bishop sacrifices strip the king; the queen and rook lift finish the job. |
| 22 | englund-tuzagi | Englund Gambiti Tuzağı | opening-trap | Black wins a rook or mates | 5 | yes (Bb4: +3.91; 2nd best Qb6 -0.14) | Pin and deflect the defender of c1, then mate on the back rank. |
| 23 | olta-tuzagi | Olta Tuzağı: Atımızı Yem Olarak Bırakmak | opening-trap | Black wins (mating attack) | 3 | yes (hxg4: +3.22; 2nd best a6 -1.49) | Opening the h-file with ...h5 turns a lost knight into a mating attack. |
| 24 | kieninger-tuzagi | Kieninger Tuzağı: Budapeşte'de At Matı | opening-trap | trap: mate if White takes the bishop (objectively equal) | 3 | no (Ngxe5: -0.37; trap position: 2nd best Ncxe5 -0.49 keeps a similar eval; the move only sets the trap) | The bishop is 'hanging', but Nd3 mate punishes axb4. |

## Lines

**reti-etudu** – Şahımız iki piyonun da çok uzağında. Bu oyunu nasıl kurtarırız?  
FEN `7K/8/k1P5/7p/8/8/8/8 w - - 0 1`  
Main: Kg7 h4 Kf6 Kb6 Ke5 Kxc6 Kf4  (think before ply 0: Kg7)  
- after ply 0: Kh7 h4 Kg6 h3 Kf5 h2 → Straight chase on the h-file is one tempo too slow: Black queens and wins. [#-13 (d22)]
- after ply 0: c7 Kb7 Kg7 h4 Kf6 h3 → Pushing our pawn alone fails: Black's king eats it and the h-pawn queens. [#-13 (d22)]
- after ply 3: h3 Ke7 h2 c7 Kb7 Kd7 h1=Q c8=Q+ → If Black runs with the pawn, we promote too (with check): queen vs queen, draw. [+0.00 (d22)]
- after ply 5: h3 Kd6 h2 c7 Kb7 Kd7 h1=Q c8=Q+ → Same story: both sides queen, draw. [+0.00 (d22)]

**saavedra** – Piyonumuz vezir olmak üzere. Ama vezir çıkarırsak neden kazanamıyoruz?  
FEN `8/8/1KP5/3r4/8/8/8/k7 w - - 0 1`  
Main: c7 Rd6+ Kb5 Rd5+ Kb4 Rd4+ Kb3 Rd3+ Kc2 Rd4 c8=R Ra4 Kb3  (think before ply 10: c8=R)  
- after ply 10: c8=Q Rc4+ Qxc4 → 8.c8=Q? Rc4+! 9.Qxc4 is stalemate - the queen takes all the black king's squares. [stalemate]
- after ply 2: Kc5 Rd1 → 2.Kc5? Rd1 and the rook gets behind the pawn: draw. [+0.00 (d22)]
- after ply 11: Rc4+ Rxc4 → The same trick against the rook fails: after Rxc4 Black is NOT stalemated (a2 free) and soon Ra4 mates. [#1 (d22)]

**piyon-yarmasi** – Şahlar çok uzakta, piyonlar kilitli. Bir piyonu nasıl vezir yaparız?  
FEN `6k1/ppp5/8/PPP5/8/8/8/6K1 w - - 0 1`  
Main: b6 axb6 c6 bxc6 a6 Kf7 a7 Ke7 a8=Q  (think before ply 0: b6)  
- after ply 1: cxb6 a6 bxa6 c6 → 1...cxb6 2.a6! bxa6 3.c6 - mirror image, same result. [#20 (d22)]
- after ply 0: a6 bxa6 c6 Kf7 → 1.a6? bxa6 and there's no breakthrough left; Black wins the race instead. [-7.47 (d22)]

**pat-kurtulusu** – Mat tehdidi var ve savunma yok gibi. Bu oyunu nasıl kurtarırız?  
FEN `7k/1q5p/4Q2P/8/8/8/6PP/5R1K b - - 0 1`  
Main: Qxg2+ Kxg2  (think before ply 0: Qxg2+)  
- after ply 0: Qf7 Rxf7 Kg8 Qe8# → 1...Qf7? 2.Rxf7 and Qe8 mate. [checkmate]
- after ply 0: Qg7 Qc8+ Qg8 Qc3+ Qg7 Qxg7# → 1...Qg7 blocks, but Qc8+ and Qc3 mates soon. [checkmate]
- after ply 0: Qb8 Qf6+ Kg8 Qg7# → 1...Qb8 2.Qf6+ Kg8 3.Qg7 mate. [checkmate]

**opera-oyunu** – Gelişimde çok öndeyiz ama siyah kale kapatıyor. Hücumu nasıl bitiririz?  
FEN `3rkb1r/p2nqppp/5n2/1B2p1B1/4P3/1Q6/PPP2PPP/2KR3R w k - 3 13`  
Main: Rxd7 Rxd7 Rd1 Qe6 Bxd7+ Nxd7 Qb8+ Nxb8 Rd8#  (think before ply 6: Qb8+)  
- after ply 1: Nxd7 Bxe7 Bxe7 → 13...Nxd7 opens the bishop's diagonal: 14.Bxe7 wins the queen. [+6.08 (d22)]

**lasker-thomas** – Siyah şah güvende görünüyor. Onu g1'e kadar sürükleyebilir miyiz?  
FEN `rn3rk1/pbppq1pp/1p2pb2/4N2Q/3PN3/3B4/PPP2PPP/R3K2R w KQ - 6 11`  
Main: Qxh7+ Kxh7 Nxf6+ Kh6 Neg4+ Kg5 h4+ Kf4 g3+ Kf3 Be2+ Kg2 Rh2+ Kg1 Kd2#  (think before ply 0: Qxh7+)  
- after ply 3: Kh8 Ng6# → 12...Kh8 13.Ng6 is mate at once. [checkmate]
- after ply 2: Ng5+ → 12.Ng5+? lets the king escape; Black is winning. [-5.86 (d22)]
- after ply 14: O-O-O# → 18.O-O-O is also mate. [checkmate]

**philidor-mirasi** – Siyahın veziri tehdit ediyor. Tek bir atla şahı boğabilir miyiz?  
FEN `r6k/6pp/1q6/6N1/2Q5/8/5PPP/6K1 w - - 0 1`  
Main: Nf7+ Kg8 Nh6+ Kh8 Qg8+ Rxg8 Nf7#  (think before ply 4: Qg8+)  
- after ply 3: Kf8 Qf7# → 2...Kf8 3.Qf7 mate. [checkmate]
- after ply 0: Qg8+ Kxg8 → 1.Qg8+? Kxg8 just loses the queen. [#-17 (d22)]

**marshall-qg3** – Vezirimiz alınacak gibi. Onu kurtarmak yerine en zehirli kareye koyalım mı?  
FEN `5rk1/pp4pp/4p3/2R3Q1/3n4/2q4r/P1P2PPP/5RK1 b - - 1 23`  
Main: Qg3  (think before ply 0: Qg3)  
- after ply 1: hxg3 Ne2# → 24.hxg3 Ne2 mate. [checkmate]
- after ply 1: fxg3 Ne2+ Kh1 Rxf1# → 24.fxg3 Ne2+ 25.Kh1 Rxf1 mate. [checkmate]
- after ply 1: Qxg3 Ne2+ Kh1 Nxg3+ → 24.Qxg3 Ne2+ 25.Kh1 Nxg3+ and Black stays a piece up. [+5.25 (d22)]

**legal-tuzagi** – Fil vezirimize bağlı. Ama veziri feda edebilirsek ne olur?  
FEN `rn1qkbnr/ppp2p1p/3p2p1/4p3/2B1P1b1/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 0 5`  
Main: Nxe5 Bxd1 Bxf7+ Ke7 Nd5#  (think before ply 0: Nxe5)  
- after ply 1: dxe5 Qxg4 → 5...dxe5 is correct; 6.Qxg4 and we are a clean pawn up. [+2.13 (d22)]

**yuzyilin-oyunu** – Vezirimiz saldırı altında. Fischer neden onu bilerek verdi?  
FEN `r3r1k1/pp3pbp/1qp3p1/2B5/2BP2b1/Q1n2N2/P4PPP/3R1K1R b - - 3 17`  
Main: Be6 Bxb6 Bxc4+ Kg1 Ne2+ Kf1 Nxd4+ Kg1 Ne2+ Kf1 Nc3+ Kg1 axb6  (think before ply 0: Be6)  
- after ply 1: Bxe6 Qb5+ Kg1 Ne2+ Kf1 Ng3+ Kg1 Qf1+ Rxf1 Ne2# → 18.Bxe6 Qb5+ 19.Kg1 Ne2+ 20.Kf1 Ng3+ 21.Kg1 Qf1+ 22.Rxf1 Ne2 mate. [checkmate]

**lucena-kopru** – Şahımız piyonun önünde hapis. Kale şahlarından nasıl kaçarız?  
FEN `1K6/1P1k4/8/8/8/8/r7/2R5 w - - 0 1`  
Main: Rd1+ Ke7 Rd4 Ra1 Kc7 Rc1+ Kb6 Rb1+ Kc6 Rc1+ Kb5 Rb1+ Rb4  (think before ply 2: Rd4)  
- after ply 1: Ke6 Kc7 → 1...Ke6 is more stubborn, but then the king simply walks out with Kc7. [+46.12 (d22)]
- after ply 2: Kc7 Rc2+ Kb6 Rb2+ Kc6 Rc2+ Kb5 Rb2+ → Leaving early: endless checks, our king must come back - the bridge is the clean way. [+6.41 (d22)]

**fil-tuzagi-elephant** – Rakip piyonu aldı, atımız bağlı görünüyor. Gerçekten bağlı mı?  
FEN `r1bqkb1r/pppn1ppp/5n2/3N2B1/3P4/8/PP2PPPP/R2QKBNR b KQkq - 0 6`  
Main: Nxd5 Bxd8 Bb4+ Qd2 Bxd2+ Kxd2 Kxd8  (think before ply 0: Nxd5)  
- after ply 1: Bd2 → 7.Bd2 and we are simply a piece up. [+4.08 (d22)]
- after ply 2: Kxd8 → 7...Kxd8? We lose the queen for two minor pieces. [-4.77 (d22)]

**anastasia-mati** – Vezirimiz h7'ye bakıyor ama şah kaçıyor. Nasıl kilitleriz?  
FEN `q4rk1/5ppp/8/3N3Q/8/4R3/5PPP/6K1 w - - 0 1`  
Main: Ne7+ Kh8 Qxh7+ Kxh7 Rh3#  (think before ply 2: Qxh7+)  
- after ply 0: Qxh7+ Kxh7 Rh3+ Kg6 → 1.Qxh7+? first: the king escapes via g6 and we're just down a queen. [-4.71 (d22)]

**boden-mati** – Beyaz uzun rok attı. İki filimizle mat var mı?  
FEN `2k1rb1r/ppp3pp/2n2q2/3B1b2/5P2/2P1BQ2/PP1N1P1P/2KR3R b - - 0 14`  
Main: Qxc3+ bxc3 Ba3#  (think before ply 0: Qxc3+)  

**torre-degirmen** – Vezirimiz alınıyor. Bırakırsak ne kazanırız?  
FEN `r3rnk1/pb3pp1/3pp2p/1q4BQ/1P1P4/4N1R1/P4PPP/4R1K1 w - - 4 25`  
Main: Bf6 Qxh5 Rxg7+ Kh8 Rxf7+ Kg8 Rg7+ Kh8 Rxb7+ Kg8 Rg7+ Kh8 Rg5+ Kh7 Rxh5 Kg6 Rh3 Kxf6 Rxh6+  (think before ply 0: Bf6)  
- after ply 1: Qd7 Qxh6 → 25...Qd7 26.Qxh6 and Qh8 mate is coming. [#1 (d22)]

**lasker-tuzagi-albin** – Piyonumuz terfi ediyor ama vezir değil. Neden at?  
FEN `rnbqkbnr/ppp2ppp/8/4P3/2Pp4/4P3/PP3PPP/RNBQKBNR b KQkq - 0 4`  
Main: Bb4+ Bd2 dxe3 Bxb4 exf2+ Ke2 fxg1=N+  (think before ply 6: fxg1=N+)  
- after ply 5: Kxf2 Qxd1 → 7.Kxf2 Qxd1 - Black wins the queen. [+6.17 (d22)]
- after ply 3: fxe3 → 6.fxe3 is correct; the position is level. [-0.05 (d22)]
- after ply 6: fxg1=Q Qxd8+ → 7...fxg1=Q? 8.Qxd8+ - our own queen falls first. [-0.11 (d22)]
- after ply 7: Rxg1 Bg4+ → 8.Rxg1 Bg4+ wins the white queen. [+8.42 (d22)]

**sibirya-tuzagi** – Beyaz h3 ile atımızı kovaladı. Ata hiç dokunmasak?  
FEN `r1b1kb1r/ppqp1ppp/2n1p3/8/2B1P1n1/2N2N1P/PP2QPP1/R1B2RK1 b kq - 0 9`  
Main: Nd4 Nxd4 Qh2#  (think before ply 0: Nd4)  
- after ply 1: Qd1 Nxf3+ Qxf3 Qh2# → 10.Qd1 Nxf3+ 11.Qxf3 Qh2 mate. [checkmate]

**nuh-un-gemisi** – Beyaz vezirle piyon aldı. Ama b3'teki fil kaçamıyor olabilir mi?  
FEN `r1bqkbnr/2p2ppp/p2p4/1p6/3QP3/1B6/PPP2PPP/RNB1K2R b KQkq - 0 8`  
Main: c5 Qd5 Be6 Qc6+ Bd7 Qd5 c4  (think before ply 0: c5)  
- after ply 2: c4 Qxa8 → 9...c4? 10.Qxa8 - first chase the queen away. [-3.96 (d22)]
- after ply 1: Qc3 c4 → 9.Qc3 c4 also wins the bishop. [+3.14 (d22)]

**blackburne-silin** – Beyaz e5'i aldı. Vezirimiz g2'ye uçarsa ne olur?  
FEN `r1bqkbnr/pppp1ppp/8/4N3/2BnP3/8/PPPP1PPP/RNBQK2R b KQkq - 0 4`  
Main: Qg5 Nxf7 Qxg2 Rf1 Qxe4+ Be2 Nf3#  (think before ply 0: Qg5)  
- after ply 1: O-O → 5.O-O and Black is roughly level - the trap needs White's greed. [+0.56 (d22)]
- after ply 5: Qe2 Nxe2 → 7.Qe2 avoids mate but loses the queen. [+6.81 (d22)]

**halosar-tuzagi** – Fil vezirimize saldırıyor. Vezirden önce at hamlesi?  
FEN `rn2kb1r/ppp1pppp/5n2/8/1q4b1/2N1BQ2/PPP3PP/2KR1BNR w kq - 4 8`  
Main: Nb5 Bxf3 Nxc7#  (think before ply 0: Nb5)  
- after ply 1: Qxb5 Bxb5+ → 8...Qxb5 9.Bxb5+ and we are a queen-for-bishop up. [+4.25 (d22)]
- after ply 1: Na6 Qxb7 → 8...Na6 9.Qxb7 and our attack crashes through. [+3.59 (d22)]

**lasker-bauer** – İki filimizi de feda edebilir miyiz? Şah açılırsa ne olur?  
FEN `r4rk1/1b2bppp/ppq1p3/2ppB2n/5P2/1P1BP3/P1PPQ1PP/R4RK1 w - - 0 15`  
Main: Bxh7+ Kxh7 Qxh5+ Kg8 Bxg7 Kxg7 Qg4+ Kh7 Rf3 e5 Rh3+ Qh6 Rxh6+ Kxh6 Qd7  (think before ply 4: Bxg7)  
- after ply 5: f5 Rf3 → 17...f5 18.Rf3 and the attack goes on. [+3.64 (d22)]

**englund-tuzagi** – Beyaz filini c3'e getirdi. Kaleyi nasıl alırız, hatta mat?  
FEN `r1b1kbnr/pppp1ppp/2n5/4P3/8/2B2N2/PqP1PPPP/RN1QKB1R b KQkq - 1 6`  
Main: Bb4 Qd2 Bxc3 Qxc3 Qc1#  (think before ply 0: Bb4)  
- after ply 1: Bd2 Qxa1 → 7.Bd2 Qxa1 - we win a rook. [+4.02 (d22)]
- after ply 3: Nxc3 Qxa1+ → 8.Nxc3 Qxa1+ - we win a rook. [+5.64 (d22)]

**olta-tuzagi** – Atımız alındı. Bu bir hata mı, yoksa yem mi?  
FEN `r1bqkb1r/pppp1pp1/2n5/1B2p2p/4P1P1/5N2/PPPP1PP1/RNBQ1RK1 b kq - 0 6`  
Main: hxg4 Nh2 Qh4  (think before ply 0: hxg4)  
- after ply 1: Nxe5 Qh4 → 7.Nxe5 Qh4 and mate follows. [#4 (d22)]
- after ply 1: Ne1 Qh4 f3 g3 → 7.Ne1 Qh4 8.f3 g3 and mate on h1. [#1 (d22)]

**kieninger-tuzagi** – Fil tehdit altında. Kaçmak yerine piyon alırsak?  
FEN `r1b1k2r/ppppqppp/2n5/4P3/1bP2Bn1/P4N2/1P1NPPPP/R2QKB1R b KQkq - 0 7`  
Main: Ngxe5 axb4 Nd3#  (think before ply 0: Ngxe5)  
- after ply 1: Nxe5 Nxe5 → 9.Nxe5 is correct: equal. [-0.39 (d22)]
