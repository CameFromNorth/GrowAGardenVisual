# Human-written text per item. Comments align 1:1 with main-line plies; side verdicts align with candidates' side lines.
ORDER = ["reti-etudu","saavedra","piyon-yarmasi","pat-kurtulusu","opera-oyunu","lasker-thomas","philidor-mirasi",
 "marshall-qg3","legal-tuzagi","yuzyilin-oyunu","lucena-kopru","fil-tuzagi-elephant","anastasia-mati","boden-mati",
 "torre-degirmen","lasker-tuzagi-albin","sibirya-tuzagi","nuh-un-gemisi","blackburne-silin","halosar-tuzagi",
 "lasker-bauer","englund-tuzagi","olta-tuzagi","kieninger-tuzagi"]
T = {}
T["reti-etudu"] = dict(
 title_tr="İmkânsız Görünen Beraberlik: Réti Etüdü",
 hook_tr="Şahımız iki piyonun da çok uzağında. Bu oyunu nasıl kurtarırız?",
 source="Richard Réti, 1921 (published in Kagans Neueste Schachnachrichten)",
 aha="A king walking diagonally chases two goals at once: it runs after the h-pawn while drifting toward its own pawn.",
 comments=["Diagonal step: towards the h-pawn AND towards c6 at the same time.",
  "Black pushes; the pawn looks unstoppable.",
  "Still diagonal, still two threats: catching h-pawn or supporting c6.",
  "Black eliminates the c-pawn threat first.",
  "The key point: now we threaten c7 Kb7 Kd7, queening with Black.",
  "Black must spend a tempo taking our pawn.",
  "And now we are inside the h-pawn's square: it falls, draw."],
 sides=["Straight chase on the h-file is one tempo too slow: Black queens and wins.",
  "Pushing our pawn alone fails: Black's king eats it and the h-pawn queens.",
  "If Black runs with the pawn, we promote too (with check): queen vs queen, draw.",
  "Same story: both sides queen, draw."])
T["saavedra"] = dict(
 title_tr="Vezir Değil, Kale! Saavedra Pozisyonu",
 hook_tr="Piyonumuz vezir olmak üzere. Ama vezir çıkarırsak neden kazanamıyoruz?",
 source="Fernando Saavedra, 1895 (correction of a Barbier study, Glasgow Weekly Citizen)",
 aha="Promoting to a queen allows stalemate; promoting to a rook avoids stalemate and creates a double threat.",
 comments=["Push: the pawn is one step from queening.","Rook checks from the side.",
  "King walks up toward the rook to escape the checks.","Check.","Keep approaching.","Check.",
  "Again approach.","Last check.","Now the checks are over and c8 is ready.",
  "The famous trick: Rd4 prepares ...Rc4+ and a stalemate.",
  "Underpromotion to a ROOK: no stalemate, and we threaten Ra8 mate.",
  "Black stops the mate, but the rook is now loose on a4.",
  "Double threat: Rc1 mate and Kxa4. White wins."],
 sides=["8.c8=Q? Rc4+! 9.Qxc4 is stalemate - the queen takes all the black king's squares.",
  "2.Kc5? Rd1 and the rook gets behind the pawn: draw.",
  "The same trick against the rook fails: after Rxc4 Black is NOT stalemated (a2 free) and soon Ra4 mates."])
T["piyon-yarmasi"] = dict(
 title_tr="Üç Piyona Karşı Üç Piyon: Yarma Taktiği",
 hook_tr="Şahlar çok uzakta, piyonlar kilitli. Bir piyonu nasıl vezir yaparız?",
 source="well-known pattern (classic pawn breakthrough)",
 aha="Sacrifice two pawns in the middle to clear a path for the third: b6! and c6/a6.",
 comments=["Breakthrough: threatens to capture and queen.",
  "Natural capture.","Second sacrifice: the b-pawn must take.","Forced, otherwise c7 or cxb7 queens.",
  "The a-pawn is free and Black's king is too far.","King races back.","One step to go.","Too late.","Queen! White wins."],
 sides=["1...cxb6 2.a6! bxa6 3.c6 - mirror image, same result.",
  "1.a6? bxa6 and there's no breakthrough left; Black wins the race instead."])
T["pat-kurtulusu"] = dict(
 title_tr="Kaybedilmiş Oyundan Pat Kurtuluşu",
 hook_tr="Mat tehdidi var ve savunma yok gibi. Bu oyunu nasıl kurtarırız?",
 source="composed for this series",
 aha="If our king has no legal moves, giving away our last active piece can force a stalemate.",
 comments=["Queen sacrifice with check: the king must take.",
  "Only legal move: Kxg2 - and Black has no legal move left. Stalemate, draw."],
 sides=["1...Qf7? 2.Rxf7 and Qe8 mate.","1...Qg7 blocks, but Qc8+ and Qc3 mates soon.","1...Qb8 2.Qf6+ Kg8 3.Qg7 mate."])
T["opera-oyunu"] = dict(
 title_tr="Morphy'nin Opera Oyunu: Son Darbe",
 hook_tr="Gelişimde çok öndeyiz ama siyah kale kapatıyor. Hücumu nasıl bitiririz?",
 source="Paul Morphy vs. Duke Karl of Brunswick & Count Isouard, Paris (opera house) 1858",
 aha="Sacrifice material to keep the pins alive; finish with a queen sacrifice and a rook mate.",
 comments=["Exchange sacrifice: remove the defender of the pin.",
  "Black recaptures with the rook (historical choice).","Bring the second rook onto the pinned piece.",
  "Black defends d7 once more with the queen (Qd6/Kd8 were a bit more stubborn).","Take the rook with check.",
  "Forced recapture with the knight.","Queen sacrifice! Deflects the last defender of d8.","Forced.","Rook mates on d8."],
 sides=["13...Nxd7 opens the bishop's diagonal: 14.Bxe7 wins the queen."])
T["lasker-thomas"] = dict(
 title_tr="Şah Avı: Lasker–Thomas 1912",
 hook_tr="Siyah şah güvende görünüyor. Onu g1'e kadar sürükleyebilir miyiz?",
 source="Edward Lasker vs. George Alan Thomas, London 1912",
 aha="A queen sacrifice drags the king out; consecutive checks walk it all the way across the board to be mated.",
 comments=["Queen sacrifice!","Forced.","Double check: knight and the d3-bishop.","King forward (Kh8 allows Ng6 mate).",
  "Knight check drives the king on.","Forced.","Pawn check pushes the king further.","Forced.",
  "Another pawn check.","Forced.","Bishop check (O-O or Kf1 mates one move faster).","Forced.","Rook check.","Forced.",
  "King move mates - castling O-O-O would also mate."],
 sides=["12...Kh8 13.Ng6 is mate at once.","12.Ng5+? lets the king escape; Black is winning.","18.O-O-O is also mate."])
T["philidor-mirasi"] = dict(
 title_tr="Philidor'un Mirası: Boğmaca Mat",
 hook_tr="Siyahın veziri tehdit ediyor. Tek bir atla şahı boğabilir miyiz?",
 source="well-known pattern (Philidor's legacy / smothered mate)",
 aha="Double check forces the king into the corner, a queen sacrifice blocks it in with its own rook: smothered mate.",
 comments=["Fork-check: king must move.","Forced.","Double check (knight + queen): the king must move.",
  "Kf8 allows Qf7 mate.","Queen sacrifice! The rook must take.","Forced - the king is now surrounded by its own pieces.","Smothered mate."],
 sides=["2...Kf8 3.Qf7 mate.","1.Qg8+? Kxg8 just loses the queen."])
T["marshall-qg3"] = dict(
 title_tr="Altın Yağmuru: Marshall'ın Vezir Hamlesi",
 hook_tr="Vezirimiz alınacak gibi. Onu kurtarmak yerine en zehirli kareye koyalım mı?",
 source="Stepan Levitsky vs. Frank Marshall, Breslau 1912",
 aha="A queen can be offered on a square where every capture loses: each recapture opens a different mate or fork.",
 comments=["The queen goes to g3, attacked three times - and White resigned."],
 sides=["24.hxg3 Ne2 mate.","24.fxg3 Ne2+ 25.Kh1 Rxf1 mate.","24.Qxg3 Ne2+ 25.Kh1 Nxg3+ and Black stays a piece up."])
T["legal-tuzagi"] = dict(
 title_tr="Vezirini Ver, Mat Et: Légal Tuzağı",
 hook_tr="Fil vezirimize bağlı. Ama veziri feda edebilirsek ne olur?",
 source="Légal de Kermeur vs. Saint Brie, Paris 1750 (traditional attribution)",
 aha="A pin on the queen is only a 'relative' pin: ignore it and the minor pieces mate.",
 comments=["Ignore the pin and grab e5!","Greedy - Black takes the queen.","Check: the king must step forward.","Forced.","Mate by three minor pieces."],
 sides=["5...dxe5 is correct; 6.Qxg4 and we are a clean pawn up."])
T["yuzyilin-oyunu"] = dict(
 title_tr="Yüzyılın Oyunu: 13 Yaşındaki Fischer'in Vezir Fedası",
 hook_tr="Vezirimiz saldırı altında. Fischer neden onu bilerek verdi?",
 source="Donald Byrne vs. Robert James Fischer, Rosenwald Memorial, New York 1956",
 aha="Giving up the queen for a windmill of discovered and knight checks wins far more material.",
 comments=["Bishop offers itself and leaves the queen hanging!","Byrne takes the queen (Qxc3 was a better try).",
  "Check with gain of material starts.","Forced.","Knight check - windmill begins.","Forced.",
  "Pick up the d4-pawn with check.","Forced.","Back with check.","Forced.","Knight check again; the rook will fall too.","Forced.","Now take the bishop: Black has far too much material."],
 sides=["18.Bxe6 Qb5+ 19.Kg1 Ne2+ 20.Kf1 Ng3+ 21.Kg1 Qf1+ 22.Rxf1 Ne2 mate."])
T["lucena-kopru"] = dict(
 title_tr="Kale Oyunsonunun Sırrı: Lucena Köprüsü",
 hook_tr="Şahımız piyonun önünde hapis. Kale şahlarından nasıl kaçarız?",
 source="Lucena position (named after Luis Ramírez de Lucena, c. 1497); standard theoretical method",
 aha="Build a bridge: put the rook on the 4th rank so it can block the checks.",
 comments=["Push the black king one file further away.","King steps aside.","The bridge rook to the 4th rank (Rd5/Kc7 also win).",
  "Black waits.","Now the king walks out.","Checks begin.","Approach the rook.","Check.","Keep coming.","Check.","Last step.","Check.","Block with the bridge - no more checks, b8 queens."],
 sides=["1...Ke6 is more stubborn, but then the king simply walks out with Kc7.",
  "Leaving early: endless checks, our king must come back - the bridge is the clean way."])
T["fil-tuzagi-elephant"] = dict(
 title_tr="Fil Tuzağı: Piyon Kapan Atı Yakalamak",
 hook_tr="Rakip piyonu aldı, atımız bağlı görünüyor. Gerçekten bağlı mı?",
 source="well-known opening trap (Elephant trap, Queen's Gambit Declined)",
 aha="A pin against the queen is not absolute: give the queen, check, and win it back with interest.",
 comments=["Take the knight - the queen is left 'hanging'.","White grabs the queen.","Check! Win the queen back.","Forced (Ke2? Kxd8).","Take the queen.","Forced.","Take the bishop: we are a whole knight up."],
 sides=["7.Bd2 and we are simply a piece up.","7...Kxd8? We lose the queen for two minor pieces."])
T["anastasia-mati"] = dict(
 title_tr="Anastasya Matı: Atla Kalenin Ortaklığı",
 hook_tr="Vezirimiz h7'ye bakıyor ama şah kaçıyor. Nasıl kilitleriz?",
 source="well-known pattern (Anastasia's mate)",
 aha="Knight on e7 locks g6/g8; queen sacrifice drags the king to h7 for a rook mate on the h-file.",
 comments=["Knight check: the king must go to h8.","Forced.","Queen sacrifice opens the h-file.","Forced.","Rook mate on the h-file."],
 sides=["1.Qxh7+? first: the king escapes via g6 and we're just down a queen."])
T["boden-mati"] = dict(
 title_tr="Boden Matı: İki Fil Çapraz Ateş",
 hook_tr="Beyaz uzun rok attı. İki filimizle mat var mı?",
 source="Schulder vs. Samuel Boden, London 1853 (line verified; attribution from memory)",
 aha="Two bishops on crossing diagonals mate a castled-long king once a sacrifice opens b2.",
 comments=["Queen sacrifice on c3!","Forced.","Criss-cross bishop mate."],
 sides=[])
T["torre-degirmen"] = dict(
 title_tr="Değirmen: Torre–Lasker 1925",
 hook_tr="Vezirimiz alınıyor. Bırakırsak ne kazanırız?",
 source="Carlos Torre vs. Emanuel Lasker, Moscow 1925",
 aha="Discovered checks with a rook and bishop act like a windmill: every swing grabs a piece.",
 comments=["Bf6!! - the g7-pawn is pinned, so it cannot take.","Black takes the queen.","Windmill starts.","Forced.",
  "Discovered check, taking f7.","Forced.","Back with check.","Forced.","Grab the b7-bishop.","Forced.","Back again.","Forced.",
  "Now head for the queen.","Forced.","Take the queen back.","King attacks the bishop.","Save the rook.","Takes bishop.","Take h6: White ends up a pawn up in a winning ending."],
 sides=["25...Qd7 26.Qxh6 and Qh8 mate is coming."])
T["lasker-tuzagi-albin"] = dict(
 title_tr="Ata Terfi! Albin'de Lasker Tuzağı",
 hook_tr="Piyonumuz terfi ediyor ama vezir değil. Neden at?",
 source="well-known opening trap (Lasker trap, Albin Countergambit)",
 aha="Promoting to a knight with check keeps the initiative; a queen promotion would let White win our queen.",
 comments=["Check.","Natural block.","Counter-attack on e3.","The mistake: White takes the bishop (fxe3 was correct).","Check!","King must move (Kd2 is illegal, queen on d-file).","Knight promotion with check!"],
 sides=["7.Kxf2 Qxd1 - Black wins the queen.","6.fxe3 is correct; the position is level.","7...fxg1=Q? 8.Qxd8+ - our own queen falls first.","8.Rxg1 Bg4+ wins the white queen."])
T["sibirya-tuzagi"] = dict(
 title_tr="Sibirya Tuzağı: Tek Atla Mat",
 hook_tr="Beyaz h3 ile atımızı kovaladı. Ata hiç dokunmasak?",
 source="well-known opening trap (Siberian trap, Smith-Morra Gambit)",
 aha="Two threats at once: the queen is attacked and h2 is mate.",
 comments=["Attack the queen and open h2 for our queen.","White grabs the knight.","Qh2 mate."],
 sides=["10.Qd1 Nxf3+ 11.Qxf3 Qh2 mate."])
T["nuh-un-gemisi"] = dict(
 title_tr="Nuh'un Gemisi: Hapsolan Fil",
 hook_tr="Beyaz vezirle piyon aldı. Ama b3'teki fil kaçamıyor olabilir mi?",
 source="well-known opening trap (Noah's Ark trap, Ruy Lopez)",
 aha="Pawns on a6-b5-c4 build a cage around the bishop on b3.",
 comments=["Kick the queen with tempo.","Queen goes to d5 (attacks a8).","Kick again.","Check.","Block.","Back to d5.","Trap: the b3-bishop is lost."],
 sides=["9...c4? 10.Qxa8 - first chase the queen away.","9.Qc3 c4 also wins the bishop."])
T["blackburne-silin"] = dict(
 title_tr="Blackburne Şilin Tuzağı",
 hook_tr="Beyaz e5'i aldı. Vezirimiz g2'ye uçarsa ne olur?",
 source="well-known opening trap (Blackburne Shilling Gambit)",
 aha="Greed punished: g2 and e4 fall and the knight mates on f3.",
 comments=["Double attack on e5 and g2.","Greedy fork of queen and rook.","Rook is attacked.","Natural.","Check!","Block.","Smothered-style mate on f3."],
 sides=["5.O-O and Black is roughly level - the trap needs White's greed.","7.Qe2 avoids mate but loses the queen."])
T["halosar-tuzagi"] = dict(
 title_tr="Halosar Tuzağı: c7'de Mat",
 hook_tr="Fil vezirimize saldırıyor. Vezirden önce at hamlesi?",
 source="well-known opening trap (Halosar trap, Blackmar-Diemer Gambit)",
 aha="Ignore the attacked queen when a knight check mates: the d-file rook covers d7/d8.",
 comments=["Ignore the attacked queen - threat Nxc7 mate.","Black takes the queen.","Mate."],
 sides=["8...Qxb5 9.Bxb5+ and we are a queen-for-bishop up.","8...Na6 9.Qxb7 and our attack crashes through."])
T["lasker-bauer"] = dict(
 title_tr="Çifte Fil Fedası: Lasker–Bauer 1889",
 hook_tr="İki filimizi de feda edebilir miyiz? Şah açılırsa ne olur?",
 source="Emanuel Lasker vs. Johann Bauer, Amsterdam 1889",
 aha="Two bishop sacrifices strip the king; the queen and rook lift finish the job.",
 comments=["First bishop sacrifice.","Forced.","Queen recaptures with check.","Forced.","Second bishop sacrifice!","Accepted.","Check.","Forced.","Rook lift threatens Rh3.","Black makes room so the queen can block on h6.","Check.","Block with the queen.","Win the queen.","Forced.","Fork: the bishops on b7 and e7 - White wins."],
 sides=["17...f5 18.Rf3 and the attack goes on."])
T["englund-tuzagi"] = dict(
 title_tr="Englund Gambiti Tuzağı",
 hook_tr="Beyaz filini c3'e getirdi. Kaleyi nasıl alırız, hatta mat?",
 source="well-known opening trap (Englund Gambit)",
 aha="Pin and deflect the defender of c1, then mate on the back rank.",
 comments=["Pin the bishop.","Natural defence.","Take the defender.","Recapture with the queen?","Qc1 mate!"],
 sides=["7.Bd2 Qxa1 - we win a rook.","8.Nxc3 Qxa1+ - we win a rook."])
T["olta-tuzagi"] = dict(
 title_tr="Olta Tuzağı: Atımızı Yem Olarak Bırakmak",
 hook_tr="Atımız alındı. Bu bir hata mı, yoksa yem mi?",
 source="well-known opening trap (Fishing Pole trap, Ruy Lopez Berlin)",
 aha="Opening the h-file with ...h5 turns a lost knight into a mating attack.",
 comments=["Recapture opens the h-file.","White's knight runs away.","Qh4 - mate on h2 can't be stopped."],
 sides=["7.Nxe5 Qh4 and mate follows.","7.Ne1 Qh4 8.f3 g3 and mate on h1."])
T["kieninger-tuzagi"] = dict(
 title_tr="Kieninger Tuzağı: Budapeşte'de At Matı",
 hook_tr="Fil tehdit altında. Kaçmak yerine piyon alırsak?",
 source="well-known opening trap (Kieninger trap, Budapest Gambit)",
 aha="The bishop is 'hanging', but Nd3 mate punishes axb4.",
 comments=["Recover the pawn and ignore the bishop.","White takes the bishop.","Nd3 smothered mate."],
 sides=["9.Nxe5 is correct: equal."])
