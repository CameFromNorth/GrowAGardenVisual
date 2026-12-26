# fischer-story

The channel's first long film: 1920x1080, 30 fps, 523.9 s (8:43.9). Bobby Fischer's life told over his real games: short lines on screen, our own music, piece sounds.
**The film runs without the narrator**, with the music kept low: the owner's choice after the preview. His 1204 words (Kokoro, am_michael) still set the time of every beat, move and line,
voice.wav is still written, and fischer-story.srt (his words, timed) can be offered as captions. The lines on screen (`screen.py`)
were rewritten so that they tell the whole story alone. To bring him back: `NARRATOR = True` at the top of sound.py, run it, render again (the picture does not change).
What was asked for: `BRIEF.md`. Two halves meet in `build/edits/fischer-story/timeline.json`: words and sound (this page), picture (`render.py`, `check.py`, `build.sh` and their modules).

    story.py        the story as data: narrator's words, lines on screen, which move falls on which word; prints the words, writes story.json
    clean.py, clone.py, pick.py  the narrator in a cloned voice, see below
    screen.py       what really stands on the screen, for every beat whose name in story.py is not shown as it is
    voice.py        narrator: Kokoro v1.0 through sherpa-onnx; "samples" = three voices to choose from, "check" = Whisper hears every sentence back
    timing.py       story + length of every sentence -> beats, moves (grid of 0.3 s = an eighth at 100 bpm), marks; prints the table
                    a move comes at least 0.4 s after a cut (settle); the lines of screen.py are put on last
    music.py        our own score, computed: felt piano, strings, low pulse; one theme that returns in every chapter
    sound.py        voice, music, piece sounds, mix, subtitles, story.json, and at the very end timeline.json (temp name, checked, renamed)
    check_story.py  moves legal and consecutive, times, gaps, shares, and the material claims counted again on the board

Rebuild words and sound (about 2 minutes, 6 without the cached voice):

    ./setup.sh --asr                                    # venv, Whisper
    .venv/bin/pip install scipy librosa pyloudnorm numba
    curl -L https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-multi-lang-v1_0.tar.bz2 | tar xj -C vendor/tts
    .venv/bin/python edits/fischer-story/voice.py check
    .venv/bin/python edits/fischer-story/sound.py       # then build.sh for the picture

Another voice: `VOICE` in voice.py (michael, george, heart). Every length changes with it, so run timing.py first: the film has to stay between 485 and 525 s.
Only words on screen changed (screen.py): `sound.py --lines` writes the new timeline.json and leaves the sound as it is.
Any change of a sentence moves everything after it: sound.py must run again before the picture is rendered.

Files: `build/edits/fischer-story/` mix.wav, voice.wav, music.wav, sfx.wav, timeline.json; `edits/private/` fischer-story.srt, fischer-story_voice_{michael,george,heart}.wav.
Mix, as the film is now: -23.3 LUFS, true peak -6.5 dB; music alone -24.0 LUFS at one constant gain; pieces about 3 LU under it on average (peaks -9 dB), a little louder where the music is full. No ducking, no loudness normalisation.
With the narrator: -14.0 LUFS, true peak -1.3 dB; the music lies 13 LU under the voice and comes up when he is silent.

Voice: Kokoro-82M v1.0 (Apache 2.0), speaker am_michael. Music: made by music.py, no samples, no foreign melody.

## The narrator in the owner's own voice

The second film: edits/private/fischer-story_clone.mp4, 570.3 s (9:30.3), all 156 sentences. sound.py without options still builds the silent film, and nothing here touches its files.
The recording and everything made from it are private (git-ignored).

    P=.venv/bin/python; C=build/clone-venv/bin/python; S=edits/fischer-story; R=build/edits/fischer-story/ref/owner_clean.wav
    $P $S/clean.py RAW.wav $R                       # room noise out of the recording first: the engine copies it with the voice
    $C $S/clone.py $R --share 1/2 & $C $S/clone.py $R --share 2/2      # two takes of every sentence, about 65 minutes
    $P $S/pick.py                                   # Whisper hears every take; the liveliest right one goes into the film; again.txt = the rest
    $C $S/clone.py $R --takes 3 --more build/edits/fischer-story/voice_clone/again.txt       # then pick.py again, until nothing is left
    $P $S/sound.py --voice clone [--part 32]        # build/edits/fischer-story/clone/ (clone_part/ = only the opening): timeline.json, mix.wav, clone.srt
    $P $S/render.py --timeline build/edits/fischer-story/clone/timeline.json --workers 4 --dst edits/private/fischer-story_clone.mp4

Delivery: exaggeration .8, cfg_weight .35 (the owner asked for a livelier narrator), and the choice among takes by pitch movement. One or two words alone came out as noise: they are spoken in company and cut out (TOGETHER in clone.py).
A take that passes alone but is not understood in the finished mix goes into voice_clone/refused.json.
The voice is about 16 % slower than Kokoro, so all times are laid out again; `pace.json` (length of every Kokoro sentence) moves marks and second lines with their words. A few long sentences have their own lines (`NARRATED` in screen.py).
A 3D picture that would pass 6 s hands its last line to the board that follows. Mix: -16 LUFS, peak -1.9 dB after AAC, music 15 LU under the voice, 10 LU under it between sentences and in the runs of moves.

## Two things that rhyme

- Move eleven, twice: 11...Na4 (1956) and 11...Nh5 (game 3, 1972), both a knight on the edge that White could take.
- The pawn on h2, twice: 29...Bxh2 (game 1, the bishop is caught) and 20...Bxh2+ (game 21, White takes the bishop and loses a rook), the same bishop from d6.

## Claims

"DB" = the PGN collections Candidates1962, Candidates1971, WorldChamp1972, Fischer, Spassky, Petrosian, Keres of PgnMentor in github.com/rozim/ChessData, counted with a script.
"Excerpt" = read only in the summary or excerpt of a web search; the page itself could not be opened from here (Wikipedia, chess.com and chessbase are not reachable).
"Board" = counted by check_story.py. "Engine" = Stockfish 17, 4 s.

Games. 1972 games 1, 3, 6 and 21: lichess masters database = DB = two lichess studies (FeAwvrlI, jtR7VzLj), move for move. 1992 game 1: lichess = DB. 1956, 1960 and 1963: equal to DB.
Petrosian game 7, 1971: lichess has 33...Nxf4, DB has 33...Nxb4; ours follows DB (the move I also know from memory). Keres - Petrosian 1962: DB only (two of its files); its length and result also in an excerpt from chessgames.

| Said | Checked |
|---|---|
| "a pawn that nobody takes ... he lost the bishop, and he lost the game" | Board. The words do not say that the pawn alone lost the game: engine +0.1 before, +0.5 after 29...Bxh2; the loss came later |
| he did not come to game 2; 0-2 | Excerpts (Wikipedia, chess.com): forfeit in a dispute over the cameras |
| six years old, set from the candy store below the flat, moves from its instructions, with his sister Joan | Excerpts (chess.com, World Chess Hall of Fame, others). One says the sister read them to him |
| she lost interest, he was left to play against himself | Excerpts (Wikipedia and one more): left to play many games alone. "turned the board around" is our picture of it |
| thirteen; opponent twice his age, one of the best players in America; "the game of the century" | README of edits/fischer-13 (26 and 13); excerpts: top ten of the US federation (World Chess Hall of Fame) |
| "a teenager for seven months" | born 9 March 1943, game on 17 October 1956 |
| "it was a trap" (12.Nxa4) | Engine: -3.3 after 12...Nxe4 |
| rook, two bishops and a pawn for the queen; five checks; mate | Board (balance after 25...Nxd1) |
| US champion at 14; grandmaster at 15, youngest ever | Excerpts (Wikipedia, New World Encyclopedia, EBSCO). The month January 1958 was not confirmed and is not said |
| left school at 16 | Excerpts |
| Soviet chess: state-run, schools, trainers, paid players | Excerpts (general articles) |
| Soviet magazines at home; learned Russian to read them | Excerpts (World Chess Hall of Fame; The New American; chess.com tells it of one book). "Enough Russian" is our wording |
| seventeen at Leipzig; rook for a bishop, rook for a rook, queen for a pawn; mate after 24.Kxf4 | README of edits/queen-for-king; Board. Kxf4 Bh6 is marked not played |
| every champion since 1948 a Soviet | General knowledge (Botvinnik, Smyslov, Tal, Petrosian, Spassky); excerpt "24 years" |
| 1962: fourth; magazine article; quick draws "he said"; twelve games, twelve draws; rules changed | DB (14 points, fourth); excerpts (Sports Illustrated, 20 August 1962: "The Russians Have Fixed World Chess"; ChessBase; knockout matches). The twelve draws: excerpts of several sources; DB has them too, mixed with the Keres - Geller play-off. Still disputed, and the film says so |
| Eleven games, eleven wins; the game with R. Byrne was the third | DB, all eleven; excerpts |
| the two grandmasters next door | README of edits/fischer-byrne-1963, excerpts only |
| 7 + 6 + 6 + 1 = twenty wins in a row, then a loss | DB, game by game. The last of the seven at Palma: Panno resigned after one move, which is why some count nineteen |
| the state took Taimanov's salary | Excerpts (Wikipedia, Irish Times) |
| Petrosian game 7: "best piece on the board" | the usual comment on 22.Nxd7+, from memory; a judgement, not a fact. Engine prefers 22.a4 |
| five games against Spassky, no win | DB: three losses, two draws |
| "very close to flying home"; away from the cameras; Spassky agreed; small back room | Excerpts (chess.com, ChessBase, Wikipedia) |
| game 3: first win; "it looked wrong" | DB; engine +0.7 for White after 11...Nh5 |
| even score before game 6 | DB: 2.5 - 2.5 |
| "almost all his life" 1.e4 | DB: 376 of 407 games with White before that day |
| Spassky had played that defence for sixteen years | DB: first in 1956. The well-known "he had never lost with it" is wrong in DB (Portisch 1967) and is not said |
| "mate was coming" | Engine: mate in 7 at most |
| the hall and Spassky applauded | Excerpts (chess.com, two lichess studies). "Stood up" was not confirmed and is not said |
| game 21 on 31 August, resigned by telephone the next day | lichess date; excerpts (Washington Times, History.com) |
| 1975: his conditions not all accepted, title given back, Karpov champion in April | Excerpts (Wikipedia: telegram of 27 June 1974, declared on 3 April 1975) |
| twenty years without a tournament or match | Excerpts; DB has only three games against a computer (1977) |
| on screen only: "he and his sister learned the rules", "chess was a job", "his best piece for a bad bishop", "america put out a warrant" | short forms of the claims in this table (instructions in the box; paid players; the usual comment on 22.Nxd7+; US arrest warrant) |
| 1992: won, Yugoslavia under UN sanctions, US warrant, never home again | Excerpts (Wikipedia) |
| "I hate chess", on a plane to Iceland | Excerpts only (chess.com forum, video descriptions): March 2005, from Japan. One source says 2002; so no year is spoken |
| died in Reykjavik in January 2008, aged 64 | Excerpts (17 January 2008) |

Not claimed: why he stopped. The film says only "he kept the answer" (narrator: "he took that answer with him").

On screen, "1975 - the match that was not played" stands over an untouched start position (the first position of the 1992 game). In the silent years twenty squares light up, one for each year.

## The words

Left: on screen (a / b: two lines one after the other; kicker | title: a card). Right: the narrator, not heard in the film as it is; his words are the captions.

reykjavik (1972)

    iceland, 1972. / bobby fischer against a whole country.            Iceland, nineteen seventy-two. One man came to play chess against a whole country.
    he took a pawn nobody takes.                                       In the first game, he took a pawn that nobody takes.
    the door closed behind his bishop.                                 The door closed behind his bishop.
    how did he beat a whole country?                                   So how did he beat a whole country, at its own game?
    and why did he then walk away?                                     And why did he then walk away, without moving a piece?
    he lost game one.                                                  He lost the bishop, and he lost the game.
    game two. / his chair stayed empty.                                When it was time for the second one, his chair stayed empty.
    after two games | 0 - 2                                            Two to nothing, for the champion of the world.

brooklyn (1943 - 1956)

    1943 - 1956 | brooklyn                                             To see what came next, you have to go back to Brooklyn.
    bobby fischer was six. / a cheap chess set from a candy store.     To a boy of six, named Bobby Fischer, and a cheap chess set from the candy store downstairs.
    he and his sister learned the rules.                               He and his sister learned the moves from the paper in the box.
    she stopped. he did not.                                           Soon, his sister had had enough. The boy had not.
    he played against himself.                                         So he turned the board around, and played against himself.
    seven years later, he was thirteen.                                Seven years later, he was thirteen, and he sat across from one of the best players in America.
    he faced a man twice his age.                                      A man twice his age.
    he put a knight on the edge.                                       On move eleven, he put a knight on the edge of the board, where White could simply take it.
    white could take it. it was a trap.                                White did not take it. It was a trap.
    the center broke open.                                             And the boy tore the center open.
    his queen was in danger.                                           Now his queen was under attack. Everyone knows what you do then.
    everyone moves the queen.                                          You move the queen.
    he moved a bishop.                                                 He moved a bishop.
    he left the queen there.                                           And he left her there, to be taken.
    white took her.                                                    So White took her.
    check.                                                             One.
    check. check.                                                      Two.
    check. check. check.                                               Three.
    check. check. check. check.                                        Four.
    check. check. check. check. check.                                 Five.
    for his queen: a rook, two bishops, a pawn.                        When the smoke was gone, the boy had a rook, two bishops and a pawn, for his queen.
    then the white king ran.                                           Then he chased the white king across the board, step by step,
    there was nowhere left to run.                                     until there was nowhere left to go.
    they called it the game of the century.                            They called it the game of the century.
    they called it the game of the century. / a teenager for seven months. He had been a teenager for seven months.

alone (1958 - 1960)

    1958 - 1960 | alone / at fourteen | u.s. champion.                 At fourteen, he was the champion of the United States.
    a grandmaster at fifteen. / the youngest the world had seen.       At fifteen, he was a grandmaster. Nobody in the world had ever been one so young.
    at sixteen he left school.                                         At sixteen, he left school.
    in the soviet union, chess was a job.                              In the Soviet Union, chess was the pride of a state.
    schools. trainers. salaries.                                       It had schools for it, and trainers, and players who were paid to play.
    he had a room, and their magazines.                                He had a room in Brooklyn, and their magazines.
    so he learned russian to read them.                                So he taught himself enough Russian to read them.
    at seventeen, he played for his country.                           At seventeen, he went to Leipzig, to play for his country.
    white came at him like a storm. / pawn after pawn.                 White came at him like a storm. Pawn after pawn after pawn.
    but the white king had no home.                                    But behind the storm, the white king had no home.
    he gave a rook for a bishop.                                       He gave a rook for a bishop.
    a rook for a rook.                                                 A rook for a rook.
    then his queen, for a pawn.                                        And then, his queen, for a pawn.
    white resigned.                                                    White looked at the queen, and resigned.
    if white took her, it was mate.                                    Because if the king takes her, one quiet step of the bishop is mate.

the machine (1962 - 1964)

    1962 - 1964 | the machine / since 1948 | every world champion was soviet. Since nineteen forty-eight, every champion of the world had been a Soviet.
    1962: he played for a shot at the title.                           In nineteen sixty-two, he tried to break in.
    he came fourth.                                                    He came fourth.
    then he told a magazine why.                                       Then he told a magazine what he believed.
    he said the soviets made quick draws with each other.              The Soviet players, he said, made quick draws with each other, and saved their strength for everyone else.
    this was one. fourteen moves, a draw.                              This is one of them. Fourteen moves, and then a draw.
    three of them: twelve games.                                       Three of them played twelve games against each other.
    twelve draws.                                                      All twelve were draws.
    people still argue. / but the rules were changed.                  People still argue about it, but the rules were changed.
    the next year: the u.s. championship.                              The next year, he played for the title of his own country.
    eleven games. this was the third.                                  Eleven games. This was the third.
    he gave a knight for a pawn.                                       Here, he gave a knight for a pawn.
    next door, two grandmasters explained the game.                    In the next room, two grandmasters explained the game to the crowd.
    they said he was losing.                                           They told them he was losing.
    then he made one quiet move.                                       Then he made one quiet move with his queen.
    white resigned.                                                    And White resigned.
    next door, they still thought white was winning.                   In the next room, they still thought that White was winning.
    they had not seen this.                                            This is what they had not seen.
    u.s. championship | 11 - 0                                         Eleven games. Eleven wins.

the run (1970 - 1971)

    1970 - 1971 | the run                                              In nineteen seventy, he came for the world title again.
    the qualifier, 1970: his last seven games | 7 - 0                  He won the last seven games of the qualifying tournament.
    then, from the soviet union | mark taimanov                        Then came Mark Taimanov, of the Soviet Union.
    mark taimanov, soviet union | 6 - 0                                Six to nothing.
    at home, the state took taimanov's salary.                         Taimanov went home, and the state took his salary away.
    then, from denmark | bent larsen                                   Then Bent Larsen, of Denmark.
    bent larsen, denmark | 6 - 0                                       Six to nothing, again.
    then petrosian, once the world champion.                           That left Tigran Petrosian, who had been champion of the world.
    he won the first. twenty in a row.                                 Petrosian lost the first one, too. That made twenty wins in a row.
    then petrosian won one. / it changed nothing.                      Then, at last, Petrosian won a game. It changed nothing.
    he traded his best piece for a bad bishop.                         In game seven, his knight was the best piece on the board. He traded it, for a bishop that did nothing.
    behind that bishop, a door was open.                               Because behind that bishop, there was an open door.
    one rook walked in.                                                One rook walked in. His king came closer.
    then the other rook.                                               And then, the other rook.
    petrosian resigned.                                                Petrosian resigned.
    only the champion was left.                                        Now there was only one man left.

reykjavik (1972)

    world champion, soviet union | boris spassky                       Boris Spassky, the champion of the world.
    fischer had never beaten spassky.                                  They had played five times before. He had never won.
    now he was two games behind.                                       Now he was two games behind, and very close to flying home.
    he would only play away from the cameras.                          He would only play on, away from the cameras.
    spassky said yes.                                                  Spassky did not have to agree. He said yes.
    they played in a small back room.                                  So they carried the game into a small room at the back.
    he put a knight on the edge again.                                 And on move eleven, he put a knight on the edge of the board.
    like the boy in new york.                                          Just like the boy in New York.
    it looked wrong.                                                   This time, White took it, and broke the wall in front of his king. It looked wrong.
    it worked.                                                         It worked. He won.
    his first win ever against spassky.                                For the first time in his life, he had beaten Boris Spassky.
    nearly all his life, he opened with this pawn.                     By game six, the score was even. Almost all his life, he had opened with this pawn.
    not that day.                                                      That day, he moved another one.
    it led to a defence spassky knew well.                             It led to a defence that Spassky had played for sixteen years.
    just watch.                                                        There is not much to say about this game. Just watch.

    a knight for a bishop.
    then his pawns began to walk.
    spassky stepped back.
    and back again.
    the black queen went from side to side.                            The black queen could only step from side to side.
    left. right. left. right.
    then he gave a rook for a knight.
    mate was coming. nothing could stop it.                            Mate was coming, and nothing could stop it.
    the hall began to clap.                                            The hall began to clap.
    and spassky clapped too.                                           And then the champion of the world was clapping too.
    then came the last game.                                           On the last day of August, they sat down for the last game.
    the same bishop took the same pawn.                                The same bishop took the same pawn, that had been a trap in the first one.
    white took it, and lost a rook.                                    This time, White took the bishop, and lost a rook for it.
    the next day, spassky stayed away.                                 The next day, Spassky did not come back to the board.
    spassky resigned by telephone.                                     He resigned by telephone.
    fischer was world champion. / the title left the soviet union.     After twenty-four years, the title left the Soviet Union.

gone (1975)

    1975 | gone                                                        Everyone waited for his next game.
    1975: a new challenger, anatoly karpov.                            Three years later, there was a new challenger, Anatoly Karpov.
    the board was ready.                                               The board was ready.
    fischer sent his own rules.                                        Fischer sent his own rules for the match.
    not all were accepted.                                             He did not get all of them.
    he gave the title back.                                            So he gave the title back.
    april 1975. / karpov became the champion.                          In April nineteen seventy-five, Karpov became the champion of the world,
    nobody moved a piece.                                              and nobody had moved a piece.
    fischer did not play for a year.                                   And then, nothing. No tournament. No match.
    for ten years. for twenty.                                         Ten years.
    for ten years. for twenty.                                         Twenty.
    1992: he came back, in yugoslavia.                                 In nineteen ninety-two, he came back, once.
    it was spassky again, twenty years older.                          They were older now. The moves were still young.
    he won again.                                                      He won again.
    he won again. / but that country was under sanctions. / america put out a warrant. But he had played in a country under sanctions, and his own country put out a warrant for his arrest.
    he never went home again.                                          He never went home again.
    years later, on a plane, / he said: i hate chess.                  Years later, on a plane to Iceland, he said it. I hate chess.
    this was the same boy. / he had played against himself.            This was the same boy, who had played against himself when nobody else would play.
    iceland took him in.                                               Iceland took him in.
    he died in reykjavik in 2008. / where he had won.                  And in January two thousand and eight, he died there, in the city where he had won.
    how did he beat a country?                                         So how did he beat a whole country?
    he learned their language.                                         He learned their language. He read their games.
    and he put his knight where nobody else would.                     And then, he put his knight where nobody else would.
    why did he walk away?                                              And why did he walk away?
    he kept the answer.                                                He took that answer with him.
    he died at sixty-four.                                             He was sixty-four years old.
    1943 - 2008 | one year for every square.                           One year for every square.


Font: Inter Tight (The Inter Project Authors), SIL OFL 1.1, `fonts/OFL-InterTight.txt`.

## Shorts

Four Shorts cut out of the narrated film, 1080x1920: `shorts.py --render` (12 minutes), then `shorts.py --check`; `--sound` only mixes again. Out: `edits/private/fischer-shorts/` (queen, not-seen, clapped, gone; .mp4 and a contact sheet).
The stretches, hooks and end cards stand in `SHORTS` in shorts.py. `render.py --vertical` draws them with `vertical.py`: words above, flat board below, 3D pictures cropped from the same plates. The 16:9 film does not change.
