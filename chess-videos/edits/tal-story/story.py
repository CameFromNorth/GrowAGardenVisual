"""The story as data: chapters, beats, the narrator's words, the lines on screen, and which move falls on which word.

In a sentence, {22:key} plays ply 22 on the word that follows; the sentence waits a moment so that the move lands on the grid of the music (0.3 s).
Beside sentences a beat holds: numbers = silence, Run = moves one after another while nobody speaks, With = moves that go on under the next sentences,
Mark = arrow or square.
The first thing in a beat are its lines on screen: "he *left* it there." (the word in stars is red), or a list; a later line is ("2", line) = it comes with
the second sentence, or ("1@loud", line) = with the word "loud" of the first one.  A card is dict(kicker, title), a later one ("1@word", dict).
PASSAGES = the little stories that stand on their own: the Shorts are cut from them later.
story.py prints the words and writes story.json."""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


class Run:
    """plies a..b, dt seconds each, nobody speaks; e = {ply: emph}"""
    def __init__(self, a, b, dt=.6, e=None, wait=0.0):
        self.a, self.b, self.dt, self.e, self.wait = a, b, dt, e or {}, wait


class With(Run):
    """the same, under the sentences that follow in this beat; wait = seconds after the start of the first of them"""


class Mark:
    """at = seconds after the start of the beat, or "1@word"; it stays to the end of the beat, or for `hold` seconds"""
    def __init__(self, a, b=None, at=0.0, hold=None):
        self.a, self.b, self.at, self.hold = a, b, at, hold


def plain(s):
    return s.replace("*", "")


class Beat:
    def __init__(self, lines, *items, pic="board", **kw):
        lines = [lines] if isinstance(lines, (str, dict)) else list(lines)
        self.parts = []                                 # (when, line, accent, card)
        for n, q in enumerate(lines):
            at, q = (None, q) if n == 0 else q
            red = re.findall(r"\*([^*]+)\*", q) if isinstance(q, str) else []
            self.parts.append((at, plain(q) if isinstance(q, str) else None, [w.strip(".,:?") for r in red for w in r.split()] or None, q if isinstance(q, dict) else None))
        self.line = self.parts[0][1] or "card:" + self.parts[0][3]["title"]             # its name
        self.items, self.pic = items, pic
        self.game, self.start, self.san, self.label = kw.get("game"), kw.get("start"), kw.get("san"), kw.get("label")
        self.chapter = None

    def sentences(self):
        return [clean(q) for q in self.items if isinstance(q, str)]


def clean(q):
    return re.sub(r"\s+", " ", re.sub(r"\{[^}]*\}", " ", q)).strip()


def shot(name, lines, *items):
    return Beat(lines, *items, pic="shot:" + name)


def card(kicker, title, *items, then=None):
    return Beat([dict(kicker=kicker, title=title)] + list(then or []), *items, pic="card")


GAMES = {   # flip = Tal's side
    "tal-kasparov-1992": (False, "Tal - Kasparov, Moscow 1992, blitz"),
    "tal-smyslov-1959": (False, "Tal - Smyslov, Bled 1959"),
    "botvinnik-tal-1960-g6": (True, "Botvinnik - Tal, Moscow 1960, game 6"),
    "botvinnik-tal-1961-g21": (True, "Botvinnik - Tal, Moscow 1961, game 21"),
    "tal-fischer-1962": (False, "Tal - Fischer, Curacao 1962"),
    "tal-vasiukov-1964": (False, "Tal - Vasiukov, Kiev 1964"),
    "tal-suetin-1969": (False, "Tal - Suetin, Tbilisi 1969"),
    "polugaevsky-tal-1979": (True, "Polugaevsky - Tal, Riga 1979"),
    "tal-akopian-1992": (False, "Tal - Akopian, Barcelona 1992"),
    "tal-vaganian-1988": (False, "Tal - Vaganian, Saint John 1988, blitz"),
}
B = Beat
COLD = "Moscow, May 1992"                                 # no names in the opening: who he was is the question

STORY = [
    ("ch0", "moscow", "1992", [
        shot("ward", ["a month before he died, he left the *hospital*.", ("2", "he wanted to play *chess*.")], "A month before he died, he left the hospital.", .48, "He wanted to play chess."),
        B("he faced the world *champion*.", With(27, 28, .9, wait=.6), "Across the board sat the champion of the world.", game="tal-kasparov-1992", start=26, label=COLD),
        B("he *gave* him a knight.", "And he gave him {29:sac} a knight.", .9, Run(30, 30), label=COLD),
        B(["who was he?", ("2", "why would a *dying* man do this?")], With(31, 32, .9, wait=.3), "But who was this man?", "And why would a dying man leave his bed, to give away a knight?", .3, Mark("d5", at="2@bed"), label=COLD),
    ]),
    ("ch1", "riga", "1936 - 1959", [
        card("riga, 1936", "mikhail tal", "His name was Mikhail Tal, and he was born in Riga."),
        shot("boy_king", ["he watched his *father*,", ("1@doctor", "a doctor, play *chess*.")], "As a boy, he watched his father, a doctor, play chess."),
        B("he was often *ill*, even as a child.", With(1, 4, .9, wait=.4), "He was often ill, even as a child.", game="tal-smyslov-1959", start=0),
        B("but he played against *anybody*.", With(5, 7, .6, wait=.2), "But he played against anybody, just for the joy of it."),
        B("at *twenty*: soviet champion.", With(8, 11, .6, wait=.2), "At twenty, he was the champion of the Soviet Union."),
        B(["1959: vasily *smyslov*,", ("1@who", "once the world *champion*.")], With(12, 16, .6, wait=.2), "In nineteen fifty-nine, he played Vasily Smyslov, who had been champion of the world."),
        B("eight players. one chance at the *title*.", With(17, 21, .6, wait=.2), "Eight players were fighting for one chance at the title."),
        B("a pawn attacked his *bishop*.", "And a pawn {22:key} attacked his bishop.", Mark("b5", "c4", "1@attacked"), .5),
        B("he *left* it there.", "He just {23} left it there.", Run(24, 27)),
        B("so the pawn *took* it.", "So the pawn {28:key} took it.", .3),
        B("he just kept *coming*.", With(29, 35, .6, wait=.2), "But he did not stop, he just kept coming."),
        B("then his *queen* was attacked.", "Then his queen {36:key} was attacked.", Mark("f6", "h5", "1@attacked"), .5),
        B("he *gave* her away, too.", "And he {37:sac} gave her away, too.", .7),
        B("if the rook takes her, it is *mate*.", "If the rook {38} takes her, {39:none} there is no way out.", Run(40, 40), Run(41, 41, 1.8, {41: "mate"}), start=37,
          san={38: "Rxf7", 39: "Rxd8+", 40: "Ng8", 41: "Nxf7#"}),
        B(["black took her one move *later*.", ("2", "it did *not* help.")], With(38, 45, .6, wait=.3), "First he gave a check, and then he took her.", "It did not help.", start=37),
        B("six moves later, he *resigned*.", With(46, 50, .6, wait=.1), "Six moves later, he resigned.", Run(51, 51, .9, {51: "key"})),
        B(["somebody *asked* him:", ("1@if", "were his sacrifices *correct*?")], "They say that somebody asked him if his sacrifices were correct."),
        shot("knight", ["there are two kinds of sacrifices:", ("2", "correct ones, and *mine*.")], "There are two kinds of sacrifices, he answered.", "Correct ones, and mine."),
    ]),
    ("ch2", "the title", "1960", [
        card("moscow, 1960", "the title", "In nineteen sixty, he played for the title of world champion.", then=[("1@title", dict(kicker="moscow, 1960", title="botvinnik - tal"))]),
        B("mikhail *botvinnik*, twice his age.", With(35, 38, .9, wait=.2), "The champion was Mikhail Botvinnik, an engineer, and twice his age.", game="botvinnik-tal-1960-g6", start=34),
        B("for him, chess was a *science*.", With(39, 41, .75, wait=.2), "For Botvinnik, chess was a science."),
        B("a knight, in front of a *pawn*.", "And in game six, {42:sac} the young man put a knight right in front of a pawn.", Mark("g3", "f4", "1@front"), .3),
        B("the pawn *took* it.", "And the pawn {43} took it.", Run(44, 44)),
        B("a whole *knight*, for one pawn.", With(45, 46, .9, wait=.3), "A whole knight, and all he had for it was one pawn."),
        B(["the sacrifice was *wrong*.", ("2", "there was a way *out*.")], With(47, 48, .9, wait=.3), "The sacrifice was wrong.", "There was a way out."),
        B("his *clock* was running.", "But his clock was running, and everybody was watching.", Mark("h2", at="1@watching")),
        B(["a computer finds it in a *second*.", ("2", "in 1960, there was no *computer* to ask.")], "Today, a computer finds it in a second.", "In nineteen sixty, there was no computer to ask."),
        B("he had to take this *pawn*.", "He only had to take this little pawn.", Mark("g2", "f3", "1@take")),
        B("he took the *queen*.", "But he {49:key} took the queen.", .5),
        B("that was the *mistake*.", With(50, 54, .6, wait=.2), "And that was the mistake."),
        B(["the crowd got so *loud*", ("1@referees", "that they moved the game to a closed room.")], With(55, 56, .9, wait=.3), "The crowd got so loud that the referees moved the game to a closed room."),
        B(["it was quiet in there.", ("1@champion", "but the champion was *lost*.")], With(57, 64, .6, wait=.2), "It was quiet in there, but the champion was lost."),
        B("the champion *resigned*.", With(87, 92, .6, wait=.4), "On move forty-seven, the champion resigned.", start=86),
        card("a few weeks later", "mikhail tal", "A few weeks later, Mikhail Tal was the champion of the world.", "He was twenty-three, and nobody that young had ever done it.", then=[("1@champion", dict(kicker="moscow, 1960", title="world champion")), ("2", dict(kicker="world champion", title="23 years old")), ("2@nobody", dict(kicker="until then", title="the youngest ever"))]),
    ]),
    ("ch3", "the patient", "1961 - 1962", [
        card("1961", "the rematch", "One year later, he had to play Botvinnik again."),
        B("his *kidneys* were sick.", With(1, 5, .6, wait=.4), "This time, his kidneys were sick.", game="botvinnik-tal-1961-g21", start=0),
        B("his doctors said: *wait* a month.", With(6, 10, .6, wait=.2), "His doctors told him to wait a month."),
        B("he did not *wait*.", With(11, 13, .6, wait=.1), "He did not wait."),
        B("he lost the *title*.", With(58, 64, .6, wait=.4), "He lost the match, and he lost the title.", Run(65, 65, .9, {65: "key"}), start=57),
        B("he never played for it *again*.", "He had been the champion for one year, and he would never play for the title again.", Mark("d6", at="1@never")),
        B(["people blamed his kidneys.", ("2", "he said botvinnik played *better*.")], "People said it was his kidneys.", "He said that Botvinnik had simply played better.", Mark("f7", at="2@better")),
        B(["1962: he fell *ill* again,", ("1@middle", "in the *middle* of a tournament.")], With(37, 44, .6, wait=.4), "The next year, he fell ill in the middle of a tournament, far from home.", game="tal-fischer-1962", start=36),
        B("another *player* came to visit.", With(45, 47, .6, wait=.2), "Another player came to visit him in the hospital."),
        shot("visit", "bobby *fischer*, nineteen.", "It was Bobby Fischer, and he was nineteen."),
        B("they played *chess* by the bed.", With(48, 54, .6, wait=.4), "And right there by the bed, they played a game of chess.", .2),
    ]),
    ("ch4", "the hippo", "1964", [
        card("1964", "the hippo", "This is a story that he told himself."),
        B("he saw a *sacrifice*.", With(29, 34, .6, wait=.4), "He was in the middle of a game, and he saw a sacrifice.", game="tal-vasiukov-1964", start=28),
        B("this *knight*, for this pawn.", With(35, 36, .9, wait=.2), "This knight, for this little pawn.", Mark("h5", "g7", "1@little")),
        B("there was too much to *count*.", "He tried to count all the moves, and there were too many.", Mark("f3", "d4", "1@count"), Mark("e2", "g4", "1@moves"), Mark("d4", "e6", "1@many")),
        B(["then he remembered", ("1@poem", "a children's *poem*.")], "And then he remembered a line from a poem for children."),
        shot("knight", ["how do you pull a *hippo*", ("1@out", "out of a *swamp*?")], "How hard it is, to pull a hippopotamus out of a swamp."),
        B(["he thought about *ropes*.", ("1@ladders", "ladders. a *helicopter*.")], "So he thought about ropes, and ladders, and even a helicopter.", Mark("g7", at="1@ropes"), Mark("e6", at="1@helicopter")),
        B(["it did not work.", ("1@gave", "he let the hippo *drown*.")], "Nothing worked, so he gave up, and let the hippopotamus drown."),
        B("he could not count it. he *trusted* it.", "He still could not count it all, but it felt right."),
        B("then he just played the *move*.", "Then he just {37:sac} played the move.", .6, Run(38, 38)),
        B(["the newspaper wrote:", ("1@forty", "he thought for *forty* minutes,")], With(39, 46, .6, wait=.2), "The next day, the newspaper wrote that he had thought for forty minutes,"),
        B("and calculated *everything*.", With(47, 51, .6, wait=.1), "and that he had calculated everything."),
        B(["he *won* the game.", ("2", "the hippo did *not*.")], With(108, 114, .6, wait=.4), "He won the game.", "The hippopotamus did not make it.", Run(115, 115, .9, {115: "key"}), .3, start=107),
    ]),
    ("ch5", "the obituary", "1969", [
        card("1969", "the operation", "In nineteen sixty-nine, the doctors took out one of his kidneys.", then=[("1@one", dict(kicker="1969", title="one kidney left"))]),
        B(["a magazine wrote his *obituary*,", ("1@just", "just in *case*.")], With(1, 8, .6, wait=.4), "It was so dangerous, that a chess magazine wrote his obituary, just in case.", game="tal-suetin-1969", start=0),
        B(["he *lived*.", ("1@somebody", "and he got to *read* it.")], With(9, 13, .6, wait=.2), "But he lived, and somebody showed it to him."),
        B(["the only man, he joked,", ("1@read", "who *corrected* his own obituary.")], With(14, 21, .6, wait=.2), "He joked that he was the only man who ever read his own obituary, and corrected it."),
        B(["in and out of *hospital*.", ("1@between", "and in between, he *played*.")], With(22, 24, .6, wait=.2), "From now on, he was in and out of hospital, and in between, he played."),
        B("a few weeks later, he was *back*.", With(25, 28, .6, wait=.2), "A few weeks after the operation, he was back at the board."),
        B("and he was *attacking* again.", With(29, 34, .6, wait=.2), "And he was attacking again."),
        B("his *queen*, for a knight.", Run(35, 38), "And then, {39:sac} he gave his queen for a knight.", .5),
        B("one pawn, and it was *over*.", Run(40, 40), "One little pawn, {41:key} and it was over.", .4),
        B("if the king goes here: *mate*.", "If the king {42} goes here, {43:mate} it is checkmate.", .9, start=41, san={42: "Kf8", 43: "Bh6#"}),
        B(["somebody in the crowd said:", ("1@not", "not bad for a *dead* man.")], "And somebody in the crowd said, not bad, for a dead man.", .3, start=41),
        card("1973", "the run", "A few years later, he played ninety-five games in a row, and he did not lose a single one.", "At the top, that record stood for forty-four years.",
             then=[("1@ninety", dict(kicker="1973 - 1974", title="95 games")), ("1@did", dict(kicker="95 games", title="0 losses")), ("2", dict(kicker="1973 - 1974", title="a record")), ("2@forty", dict(kicker="it stood for", title="44 years"))]),
    ]),
    ("ch6", "still here", "1979 - 1988", [
        card("1979", "home", "In nineteen seventy-nine, he came home to Riga, to play.", then=[("1@Riga", dict(kicker="the city where he was born", title="riga"))]),
        B(["he was *forty-two*.", ("2", "seventeen games. *none* lost.")], With(35, 39, .6, wait=.4), "He was forty-two.", "He played seventeen games there, and he did not lose one.", game="polugaevsky-tal-1979", start=34),
        B("he threw his *knight* into the fire.", "And here, he {40:sac} threw his knight into the fire.", Run(41, 44)),
        B("he left a *rook* behind.", Run(45, 46), "He left {47} the rook behind, and went for the king.", Mark("f8", at="1@rook")),
        B("and he *won* the tournament.", With(48, 55, .6, wait=.2), "And he won the tournament, far ahead of everybody else.", Run(56, 56, .9, {56: "key"})),
        card("nine years later", "1988", "In nineteen eighty-eight, some of the best players in the world met in Canada, to play blitz.", then=[("1@best", dict(kicker="canada, 1988", title="world blitz"))]),
        B(["kasparov was there.", ("1@Karpov", "*karpov* was there.")], With(43, 49, .6, wait=.4), "Kasparov was there, and Karpov was there.", game="tal-vaganian-1988", start=42),
        B("both were *knocked out*.", With(50, 55, .6, wait=.2), "And both of them were knocked out."),
        B("the winner was *fifty-one* years old.", With(56, 62, .6, wait=.2), "The winner was fifty-one years old."),
        B("it was *tal*.", With(63, 65, .6), "It was the man with one kidney.", Run(66, 70), Run(71, 71, .9, {71: "key"})),
    ]),
    ("ch7", "the last knight", "1992", [
        card("spring", "1992", "In the spring of nineteen ninety-two, he played in Barcelona.", then=[("1@played", dict(kicker="spring 1992", title="barcelona"))]),
        B("he was very *ill*.", With(59, 62, .6, wait=.4), "He was very ill, and he played anyway.", game="tal-akopian-1992", start=58),
        B("in the last round, he *won*.", With(63, 74, .6, wait=.2), "But in the last round, he attacked, and he won.", Run(75, 75, .9, {75: "key"})),
        B("his last long game was a *win*.", "The last long game of his life was a win.", Mark("e7", at="1@win")),
        card("may 1992", "moscow", "By May, he was in a hospital in Moscow, and he was dying.", then=[("1@Moscow", dict(kicker="may 1992", title="he was dying."))]),
        shot("ward", ["there was a blitz tournament in *moscow*.", ("2", "so he got up, and *went*.")], "But across the city, there was a blitz tournament.", "So he got up, and he went."),
        shot("empty", ["some say the *nurses*", ("1@found", "found an empty *bed*.")], "Some say that the nurses found an empty bed."),
        B("some say a doctor let him *go*.", With(1, 2, .6, wait=.9), "Some say that a doctor let him go.", game="tal-kasparov-1992", start=0),
        B(["garry *kasparov* was there,", ("1@champion", "the *champion* of the world.")], With(3, 6, .6, wait=.2), "Garry Kasparov was there, the champion of the world."),
        B(["kasparov said he looked *terrible*.", ("2", "but tal was still *tal*.")], With(7, 15, .6, wait=.2), "Kasparov said later that he looked terrible.", "But Mikhail Tal was still Mikhail Tal."),
        B("in blitz there is no time to *think*.", With(16, 21, .6, wait=.2), "In blitz, there is almost no time to think."),
        B("then he gave him a *knight*.", Run(22, 28), "And then, {29:sac} he gave him a knight.", .7),
        B(["was it correct?", ("2", "*no*. it was a mistake.")], Run(30, 30), With(31, 32, .9, wait=.3), "Was the sacrifice correct?", "No, it was a mistake.", .3),
        B(["kasparov was *winning*.", ("1@but", "but he had to find the *moves*.")], "Now {33:key} Kasparov was winning, but he had to find the moves."),
        B("he looked, and his *time* ran out.", "He looked, and he looked, and then his time ran out.", Mark("f8", at="1@time"), .4),
        B("the only game kasparov *lost* there.", "It was the only game that Kasparov lost in that tournament.", Mark("f8", at="1@lost"), .2),
        B(["the man from the *hospital*", ("1@finished", "finished *third*.")], "And the man from the hospital finished third."),
        shot("empty", ["one month later,", ("1@he", "he *died*.")], "One month later, in a hospital in Moscow, he died.", .2),
        card("1936 - 1992", "55 years old", "He was fifty-five years old."),
        B("why did he *leave* the hospital?", "So why would a dying man leave the hospital, to play chess?", Mark("d5", at="1@leave"), start=29),
        shot("ward", "in there, he was a *patient*.", "Maybe because in there, he was only a patient.", .2),
        B("at the board, he was *mikhail tal*.", "And at the board, he was Mikhail Tal.", .4, Mark("d5", at="1@board"), start=29),
        shot("knight", "there are two kinds of *sacrifices*.", "There are two kinds of sacrifices.", .2),
        Beat(["this one was *his*."], "And this one was his.", 2.4, pic="card"),
    ]),
]

# name: (first beat, last beat) by (name of the beat, which one of that name)
PASSAGES = {
    "correct": (("1959: vasily smyslov,", 0), ("there are two kinds of sacrifices:", 0)),
    "way-out": (("mikhail botvinnik, twice his age.", 0), ("card:mikhail tal", 1)),
    "hippo": (("he saw a sacrifice.", 0), ("he won the game.", 0)),
    "obituary": (("card:the operation", 0), ("somebody in the crowd said:", 0)),
    "last-knight": (("card:moscow", 0), ("this one was his.", 0)),
}
CHAPTERS = [(i, t, k) for i, t, k, _ in STORY]
BEATS = []
for i, _, _, bb in STORY:
    for b in bb:
        b.chapter = i
        BEATS.append(b)


def names():
    """(name, which beat of that name) of every beat; a card is called card:<title>"""
    out, n = [], {}
    for b in BEATS:
        out.append((b.line, n.setdefault(b.line, 0)))
        n[b.line] += 1
    return out


def words():
    return sum(len(re.findall(r"[\w'’-]+", q)) for b in BEATS for q in b.sentences())


def dump():
    """story.json: the words in reading order"""
    out = [dict(chapter=i, title=t, kicker=k, beats=[dict(picture=b.pic, screen=[q or f"{c['kicker']} | {c['title']}" for _, q, _, c in b.parts], say=" ".join(b.sentences()) or None) for b in bb]) for i, t, k, bb in STORY]
    (HERE / "story.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    return out


if __name__ == "__main__":
    for c in dump():
        print(f"\n{c['kicker']}  {c['title']}")
        for b in c["beats"]:
            print(f"  {' / '.join(b['screen']):60s} {b['say'] or ''}")
    assert all(q in names() for p in PASSAGES.values() for q in p), "a passage names a beat that is not there"
    print("\n", words(), "words,", len(BEATS), "beats")
