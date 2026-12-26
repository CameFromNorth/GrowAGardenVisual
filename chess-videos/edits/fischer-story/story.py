"""The story as data: chapters, beats, the narrator's words, the lines on screen, and which move falls on which word.

In a sentence, {22:key} plays ply 22 on the word that follows; the sentence waits a moment so that the move lands on the grid of the music (0.3 s).
Beside sentences a beat holds: numbers = silence, Run = moves one after another while nobody speaks, With = moves that go on under the next sentences,
Mark = arrow or square.
The first line of a beat is its name; what is really shown stands in screen.py.  story.py prints the words and writes story.json."""
import json
import re
from pathlib import Path

from screen import NARRATED, SCREEN

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


class Run:
    """plies a..b, dt seconds each, nobody speaks; e = {ply: emph}"""
    def __init__(self, a, b, dt=.6, e=None, wait=0.0):
        self.a, self.b, self.dt, self.e, self.wait = a, b, dt, e or {}, wait


class With(Run):
    """the same, under the sentences that follow in this beat; wait = seconds after the start of the first of them"""


class Mark:
    def __init__(self, a, b=None, at=0.0, to=None):
        self.a, self.b, self.at, self.to = a, b, at, to     # seconds after the start of the beat (to: None = its end)


class Beat:
    def __init__(self, line, *items, accent=None, pic="board", **kw):
        self.line, self.items, self.pic = line, items, pic
        self.accent = [accent] if isinstance(accent, str) else accent
        self.card, self.game, self.start, self.san, self.label = kw.get("card"), kw.get("game"), kw.get("start"), kw.get("san"), kw.get("label")
        self.chapter = None

    def sentences(self):
        return [clean(q) for q in self.items if isinstance(q, str)]


def clean(q):
    return re.sub(r"\s+", " ", re.sub(r"\{[^}]*\}", " ", q)).strip()


def shot(name, line, *items, accent=None):
    return Beat(line, *items, accent=accent, pic="shot:" + name)


def card(kicker, title, *items):
    return Beat(None, *items, pic="card", card=dict(kicker=kicker, title=title))


GAMES = {   # flip = Fischer's side
    "spassky-fischer-1972-g1": (True, "Spassky - Fischer, Reykjavik 1972, game 1"),
    "spassky-fischer-1972-g3": (True, "Spassky - Fischer, Reykjavik 1972, game 3"),
    "fischer-spassky-1972-g6": (False, "Fischer - Spassky, Reykjavik 1972, game 6"),
    "spassky-fischer-1972-g21": (True, "Spassky - Fischer, Reykjavik 1972, game 21"),
    "byrne-fischer-1956": (True, "D. Byrne - Fischer, New York 1956"),
    "letelier-fischer-1960": (True, "Letelier - Fischer, Leipzig 1960"),
    "rbyrne-fischer-1963": (True, "R. Byrne - Fischer, New York 1963"),
    "keres-petrosian-1962": (False, "Keres - Petrosian, Curacao 1962"),
    "fischer-petrosian-1971-g7": (False, "Fischer - Petrosian, Buenos Aires 1971, game 7"),
    "fischer-spassky-1992-g1": (False, "Fischer - Spassky, Sveti Stefan 1992, game 1"),
}
YEARS = [f + r for r in "345" for f in "abcdefgh"][:20]      # twenty squares, one for every year
B = Beat

STORY = [
    ("ch0", "reykjavik", "1972", [
        shot("lone_king", "one man against a country.", "Iceland, nineteen seventy-two.", "One man came to play chess against a whole country.", accent="country"),
        B("a pawn nobody takes.", With(57, 57), "In the first game, he took a pawn {58:key} that nobody takes.", accent="nobody", game="spassky-fischer-1972-g1", start=56),
        B("the door closed.", "The door closed {59} behind his bishop.", accent="closed"),
        B("how did he beat them?", With(60, 63, .9, wait=.3), "So how did he beat a whole country, at its own game?", accent="how"),
        B("why did he walk away?", With(64, 66, .9, wait=.3), "And why did he then walk away, without moving a piece?", .5, accent="why"),
        B("he lost.", Run(67, 68, .6), "He lost the bishop, {69:key} and he lost the game.", accent="lost"),
        shot("lone_king", "his chair stayed empty.", "When it was time for the second one, his chair stayed empty.", accent="empty"),
        card("after two games", "0 - 2", "Two to nothing, for the champion of the world.", .3),
    ]),
    ("ch1", "brooklyn", "1943 - 1956", [
        card("1943 - 1956", "brooklyn", "To see what came next, you have to go back to Brooklyn."),
        shot("boy_king", "he was six.", "To a boy of six, named Bobby Fischer, and a cheap chess set from the candy store downstairs.", accent="six"),
        B("a paper in the box.", With(1, 3, 1.2, wait=.3), "He and his sister learned the moves from the paper in the box.", game="byrne-fischer-1956", start=0),
        B("she stopped. he did not.", With(4, 6, 1.2, wait=.2), "Soon, his sister had had enough. The boy had not.", accent="not"),
        B("he played against himself.", With(7, 11, .9, wait=.2), "So he turned the board around, and played against himself.", accent="himself"),
        B("then he was thirteen.", With(12, 16, .9, wait=.2), "Seven years later, he was thirteen, and he sat across from one of the best players in America.", accent="thirteen"),
        B("a man twice his age.", With(17, 21, .6), "A man twice his age.", accent="twice"),
        B("a knight on the edge.", "On move eleven, {22:key} he put a knight on the edge of the board, where White could simply take it.", Mark("c3", "a4", 2.4), accent="edge"),
        B("it was a trap.", "White {23} did not take it.", "It was a trap.", accent="trap"),
        B("the center broke open.", Run(24, 27, .6), With(28, 30, .6), "And the boy tore the center open.", .2),
        B("his queen was in danger.", "Now his queen {31:key} was under attack.", Mark("c5", "b6", 1.4), With(32, 33, .9, wait=.6), "Everyone knows what you do then.", accent="queen"),
        B("you move the queen.", "You move the queen.", .5),
        B("he moved a bishop.", "He {34:sac} moved a bishop.", 1.0, accent="bishop"),
        shot("queen", "he left her there.", "And he left her there, to be taken.", accent="left"),
        B("white took her.", "So White {35:sac} took her.", .9, accent="took"),
        B("check.", "{36:check} One.", Run(37, 37), accent="check"),
        B("check. check.", "{38:check} Two.", Run(39, 39), accent="check"),
        B("check. check. check.", "{40:check} Three.", Run(41, 41), accent="check"),
        B("check. check. check. check.", "{42:check} Four.", Run(43, 43), accent="check"),
        B("check. check. check. check. check.", "{44:check} Five.", Run(45, 46), accent="check"),
        B("it was more than enough.", With(47, 49, .9), "When the smoke was gone, the boy had a rook, {50:key} two bishops and a pawn, for his queen.", accent="enough"),
        B("the king ran.", With(70, 75, .6, e={70: "check"}), "Then he chased the white king across the board, step by step,", accent="ran", start=69),
        B("there was nowhere left.", With(76, 81, .6), "until there was nowhere left to go.", .3, Run(82, 82, 1.8, {82: "mate"}), accent="nowhere"),
        B("the game of the century.", "They called it the game of the century.", accent="century"),
        B("a teenager for seven months.", "He had been a teenager for seven months.", .5, accent="seven"),
    ]),
    ("ch2", "alone", "1958 - 1960", [
        card("1958 - 1960", "alone", "At fourteen, he was the champion of the United States."),
        B("a grandmaster at fifteen.", With(1, 5, 1.2, wait=.2), "At fifteen, he was a grandmaster.", "Nobody in the world had ever been one so young.", accent="fifteen", game="letelier-fischer-1960", start=0),
        B("at sixteen he left school.", With(6, 7, 1.2, wait=.2), "At sixteen, he left school.", accent="left"),
        B("a whole state played.", With(8, 11, .9, wait=.2), "In the Soviet Union, chess was the pride of a state.", accent="state"),
        B("schools. trainers. salaries.", With(12, 15, .9, wait=.2), "It had schools for it, and trainers, and players who were paid to play."),
        B("he had their magazines.", With(16, 18, .9, wait=.2), "He had a room in Brooklyn, and their magazines.", accent="magazines"),
        B("so he learned their language.", With(19, 21, .9, wait=.2), "So he taught himself enough Russian to read them.", accent="language"),
        B("he was seventeen.", With(22, 26, .75, wait=.2), "At seventeen, he went to Leipzig, to play for his country.", accent="seventeen"),
        B("pawn after pawn.", "White came at him {27:key} like a storm.", With(28, 33, .6), "Pawn after pawn after pawn."),
        B("the king had no home.", With(34, 39, .6), "But behind the storm, the white king had no home.", Mark("f2", at=2.6), accent="king"),
        B("a rook for a bishop.", With(40, 41, .6), "He gave {42:sac} a rook for a bishop.", Run(43, 43), accent="rook"),
        B("a rook for a rook.", "A rook {44:key} for a rook.", Run(45, 45), .3),
        B("his queen for a pawn.", "And then, {46:sac} his queen, for a pawn.", .9, accent="queen"),
        B("white resigned.", "White looked at the queen, and resigned."),
        B("take her, and it is mate.", "Because if the king {47:none} takes her,", "one quiet step {48:mate} of the bishop is mate.", 1.0, accent="mate", san={47: "Kxf4", 48: "Bh6#"}, start=46),
    ]),
    ("ch3", "the machine", "1962 - 1964", [
        card("1962 - 1964", "the machine", "Since nineteen forty-eight, every champion of the world had been a Soviet."),
        B("he tried to break in.", With(1, 5, .75, wait=.2), "In nineteen sixty-two, he tried to break in.", accent="break", game="keres-petrosian-1962", start=0),
        B("he came fourth.", With(6, 8, .6), "He came fourth.", accent="fourth"),
        B("then he said it out loud.", With(9, 12, .75, wait=.2), "Then he told a magazine what he believed.", accent="loud"),
        B("quick draws.", With(13, 18, .9, wait=.2), "The Soviet players, he said, made quick draws with each other, and saved their strength for everyone else.", accent="quick"),
        B("fourteen moves.", With(19, 28, .6), "This is one of them.", "Fourteen moves, and then a draw.", accent="fourteen"),
        B("twelve games.", "Three of them played twelve games against each other.", accent="twelve"),
        B("twelve draws.", "All twelve were draws.", accent="draws"),
        B("the rules were changed.", "People still argue about it, but the rules were changed.", .3, accent="changed"),
        B("eleven games.", With(23, 26, .75, wait=.2), "The next year, he played for the title of his own country.", accent="eleven", game="rbyrne-fischer-1963", start=22),
        B("eleven games.", With(27, 29, .6), "Eleven games.", "This was the third.", accent="eleven"),
        B("a knight for a pawn.", "Here, he gave {30:sac} a knight for a pawn.", Run(31, 33), accent="knight"),
        B("in the next room", With(34, 36, .9, wait=.2), "In the next room, two grandmasters explained the game to the crowd.", accent=None),
        B("they said he was losing.", With(37, 39, .9, wait=.2), "They told them he was losing.", accent="losing"),
        B("one quiet move.", Run(40, 41, .9), "Then he made {42:key} one quiet move with his queen.", .3, accent="quiet"),
        B("white resigned.", "And White resigned.", accent="resigned"),
        B("next door, white was winning.", "In the next room, they still thought that White was winning.", accent="winning"),
        B("they had not seen this.", With(43, 44, .9, wait=.6), "This is what they had not seen.", Run(45, 49, .6), Run(50, 50, 1.8, {50: "mate"}), accent="this", start=42,
          san={43: "Qf2", 44: "Qh3+", 45: "Kg1", 46: "Re1+", 47: "Rxe1", 48: "Bxd4", 49: "Qxd4", 50: "Qg2#"}),
        card("u.s. championship", "11 - 0", "Eleven games.", "Eleven wins.", .3),
    ]),
    ("ch4", "the run", "1970 - 1971", [
        card("1970 - 1971", "the run", "In nineteen seventy, he came for the world title again."),
        card("palma, 1970", "7 - 0", "He won the last seven games of the qualifying tournament."),
        card("soviet union", "mark taimanov", "Then came Mark Taimanov, of the Soviet Union."),
        card("mark taimanov, soviet union", "6 - 0", "Six to nothing."),
        shot("lone_king", "the state took his salary.", "Taimanov went home, and the state took his salary away.", accent="salary"),
        card("denmark", "bent larsen", "Then Bent Larsen, of Denmark."),
        card("bent larsen, denmark", "6 - 0", "Six to nothing, again."),
        B("a champion of the world.", With(29, 32, .9, wait=.2), "That left Tigran Petrosian, who had been champion of the world.", accent="champion",
          game="fischer-petrosian-1971-g7", start=28),
        B("twenty wins in a row.", With(33, 37, .6), "Petrosian lost the first one, too.", "That made twenty wins in a row.", accent="twenty"),
        B("it changed nothing.", With(38, 42, .6), "Then, at last, Petrosian won a game.", "It changed nothing.", accent="nothing"),
        B("a strange trade.", "In game seven, his knight was the best piece on the board.", "He traded it, {43:key} for a bishop that did nothing.", Mark("c5", "d7", .8, 5.2), accent="strange"),
        B("a door was open.", With(44, 46, .75), "Because behind that bishop, {47:key} there was an open door.", accent="open"),
        B("one rook walked in.", With(48, 60, .6), "One rook walked in.", "His king came closer."),
        B("then the other.", "And then, {61:key} the other rook.", Run(62, 66, .6), Run(67, 67, .9, {67: "key"}), accent="other"),
        B("petrosian resigned.", "Petrosian resigned."),
        B("one man was left.", "Now there was only one man left.", .1, accent="one"),
    ]),
    ("ch5", "reykjavik", "1972", [
        card("reykjavik, 1972", "spassky", "Boris Spassky, the champion of the world."),
        B("he had never beaten him.", With(1, 5, .9, wait=.2), "They had played five times before.", "He had never won.", accent="never", game="spassky-fischer-1972-g3", start=0),
        B("two games behind.", With(6, 9, .9, wait=.2), "Now he was two games behind, and very close to flying home.", accent="two"),
        B("not in front of the cameras.", With(10, 12, .9, wait=.2), "He would only play on, away from the cameras.", accent="not"),
        B("spassky said yes.", With(13, 15, .9, wait=.2), "Spassky did not have to agree.", "He said yes.", accent="yes"),
        B("a small room at the back.", With(16, 21, .6, wait=.2), "So they carried the game into a small room at the back.", .2, accent="small"),
        B("a knight on the edge.", "And on move eleven, {22:key} he put a knight on the edge of the board.", Mark("h5", at=2.0), accent="edge"),
        B("like the boy he was.", "Just like the boy in New York.", .3, accent="boy"),
        B("it looked wrong.", "This time, White {23:key} took it, {24:none} and broke the wall in front of his king.", "It looked wrong.", accent="wrong"),
        B("it worked.", "It worked.", With(78, 81, .6), "He won.", .1, Run(82, 82, .9, {82: "key"}), accent="worked", start=77),
        B("the first time in his life.", "For the first time in his life, he had beaten Boris Spassky.", .3, accent="first"),
        B("almost always, this pawn.", "By game six, the score was even.", "Almost all his life, he had opened with this pawn.", Mark("e2", "e4", 3.3), accent="this", game="fischer-spassky-1972-g6", start=0),
        B("not today.", "That day, he {1:key} moved another one.", accent="not"),
        B("a defence spassky knew.", With(2, 14, .6, wait=.0), "It led to a defence that Spassky had played for sixteen years.", accent="knew"),
        B("just watch.", With(15, 20, .6), "There is not much to say about this game.", "Just watch.", accent="watch"),
        B(None, Run(21, 36, .6)),
        B("a knight for a bishop.", Run(37, 40, .6, {37: "key"}), accent="knight"),
        B("then the pawns began to walk.", Run(41, 45, .6, {43: "key"}), accent="walk"),
        B("one step back.", Run(46, 50, .6), accent="back"),
        B("and another.", Run(51, 54, .6, {53: "key"}), accent="another"),
        B("left. right. left. right.", With(55, 65, .6), "The black queen could only step from side to side."),
        B("left. right. left. right.", Run(66, 72, .6)),
        B("a rook for a knight.", Run(73, 74, .6), Run(75, 75, 1.2, {75: "sac"}), Run(76, 80, .6), accent="rook"),
        B("nothing could stop it.", Run(81, 81, 1.2, {81: "key"}), "Mate was coming, and nothing could stop it.", accent="nothing"),
        B("the hall began to clap.", "The hall began to clap.", .2),
        B("the champion clapped too.", "And then the champion of the world was clapping too.", .3, accent="champion"),
        B("the last game.", With(37, 38, .9, wait=.2), "On the last day of August, they sat down for the last game.", accent="last", game="spassky-fischer-1972-g21", start=36),
        B("the same pawn.", With(39, 39, .9), "The same bishop {40:key} took the same pawn, that had been a trap in the first one.", Mark("d6", "h2", .9, 4.0), accent="same"),
        B("a bishop for a rook.", "This time, White {41:none} took the bishop, {42:key} and lost a rook for it.", accent="rook"),
        B("spassky stayed away.", "The next day, Spassky did not come back to the board.", accent="away", start=81),
        B("the champion called.", "He resigned by telephone.", accent="called"),
        B("after twenty-four years.", "After twenty-four years, the title left the Soviet Union.", .3, accent="twenty-four"),
    ]),
    ("ch6", "gone", "1975", [
        card("1975", "gone", "Everyone waited for his next game."),
        shot("set_board", "a new challenger.", "Three years later, there was a new challenger, Anatoly Karpov.", accent="new"),
        shot("set_board", "the board was ready.", "The board was ready.", accent="ready"),
        B("he sent his own rules.", "Fischer sent his own rules for the match.", accent="own", game="fischer-spassky-1992-g1", start=0, label="1975 - the match that was not played"),
        B("he did not get them all.", "He did not get all of them.", .25, accent="not", label="1975 - the match that was not played"),
        B("he gave the title back.", "So he gave the title back.", accent="back", label="1975 - the match that was not played"),
        B("april 1975.", "In April nineteen seventy-five, Karpov became the champion of the world,", label="1975 - the match that was not played"),
        B("nobody moved a piece.", "and nobody had moved a piece.", .3, accent="nobody", label="1975 - the match that was not played"),
        B("one year. two years. three.", "And then, nothing.", "No tournament. No match.", accent="years", label="1975"),
        B("ten.", "Ten years.", accent="ten", label="1982"),
        B("twenty.", .3, "Twenty.", .8, accent="twenty", label="1992"),
        B("he came back once.", With(79, 82, .6), "In nineteen ninety-two, he came back, once.", accent="once", start=78),
        B("the moves were still young.", With(83, 88, .6), "They were older now.", "The moves were still young.", .2, accent="young"),
        B("he won again.", With(89, 90, .6), "He won again.", accent="again"),
        B("a warrant for his arrest.", With(91, 98, .6), "But he had played in a country under sanctions, and his own country put out a warrant for his arrest.", accent="arrest"),
        B("he never went home again.", Run(99, 99, .9, {99: "key"}), "He never went home again.", .3, accent="never"),
        shot("queen", "years later, on a plane.", "Years later, on a plane to Iceland, he said it.", .2, "I hate chess."),
        B("this was the same boy.", "This was the same boy, who had played against himself when nobody else would play.", .3, accent="same", game="byrne-fischer-1956", start=34),
        B("iceland took him in.", "Iceland took him in.", accent="in", game="fischer-spassky-1972-g6", start=81),
        B("he died in reykjavik.", "And in January two thousand and eight, he died there, in the city where he had won.", .3, accent="died"),
        B("how did he beat them?", "So how did he beat a whole country?", accent="how", game="byrne-fischer-1956", start=19),
        B("he learned their language.", With(20, 21, .9), "He learned their language. He read their games.", accent="language"),
        B("where nobody else would.", "And then, {22:key} he put his knight where nobody else would.", .4, accent="nobody"),
        B("why did he walk away?", "And why did he walk away?", accent="why", game="fischer-spassky-1992-g1", start=0, label="1975 - the match that was not played"),
        shot("lone_king", "he took the answer with him.", "He took that answer with him.", .3, accent="answer"),
        shot("sixty_four", "he was sixty-four.", "He was sixty-four years old.", .9, accent="sixty-four"),
        card("1943 - 2008", "one year for every square.", "One year for every square.", 2.4),
    ]),
]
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
        k = b.line or ("card:" + b.card["title"] if b.card else None)
        out.append((k, n.setdefault(k, 0)))
        n[k] += 1
    return out


def shown(narrated=False):
    """for every beat its parts on screen: (second inside the beat, line, accent, card)"""
    out, used = [], set()
    table = dict(SCREEN, **NARRATED) if narrated else SCREEN
    for b, (k, n) in zip(BEATS, names()):
        key = (k, n) if (k, n) in table else k if k in table else None
        used.add(key)
        out.append([(t, None if isinstance(q, dict) else q, [a] if a else None, q if isinstance(q, dict) else None) for t, q, a in table[key]] if key else [(0, b.line, b.accent, b.card)])
    assert not set(table) - used, set(table) - used
    return out


def words():
    return sum(len(re.findall(r"[\w'’-]+", q)) for b in BEATS for q in b.sentences())


def dump():
    """story.json: the words in reading order"""
    sc = iter(shown())
    out = [dict(chapter=i, title=t, kicker=k, beats=[dict(picture=b.pic, screen=[q or f"{c['kicker']} | {c['title']}" for _, q, _, c in next(sc) if q or c], say=" ".join(b.sentences()) or None) for b in bb])
           for i, t, k, bb in STORY]
    (HERE / "story.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    return out


if __name__ == "__main__":
    for c in dump():
        print(f"\n{c['kicker']}  {c['title']}")
        for b in c["beats"]:
            print(f"  {' / '.join(b['screen']) or '-':60s} {b['say'] or ''}")
    print("\n", words(), "words,", len(BEATS), "beats")
