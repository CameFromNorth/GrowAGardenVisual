"""What stands on the screen.  The film runs without its narrator, so these lines alone have to tell the story, from top to bottom.

The first line of a Beat in story.py is its name (music.py and timing.py find beats by it); it is shown as it is unless the name stands here.
name, or (name, n) for the n-th beat with that name from 0 -> parts (second inside the beat, line, accent); a card has dict(kicker=, title=) in place of a line.
New words here never move a beat, a move or a sentence: run sound.py --lines afterwards, the mix stays as it is."""

card = lambda kicker, title: dict(kicker=kicker, title=title)
SILENT = ("one year. two years. three.", "ten.", "twenty.")     # the twenty years: names of the beats in which the squares light up

SCREEN = {
    # iceland
    "one man against a country.": [(0, "iceland, 1972.", None), (2.37, "bobby fischer against a whole country.", "country")],
    "a pawn nobody takes.": [(0, "he took a pawn nobody takes.", "nobody")],
    "the door closed.": [(0, "the door closed behind his bishop.", "closed")],
    ("how did he beat them?", 0): [(0, "how did he beat a whole country?", "how")],
    ("why did he walk away?", 0): [(0, "and why did he then walk away?", "why")],
    "he lost.": [(0, "he lost game one.", "lost")],
    "his chair stayed empty.": [(0, "game two.", None), (1.7, "his chair stayed empty.", "empty")],
    # brooklyn
    "he was six.": [(0, "bobby fischer was six.", "six"), (2.5, "a cheap chess set from a candy store.", "chess")],
    "a paper in the box.": [(0, "he and his sister learned the rules.", "sister")],
    "then he was thirteen.": [(0, "seven years later, he was thirteen.", "thirteen")],
    "a man twice his age.": [(0, "he faced a man twice his age.", "twice")],
    ("a knight on the edge.", 0): [(0, "he put a knight on the edge.", "edge")],
    "it was a trap.": [(0, "white could take it. it was a trap.", "trap")],
    "you move the queen.": [(0, "everyone moves the queen.", None)],
    "he left her there.": [(0, "he left the queen there.", "left")],
    "it was more than enough.": [(0, "for his queen: a rook, two bishops, a pawn.", "queen")],
    "the king ran.": [(0, "then the white king ran.", "ran")],
    "there was nowhere left.": [(0, "there was nowhere left to run.", "nowhere")],
    "the game of the century.": [(0, "they called it the game of the century.", "century")],
    "a teenager for seven months.": [(0, "they called it the game of the century.", "century"), (.9, "a teenager for seven months.", "seven")],
    # alone
    "card:alone": [(0, card("1958 - 1960", "alone"), None), (1.6, card("at fourteen", "u.s. champion."), None)],
    "a grandmaster at fifteen.": [(0, "a grandmaster at fifteen.", "fifteen"), (2.8, "the youngest the world had seen.", "youngest")],
    "a whole state played.": [(0, "in the soviet union, chess was a job.", "job")],
    "he had their magazines.": [(0, "he had a room, and their magazines.", "magazines")],
    "so he learned their language.": [(0, "so he learned russian to read them.", "russian")],
    "he was seventeen.": [(0, "at seventeen, he played for his country.", "seventeen")],
    "pawn after pawn.": [(0, "white came at him like a storm.", "storm"), (2.9, "pawn after pawn.", None)],
    "the king had no home.": [(0, "but the white king had no home.", "king")],
    "a rook for a bishop.": [(0, "he gave a rook for a bishop.", "rook")],
    "his queen for a pawn.": [(0, "then his queen, for a pawn.", "queen")],
    "take her, and it is mate.": [(0, "if white took her, it was mate.", "mate")],
    # the machine
    "card:the machine": [(0, card("1962 - 1964", "the machine"), None), (1.6, card("since 1948", "every world champion was soviet."), None)],
    "he tried to break in.": [(0, "1962: he played for a shot at the title.", "title")],
    "then he said it out loud.": [(0, "then he told a magazine why.", "why")],
    "quick draws.": [(0, "he said the soviets made quick draws with each other.", "quick")],
    "fourteen moves.": [(0, "this was one. fourteen moves, a draw.", "fourteen")],
    "twelve games.": [(0, "three of them: twelve games.", "twelve")],
    "the rules were changed.": [(0, "people still argue.", None), (1.65, "but the rules were changed.", "changed")],
    ("eleven games.", 0): [(0, "the next year: the u.s. championship.", None)],
    ("eleven games.", 1): [(0, "eleven games. this was the third.", "eleven")],
    "a knight for a pawn.": [(0, "he gave a knight for a pawn.", "knight")],
    "in the next room": [(0, "next door, two grandmasters explained the game.", None)],
    "one quiet move.": [(0, "then he made one quiet move.", "quiet")],
    "next door, white was winning.": [(0, "next door, they still thought white was winning.", "winning")],
    # the run
    "card:7 - 0": [(0, card("the qualifier, 1970: his last seven games", "7 - 0"), None)],
    "card:mark taimanov": [(0, card("then, from the soviet union", "mark taimanov"), None)],
    "the state took his salary.": [(0, "at home, the state took taimanov's salary.", "salary")],
    "card:bent larsen": [(0, card("then, from denmark", "bent larsen"), None)],
    "a champion of the world.": [(0, "then petrosian, once the world champion.", "petrosian")],
    "twenty wins in a row.": [(0, "he won the first. twenty in a row.", "twenty")],
    "it changed nothing.": [(0, "then petrosian won one.", None), (1.99, "it changed nothing.", "nothing")],
    "a strange trade.": [(0, "he traded his best piece for a bad bishop.", "best")],
    "a door was open.": [(0, "behind that bishop, a door was open.", "open")],
    "then the other.": [(0, "then the other rook.", "other")],
    "one man was left.": [(0, "only the champion was left.", "champion")],
    # reykjavik
    "card:spassky": [(0, card("world champion, soviet union", "boris spassky"), None)],
    "he had never beaten him.": [(0, "fischer had never beaten spassky.", "never")],
    "two games behind.": [(0, "now he was two games behind.", "two")],
    "not in front of the cameras.": [(0, "he would only play away from the cameras.", "away")],
    "a small room at the back.": [(0, "they played in a small back room.", "small")],
    ("a knight on the edge.", 1): [(0, "he put a knight on the edge again.", "again")],
    "like the boy he was.": [(0, "like the boy in new york.", "boy")],
    "the first time in his life.": [(0, "his first win ever against spassky.", "first")],
    "almost always, this pawn.": [(0, "nearly all his life, he opened with this pawn.", "this")],
    "not today.": [(0, "not that day.", "not")],
    "a defence spassky knew.": [(0, "it led to a defence spassky knew well.", "knew")],
    "then the pawns began to walk.": [(0, "then his pawns began to walk.", "walk")],
    "one step back.": [(0, "spassky stepped back.", "back")],
    "and another.": [(0, "and back again.", "again")],
    ("left. right. left. right.", 0): [(0, "the black queen went from side to side.", None)],
    "a rook for a knight.": [(0, "then he gave a rook for a knight.", "rook")],
    "nothing could stop it.": [(0, "mate was coming. nothing could stop it.", "nothing")],
    "the champion clapped too.": [(0, "and spassky clapped too.", "spassky")],
    "the last game.": [(0, "then came the last game.", "last")],
    "the same pawn.": [(0, "the same bishop took the same pawn.", "same")],
    "a bishop for a rook.": [(0, "white took it, and lost a rook.", "rook")],
    "spassky stayed away.": [(0, "the next day, spassky stayed away.", "away")],
    "the champion called.": [(0, "spassky resigned by telephone.", "telephone")],
    "after twenty-four years.": [(0, "fischer was world champion.", "champion"), (1.8, "the title left the soviet union.", None)],
    # gone
    "a new challenger.": [(0, "1975: a new challenger, anatoly karpov.", "new")],
    "he sent his own rules.": [(0, "fischer sent his own rules.", "own")],
    "he did not get them all.": [(0, "not all were accepted.", "not")],
    "april 1975.": [(0, "april 1975.", None), (2.098, "karpov became the champion.", None)],
    SILENT[0]: [(0, "fischer did not play for a year.", "not")],
    SILENT[1]: [(0, "for ten years. for twenty.", "twenty")],
    SILENT[2]: [(0, "for ten years. for twenty.", "twenty")],
    "he came back once.": [(0, "1992: he came back, in yugoslavia.", "back")],
    "the moves were still young.": [(0, "it was spassky again, twenty years older.", "spassky")],
    "a warrant for his arrest.": [(0, "he won again.", "again"), (.6, "but that country was under sanctions.", None), (2.9, "america put out a warrant.", "warrant")],
    "years later, on a plane.": [(0, "years later, on a plane,", None), (2.1, "he said: i hate chess.", "hate")],
    "this was the same boy.": [(0, "this was the same boy.", "same"), (2.05, "he had played against himself.", "himself")],
    "he died in reykjavik.": [(0, "he died in reykjavik in 2008.", "died"), (3.242, "where he had won.", "won")],
    ("how did he beat them?", 1): [(0, "how did he beat a country?", "how")],
    "where nobody else would.": [(0, "and he put his knight where nobody else would.", "nobody")],
    "he took the answer with him.": [(0, "he kept the answer.", "answer")],
    "he was sixty-four.": [(0, "he died at sixty-four.", "sixty-four")],
}

# only when the narrator speaks (his sentences are longer than the lines, a line may follow each of them): in place of the entry above.
# "2" = when his second sentence of the beat begins
NARRATED = {
    "card:the run": [(0, card("1970 - 1971", "the run"), None), (1.8, card("1970", "one more time, for the world title."), None)],
    "the state took his salary.": [(0, "taimanov went home.", None), (1.7, "the state took his salary.", "salary")],
    "it looked wrong.": [(0, "white took it.", None), (3.3, "it looked wrong.", "wrong")],
    "the first time in his life.": [(0, "for the first time ever,", "first"), (1.95, "he had beaten boris spassky.", None)],
    "nothing could stop it.": [(0, "mate was coming.", "mate"), (2.15, "nothing could stop it.", "nothing")],
    "a new challenger.": [(0, "1975: a new challenger.", "new"), (2.35, "anatoly karpov.", None)],
    "card:7 - 0": [(0, card("1970, the qualifier", "his last seven games"), None), (1.7, card("his last seven games", "7 - 0"), None)],
    "a strange trade.": [(0, "his knight was his best piece.", "best"), ("2", "he traded it for a bad bishop.", "bad")],
    "almost always, this pawn.": [(0, "then the score was even.", "even"), ("2", "nearly all his life, he opened with this pawn.", "this")],
}
MARKS = {                                               # and a square that lights up in a long sentence without a move: (second, square)
    "the champion clapped too.": (1.9, "h8"),           # the king that could not be saved
}
