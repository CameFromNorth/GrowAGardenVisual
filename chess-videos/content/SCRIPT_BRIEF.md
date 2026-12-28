# Script-writer brief (read fully before starting)

You write and produce finished Turkish chess Shorts (1080x1920) with the existing engine in
`/home/user/GrowAGardenVisual/chess-videos`. One JSON script per video → rendered mp4. The owner wants
videos that look and feel like a reference Short they like; quality matters more than speed. Nobody is
available for questions — decide and keep going.

## Read first
1. `README.md` (engine schema, timing rules, caption rules, pronunciation guide, tools). The README is the
   source of truth for the schema — if it disagrees with anything here, follow the README.
2. `scripts/00-demo.json` (working example).
3. Reference style: `ref/sheet_01.jpg`, `ref/sheet_02.jpg`, `ref/sheet_03.jpg` (one frame per 3 s of the
   reference video, with its captions) and `ref/f13.png`. Study how the reference tells its story.
4. Your items in `content/plan.json` (machine-verified positions, main line, side lines, engine verdicts,
   `aha`, `think_moment_ply`) and their prose in `content/plan.md`.

## The format (what makes the reference work)
- Narrator = the avatar, speaking as "biz" (we are the side at the bottom of the board), warm, confident,
  slightly playful teacher. Short spoken sentences. One idea per beat; a new beat every ~2–4 s.
- Beat 1 (first second) = the HOOK: state the tension and ask the question (use/refine `hook_tr`). The
  board already shows the position; draw arrows for the threats you mention.
- Build-up: walk the line move by move. Show WHY: tempting tries that fail ("… oynarsak, …"), the
  opponent's best defence ("İşte bu yüzden siyah … oynuyor"), red arrows for threats, orange/yellow arrows
  for ideas, red squares for squares a king cannot enter, badges on key moves ("!" great, "!!" brilliant
  for the star move only, "??" for the blunder in a failed try, "#" mate). Use `set_position` to return
  to the main position after a side line ("Geri dönelim.").
- Before the star move: a "pause and think" beat ("PEKİ ŞİMDİ NE YAPARSIN?" / "Düşün…") followed by a
  3-second countdown beat. Exactly one countdown per video.
- PAYOFF last: the final move/mate/drawn or winning position that answers the hook question, then ONE
  closing line with the takeaway (the `aha`), happy expression. End right there (no "like/subscribe"
  begging; a single short question to the viewer is fine if it is natural). Total 55–110 s
  (traps and mating patterns 45–80 s; rich studies / famous games up to ~130 s). Never pad.
- Opening traps: begin from the initial position (or a few moves before the plan's start FEN) and blitz
  through the opening moves quickly (several moves per beat) so the viewer sees how the position arises,
  then slow down at the critical moment. Verify the move order reaches exactly the plan's start FEN.
- Famous games: one sentence of story (who, when, where) — only facts given in the plan's `source`.

## Chess accuracy (hard rules)
- Use only positions/lines/claims from the plan. Anything extra you want to show (an additional side
  line, a threat you mention, "X loses to Y") must be verified by you with python-chess + Stockfish
  (`vendor/sf`, `.venv/bin/python`, use Threads=1 — the machine is shared) before it goes in the script.
- Wording cautions from the researcher — obey them:
  - Never say "tek hamle / the only move" unless the plan says the key move is unique.
  - saavedra: c8=V? only draws (pat); c8=K! wins at once — do not call it the only win. Black's …Rd4 is a
    trick try, narrate it as such.
  - lucena-kopru, marshall-qg3, philidor-mirasi: teach the method/idea; other moves also win.
  - opera-oyunu, yuzyilin-oyunu, torre-degirmen, lasker-thomas: opponent moves were sometimes not the best
    defence — narrate as "oyunda …" (in the game), not as forced. Opera is not "mate in N" from the start.
  - torre-degirmen ends in a winning ending a pawn up (not mate); the 19-ply line may be trimmed — but any
    trimmed version must still be the real game sequence.
  - boden-mati (Schulder–Boden 1853) and legal-tuzagi (Légal–Saint Brie 1750): attribution is "geleneksel
    olarak … atfedilir"-level; keep historical claims minimal.
  - Opening traps: the punchline depends on the opponent's natural-looking mistake — say that it is a
    trap ("rakip … oynarsa"), not a forced win from move one.
- Describe what is on the board truthfully: if you say "at çatal atıyor", "açmaz", "çifte şah", "pat",
  check it is literally true in that position.

## Turkish language rules
- Terms: Şah, Vezir, Kale, Fil, At, piyon; şah çekmek, mat, pat, rok (kısa/uzun rok), terfi / vezir
  çıkmak, açmaz, çatal, açarak şah, çifte şah, feda, tempo, opozisyon, zugzwang, beraberlik, tehdit.
- Caption notation uses Turkish piece letters: Ş V K F A (e.g. "Kd5!", "Şb4", "Vxf7+", "c8=K!", "O-O").
  Captions are UPPERCASE with correct Turkish casing (i→İ, ı→I) EXCEPT notation tokens and their
  suffixes, exactly like the reference ("Kxa5 DEDİYSEN, O KADAR KOLAY DEĞİL.", "KALEYLE a6'daki PİYONU
  ALIP"). Keep captions short (aim ≤ 45 characters, max 3 lines); a caption may be a tightened version
  of the spoken sentence.
- `say` = natural spoken Turkish with notation spelled out per the README pronunciation guide. Proper
  names: write them the way a Turkish TTS will read them correctly (e.g. "Morfi", "Fişer", "Legal",
  "Marşıl") in `say`, normal spelling in captions.
- Flawless grammar, natural idiom — reread every line as a native speaker would hear it.

## Metadata
Fill `title` (≤ 60 chars, curiosity-driven, Turkish), `description` (2–3 sentences + the lesson),
`hashtags` (8–12, mix of #satranç #chess #shorts + topical). Put 3 alternative hook lines (for A/B
"trial" versions) and which of entertainment/education/emotion the video delivers in `notes`.

## Production loop for EACH video (id = `NN-slug`, given in your assignment)
1. Write `scripts/NN-slug.json`.
2. `.venv/bin/python tools/validate.py scripts/NN-slug.json` → fix until 0 errors, 0 warnings.
3. `nice -n 5 .venv/bin/python tools/render.py scripts/NN-slug.json --draft` then
   `tools/contact_sheet.py` on the result; READ the sheet images. Check frame by frame: caption matches
   what the board shows at that moment; arrows/highlights point at the right squares; badges on the right
   moves; nothing stale left on the board after a jump; orientation correct; text not clipped; pacing
   (no beat where nothing happens for > 5 s; no wall of text).
4. If `tools/asr_check.py` exists (it is being added), run it and reword lines it flags as badly
   pronounced (re-check after rewording). If it does not exist yet, skip and mention it in your report.
5. Final render (no `--draft`): `nice -n 5 .venv/bin/python tools/render.py scripts/NN-slug.json` →
   `out/NN-slug.mp4`; contact sheet; read it again; verify with ffprobe that audio and video durations match.
6. Fix and repeat until you would be proud to publish it.

## Rules of the road
- The engine is being polished by another agent at the same time (avatar art, hard cuts, new tools). Do
  NOT edit anything under `engine/`, `tools/`, `assets/`, `README.md`. If a tool crashes inside engine code,
  wait 3–5 minutes and retry (it may be mid-edit); if it still fails after 3 tries, report the traceback.
  If you believe the engine has a real bug or lacks something you need, describe it precisely in your final
  report instead of patching it.
- Other writers are rendering concurrently on the same 4 cores: render one video at a time, always with
  `nice`, and only touch your own `scripts/NN-*.json` and `out/NN-*` files. Scratch files go in
  `build/scratch-<your first id>/`.
- Do NOT git commit or push.

## Final report (concise)
Per video: id, duration, beats count, one-line summary of the story arc, anything you verified beyond the
plan, any ASR-flagged lines you could not fix, and any doubts about quality. Plus a list of engine
issues/wishes if any.
