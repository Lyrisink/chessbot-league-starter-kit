# Team name: Gae
**Members:** Piyush Gotekar (25B0070), Sasmit Srivastava (25B0040)

## Our approach

**Evaluation.** Every term has a middlegame and an endgame value, packed into one integer and blended by how much material is left on the board (a tapered evaluation). It scores material, piece-square tables (PeSTO-style), piece mobility, pawn structure (doubled, isolated, backward, protected and passed pawns), king safety (pawn shield, open files near the king, enemy pieces attacking the king zone), rooks on open files and the 7th rank, the bishop pair, outposts, hanging pieces and pawn threats, plus a few endgame rules (drawish endings, driving the enemy king to the edge). Pawn-structure scores and whole-position scores are cached.

**Search.** Iterative-deepening negamax with alpha-beta, principal-variation search and aspiration windows. Quiescence search at the leaves (captures and promotions, pruned with delta pruning and static exchange evaluation). A fixed-size transposition table, null-move pruning, late-move reductions, futility-style pruning, ProbCut, and check, singular and passed-pawn extensions. Moves are tried in this order: transposition-table move, winning captures (SEE / MVV-LVA), killers, counter-move, then history tables.

**Time.** Each move gets min(74% of `time_limit`, `time_limit` - 55 ms). We stop starting a new depth once 58% of that budget is used (76% if the best move or score just changed), and a deadline exception stops a depth that runs over, so the bot always plays the best move found so far. A position with one legal move is answered instantly.

**Rules.** All rules come from python-chess and nothing is hard-coded to standard chess, so Chess960 works and rule-variant boards are detected automatically. Repetitions in the game history are counted so the search recognises draws.

## How we got here, step by step

We did not start with a strong bot. We built it one idea at a time, and after every step we measured it (nodes per second, nodes needed to reach a fixed depth, and 20 to 40 games against the previous version at 0.25 s per move) before deciding to keep it. Stockfish was used only as a local sparring partner and is not part of the submission.

1. **Negamax with alpha-beta, material only, captures tried first.** Our first bot that actually searched: it looked a few moves ahead instead of playing the move that looked best right now.
2. **Iterative deepening with a timer.** Search depth 1, 2, 3 ... and stop at about 70% of the time limit, always keeping the best move so far, so a move is always ready in time. It reached depth 3 to 4 at 0.25 s and scored 3-1 against the house level 1 bot.
3. **Piece-square tables and better capture ordering** (a separate king table for the endgame, blended by game phase). 4-0 against level 1, 6-0 against level 2, 7.5-2.5 against step 2.
4. **Quiescence search and repetition awareness.** At the end of the search the bot now keeps looking at captures, so it stops giving away pieces at the horizon, and it recognises draws by repetition. 20-0 against step 3, 6-0 against level 2.
5. **Practice against Stockfish.** We beat its weakest setting 6.5-3.5, but were behind its 1320 and 1500 settings (4-6 and 4.5-5.5). Some of the games we lost were quick mates, which showed us what the evaluation was missing: king safety and piece development.
6. **Profiling, then a bitboard evaluation.** The profiler said the evaluation took 56% of the time, so we rewrote it with bitboards (13-7 against the version before). We checked the new evaluation gave the same scores as the old one on 2,400 positions, then added development and king pawn-shield terms.
7. **Killer and history move ordering, and check extensions.** We also wrote a benchmark script to measure nodes per second and depth reached, so every later change could be judged by numbers instead of feel (baseline about 35,000 nodes/s, average depth 3.3).
8. **Cheaper nodes.** Profiling showed the game-over checks at every node were costing about 16% of the time. Cutting them raised speed to about 42,000 nodes/s and average depth to 3.5, and the new version beat the old one 11-9.
9. **Transposition table.** About 30% fewer nodes to reach the same depth (183,721 down to 129,493 at depth 4).
10. **Null-move pruning.** 89% and 81% of the previous node counts at depths 4 and 5, with the same moves chosen. 20.5-19.5 in 40 games.
11. **Principal-variation search and late-move reductions.** At depth 5 the search needed 49% of the previous nodes (247,636 against 503,715) and 59% of the time. 22.5-17.5 in 40 games.
12. **Leaner quiescence search.** Delta pruning and skipping clearly losing captures cut quiescence calls to about 70% of before.
13. **Final version: learning from a stronger AI-written bot.** Once our own bot had reached this point, we asked an AI (Gemini) to write a strong bot from the problem statement. We did not submit it as it was. We read it technique by technique, picked out the ideas our bot did not have yet, and merged them into our own code to make the final version. The new pieces were: a richer evaluation (mobility, pawn structure, threats, king safety, endgame knowledge), real static exchange evaluation, ProbCut, singular extensions, forward pruning (reverse futility, razoring, futility, late-move pruning), counter-move and continuation history, aspiration windows, and fixed-size caches for the transposition table, evaluation and pawn structure. The main search techniques (null-move, PVS, LMR, quiescence pruning, forward pruning, ProbCut, singular extensions, aspiration windows) each sit behind a `USE_...` switch at the top of `bot.py`, so we could switch them off one at a time and test what each was worth.

## AI tools used

- **Claude-Sonnet 5.5 (Anthropic)**: our tutor and pair programmer for steps 1 to 12. It explained each technique before we added it, drafted the code for most steps, wrote the benchmark, profiling and fixed-depth test scripts, and helped us read the results. We ran every test ourselves and decided what to keep.
- **Gemini-Neon-4 (Google)**: wrote the stronger reference bot described in step 13. We used it as study material to learn techniques we did not know, and built the final version from our own code plus those ideas.
- **Chess Programming Wiki** (not an AI tool): the source for the techniques above. The piece-square values are PeSTO-style, which are publicly published tables.

We used AI heavily, and we want to be clear about that. What we got out of it was learning: we went from a bot that only counted material to one that uses most of the standard techniques in modern engines, and we have been working through why each one is there.