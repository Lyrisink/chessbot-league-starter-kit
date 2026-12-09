# v8: transposition table (TT)

**File:** `bot.py` (identical to `bot_v7.py`; that backup already contained the TT)

## Idea
The same position can be reached by different move orders (a *transposition*). A TT remembers what we already learned about a position (depth searched, score, best move), so we reuse it instead of searching again. The stored best move is also tried first in later searches, which helps alpha-beta cut earlier.

## What we built
- `TT[key] = (depth, flag, score, best_move)`, with the key from `board._transposition_key()` (pieces, side to move, castling, en passant).
- **Flag** says what the score means: `EXACT` (true value), `LOWER` (at least this), `UPPER` (at most this). We only return early if the stored depth is at least the depth we need and the flag fits the current alpha/beta window.
- **Mate scores** are stored relative to the position, not the root (`score_to_tt` / `score_from_tt`), because the same position can appear at different plies.
- **Replacement:** never overwrite a deeper entry with a shallower one; the table is cleared if it passes 300,000 entries (memory cap).
- TT move is searched first in `ordered_moves`.
- Standard boards only (`FAST_RULES`). Non-standard boards skip the TT, because we cannot be sure the key captures everything a rule variant cares about.
- The TT is **not** wiped between moves of one game; positions from the last search are often still useful.

## How we tested it (and what went wrong on the way)
1. First comparison v7 vs v8 showed identical node counts. Cause: **both files already contained a TT**, so we were comparing TT against TT.
2. `fixed_depth.py` at depth 4, TT off vs on, on the real files:

| | Nodes |
|---|---|
| TT off | 183,721 |
| TT on | 129,493 |

That is about **30% fewer nodes** for the same result, and a similar saving in time.

3. At 0.25 s per move the average completed depth stayed at **3.50** (nodes per second ~41k, same as v7). The saved nodes are too few to buy a whole extra ply at this depth.
4. A 40-game match vs the earlier version ended 19.5-20.5, but that was TT vs TT, so it says nothing about the TT itself.

## What we learned
- Always check that the two things you compare really differ. We lost time to the mix-up.
- A fixed-depth node count is the cleanest way to test a search optimisation; match results at 20-40 games are too noisy.
- The TT helps more when the search is deeper, so pruning (null-move, LMR) should make it worth more.

## Known limits / next step
Still stuck against stockfish1500 (about 4.5-5.5 in our test). We used an AI-built reference bot to find which ideas we were missing (see the v9 notes), starting with null-move pruning.
