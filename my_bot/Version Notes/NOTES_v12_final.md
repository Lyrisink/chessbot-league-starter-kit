# v12: full search, evaluation, and cache upgrade (final)

## Why we did it
By v11 we had built the core alpha-beta stack step by step (tapered PSTs, move ordering, TT, null-move pruning, PVS, LMR, and quiescence pruning), but our benchmarks exposed two clear ceilings:
1. **Search depth ceiling (~3.4 plies at 0.25 s):** Python overhead (dict TT, per-node clock checks, `is_repetition`, generating all legal moves before testing the TT move) and the lack of forward pruning near the leaves kept the search too shallow.
2. **Evaluation ceiling:** v11 only scored material, single-phase piece-square tables, minor development, and a basic king pawn shield — it had no mobility, pawn structure, tactical threats, passed-pawn logic, or endgame scaling.

With submission approaching, instead of stretching the remaining upgrades across 6–7 small versions, we studied the Gemini reference bot, mapped out every major missing concept, and integrated them into our v11 architecture in one clean version jump.

## What we built (grouped into 4 pillars)

### 1. Speed and bounded memory
- **Fixed-size O(1) caches:** Replaced the growing Python dict TT (which had to be cleared periodically) with fixed-size power-of-two lists for the transposition table (`65,536` entries), evaluation cache (`32,768`), and pawn-structure cache (`8,192`), using `SEARCH_GEN` aging instead of wiping memory.
- **Packed `(mg, eg)` scores:** Middlegame and endgame weights are packed into a single integer (`pack_score`), cutting evaluation arithmetic in half.
- **Direct bitboard evaluation & fast clocks:** Switched from `pieces_mask`/`piece_type_at` loops to direct bitboard LSB extraction and byte-indexed pawn-rank tables; replaced `board.is_repetition(2)` with an O(1) `PATH_COUNTS` dictionary; check `time.perf_counter()` every 16 nodes instead of every node.

### 2. Tapered evaluation and endgame knowledge
- **PeSTO-calibrated MG/EG tables:** Separate middlegame and endgame material values and PSTs for every piece type.
- **Cached pawn structure (`evaluate_pawns`):** Center control, doubled, isolated, backward, protected, phalanx, and connected passed pawns, plus open/semi-open file masks.
- **Piece activity and tactical threats:** Non-linear safe-square mobility tables, knight/bishop outposts, bishop pair / bad bishop, open/semi-open/7th-rank/connected rooks, pawn-count imbalances, pawn attacks on pieces, and hanging-piece detection.
- **Chess960-ready king safety:** Near/far pawn shield, open/semi-open files near the king, opposite-side castling pawn storms, castling-rights awareness, and a quadratic king-zone attacker danger table.
- **Passed pawns & endgame scaling:** Blockade penalties, clear-path bonuses, rook-behind-passer, Rule of the Square (unstoppable passers), opposite-coloured bishop and wrong-bishop corner-fortress scaling, KBN-vs-K / mop-up terms, and 50-move draw decay.
- **Variant safety:** Keeps our `FAST_RULES` fallback for non-standard boards and adds lightweight eval hooks for Three-Check, Crazyhouse pockets, and King of the Hill.

### 3. Deeper, sharper search
- **Deferred move generation (TT fast path):** When a legal TT move exists, we search it *before* generating and sorting all legal moves; on a beta cutoff we skip move generation completely.
- **Real Static Exchange Evaluation (`see_ge`) + fast check filter (`might_give_check`):** Replaces v11's `attackers_mask` SEE-lite with a full swap loop (including x-ray recaptures) and ensures pruning never skips checking moves.
- **Forward pruning (non-PV, not in check):** Reverse Futility Pruning (`depth <= 4`), Razoring (`depth <= 2`), Futility Pruning (`depth <= 3`), Late Move Pruning (`5 + 3*d^2`), and SEE pruning for bad quiet moves and losing captures.
- **Stronger pruning & extensions:** Adaptive null-move pruning with a verification search at `depth >= 10` (zugzwang guard), ProbCut (`depth >= 5`), Singular Extensions + Multi-Cut (`depth >= 6`), Internal Iterative Reduction (when no TT move exists), and 7th-rank passed-pawn extensions.
- **Upgraded quiescence & LMR:** Quiescence now uses the TT, resolves in-check evasions legally (instead of standing pat in check), includes quiet queen promotions, and prunes with delta + real SEE. LMR uses a precomputed logarithmic table adjusted by PV, killers/countermove, `improving` flag, and history score.

### 4. Move ordering and time management
- **Richer history heuristics:** Added piece-to history, 1-ply continuation history, capture history, and the countermove heuristic, all updated with gravity (rewarding the cutoff move and penalising earlier failed moves) and decayed (`>> 2`) across turns rather than wiped.
- **Aspiration windows & adaptive time:** Searches narrow windows (`±30` cp) from depth 4 onward, widening on fail-low/fail-high. A volatility-aware soft time cutoff (`58%` normally, `76%` if the best move changed or score dropped) pairs with an arena-safe hard cap (`min(74%, time_limit - 55ms)`).

## Keeping our own structure
- Preserved our v1–v11 file layout, naming conventions (`FAST_RULES`, `DEADLINE`, `MAX_DEPTH`, `EXACT/LOWER/UPPER`, `negamax`, `quiesce`, `evaluate`), and backward-compatible function signatures so all our testing scripts work out of the box.
- Added `USE_*` switches at the top (`USE_NULL_MOVE`, `USE_PVS`, `USE_LMR`, `USE_QPRUNE`, `USE_FORWARD_PRUNE`, `USE_PROBCUT`, `USE_SINGULAR`, `USE_ASPIRATION`) so every upgrade can be toggled and verified independently.

## Results (measured on our laptop, 0.25 s/move)
| Test | Result |
|---|---|
| `benchmark.py` (14 positions, 0.25 s) | **4.93** avg depth (min 4, max 6), **27,540** nodes/s, slowest move **187 ms** |
| `fixed_depth.py --depth 5` vs `bot_v11_qsearch.py` | **64,457** nodes vs 247,636 (**26%** nodes, **39%** time: 2.5 s vs 6.5 s) |
| `mem_check.py` (150 plies) | **8.1 MB** peak (65,536 fixed TT entries; ~58 MB total vs 256 MB limit) |
| 40-game Chess960 match vs `bot_v11_qsearch.py` | **36.5 – 3.5** (+35 =3 -2, **91.25%**, ~+407 Elo; max move 199 ms) |
| Match vs reference bot (`bot_gem2.py`) / Stockfish | _optional: add if run_ |

## What we learned
- Moving from v11 to v12 shows how search, evaluation, and Python-level speed compound together: forward pruning and deferred move generation buy extra plies, while cached bitboard evaluation and SEE make each ply both faster and much more accurate.
- Keeping explicit feature switches and clean section boundaries makes even a full-featured engine easy to debug, benchmark, and explain.

## How this version was made
We studied the AI reference bot from our earlier baseline experiment, identified the missing search, evaluation, and caching concepts compared to our v11 engine, and rewrote the integration cleanly into our v11 architecture with AI assistance so every mechanism follows our codebase style and can be tested and explained clearly.