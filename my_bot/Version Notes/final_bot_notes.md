# Final Bot Notes (v12) — Complete Architecture, Logic & Viva Study Guide

This document is a complete technical breakdown of our final **Chessbot League 2026** engine (`my_bot/bot.py`, v12). It is written both as a comprehensive README and as a study guide to explain every design choice, algorithm, and optimization clearly during a viva or presentation.

---

## 1. High-Level Overview

Our bot is a **single-file, pure Python 3.11 + `python-chess`** engine designed for **Chess960** and **variant-safe** play under strict per-move time and memory limits.

### How We Got Here (The Evolution Story)
If asked how the bot was built, the progression is straightforward and honest:
1. **v1–v7 (Foundations):** Iterative deepening, alpha-beta negamax, quiescence search, piece-square tables, MVV-LVA + killers/history move ordering, and trimming expensive `python-chess` calls.
2. **v8–v11 (Core Search Pruning):** Added a transposition table (v8), null-move pruning (v9), Principal Variation Search + Late-Move Reductions (v10), and delta/losing-capture pruning in quiescence (v11).
3. **v12 (Final Integration):** Benchmarking v11 revealed two ceilings: a **~3.4 ply depth ceiling** (due to Python overhead and lack of forward pruning) and an **evaluation ceiling** (no mobility, pawn structure, threats, or endgame scaling). Studying an AI-generated reference engine showed us the exact missing concepts. We integrated all of them into our v11 codebase structure—keeping our naming conventions, backward-compatible signatures, and `USE_*` ablation switches—to create v12.

### The Core Loop (Big Picture)
Every time `get_move(board, time_limit)` is called:
```text
get_move()
  ├── Detect standard vs variant board (FAST_RULES)
  ├── Set hard time deadline & decay history tables (>> 2)
  ├── Populate repetition table (PATH_COUNTS) from game history
  └── Iterative Deepening (depth = 1, 2, 3, ...)
        ├── Soft time check (stops early if move is stable)
        ├── Aspiration Window (narrow alpha-beta window at depth >= 4)
        └── search_root()
              └── negamax()  <──>  TT / Forward Pruning / NMP / ProbCut / Singular / PVS / LMR
                    └── quiesce()  <──>  TT / In-check evasions / Delta + SEE pruning
                          └── evaluate()  <──>  EVAL_CACHE / PAWN_CACHE / Bitboard scoring
```

---

## 2. Speed, Memory & Data Structures

Python is much slower than C++, so **how** we store and look up data matters as much as the chess algorithms themselves.

### A. Fixed-Size O(1) Caches (Bounded RAM, Zero Spikes)
In v8–v11, `TT` was a Python `dict` that grew until `300,000` entries and then called `TT.clear()`, causing memory spikes and sudden loss of search knowledge.
In v12, we use **power-of-two fixed-size lists** indexed by bitmasking (`hash(key) & MASK`):
- **`TT` (`65,536` slots):** Stores `(tt_key, depth, flag, score, best_move, SEARCH_GEN)`.
- **`EVAL_CACHE` (`32,768` slots):** Caches static evaluation by `(piece_bitboards, white_occ, castling_bits)`.
- **`PAWN_CACHE` (`8,192` slots):** Caches pawn structure evaluation by `(white_pawns, black_pawns)`. Because pawns move rarely, this has a very high hit rate.

**Replacement Policy (`SEARCH_GEN`):** Instead of clearing the TT between moves, we increment `SEARCH_GEN += 1` at the start of each `get_move`. An entry is overwritten if the slot is empty, from an older move (`old[5] < SEARCH_GEN`), or if the new search is deeper.

### B. Packed `(mg, eg)` Arithmetic (`pack_score`)
Instead of tracking two separate variables `mg` and `eg` in every loop, we pack both into a single Python integer:
$$\text{packed} = (\text{eg} \ll 18) + \text{mg}$$
Adding two packed scores adds both middlegame and endgame components in **one CPU operation**. At the end of `evaluate()`, we unpack them once:
```python
eg_base = (total + PACK_HALF) >> PACK_SHIFT
mg = total - (eg_base << PACK_SHIFT)
```

### C. Direct Bitboards & Low-Overhead Checks
- **No `board.pieces_mask()` or `board.piece_type_at()` in hot loops:** We read `board.pawns`, `board.knights`, etc. directly and extract squares with LSB bit-tricks (`lsb = bb & -bb; sq = lsb.bit_length() - 1; bb ^= lsb`).
- **O(1) Repetition Detection (`PATH_COUNTS`):** `board.is_repetition(2)` is slow in `python-chess`. We maintain a dictionary `PATH_COUNTS[pkey]` of reversible positions along the current search path. If a position has count `>= 1`, it's an immediate draw (`0`).
- **Batched Clock Checks:** Calling `time.perf_counter()` at every node wastes time. We only check the clock every 16 nodes (`if (NODES & 15) == 0`).

---

## 3. Evaluation Function (`evaluate`)

Our evaluation is **tapered**: it computes a middlegame score (`mg`) and an endgame score (`eg`), then blends them smoothly using `phase` (0 to 24, where Knight/Bishop = 1, Rook = 2, Queen = 4):
$$\text{score} = \frac{\text{mg} \times \text{phase} + \text{eg} \times (24 - \text{phase})}{24}$$
Finally, it flips the sign for Black, applies **50-move draw decay** when `halfmove_clock >= 40`, and adds a **+12 cp tempo bonus** for the side to move.

### Evaluation Components
1. **Material + PeSTO Piece-Square Tables (`PST_WHITE`, `PST_BLACK`):**
   - Separate MG and EG material values and 64-square positional tables for all 6 piece types.
   - Pawns use **byte-indexed rank lookup tables (`PAWN_RANK_WHITE/BLACK`)**, scoring an entire rank of up to 8 pawns in a single array lookup.
2. **Pawn Structure (`evaluate_pawns`):**
   - **Center control:** Pawns attacking `d4, e4, d5, e5`.
   - **Doubled pawns** (penalty), **Isolated pawns** (penalty — no friendly pawns on adjacent files), **Backward pawns** (penalty — stop square controlled by enemy pawns and no friendly pawn can support it).
   - **Protected pawns** and **Phalanx pawns** (side-by-side pawns, bonus).
   - **Passed pawns** and **Connected passers**, plus open/semi-open file bitmasks reused later.
3. **Piece Activity & Mobility:**
   - Uses `python-chess`'s precomputed sliding attack tables (`DIAG_ATT`, `FILE_ATT`, `RANK_ATT`) to count **safe target squares** (squares not occupied by friendly pieces and not attacked by enemy pawns).
   - Scores mobility via **non-linear lookup tables** (`MOBILITY_KNIGHT`, `MOBILITY_BISHOP`, `MOBILITY_ROOK`, `MOBILITY_QUEEN`) so trapped pieces are heavily penalized while extra squares have diminishing returns.
   - **Outposts:** Knights/bishops on ranks 4–6 (3–5 for Black) supported by a friendly pawn and unattackable by enemy pawns.
   - **Bishop Pair** bonus; **Bad Bishop** penalty (single bishop with many friendly pawns on its own square colour).
   - **Rooks:** Open file, semi-open file, 7th rank (when enemy king is on 8th or pawns on 7th), and connected rooks.
   - **Pawn-count imbalance:** Knights gain value in closed positions (many pawns); rooks gain value in open positions (few pawns).
4. **Tactical Threats:**
   - Bonus when our pawns attack enemy minors/rooks/queens, or minors attack rooks/queens, or rooks attack queens.
   - **Hanging pieces:** Bonus for enemy non-pawn pieces attacked by us and completely undefended by the opponent.
5. **Passed Pawns (Dynamic):**
   - Rank-based bonus, halved if blockaded by an enemy piece, boosted if the path ahead is clear and unattacked.
   - **Rook behind passer** bonus (or penalty if enemy rook is behind it).
   - **King proximity** in endgames (friendly king close, enemy king far).
   - **Rule of the Square:** If the opponent has no non-pawn pieces and their king cannot catch the pawn before promotion, award a huge unstoppable-passer bonus (`440 + r * 35`).
6. **King Safety (Middlegame, `phase >= 7`):**
   - **Pawn shield:** Near (1 rank ahead) and far (2 ranks ahead) friendly pawns on the 3 files in front of the king (edge-clamped for Chess960 corner kings).
   - **Open/semi-open files near the king:** Penalty, plus extra attacker weight if enemy pieces are already targeting the king zone.
   - **Opposite-side castling pawn storms:** Penalty when enemy pawns advance on ranks 3–4 (or 5–6) toward our king.
   - **Quadratic King Danger (`KING_DANGER`):** When 2 or more enemy pieces attack the king's zone (weights: Knight/Bishop = 2, Rook = 3, Queen = 5), danger scales quadratically ($1.45 \times w^2$), halved if the attacker has no queen.
7. **Endgame Scaling & Mop-Up (`phase <= 6`):**
   - **Insufficient/drawish material:** Pawnless single-minor or two-knight endgames are scaled down toward 0.
   - **Wrong-coloured bishop + rook-pawn fortress:** Scaled down by `>> 3` if the defending king sits in the safe corner.
   - **Opposite-coloured bishops:** Scaled down to `52%` (pure) or `76%` (with equal rooks).
   - **Mop-up:** When winning by $\ge 250$ cp, push the losing king to the edge (or the bishop's corner in KBN vs K) and bring the winning king closer.

---

## 4. Move Ordering & History Heuristics (`ordered_moves`)

Alpha-beta pruning only reaches its theoretical speed if the **best move is searched first**. Our ordering hierarchy is:

1. **TT Move (`10,000,000`):** The best move remembered from the Transposition Table.
2. **Good Captures & Queen Promotions (`2,000,000+`):** Queen promotions or captures where `victim >= attacker`, ordered by MVV-LVA + Capture History.
3. **Equal/Winning SEE Captures (`1,900,000+`):** Captures where `victim < attacker` (e.g., QxP) that still pass `see_ge(board, move, 0)`.
4. **Killer Moves (`950,000` and `850,000`):** The 2 most recent quiet moves that caused a beta cutoff at the same ply.
5. **Countermove (`750,000`):** The quiet move that previously refuted the opponent's exact last `(piece_type, to_square)` move.
6. **Quiet History (`h_score`):** Sum of three tables:
   - `HISTORY[turn][from_sq * 64 + to_sq]`
   - `PIECE_HISTORY[turn][piece_type * 64 + to_sq]`
   - `CONT_HISTORY[prev_piece_to][piece_type * 64 + to_sq]` (1-ply continuation history)
7. **Losing Captures (`-500,000+`):** Captures that fail `see_ge(board, move, 0)` are pushed to the very end.

**Gravity Updates & Decay:**
- When a quiet move causes a beta cutoff, it gets a positive bonus `min(450, depth * depth * 12)` and **all earlier quiet moves that failed to cut off get a penalty** (malus). The gravity formula `v + bonus - (v * bonus) // MAX_HIST` keeps scores smoothly bounded within `[-16384, +16384]`.
- Between moves in `get_move()`, history tables are **decayed (`x >> 2`)** instead of wiped, preserving useful move-ordering knowledge from the previous turn.

---

## 5. Search Engine (`negamax` & `quiesce`)

### A. Iterative Deepening & Aspiration Windows (`get_move`, `search_root`)
- Searches depth `1, 2, 3, ...` so we always have a valid best move if time runs out.
- **Aspiration Windows (`depth >= 4`):** Instead of searching `(-INF, +INF)`, we search a tight window `(best_score - 30, best_score + 30)`. If the score falls outside (fail-low or fail-high), we widen the window exponentially and re-search.
- **Volatility-Aware Time Management:**
  - Hard cap: `min(time_limit * 0.74, time_limit - 0.055)` (always leaves 55 ms for arena overhead).
  - Soft cap: Stops starting a new depth after **58%** of the budget if the best move and score are stable, or extends to **76%** if the best move just changed or the score dropped by `> 35` cp.

### B. Deferred Move Generation (TT Fast Path)
Generating and sorting all 35+ legal moves in Python is expensive. When a legal `tt_move` exists, we **search it immediately before calling `list(board.legal_moves)`**. If it causes a beta cutoff (which happens ~70%+ of the time at cut-nodes), we return immediately without ever generating the remaining moves.

### C. Pruning Techniques (Why v12 Searches Much Deeper)
All aggressive pruning is restricted to **non-PV nodes** and **not in check**:
- **Mate Distance Pruning:** Tightens `[alpha, beta]` to `[-MATE + ply, MATE - ply - 1]` so we never waste time searching for a slower mate.
- **Internal Iterative Reduction (IIR):** At `depth >= 4`, if there is no `tt_move`, reduce `depth -= 1` so we don't waste a full-depth search with poor move ordering.
- **Reverse Futility Pruning (RFP):** At `depth <= 4`, if `eval_score - margin * depth >= beta` (margin is `75` if improving, `92` otherwise), the position is so good we return `eval_score` immediately.
- **Razoring:** At `depth <= 2`, if `eval_score + 240 + 140 * (depth - 1) <= alpha`, drop straight into `quiesce()`.
- **Adaptive Null-Move Pruning (NMP):** At `depth >= 3`, if `eval_score >= beta` and we have non-pawn material (zugzwang guard), pass our turn (`chess.Move.null()`) and search at `depth - 1 - red`. If even after passing we beat `beta`, prune. At `depth >= 10`, we run a **verification search** to protect against deep zugzwangs.
- **ProbCut:** At `depth >= 5`, if a capture with high SEE beats `beta + 185` in both `quiesce` and a `depth - 4` search, cut off early.
- **Move-Loop Pruning:**
  - **Futility Pruning (`depth <= 3`):** Skip quiet moves when `eval_score + 125 * depth <= alpha`.
  - **Late Move Pruning (LMP, `depth <= 3`):** Skip quiet moves after `5 + 3 * depth^2` moves have been searched.
  - **SEE Pruning:** Skip bad quiet moves (`depth <= 2`) and losing captures (`depth <= 4`) that fail a depth-scaled SEE threshold.
  - *Safety:* Killers, countermoves, 7th-rank pawn pushes, and moves that `might_give_check()` are **never** forward-pruned.

### D. Extensions & Reductions
- **Check Extension:** `depth += 1` when in check (up to `EXT_LIMIT`).
- **Passed-Pawn Extension:** `depth += 1` when pushing a pawn to the 7th rank.
- **Singular Extensions + Multi-Cut (`depth >= 6`):** If the TT move looks much better than every other move (verified by searching all *other* moves at reduced depth with `excluded_move = tt_move`), extend it by `+1` ply. If another move also beats `s_beta >= beta`, trigger a **Multi-Cut** cutoff.
- **Principal Variation Search (PVS):** Only the first move gets a full `(alpha, beta)` window; subsequent moves are tested with a cheap null window `(alpha, alpha + 1)` and re-searched only if they beat `alpha`.
- **Logarithmic, History-Modulated LMR:** Late moves are reduced by `LMR_TABLE[depth][moves_searched]`, adjusted by `-1` on PV nodes, `-1` for killers/countermoves, `+1` if not improving, and `±1` based on history score.

### E. Quiescence Search (`quiesce`)
Solves the **horizon effect** by searching tactical captures until the position is quiet:
- Integrated with `TT` (avoids re-evaluating the same tactical leaf).
- **In-Check Evasions:** If `in_check` (up to `qply < 6`), standing pat is illegal—we generate and search all legal evasions so we never miss a checkmate at the horizon.
- **Quiet Queen Promotions:** Non-capturing pawn pushes to the 8th rank are included alongside captures.
- **Delta Pruning & Real SEE (`see_ge`):** Skips captures that cannot raise `stand_pat` to `alpha` (big delta `1060`, per-capture delta `185`), and skips losing captures (`victim < attacker` with `SEE < 0`).

---

## 6. Static Exchange Evaluation (`see_ge`) & Check Filter (`might_give_check`)

- **`see_ge(board, move, threshold)`:** Simulates the entire sequence of recaptures on `move.to_square` using bitboards without pushing moves onto the board. It always picks the least valuable attacker next and updates sliding attack rays when a piece is removed (catching **x-ray** attackers behind moved pieces).
- **`might_give_check(board, move, ek_sq)`:** A fast, conservative filter. It returns `True` if the moving piece attacks the enemy king from `to_sq` OR if `from_sq` lies on a queen ray to the enemy king (possible discovered check). It never has false negatives, guaranteeing we never prune a checking move.

---

## 7. Variant Safety (`FAST_RULES`)

For Round 3 rule variants, `get_move` inspects `type(board)`:
- On a standard `chess.Board` (Chess / Chess960), `FAST_RULES = True`.
- On any subclass (e.g., Three-Check, Crazyhouse, King of the Hill, or custom arena variants):
  - `FAST_RULES = False`: disables standard-only shortcuts (NMP, ProbCut, insufficient material, eval cache) and uses `board.is_variant_end()` / `board.outcome()` for terminal scores.
  - Automatically activates variant evaluation terms (`remaining_checks`, `pockets` material, and `CENTER_DIST` king bonus for King of the Hill).

---

## 8. Feature Switches (For Testing & Ablation)

At the top of `my_bot/bot.py`, every major search upgrade has a boolean switch:
```python
USE_NULL_MOVE = True
USE_PVS = True
USE_LMR = True
USE_QPRUNE = True
USE_FORWARD_PRUNE = True
USE_PROBCUT = True
USE_SINGULAR = True
USE_ASPIRATION = True
```
Flipping any switch to `False` lets you measure its exact node-count and Elo contribution using `fixed_depth.py` and `play_local.py`.

---

## 9. Viva Preparation — Likely Questions & Crisp Answers

**Q1: Why use fixed-size arrays for the TT instead of a Python `dict`?**
> A `dict` grows unboundedly until you clear it, which causes sudden memory spikes and wipes out useful search history mid-game. A power-of-two list (`65,536` slots) with bitmask indexing (`hash(key) & TT_MASK`) gives O(1) lookup, strictly bounded RAM, and smooth aging via `SEARCH_GEN`.

**Q2: What is the difference between Null-Move Pruning and Futility Pruning?**
> **Null-Move Pruning** asks: *"If I pass my turn and let the opponent move twice, am I still above beta?"*—it prunes **fail-high (cut) nodes** at `depth >= 3`. **Futility Pruning** asks: *"Near the leaves (`depth <= 3`), is my static eval so far below alpha that a quiet move can't possibly catch up?"*—it prunes **fail-low (all) nodes**.

**Q3: Why do you need a zugzwang guard in Null-Move Pruning?**
> Null-move assumes passing is always worse than making your best move. In pawn endgames, **zugzwang** breaks that assumption (every legal move worsens your position). We guard against it in two ways: disabling NMP when the side to move has only king + pawns, and running a verification search at `depth >= 10`.

**Q4: How does your Static Exchange Evaluation (`see_ge`) improve on MVV-LVA?**
> MVV-LVA only looks at the first capture (`victim - attacker`). It thinks `QxP` is bad even if the pawn is undefended, and `NxN` is equal even if the square is defended twice. `see_ge` simulates the entire recapture chain on the target square—including x-ray pieces behind the attackers—without modifying the board.

**Q5: Why pack middlegame and endgame scores into a single integer?**
> In Python, loop overhead is expensive. Packing `(eg << 18) + mg` lets us accumulate both middlegame and endgame weights in a single addition across every piece, pawn, and mobility lookup, and unpack just once at the end of `evaluate()`.

**Q6: How do you guarantee the bot never times out in the arena?**
> Three layers: (1) a hard deadline capped at `min(74% of time_limit, time_limit - 55ms)`, (2) a soft deadline that stops starting new depths at 58% (or 76% if the position is volatile), and (3) raising `SearchTimeout` inside `negamax` and `quiesce` every 16 nodes, which unwinds the board stack cleanly and returns the best completed move.

**Q7: How does the bot handle Round 3 rule variants?**
> `get_move` checks `type(board) is chess.Board`. For any custom/variant board, `FAST_RULES` turns `False`, disabling standard-chess assumptions, checking `is_variant_end()` / `outcome()`, and enabling variant-specific evaluation terms (remaining checks, pockets, or center-king bonus).