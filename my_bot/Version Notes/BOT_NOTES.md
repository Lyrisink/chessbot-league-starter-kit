# Complete Architecture & Line-by-Line Guide to `bot.py` (v12)

This document is a complete, from-scratch explanation of `bot.py`—a tournament-grade classical chess engine written in pure Python on top of the `python-chess` library. It assumes **basic Python knowledge** and **zero prior knowledge of chess engines**.

---

## Table of Contents

1. [Zero-Prior-Knowledge Primer: How a Chess Bot Thinks](#1-zero-prior-knowledge-primer-how-a-chess-bot-thinks)
2. [High-Level Bot Architecture](#2-high-level-bot-architecture)
3. [Section A: Imports, Constants, Table Sizes & Feature Switches](#3-section-a-imports-constants-table-sizes--feature-switches)
4. [Section B: Bit-Packed Scores (`pack_score`)](#4-section-b-bit-packed-scores-pack_score)
5. [Section C: Bitboard Constants & Precomputed Tables (`build_bitboard_tables`)](#5-section-c-bitboard-constants--precomputed-tables-build_bitboard_tables)
6. [Section D: Evaluation Weights, Piece-Square Tables & `LMR_TABLE`](#6-section-d-evaluation-weights-piece-square-tables--lmr_table)
7. [Section E: Persistent Global Search State & Variant Flags](#7-section-e-persistent-global-search-state--variant-flags)
8. [Section F: Tactical & Utility Helpers (`piece_type_at_bb`, `see_ge`, `might_give_check`, `position_key`)](#8-section-f-tactical--utility-helpers)
9. [Section G: Cached Pawn Structure Evaluation (`evaluate_pawns`)](#9-section-g-cached-pawn-structure-evaluation-evaluate_pawns)
10. [Section H: Full Static Position Evaluation (`evaluate`)](#10-section-h-full-static-position-evaluation-evaluate)
11. [Section I: Move Ordering & History Learning (`record_*_cutoff`, `ordered_moves`)](#11-section-i-move-ordering--history-learning)
12. [Section J: Transposition Table Mate-Score Adjustment (`score_to_tt`, `score_from_tt`)](#12-section-j-transposition-table-mate-score-adjustment)
13. [Section K: Quiescence Search (`quiesce`)](#13-section-k-quiescence-search-quiesce)
14. [Section L: The Core Search Engine (`negamax`)](#14-section-l-the-core-search-engine-negamax)
15. [Section M: Root Search & Main Entry Point (`search_root`, `get_move`)](#15-section-m-root-search--main-entry-point-search_root-get_move)
16. [End-to-End Lifecycle of a Single Move](#16-end-to-end-lifecycle-of-a-single-move)

---

## 1. Zero-Prior-Knowledge Primer: How a Chess Bot Thinks

Before diving into the code, five core concepts explain how every classical chess engine works:

1. **Centipawns (The Scoreboard):** Chess engines score board positions as a single integer in **centipawns** (1/100th of a pawn).
   * `0` = dead equal.
   * `+100` = the current player is ahead by roughly 1 pawn.
   * `+300` = roughly a knight or bishop ahead.
   * `+900` = roughly a queen ahead.
   * `+30,000` = forced checkmate.
2. **The Two Halves of Any Chess Bot:**
   * **Evaluation (`evaluate`):** Looks at a *frozen* board snapshot (no future moves) and estimates who is winning based on material, piece placement, pawn structure, king safety, and threats.
   * **Search (`negamax` + `quiesce`):** Builds a "what-if" tree of future moves ("If I move here, they reply there, then I reply...") and uses the evaluator at the bottom of the tree to pick the move that leads to the best guaranteed outcome.
3. **Bitboards (How the Board is Stored):** Instead of an $8 \times 8$ Python list of strings (which is slow to loop over), `python-chess` represents the 64 squares of the board as a single **64-bit integer**.
   * Bit `0` is square `a1`, bit `1` is `b1`, ..., bit `7` is `h1`.
   * Bit `8` is `a2`, ..., and bit `63` is `h8`.
   * A `1` at bit $k$ means a piece is on square $k$; a `0` means it is not. Checking where White's knights attack Black's rooks becomes a single instant bitwise AND (`&`) instead of nested `for` loops.
4. **Alpha-Beta Pruning (Skipping Useless Branches):** If you already found a move that guarantees you `+200` points, and while analyzing a second move you notice the opponent has *one* reply that drops you to `-500`, you stop analyzing that second move immediately—you will never choose it anyway. The bot tracks a window $[\alpha, \beta]$ where:
   * **`alpha` ($\alpha$):** The best score *you* are already guaranteed.
   * **`beta` ($\beta$):** The best score your *opponent* will allow you to achieve.
   * Whenever $\alpha \ge \beta$, a **beta-cutoff** occurs and the rest of the branch is skipped.
5. **Ply vs. Depth:**
   * One half-move (just White moving, *or* just Black moving) is called a **ply**.
   * **`depth`** is how many plies *remain* to search downward.
   * **`ply`** is how many plies *far* we currently are from the starting root board.

---

## 2. High-Level Bot Architecture

When the game referee calls `get_move(board, time_limit)`, execution flows through four tightly coupled layers:

```text
  Referee calls: get_move(board, time_limit)
         │
         ▼
┌──────────────────────────────────────────────────────────────────────┐
│ LAYER 1: TIME & ITERATIVE DEEPENING CONTROLLER (get_move/search_root)│
│ • Calculates safe time deadline & detects standard vs variant rules  │
│ • Decays move-ordering memory from previous turn                     │
│ • Searches Depth 1, then Depth 2, Depth 3... until time runs out     │
│ • Uses narrow "Aspiration Windows" around the last depth's score     │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ calls for each root move
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│ LAYER 2: MAIN GAME-TREE SEARCH (negamax)                             │
│ • Checks draw rules (repetition, 50-move, insufficient material)     │
│ • Looks up position in Transposition Table (TT) to reuse past work   │
│ • Prunes hopeless/overwhelming branches early (RFP, Razor, NMP,      │
│   ProbCut, Futility, LMP, SEE pruning)                               │
│ • Searches best move first (Deferred TT move + ordered_moves)        │
│ • Searches unlikely late moves shallower (LMR) & re-searches if good │
│ • Saves results to TT & updates learning tables (Killers/History)    │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ when depth reaches 0
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│ LAYER 3: TACTICAL QUIESCENCE SEARCH (quiesce)                        │
│ • Doesn't stop mid-capture! Plays out captures/promotions/checks     │
│   until the board is "quiet" to avoid the Horizon Effect             │
│ • Uses Static Exchange Evaluation (see_ge) to skip losing captures   │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ at every quiet leaf position
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│ LAYER 4: TAPERED STATIC EVALUATOR (evaluate + evaluate_pawns)        │
│ • Checks EVAL_CACHE and PAWN_CACHE first                             │
│ • Scores Middlegame (MG) & Endgame (EG) simultaneously in 1 integer  │
│ • Evaluates: Material, PeSTO Piece-Square Tables, Mobility, Pawn     │
│   Structure, Outposts, Threats, Passed Pawns, King Safety, Endgames  │
│ • Blends MG and EG smoothly based on remaining pieces ("phase")      │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 3. Section A: Imports, Constants, Table Sizes & Feature Switches

### Imports
```python
import math
import time
from operator import itemgetter
import chess
```
* `math`: Used once at startup to compute logarithms for Late-Move Reductions (`LMR_TABLE`).
* `time`: Provides `time.perf_counter()` (a high-precision stopwatch) to enforce strict move deadlines.
* `itemgetter(0)`: Stored as `FIRST = itemgetter(0)`. This is a C-speed helper faster than writing `lambda x: x[0]` when sorting move lists.
* `chess`: The `python-chess` library handling legal move generation, board representation, and bitboard attack tables.

### Score, Depth, and Timing Constants
* `INF = 100_000`: Stands for $+\infty$ (a score larger than any real chess evaluation).
* `MATE = 30_000` and `MATE_BOUND = 29_000`: A checkmate on ply $p$ is scored as $\text{MATE} - p$. A mate in 2 plies (`29,998`) beats a mate in 4 plies (`29,996`), making the bot prefer *faster* checkmates. Any score beyond $\pm 29,000$ tells the bot that a forced mate has been found.
* `NO_EVAL = -999_999`: Sentinel value meaning "no static evaluation was computed at this ply" (for example, when in check).
* `MAX_DEPTH = 50` and `MAX_PLY = 64`: Hard caps on search depth so fixed arrays like `KILLERS` and `EVAL_STACK` have bounded size (`64`).
* `TIME_FRACTION = 0.74`, `TIME_MARGIN = 0.055`, `MIN_TIME_BUDGET = 0.015`: Safety guardrails so the bot never forfeits on time in an automated arena. It uses at most 74% of `time_limit`, always leaves at least 55 ms for Python overhead, and guarantees at least 15 ms to think.
* `DEADLINE = float("inf")`: Updated at the start of every move to the exact clock timestamp when the search must abort.

### Fixed-Size Cache Tables & Bitmask Indexing
* `EXACT, LOWER, UPPER = 0, 1, 2`: Flags stored in the Transposition Table (TT):
  * `EXACT (0)`: We searched the full window and know the exact true score.
  * `LOWER (1)`: The search caused a beta-cutoff ("fail-high"), meaning the true score is *at least* this high ($\ge \text{score}$).
  * `UPPER (2)`: No move improved alpha ("fail-low"), meaning the true score is *at most* this high ($\le \text{score}$).
* `TT_SIZE = 65_536` ($2^{16}$), `EVAL_CACHE_SIZE = 32_768` ($2^{15}$), `PAWN_CACHE_SIZE = 8_192` ($2^{13}$):
  * **Why powers of 2?** Instead of a Python `dict` (which grows forever until RAM runs out or causes pause spikes when cleared), the bot uses fixed-length Python lists. To turn any hash integer into a valid list index, it computes `hash(key) & TT_MASK` (where `TT_MASK = 65_535`, all `1`s in binary). That bitwise `&` acts like `% 65536` in a single CPU instruction.
* `MAX_HIST = 16_384`: Maximum ceiling for history-heuristic scores so they never overflow or grow infinitely.

### Feature Switches & `SearchTimeout`
* `USE_NULL_MOVE`, `USE_PVS`, `USE_LMR`, `USE_QPRUNE`, `USE_FORWARD_PRUNE`, `USE_PROBCUT`, `USE_SINGULAR`, `USE_ASPIRATION`: All set to `True`. They exist for A/B testing and ablation studies to measure how much Elo each search feature contributes.
* `class SearchTimeout(Exception): __slots__ = ()`: A lightweight custom exception raised when `time.perf_counter() >= DEADLINE`. Raising an exception instantly unwinds dozens of nested recursive `negamax`/`quiesce` calls straight back to `get_move()`, while `try ... finally: board.pop()` blocks safely undo every move on the way back up. `__slots__ = ()` prevents Python from allocating an unnecessary attribute dictionary on the exception object.

---

## 4. Section B: Bit-Packed Scores (`pack_score`)

```python
PACK_SHIFT = 18
PACK_HALF = 1 << (PACK_SHIFT - 1)   # 131,072

def pack_score(mg: int, eg: int) -> int:
    return (eg << PACK_SHIFT) + mg
```

In chess, a piece's value changes between the **middlegame (MG)** and **endgame (EG)**—for instance, a King is safe in the corner during the middlegame, but wants to march to the center in the endgame. Instead of tracking two separate Python variables (`mg_total += ...` and `eg_total += ...`) inside every loop, the bot packs **both numbers into one integer**:

* The **lower 18 bits** store `mg` (supporting values in $[-131072, 131071]$).
* The **upper bits** store `eg` shifted left by 18 bits (multiplied by $2^{18} = 262,144$).
* **Benefit:** Adding two packed integers adds both `mg` and `eg` simultaneously in *one* Python `+` operation.
* **How unpacking handles negative numbers:** Later in `evaluate()`, you will see:
  ```python
  eg_base = (total + PACK_HALF) >> PACK_SHIFT
  mg = total - (eg_base << PACK_SHIFT)
  ```
  Suppose `mg = -10` and `eg = +5`. Then `pack_score(-10, 5)` equals $5 \times 262144 - 10 = 1310710$. If you naively did `1310710 >> 18`, the `-10` borrowed `1` from the upper bits, giving `4` instead of `5`. Adding `PACK_HALF` (`131,072`) first shifts `-10` up to `+131,062`, cancelling the borrow so `>> 18` cleanly recovers `5`, and `1310710 - (5 << 18)` recovers `-10`.

---

## 5. Section C: Bitboard Constants & Precomputed Tables (`build_bitboard_tables`)

### Hexadecimal Bitmasks
Every 64-bit hex constant represents a pattern of squares on the $8 \times 8$ board:
* `FULL_BB = 0xFFFFFFFFFFFFFFFF`: All 64 squares set to `1`. Used with `& FULL_BB` to clip off bits that shift past square 63 (because Python integers have arbitrary precision and do not automatically overflow at 64 bits).
* `NOT_A_FILE = 0xFEFEFEFEFEFEFEFE` and `NOT_H_FILE = 0x7F7F7F7F7F7F7F7F`: Masks with all bits `1` *except* the left edge (a-file) or right edge (h-file). Without these, shifting a pawn left/right (`<< 7`, `<< 9`, `<< 1`) would "wrap around" from the h-file onto the a-file of the next rank.
* `FILE_A`, `FILE_H`, `RANK_1`, `RANK_2`, `RANK_7`, `RANK_8`, `EDGE_RANKS`: Single files or ranks.
* `LIGHT_SQUARES = 0x55AA55AA55AA55AA` / `DARK_SQUARES = 0xAA55AA55AA55AA55`: Checkerboard masks for distinguishing light-squared vs. dark-squared bishops.
* `OUTPOST_WHITE` (ranks 4–6) / `OUTPOST_BLACK` (ranks 3–5): The advanced enemy-half squares where a knight or bishop outpost is dangerous.
* `CENTER_4 = 0x0000001818000000`: The 4 central squares (`d4, e4, d5, e5`).

### Reusing `python-chess` Attack Tables
```python
HAS_FAST_ATTACKS = hasattr(chess, "BB_DIAG_ATTACKS")
```
Modern versions of `python-chess` already contain precomputed lookup dictionaries for sliding pieces (`DIAG_ATT`, `FILE_ATT`, `RANK_ATT`) and jumping pieces (`KNIGHT_ATT`, `KING_ATT`). For example, `DIAG_ATT[sq][occ & DIAG_MASK[sq]]` instantly returns the exact bitboard of squares a bishop on `sq` attacks given the current occupied squares `occ`, handling blockers in $O(1)$ time. If an older `python-chess` lacks these, the bot falls back to generating knight/king attacks itself.

### File Helper Tuples
* `FILE_BB`: Tuple of 8 bitboards, one for each column `0..7` (files a–h).
* `ADJ_FILE_BITS[f]`: An 8-bit integer marking the neighboring files left/right of file $f$ (e.g., for file `c=2`, bits 1 and 3 are set).
* `KING_FILE_BITS[f]`: An 8-bit integer marking file $f$ plus its adjacent files (used to check open files around a castled king).

### What `build_bitboard_tables()` Precomputes Once at Startup
Looping over all 64 squares (`sq = 0..63`), it splits `sq` into rank `r = sq >> 3` (`sq // 8`) and file `f = sq & 7` (`sq % 8`), then populates:
* **`CENTER_DIST[sq]`**: Manhattan distance from the 4 central squares (`0` for d4/e4/d5/e5, up to `6` for corners). Used to drive the enemy king to the edge during endgame checkmates.
* **`CORNER_LIGHT[sq]` / `CORNER_DARK[sq]`**: Distance to the nearest light-square corner (`a8`/`h1`) or dark-square corner (`a1`/`h8`). Used specifically for **King + Bishop + Knight vs. King** endgames, where checkmate can only be forced in the corner matching the bishop's color.
* **`WHITE_PAWN_ATT[sq]` / `BLACK_PAWN_ATT[sq]`**: Bitboard of the 1 or 2 squares diagonally attacked by a pawn on `sq`.
* **`WHITE_AHEAD_RAY[sq]` / `WHITE_BEHIND_RAY[sq]`** (and black equivalents): All squares strictly in front of or behind `sq` on the same file. Built using `below = (1 << sq) - 1` (all bits smaller than `sq`) and `above = (~((1 << (sq + 1)) - 1)) & FULL_BB` (all bits larger than `sq`), intersected with `FILE_BB[f]`.
* **`WHITE_KING_ZONE[sq]` / `BLACK_KING_ZONE[sq]`**: The $3 \times 3$ box around the king (`KING_ATT[sq] | (1 << sq)`) *plus* one extra row shifted forward toward the opponent—representing the danger zone around a king.
* **`WHITE_SHIELD_NEAR` / `FAR` and `WHITE_STORM_5` / `6`** (and black equivalents): Masks of the 3 files in front of a king (clamped inward via `cf` so a king on the a- or h-file still checks 3 files: a/b/c or f/g/h). `NEAR` is 1 rank ahead of the king, `FAR` is 2 ranks ahead (friendly pawn shield); `STORM` masks detect enemy pawns marching toward the castled king.
* **`CHEBYSHEV[sq][sq2]`**: King-move distance between any two squares: $\max(|r - r_2|, |f - f_2|)$.
* **`QUEEN_RAYS[sq]`**: Every square sharing a rank, file, or diagonal with `sq`. Used later by `might_give_check()` to detect if moving a piece away from `sq` could unleash a discovered check on the enemy king.

---

## 6. Section D: Evaluation Weights, Piece-Square Tables & `LMR_TABLE`

### Material & Piece-Square Tables (PeSTO-Calibrated)
* **`MAT_MG` and `MAT_EG`**: Base material values indexed by `chess.PAWN=1` through `chess.KING=6`. Knights (`336 -> 282`) and bishops (`362 -> 300`) become slightly less valuable relative to rooks (`480 -> 514`) and pawns (`84 -> 95`) in the endgame, matching modern computer-tuned PeSTO weights.
* **`SEE_VALUES`**: Fixed simplified values `(0, 100, 320, 335, 500, 950, 20_000)` used purely for fast tactical capture calculations.
* **`RAW_PST_MG` and `RAW_PST_EG`**: 64-entry bonus/penalty grids for every piece type in both middlegame and endgame, written visually from White's perspective (top row = rank 8, bottom row = rank 1).
  * In `RAW_PST_MG[chess.KING]`, castled squares `g1`/`b1` get `+28` while center squares get `-35` to `-52`.
  * In `RAW_PST_EG[chess.KING]`, the script flips: center squares get `+38` while corners get `-50`.
* **`build_pst_tables()`**: Runs once at startup. It adds the piece's base material (`MAT_MG`/`MAT_EG`) directly into its Piece-Square Table value and packs `(mg, eg)` into one integer.
  * **Why `sq ^ 56` for White?** In `python-chess`, square `0` is `a1` (bottom-left), whereas index `0` of `RAW_PST_*` is `a8` (top-left). XORing with `56` (`0b111000`) flips the 3 rank bits (`0 <-> 7`, `1 <-> 6`, etc.) without touching the file bits. For Black, we want the board mirrored vertically anyway, so `RAW_PST_*[sq]` works directly with no XOR.
* **`PAWN_RANK_WHITE` and `PAWN_RANK_BLACK`**: A major Python speed optimization. Each rank has 8 squares, which form an 8-bit byte (`0..255`). This table pre-sums the packed material + PST score for all 256 possible pawn patterns on every rank `0..7`. Later, instead of looping over up to 16 individual pawns, `evaluate_pawns` scores an entire rank of pawns with *one* array lookup.

### Mobility, Passed Pawns, King Danger, Positional & Threat Constants
* **`MOBILITY_KNIGHT`, `MOBILITY_BISHOP`, `MOBILITY_ROOK`, `MOBILITY_QUEEN`**: Non-linear packed score tables indexed by how many *safe* squares a piece can move to (e.g., a trapped knight with 0 safe moves loses `(-42, -34)`, while an active knight with 8 safe moves gains `(+24, +16)`).
* **`PASSED_BONUS` & `PASSED_FREE`**: Exponentially growing bonuses by rank (`0..7`) for passed pawns. `PASSED_FREE` uses even numbers so bit-shifting right (`>> 1`) halves both MG and EG cleanly without bit bleed.
* **`KING_DANGER`**: A quadratic curve $\min(500, \lfloor w^2 \cdot 1.45 \rfloor)$ for attack weight $w \in [0, 63]$. One piece eyeing the king is harmless; 3–4 pieces aiming at the king creates a sharp quadratic spike in danger.
* **Packed Positional Terms**: `BISHOP_PAIR` (`+35/+55`), `DOUBLED_PAWN` (`-12/-20`), `ISOLATED_PAWN` (`-14/-16`), `BACKWARD_PAWN` (`-10/-12`), `PROTECTED_PAWN`, `PHALANX_PAWN` (side-by-side pawns), `CONNECTED_PASSER`, `PAWN_CENTER_CTRL`, `ROOK_OPEN` (no pawns on file), `ROOK_SEMI` (only enemy pawns on file), `ROOK_7TH`, `ROOK_CONNECTED`, `ROOK_BEHIND_PASS`, `KNIGHT_OUTPOST`, `BISHOP_OUTPOST`, `BAD_BISHOP_PAWN`, `KNIGHT_PAWN_ADJ` (knights love closed, pawn-heavy boards), `ROOK_PAWN_ADJ` (rooks love open, pawn-light boards).
* **Tactical Threats**: Bonuses when a cheaper piece attacks a more expensive enemy piece (`THREAT_PAWN_MINOR`, `THREAT_PAWN_ROOK`, `THREAT_PAWN_QUEEN`, `THREAT_MINOR_ROOK`, `THREAT_MINOR_QUEEN`, `THREAT_ROOK_QUEEN`) or when an enemy piece is undefended (`THREAT_HANGING`).

### `LMR_TABLE` (Late-Move Reductions Table)
```python
LMR_TABLE = tuple(
    tuple(
        0 if (d < 3 or m < 2) else int(0.72 + math.log(d) * math.log(m) / 2.20)
        for m in range(64)
    )
    for d in range(32)
)
```
Precomputes how many plies to *reduce* search depth for late moves based on remaining depth $d$ and move index $m$. Because move ordering puts the best moves first, the 15th quiet move at depth 10 is very unlikely to be best—so `LMR_TABLE[10][15]` trims 3 plies off its initial search depth. Computing `math.log` once at startup avoids expensive float math inside the search loop.

---

## 7. Section E: Persistent Global Search State & Variant Flags

All these arrays persist across moves of the same game (never reallocated, preventing garbage-collection hiccups):

| Variable | Dimensions / Type | Purpose |
| :--- | :--- | :--- |
| `TT` | List of `65,536` | Transposition Table storing `(tt_key, depth, flag, score, best_move, gen)` for previously searched positions |
| `EVAL_CACHE` | List of `32,768` | Caches final `white_score` from `evaluate()` so identical positions are not re-evaluated |
| `PAWN_CACHE` | List of `8,192` | Caches expensive pawn-structure analysis keyed solely on `(white_pawns, black_pawns)` |
| `KILLERS` | $64 \times 2$ | Stores the 2 most recent quiet moves that caused a beta-cutoff at each ply |
| `HISTORY` | $2 \times 4,096$ | `[color][from_sq * 64 + to_sq]`: tracks which quiet moves historically work well |
| `PIECE_HISTORY` | $2 \times 384$ | `[color][(piece_type - 1) * 64 + to_sq]`: tracks which `(piece, destination)` pairs work well |
| `CAPTURE_HISTORY` | $2 \times 2,688$ | `[color][((att - 1) * 64 + to_sq) * 7 + victim]`: tracks which captures succeed |
| `CONT_HISTORY` | `384` lazy rows of `384` | **1-ply Continuation History**: learns good follow-up moves in direct response to the opponent's previous `(piece, destination)` |
| `TOUCHED_CONT` | `set` | Tracks which rows of `CONT_HISTORY` were actually allocated so per-move decay does not scan 384 empty rows |
| `COUNTERMOVE` | `384` | Stores the single best quiet refutation move to each opponent `(piece, destination)` |
| `EVAL_STACK` | `64` | Stores `static_eval` at each ply so the bot can check `improving = static_eval > EVAL_STACK[ply - 2]` |
| `PATH_COUNTS` | `dict` | $O(1)$ counter of positions on the current game + search path for instant repetition draw detection |
| `SEARCH_GEN` | `int` | Incremented by 1 every turn so old TT entries can be replaced by fresh ones |
| `NODES` | `int` | Counts visited nodes (used to check the clock only every 16 nodes via `(NODES & 15) == 0`) |
| `EXT_LIMIT` | `int` | Maximum ply allowed for search extensions (prevents infinite check-extension recursion) |
| `FAST_RULES` & `HAS_*` / `IS_KOTH` | `bool` | Auto-detected flags distinguishing standard chess (`chess.Board`) from variants like Three-Check (`HAS_REM_CHECKS`), Crazyhouse (`HAS_POCKETS`), or King of the Hill (`IS_KOTH`) |

---

## 8. Section F: Tactical & Utility Helpers

### 1. `piece_type_at_bb(board, bb)`
Checks the 6 piece bitboards (`pawns`, `knights`, `bishops`, `rooks`, `queens`, `kings`) against a single-bit mask `bb = 1 << sq` and returns `1..6` (or `0` if empty). Calling this directly skips `python-chess`'s wrapper overhead inside `board.piece_type_at(sq)`.

### 2. `see_ge(board, move, threshold)` — Static Exchange Evaluation (SEE)
**The problem it solves:** Suppose your Queen (`950`) captures a Pawn (`100`) on `e5`. If the pawn is undefended, you win `+100`. If a Black Knight defends `e5` and nothing else does, you lose `100 - 950 = -850`. What if *your* Rook was hiding behind your Queen (an **X-ray defender**)?

**How `see_ge` works without modifying the board:**
1. **Bail-out checks:** Returns `threshold <= 0` for Crazyhouse drops or if fast attack tables are missing.
2. **Initial gain (`v`):** Computes the SEE value of the captured victim on `to_sq` (handling *en passant* captures where `to_sq == board.ep_square` and promotions adding `SEE_VALUES[promo] - 100`).
3. **Early exit #1:** `swap = v - threshold`. If even winning the victim *for free* does not reach `threshold` (`swap < 0`), return `False` immediately.
4. **Early exit #2:** `swap = att_val - swap`. If even losing our capturing piece outright still leaves us at or above `threshold` (`swap <= 0`), return `True` immediately—no need to compute defenders at all.
5. **Compute all attackers to `to_sq`:** Removes our moving piece from the occupancy bitboard (`occ = board.occupied ^ from_bb`, plus the captured en-passant pawn if `is_ep`) and uses precomputed tables (`BLACK_PAWN_ATT`, `WHITE_PAWN_ATT`, `KNIGHT_ATT`, `KING_ATT`, `DIAG_ATT`, `FILE_ATT`, `RANK_ATT`) to find every piece of *both* colors currently aimed at `to_sq`.
6. **Simulate alternating recaptures (`while True`):**
   * Switches side (`stm = not stm`), masks `attackers & occ_co[stm]`, and stops if no attackers remain.
   * Flips `res ^= 1` (tracks whether the side making the initial capture is currently winning the threshold battle).
   * Picks the **cheapest available attacker** in order: Pawn (`100`) $\to$ Knight (`320`) $\to$ Bishop (`335`) $\to$ Rook (`500`) $\to$ Queen (`950`) $\to$ King.
   * Updates `swap = piece_val - swap`. If `swap < res`, this side cannot recover the balance even if its recapturing piece survives, so `break`.
   * Removes that attacker from `occ` (`occ ^= bb & -bb`) and **reveals X-ray sliders behind it** (moving a pawn or bishop can uncover a diagonal bishop/queen; moving a rook uncovers a file/rank rook/queen; moving a queen uncovers both).
   * If only a King can recapture, it is only legal if the opponent has zero remaining attackers (`if attackers & occ_co[not stm]: res ^= 1`).
7. Returns `bool(res)` (`True` if the capture sequence nets at least `threshold` centipawns).

### 3. `might_give_check(board, move, ek_sq)`
Before forward-pruning a move, the bot never wants to prune a move that gives check. Calling `board.push(m); board.is_check(); board.pop()` on every candidate move is slow in Python, so this function does a **fast conservative pre-check**:
* Returns `True` immediately for drops, promotions, king moves (including castling), or any move whose starting square lies on `QUEEN_RAYS[ek_sq]` (meaning moving away could unleash a discovered check).
* Otherwise, checks directly via bitboard lookup whether the moving piece on `to_sq` attacks the enemy king square `ek_bb`.
* It might occasionally say `True` when a move does not give check, but it will **never** return `False` for an actual check.

### 4. `position_key(board)` and `variant_outcome_score(board, ply)`
* `position_key`: Builds a compact 9-tuple of raw bitboards + turn + castling rights (faster than `python-chess`'s built-in `_transposition_key()`). On variant boards (`not FAST_RULES`), it appends `remaining_checks` and `pockets` so variant states do not collide in the cache.
* `variant_outcome_score`: Checks `board.outcome(claim_draw=False)` for non-standard chess variants, returning `0` for draws, `MATE - ply` if the side to move won, or `-MATE + ply` if they lost.

---

## 9. Section G: Cached Pawn Structure Evaluation (`evaluate_pawns`)

Because pawns rarely move compared to pieces, the exact same pawn layout appears across thousands of search nodes. Caching on `(wp, bp)` achieves a very high hit rate and computes 14 useful outputs in one pass:

1. **Cache lookup:** Checks `PAWN_CACHE[hash((wp, bp)) & PAWN_CACHE_MASK]`. On a hit, returns the cached 14-tuple immediately.
2. **Fast rank-byte material + PST:** Shifts `wp` and `bp` by `8, 16, 24, 32, 40, 48` bits, masks with `255` (`0xFF`), and looks up `PAWN_RANK_WHITE` / `PAWN_RANK_BLACK`. Only checks ranks 0 and 7 if `wp & EDGE_RANKS` (rare, e.g., variants).
3. **Pawn attack bitboards:**
   * White pawns attack diagonally up-left (`<< 7` after masking `NOT_A_FILE`) and up-right (`<< 9` after masking `NOT_H_FILE`).
   * Black pawns attack down-left (`>> 9` with `NOT_A_FILE`) and down-right (`>> 7` with `NOT_H_FILE`).
4. **Central control:** Counts how many squares in `CENTER_4` (`d4, e4, d5, e5`) are attacked by White vs. Black pawns.
5. **Front-fill trick (`w_front`, `b_front`):**
   ```python
   w_front = (wp << 8) & FULL_BB
   w_front |= (w_front << 8) & FULL_BB
   w_front |= (w_front << 16) & FULL_BB
   w_front |= (w_front << 32) & FULL_BB
   ```
   In just 4 shift-OR operations, this "smears" every pawn upward to the top of the board. Every square strictly in front of any White pawn is now `1` in `w_front`.
6. **Doubled, Protected & Phalanx pawns:**
   * `wp & w_front`: A White pawn sitting ahead of another White pawn on the same file $\to$ **doubled pawn** penalty.
   * `wp & w_p_att`: A White pawn defended diagonally by another White pawn $\to$ **protected pawn** bonus.
   * `wp & ((wp & NOT_H_FILE) << 1)`: Two friendly pawns standing side-by-side $\to$ **phalanx** bonus.
7. **File-collapse trick (`wf`, `bf`) & Isolated pawns:**
   * `wf = wp | (wp >> 32); wf |= wf >> 16; wf |= wf >> 8; wf &= 255` squashes all 8 ranks down into a single 8-bit mask telling you which files have at least one White pawn.
   * Shifting `wf` left by 1 and right by 1 gives files that have a *neighboring* friendly pawn. Anything in `wf` outside that is an **isolated file** (`w_iso_files`). Multiplying an 8-bit file mask by `FILE_A` (`0x0101010101010101`) expands it back into a full 64-bit column mask.
8. **Open & Semi-open files:**
   * `open_f`: Files where neither side has pawns (`~(wf | bf)`).
   * `w_semi_f`: Files with no White pawns but at least one Black pawn (`~wf & bf`).
9. **Attack spans & Backward pawns:**
   * `w_att_span` shifts `w_front` left and right by 1 square—giving every square that *could ever* be attacked by a White pawn advancing forward.
   * A White pawn is **backward** if the square directly ahead of it (`w_stop`) is occupied or attacked by a Black pawn (`b_p_att | bp`), *no* friendly pawn can ever guard that stop square (`~w_att_span`), and it is not already penalized as isolated (`~w_iso_bb`).
10. **Passed pawns & Connected passers:**
    * `w_passed = wp & ~(b_front | b_att_span | w_front)`: A White pawn is passed if no Black pawn is ahead on the same file (`b_front`) or adjacent files (`b_att_span`), and no friendly pawn is directly in front of it (`w_front`).
    * Side-by-side passed pawns earn an extra `CONNECTED_PASSER` bonus.
11. Stores and returns the 14-tuple into `PAWN_CACHE`.

---

## 10. Section H: Full Static Position Evaluation (`evaluate`)

`evaluate(board)` computes a tapered middlegame/endgame score from the **current side-to-move's** perspective:

1. **Eval Cache Lookup (Standard Rules):** Builds `ekey` from the 6 piece bitboards, White's occupancy, and a 2-bit castling summary `cr_bits` (bit 0 = White can still castle on rank 1, bit 1 = Black can still castle on rank 8). On a cache hit, flips sign if Black to move, applies 50-move-rule draw dampening if `halfmove_clock >= 40`, and returns `score + 12` (the small **tempo bonus** for having the right to move).
2. **Bitboard Splitting & Setup:** Separates all 6 piece types into White/Black bitboards via `& w_occ` and `& b_occ`. Finds king squares using `wk.bit_length() - 1` (since there is only one king bit, its bit length minus 1 is its exact square index `0..63`). Calls `evaluate_pawns(wp, bp)` and defines `w_safe = ~(w_occ | b_p_att) & FULL_BB` (squares not blocked by own pieces and not attacked by enemy pawns).
3. **Bit-Extraction Loop Pattern (used for Knights, Bishops, Rooks, Queens):**
   ```python
   while bb:
       lsb = bb & -bb            # isolates the lowest '1' bit (two's complement trick)
       sq = lsb.bit_length() - 1 # converts that single bit into square index 0..63
       bb ^= lsb                 # clears that bit from bb so the loop moves to the next piece
   ```
   This classic bitboard idiom iterates *only* over squares that actually contain a piece—never all 64 squares.
4. **Piece-by-Piece Scoring & Game Phase (`phase`):**
   * **Knights (`phase += 1` each):** Adds PST, safe-square mobility (`MOBILITY_KNIGHT`), `KNIGHT_OUTPOST` (if on ranks 4–6, defended by a friendly pawn, and unreachable by enemy pawns via `~b_att_span`), threats against enemy rooks/queens, and increments king-zone attacker counters (`w_att_cnt += 1`, `w_att_wt += 2`) if attacking `bk_zone`.
   * **Bishops (`phase += 1` each):** Adds PST, `BISHOP_OUTPOST`, diagonal mobility (`MOBILITY_BISHOP`), threats to rooks/queens, king-zone pressure (`+2` weight). After the loops:
     * **Bishop Pair:** If a side has $\ge 2$ bishops covering both light and dark squares, adds `BISHOP_PAIR`.
     * **Bad Bishop:** If a side has only 1 bishop, penalizes `BAD_BISHOP_PAWN` for every friendly pawn sitting on the same color squares as that bishop (blocking its diagonals).
   * **Rooks (`phase += 2` each, via `<< 1`):** Adds PST, file+rank mobility (`MOBILITY_ROOK`), checks if two friendly rooks see each other (`att & wr` $\to$ `ROOK_CONNECTED`), threats to queens, king-zone pressure (`+3` weight). Also rewards `ROOK_OPEN` (open file), `ROOK_SEMI` (semi-open file), and `ROOK_7TH` (rook on rank 7 when enemy king is trapped on rank 8 or enemy pawns sit on rank 7).
   * **Queens (`phase += 4` each, via `<< 2`):** Adds PST, combined diagonal+file+rank mobility (`MOBILITY_QUEEN`), and heavy king-zone pressure (`+5` weight).
   * **Pawn-Count Material Imbalance:** Adjusts knights up and rooks down as pawn count rises above 5 (and vice versa as pawns are traded off).
   * **King PSTs:** Adds `PST_WK[wk_sq]` and subtracts `PST_BK[bk_sq]`.
5. **Tactical Threats & Hanging Pieces:**
   * Scores every enemy minor, rook, or queen attacked by a pawn (`w_p_att & ...`).
   * **Hanging pieces:** `w_all_att & b_non_p & ~b_all_att` finds non-pawn enemy pieces that we attack and the opponent does *not* defend at all, awarding `THREAT_HANGING` per piece.
6. **Detailed Passed Pawn Evaluation:** Loops over every White and Black passed pawn:
   * Starts with `PASSED_BONUS[r]` (where `r` is the pawn's progress `0..7`), adds extra if protected by another pawn (`lsb & w_p_att`).
   * **Blockaded:** If an enemy piece sits directly on the stop square (`sq + 8`), unpacks and **halves** the bonus (`>> 1`).
   * **Free path:** If the entire ray ahead is empty (`not (ahead & occ)`), adds `PASSED_FREE[r]`; if no enemy piece even *attacks* the ray ahead, adds another 50% (`PASSED_FREE[r] >> 1`).
   * **Rule of the Square:** If the opponent has zero non-pawn pieces left (`b_np_cnt == 0`) and the pawn's distance to promotion is strictly smaller than the enemy king's Chebyshev distance minus 1, it is an unstoppable promotion—adds `440 + r * 35` straight into `eg_extra`.
   * **Rook behind passer:** Rewards putting a friendly rook behind the passer (`ROOK_BEHIND_PASS`) and penalizes an enemy rook behind it.
   * **King proximity (ranks 4+):** Rewards pushing the enemy king *far* from the stop square (`* 6`) and keeping the friendly king *close* (`* 3`).
7. **Unpacking `(mg, eg)`:** Extracts `eg_base` and `mg` from `total`, then adds `eg_extra` to `eg`.
8. **Middlegame King Safety (`if phase >= 7`):**
   * **Pawn Shield:** For kings on the back two ranks (`wk_sq < 16` or `bk_sq >= 48`), rewards friendly pawns 1 rank ahead (`* 14`) and 2 ranks ahead (`* 6`).
   * **Open King Files:** Checks `KING_FILE_BITS[wkf] & ~wf`. Missing shield pawns near the king incur `-20` for fully open files and `-11` for semi-open files, and amplify enemy `b_att_wt` if an attacker is already present.
   * **Opposite-Side Pawn Storms:** If kings are castled on opposite flanks (`abs(wkf - bkf) >= 3`), penalizes enemy pawns marching onto ranks 3–4 (against White) or 5–6 (against Black) on the king's files.
   * **Uncastled King in Center:** If a king is stuck on files c–f (`2 <= wkf <= 5`) with `phase >= 12`, adds `+12` if castling rights remain, or penalizes `-16` if castling rights were lost.
   * **Quadratic Attacker Danger:** Only triggers when **2 or more** enemy pieces attack the king zone (`w_att_cnt >= 2`). Looks up `KING_DANGER[w_att_wt]`—and cuts the danger in half (`>> 1`) if the attacking side has no Queen.
9. **Endgame Scaling & Mop-Up (`if phase <= 6`):**
   * **Drawish Pawnless Endgames:** If the winning side has no pawns left: $\le 1$ minor (`w_np_mat <= 350`) is a dead draw (`eg = 0`); two knights vs. bare king (`640` vs. `0`) cannot force mate (`eg >>= 3`); being ahead by $\le 1$ minor without pawns cuts the score in half (`eg >>= 1`).
   * **Wrong-Colored Bishop + Rook Pawn Fortress:** If the winning side only has a bishop + a/h-file pawn(s), the bishop does *not* control the promotion corner square, and the defending king is already in/next to that corner (`CHEBYSHEV <= 1`), scales `eg` down by $8\times$ (`>> 3`).
   * **Opposite-Colored Bishops:** Scales `eg` to `52%` in pure bishop endgames, or `76%` if rooks are equal.
   * **Mop-Up Evaluation:** When clearly winning (`|eg| >= 250`) with mating material, rewards driving the losing king away from the center (`CENTER_DIST * 12`)—or specifically toward the bishop's mating corner (`(14 - cdist) * 18`) in K+B+N vs. K—and bringing the winning king close (`(7 - CHEBYSHEV) * 10`).
10. **Variant Hooks (`if not FAST_RULES`):**
    * Three-Check (`HAS_REM_CHECKS`): $\pm 185$ per check advantage.
    * Crazyhouse (`HAS_POCKETS`): Scores pieces sitting in each player's reserve pocket.
    * King of the Hill (`IS_KOTH`): Rewards marching the king toward the 4 central squares (`CENTER_DIST`).
11. **Tapered Interpolation, Caching, 50-Move Scaling & Tempo:**
    * Caps `phase` at `24` (the starting total: $4 \text{ knights} + 4 \text{ bishops} + 4 \times 2 \text{ rooks} + 2 \times 4 \text{ queens} = 24$).
    * Blends linearly:
      $$\text{white\_score} = \left\lfloor \frac{\text{mg} \cdot \text{phase} + \text{eg} \cdot (24 - \text{phase})}{24} \right\rfloor$$
    * Stores `white_score` in `EVAL_CACHE` (if `FAST_RULES`), flips sign if Black to move, scales linearly toward `0` as `halfmove_clock` approaches `100` (50-move draw rule), and adds `+12` tempo.

---

## 11. Section I: Move Ordering & History Learning

Alpha-beta pruning becomes exponentially faster when you search the **best move first**. These three functions learn which moves work and sort them.

### 1. `record_quiet_cutoff(...)` & `record_capture_cutoff(...)`
Called whenever a move causes a **beta-cutoff** (proving the move is "too good" for the opponent to allow):
* **Killer Moves:** Shifts the move into `KILLERS[ply][0]` (demoting the old #1 to slot #2). Quiet moves that refuted one line at this ply often refute sibling lines at the same ply.
* **Countermove:** Saves `COUNTERMOVE[prev_idx] = best_move` ("whenever the opponent plays `prev_idx`, try `best_move` first").
* **Gravity History Update:** Computes $\text{bonus} = \min(450, \text{depth}^2 \cdot 12)$ (deeper cutoffs teach stronger lessons) and updates `HISTORY`, `PIECE_HISTORY`, and `CONT_HISTORY` using the **gravity formula**:
  $$v_{\text{new}} = v + \text{bonus} - \left\lfloor \frac{v \cdot \text{bonus}}{\text{MAX\_HIST}} \right\rfloor$$
  This smoothly pulls scores toward `+MAX_HIST` without ever exceeding it, while applying the negative mirror formula to penalize all earlier quiet moves in `quiets_tried` that *failed* to cause a cutoff. `record_capture_cutoff` applies the exact same gravity math to `CAPTURE_HISTORY`.

### 2. `ordered_moves(...)` — The 7-Tier Priority Hierarchy
Scores every legal move and sorts descending (`scored.sort(key=FIRST, reverse=True)`), returning tuples `(order_score, is_quiet, attacker_pt, victim_pt, move)`:

| Priority Tier | Score Range | Move Category |
| :--- | :--- | :--- |
| **1. TT Move** | `10,000,000` | The best move remembered from an earlier search of this exact position (skipped if `skip_tt=True` because we already tried it) |
| **2. Winning Captures & Queen Promos** | `2,000,000 + MVV-LVA + capture_hist` | Queen promotions or captures where `SEE_VALUES[victim] >= SEE_VALUES[attacker]` (e.g., Pawn takes Rook). Uses **MVV-LVA** (Most Valuable Victim $-$ Least Valuable Attacker: `vic * 256 - att * 4`) |
| **3. Equal / SEE-Safe Captures** | `1,900,000 + MVV-LVA + capture_hist` | Captures where attacker $>$ victim, *verified* by `see_ge(board, m, 0)` not to lose material |
| **4. Killer #1 & Killer #2** | `950,000` / `850,000` | Quiet moves that caused recent cutoffs at this exact `ply` |
| **5. Countermove** | `750,000` | The remembered best quiet reply to the opponent's immediately preceding move |
| **6. Regular Quiet Moves** | `HISTORY + PIECE_HISTORY + CONT_HISTORY` | Ranked by the sum of all three learned history tables |
| **7. Losing Captures** | `-500,000 + MVV-LVA + capture_hist` | Captures that failed `see_ge(..., 0)` (e.g., Queen takes defended Pawn) — searched dead last |

---

## 12. Section J: Transposition Table Mate-Score Adjustment

```python
def score_to_tt(score: int, ply: int) -> int:
    if score > MATE_BOUND: return score + ply
    if score < -MATE_BOUND: return score - ply
    return score

def score_from_tt(score: int, ply: int) -> int:
    if score > MATE_BOUND: return score - ply
    if score < -MATE_BOUND: return score + ply
    return score
```

Suppose at `ply = 6`, we discover "Checkmate in 2 more plies" (so at `ply = 8`, score = $30000 - 8 = 29992$). That score is **relative to the root**. If we save `29992` directly into the TT and later reach the same position at `ply = 2`, the bot would falsely think it is mate in 6 instead of mate in 2.
* `score_to_tt` adds `ply` ($29992 + 6 = 29998$), converting it into "mate in 2 from *this position*."
* `score_from_tt` subtracts the *new* `ply` ($29998 - 2 = 29996$), restoring the exact root-relative distance.

---

## 13. Section K: Quiescence Search (`quiesce`)

**Why `quiesce` exists (The Horizon Effect):** Imagine stopping a depth-4 search right after your Queen captures a pawn—and missing that on ply 5 a Rook immediately captures your Queen. Stopping blindly at `depth == 0` produces wild blunders. `quiesce` keeps searching **forcing tactical moves** (captures, quiet queen promotions, and check evasions) until the board settles down.

Step-by-step execution:
1. **Node count & timeout check:** Increments `NODES`. Every 16th node (`(NODES & 15) == 0`), checks if `time.perf_counter() >= DEADLINE` and raises `SearchTimeout` if so.
2. **Depth guard & Variant check:** Returns `evaluate(board)` if `ply >= MAX_PLY - 1`, or returns `variant_outcome_score` on finished variant games.
3. **TT Lookup:** Checks `TT` (using `req_depth = 0` if in check, `-1` otherwise). On non-PV nodes (`beta - alpha <= 1`), returns immediately if the cached bound causes a cutoff.
4. **In-Check Evasion Mode (`if in_check and qply < 6`):** You cannot "stand pat" (decline to move) while your king is in check. It generates **all** legal evasions. If none exist, it is checkmate (`-MATE + ply`). Otherwise it searches every evasion recursively via `-quiesce(...)`, updates `TT` with depth `0`, and returns `best`.
5. **Stand-Pat Evaluation (Not in Check):** Computes `stand_pat = evaluate(board)` (refined with any tighter TT bound). In chess, you are almost never forced to make a bad capture—if standing still already beats `beta` (`stand_pat >= beta`), return immediately. Otherwise raise `alpha = max(alpha, stand_pat)`. Caps quiescence recursion at `qply >= 10`.
6. **Big Delta Pruning:** If we have no pawn about to promote (`not promo_pawns`) and `stand_pat + 1060 < alpha` (meaning even winning a full Queen would not catch up to `alpha`), return `stand_pat` right away.
7. **Capture & Queen-Promotion Generation:** Collects all legal captures (`board.generate_legal_captures()`) plus any quiet pawn pushes to the 8th/1st rank that promote to a Queen. If none exist, returns `stand_pat`.
8. **Sorting & Per-Move Pruning:** Sorts captures (TT move first, then MVV-LVA + promotion bonus). Inside the loop, for non-promotions when `USE_QPRUNE` is on:
   * **Delta Pruning:** Skips any capture where `stand_pat + see_val[vic] + 185 < alpha`.
   * **Real SEE Pruning:** If capturing a cheaper piece with a pricier piece (`see_val[vic] < see_val[att]`) and `not see_ge(board, m, 0)`, skips the losing capture.
9. **Recursive Negamax Call & TT Store:** Pushes `m`, calls `-quiesce(board, -beta, -alpha, ply + 1, qply + 1, child_chk)` (the minus sign and flipped `-beta, -alpha` reflect that what is good for the opponent is bad for us), pops `m` inside `finally`, updates `alpha`/`beta`, and stores the result in `TT` at depth `-1`.

---

## 14. Section L: The Core Search Engine (`negamax`)

`negamax` is the heart of the bot. Every line below runs thousands to millions of times per game.

### 1. Housekeeping, Mate Distance Pruning & Draw Detection
* **Timeout & Check Detection:** Increments `NODES`, checks `DEADLINE` every 16 nodes, computes `in_check` if not passed down by the parent.
* **Mate Distance Pruning:** Tightens $[\alpha, \beta]$ to $[-\text{MATE} + \text{ply}, \text{MATE} - \text{ply} - 1]$. If a faster mate was already found elsewhere in the tree ($\alpha \ge \beta$), cuts off immediately.
* **Draw & Variant Terminal Checks** (only when `ply > 0` and not inside a singular search `excluded_move is None`):
  * **Repetition Draw:** `if PATH_COUNTS.get(pkey, 0) >= 1: return 0`. Treating even a *first* repetition inside the search tree as a `0` draw prevents the bot from chasing endless loops when winning, and lets it spot perpetual-check draws when losing.
  * **50-Move / 200-Ply Cap:** If `halfmove_clock >= 100` (or `board.ply() >= 200`), returns `0`—*unless* the side to move is in check with no legal moves, in which case checkmate takes precedence over the 50-move rule.
  * **Fast Insufficient Material:** If no pawns, rooks, or queens exist, detects KvK, KvK+N, KvK+B (`mc <= 1`), and same-colored BvB instantly using bitboards.
* **Check Extension:** `if in_check and ply < EXT_LIMIT: depth += 1`. Searching 1 ply deeper when escaping check prevents tactical blindness.
* **Leaf Drop-off:** `if depth <= 0: return quiesce(...)`.

### 2. Transposition Table Lookup & Internal Iterative Reduction (IIR)
* Defines `is_pv = (beta - alpha) > 1` (a **Principal Variation** node is on the expected best line and has a wide window; non-PV nodes use a 1-point "null window" $[\alpha, \alpha+1]$ just to test yes/no cutoffs).
* Probes `TT[tt_idx]`. If not a PV node and `tt_depth >= depth`, returns immediately on an `EXACT` hit, a `LOWER >= beta` cutoff, or an `UPPER <= alpha` cutoff.
* **IIR:** `if depth >= 4 and tt_move is None: depth -= 1`. If we have no cached best move to guide ordering, searching 1 ply shallower saves time while still populating the TT for the next iteration.

### 3. Whole-Node Forward Pruning (Non-PV, Not in Check)
When not in check, the bot calculates `static_eval = evaluate(board)`, records it in `EVAL_STACK[ply]`, and sets `improving = static_eval > EVAL_STACK[ply - 2]` (are we doing better than we were 1 full move ago?). It also refines `eval_score` using any tighter TT bound. Then, on non-PV nodes without mate bounds, it applies four aggressive pruning filters:

1. **Reverse Futility Pruning (RFP / Static Null Move):** At `depth <= 4`, if `eval_score` is already far above `beta` by a margin (`75 * depth` if improving, `92 * depth` if not), assume the position is overwhelmingly winning and return `eval_score` immediately.
2. **Razoring:** At `depth <= 2`, if `eval_score` is hopelessly below `alpha` (`+ 240` at depth 1, `+ 380` at depth 2), run `quiesce` to verify there is no hidden tactical capture saving us; if `qscore <= alpha`, prune.
3. **Adaptive Null-Move Pruning (NMP):** At `depth >= 3` when `eval_score >= beta` and we still have non-pawn pieces (avoiding *zugzwang* in pawn endgames where moving hurts you):
   * Gives the opponent a **free move** (`board.push(chess.Move.null())`) and searches shallower by $\text{red} = 2 + (\text{depth} \ge 5) + \min(2, (\text{eval\_score} - \beta) // 180)$.
   * If our position is *still* $\ge \beta$ even after skipping our own turn, it must be winning.
   * At high depths (`depth >= 10`), runs a **verification search** (without null-move allowed) to catch rare deep zugzwang traps.
4. **ProbCut:** At `depth >= 5`, tests if any strong capture (`see_ge` above `pb_beta - static_eval`) beats an inflated `pb_beta = beta + 185` first in `quiesce`, then at shallow `depth - 4`. If so, stores a `LOWER` bound in `TT` and returns early.

### 4. Fast Path: Deferred TT-Move Search & Singular Extensions
Generating *all* legal moves in Python is expensive. If `TT` already gave us a valid `tt_move`, the bot checks `board.is_legal(tt_move)` and searches **only `tt_move` first** before even calling `list(board.legal_moves)`:
* **Singular Extension & Multi-Cut (`USE_SINGULAR`):** At `depth >= 6`, if `tt_move` looks strong (`tt_depth >= depth - 3`, not `UPPER`), it asks: *"Is `tt_move` uniquely good, or do other moves also work?"* It calls `negamax` recursively at half depth (`(depth - 1) >> 1`) with `excluded_move=tt_move` against a lowered threshold `s_beta = tt_score - 2 * depth`.
  * If every other move scores `< s_beta`, `tt_move` is **singular** (the only move that works) $\to$ extend its depth by `ext = 1`.
  * If another move beats `s_beta` *and* `s_beta >= beta`, multiple moves beat beta (**Multi-Cut**) $\to$ return `s_beta` right now.
* **7th-Rank Pawn Extension:** If `tt_move` pushes a pawn to the 7th/2nd rank (`to >= 48` for White, `< 16` for Black), grants `ext = 1`.
* If `tt_move` causes an immediate beta-cutoff (`alpha >= beta`), the bot updates history/TT and returns—**never having generated the remaining 30+ legal moves at all.**

### 5. Full Move Generation, Move-Loop Pruning, PVS & LMR
If `tt_move` did not cut off (or did not exist), the bot generates `list(board.legal_moves)`. If empty, returns checkmate (`-MATE + ply`) if in check, stalemate (`0`) if not (or `variant_outcome_score` for variants). Otherwise it calls `ordered_moves(..., skip_tt=searched_tt)` and loops through every move:

* **Move-Loop Pruning** (after at least 1 move is searched, never pruning checks or 7th-rank pushes):
  * **Futility Pruning:** At `depth <= 3` on non-PV nodes where `eval_score + 125 * depth <= alpha`, skips non-killer, non-countermove quiet moves that do not give check.
  * **Late Move Pruning (LMP):** At `depth <= 3` on non-PV nodes, once `moves_searched >= 5 + 3 * depth * depth` (8 moves at depth 1, 17 at depth 2, 32 at depth 3), skips remaining late quiet moves.
  * **SEE Pruning:** Skips quiet moves at `depth <= 2` that fail `see_ge(board, m, -55 * depth * depth)` (moving a piece onto a heavily defended square), and skips losing captures (`m_ord_score < 0`) at `depth <= 4` that fail `see_ge(board, m, -90 * depth)`.
* **Principal Variation Search (PVS) & Late Move Reductions (LMR):**
  * **First move (`moves_searched == 0`):** Searched at full depth and full window $[-\beta, -\alpha]$.
  * **Subsequent moves (`moves_searched > 0`):**
    1. **Calculate LMR reduction (`red`):** For `depth >= 3` and non-check, non-pass-push moves, looks up `LMR_TABLE[depth][moves_searched]`. Adjusts dynamically: `-1` on PV nodes, `-1` for killers/countermoves, `+1` if `not improving`, `-1` if combined history `> 3500`, `+1` if combined history `< -3500`. Bad captures get a milder reduction of `1` or `2`. Clamped so we never drop straight to depth 0 (`red <= depth - 2`).
    2. **Step 1 (Reduced Null-Window Search):** If `red > 0`, tests the move cheaply at `depth - 1 - red` with tiny window $[-\alpha - 1, -\alpha]$.
    3. **Step 2 (Full-Depth Null-Window Verification):** If unreduced, *or* if the reduced search surprisingly beat `alpha`, re-searches at full `depth - 1 + ext` with null window $[-\alpha - 1, -\alpha]$.
    4. **Step 3 (Full-Window PV Re-Search):** If `is_pv` and the score sits strictly inside $(\alpha, \beta)$, re-searches one final time with full window $[-\beta, -\alpha]$ to get the exact score.
* **Updating Best Score, Cutoffs, Cleanup & TT Store:**
  * Tracks `best_score` and `best_move`. On `alpha >= beta`, calls `record_quiet_cutoff` or `record_capture_cutoff` and breaks out of the loop.
  * In `finally`, decrements `PATH_COUNTS[pkey]` (deleting the key at 0 so the dict stays tiny).
  * If not inside a singular-extension sub-search (`excluded_move is None`), determines `flag` (`UPPER`, `LOWER`, or `EXACT`) and writes to `TT[tt_idx]` if the slot is empty, from an older `SEARCH_GEN`, shallower (`depth >= old[1] - 1`), or an `EXACT` upgrade for the same position.

---

## 15. Section M: Root Search & Main Entry Point (`search_root`, `get_move`)

### 1. `search_root(...)`
Runs the top-level search at `ply = 0` for a single target `depth` and $[\alpha, \beta]$ window:
* Sets `EVAL_STACK[0]`, increments `PATH_COUNTS[pkey]`, and iterates through `root_moves` (already sorted from the previous depth).
* Checks `DEADLINE` before every move (except move 0 at depth 1 so the bot is *always* guaranteed to finish at least a basic search).
* Uses PVS (`idx == 0` full window; `idx > 0` null-window scout + full re-search if $\alpha < \text{score} < \beta$).
* **Live progress saving (`best_holder`):** Updates `best_holder = [best_move, best_score, completed_first_move_flag]` after *every* improvement so if `SearchTimeout` fires mid-depth, `get_move` can still salvage a newly discovered better move.
* Saves the root result in `TT` and returns `(best_score, best_move, move_scores)`.

### 2. `get_move(board, time_limit)` — The Orchestrator
This is the single public entry point called by the arena/referee:

1. **Instant Forced-Move Check:** If `len(legal_moves) == 1`, returns that sole move immediately without wasting a millisecond.
2. **Automatic Variant Detection:** Checks `FAST_RULES = (type(board) is chess.Board)`. If a subclass (like Crazyhouse, Three-Check, Atomic, or King of the Hill) is passed in, automatically flips on the appropriate variant hooks (`HAS_VARIANT_END`, `CUSTOM_OUTCOME`, `HAS_REM_CHECKS`, `HAS_POCKETS`, `IS_KOTH`).
3. **Time Budgeting:** Sets `hard_budget = max(0.015, min(time_limit * 0.74, time_limit - 0.055))` and `DEADLINE = start_time + hard_budget`.
4. **Aging & Decaying Memory:**
   * Increments `SEARCH_GEN += 1` and resets `NODES = 0`.
   * Right-shifts all history tables by 2 (`x >> 2`, dividing by 4). This keeps useful long-term positional preferences from prior turns while letting new tactics dominate.
   * Wipes `KILLERS` (since ply 0 of the new turn is different from ply 0 of the last turn).
5. **Rebuilding Game History (`PATH_COUNTS`):** Pops up to `board.halfmove_clock` reversible moves backward off `board.move_stack`, records each position's `position_key` in `PATH_COUNTS`, and cleanly pushes them all back in `finally`. This ensures the bot never accidentally walks into a 3-fold repetition draw from moves played earlier in the game.
6. **Initial Root Move Ordering:** Looks up the root position in `TT` to recover any cached `tt_move`, then calls `ordered_moves(...)` to build the starting `root_moves` order.
7. **Iterative Deepening Loop (`for depth in range(1, max_iter_depth + 1)`):**
   * **Volatility-Aware Soft Time Cutoff:** Before starting `depth >= 2`, checks if the best move just changed (`best_move != prev_best_move`) or the score suddenly dropped by $> 35$ centipawns (`best_score < prev_best_score - 35`). If the position is **volatile**, it allows up to `76%` of `hard_budget` before stopping; if calm and stable, it stops cleanly at `58%` so it does not waste time starting a depth it cannot finish.
   * **Dynamic Extension Cap:** Sets `EXT_LIMIT = min(MAX_PLY - 6, depth * 2 + 2)`.
   * **Aspiration Windows (`depth >= 4` and not mate):** Instead of searching $[-100000, +100000]$, narrows the root window to $[\text{best\_score} - 30, \text{best\_score} + 30]$. Tight windows trigger far more alpha-beta cutoffs.
     * **Fail-low (`score <= alpha`):** Pulls `beta` halfway down, widens `alpha` downward by `delta`, and grows `delta` by $1.5\times$ (`delta += delta >> 1`). Past `delta > 450`, opens `alpha` all the way to `-INF`.
     * **Fail-high (`score >= beta`):** Promotes the newly discovered great `move` to the front of `root_moves`, widens `beta` upward by `delta`, and grows `delta` by $1.5\times$ (opening to `+INF` past `450`).
     * Loops until $\alpha < \text{score} < \beta$.
   * **Re-sorting `root_moves`:** After each completed depth, sorts `root_moves` so `best_move` is #1 and the remaining moves are ordered by their scores from that depth—maximizing cutoffs on the next depth.
   * **Early Mate Stop:** `if best_score >= MATE - depth - 1: break` (we already found a forced checkmate within this depth—no need to keep thinking).
8. **Clean Timeout Recovery & Legality Failsafe:**
   * If `SearchTimeout` is caught mid-depth, pops any leftover moves so `board.move_stack` returns to its exact original state (`root_stack_len`). If the partial depth finished checking move #1 and found a strictly better move (`partial_best[2] and partial_best[0] != best_move`), adopts it; otherwise safely keeps the best move from the last completed depth.
   * Final safety check: `if best_move not in legal_moves: best_move = legal_moves[0]`, then returns `best_move`.

---

## 16. End-to-End Lifecycle of a Single Move

1. `get_move()` receives the board and time limit, ages `SEARCH_GEN`, decays history tables, and populates `PATH_COUNTS` from the game's reversible move history.
2. Iterative deepening begins at `depth = 1, 2, 3, ...`.
3. At each depth, `search_root()` narrows its focus with Aspiration Windows and hands each candidate move to `negamax()`.
4. `negamax()` checks draws and `TT`, tries cached `tt_move` before generating anything else, uses Null-Move, ProbCut, RFP, Razoring, Futility, LMP, SEE, and LMR to discard 99%+ of bad lines, and drops into `quiesce()` at `depth == 0` to resolve captures safely.
5. At every quiet leaf, `evaluate()` + `evaluate_pawns()` score both middlegame and endgame simultaneously in one packed integer using pure 64-bit bitboard arithmetic and blend them by game phase.
6. The moment the clock hits `DEADLINE` (or the soft time cutoff triggers between depths), `SearchTimeout` unwinds the stack cleanly and `get_move()` returns the sharpest legal move found.