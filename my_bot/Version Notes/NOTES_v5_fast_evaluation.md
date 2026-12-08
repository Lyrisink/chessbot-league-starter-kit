# Version 5: Fast evaluation using bitboards

**File:** `bot_v5_fasteval.py` &nbsp;|&nbsp; **Previous version:** v4 (quiescence + repetition awareness)
**What changed:** only the **implementation** of `evaluate`. It computes exactly the same numbers as before, just faster. Search, ordering and tables are unchanged.

---

## 1. One-sentence summary

We profiled the bot, found that evaluating positions took over half of all the time, and rewrote `evaluate` to read the board's internal bitboards directly instead of building a Python object for every piece.

## 2. Where we were (v4) and what the profiler said

At 0.25 s the bot only reaches a nominal depth of 2 to 3, so **speed is strength**: more speed means more positions searched in the same time. Before changing anything we measured where the time goes, using Python's built-in `cProfile` on one middlegame position:

| Function | Calls | Time (cumulative) |
|---|---|---|
| `evaluate` (our function) | 16,786 | **1.15 s of 2.06 s = 56%** |
| inside it, `piece_map()` | 16,786 | 1.04 s |
| inside that, `piece_at()` | **501,687** | 0.51 s |
| legal move generation | ~52,000 | 0.45 s |
| `push` | ~17,000 | 0.20 s |

`board.piece_map()` builds a whole dictionary by asking "what is on this square?" for every piece and creating a `Piece` object each time: about 30 calls per evaluation. That was the bottleneck.

## 3. The idea: read the bitboards directly

A **bitboard** is a single 64-bit integer in which bit *i* is 1 if the square *i* is part of a set. python-chess already stores the position this way internally: one integer per piece type and one per colour. Instead of asking about 32 squares one by one, we ask for ten integers (5 piece types x 2 colours) and then walk over the 1-bits in each.

| Call | What it gives |
|---|---|
| `board.pieces_mask(piece_type, color)` | bitboard of all pieces of that type and colour |
| `chess.scan_forward(mask)` | loops over the squares whose bit is set |
| `mask.bit_count()` | how many bits are set (how many pieces), without looping |
| `board.king(color)` | the king's square (or `None`) |

## 4. How it is coded

```python
EVAL_PIECES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)

def evaluate(board):
    score = 0
    phase = 0
    for pt in EVAL_PIECES:
        white_mask = board.pieces_mask(pt, chess.WHITE)
        black_mask = board.pieces_mask(pt, chess.BLACK)
        white_table = WHITE_TABLE[pt]
        black_table = BLACK_TABLE[pt]
        for sq in chess.scan_forward(white_mask):
            score += white_table[sq]
        for sq in chess.scan_forward(black_mask):
            score -= black_table[sq]
        phase += PHASE_WEIGHT[pt] * (white_mask.bit_count() + black_mask.bit_count())
    ...king terms exactly as in v3/v4...
```

The scoring logic is identical to v3/v4; only the way pieces are found changed:

- no dictionary, no `Piece` objects, no per-square questions;
- piece counts for the phase come from `bit_count()`, not from looping;
- kings come from `board.king(...)`, so we no longer track them while looping.

## 5. Checks and results

**Proof that nothing changed (`compare_eval.py`).** A small script played random moves from random Chess960 starts and asserted `old.evaluate(board) == new.evaluate(board)` for every position. It printed **"all equal, 2400 positions checked"**. Always do this when optimising: a speed-up that changes the result is a bug, not an optimisation.

**Profile after the change** (same position, same 2 s budget; profiler overhead inflates the absolute numbers):

| | v4 | v5 |
|---|---|---|
| `evaluate` calls | 16,786 | 19,208 (+14%) |
| `evaluate` cumulative time | 1.15 s | 0.75 s |
| time per call | about 69 microseconds | about 39 microseconds (1.8x faster) |
| share of total time | 56% | about 36% |

So the bot searches roughly 14% more positions in the same time. That is a modest speed-up, not a revolution, because the remaining big costs (legal move generation about 30%, `push` about 14%) come from python-chess itself.

**Strength:** v5 beat v4 **13 - 7** over 20 games at 0.25 s (12 wins, 2 draws, 6 losses). With 20 games the noise is about +/- 2 points, so this is most likely a real but small improvement, consistent with the 14% speed-up.

## 6. Limits / what came next

- The remaining cost is mostly python-chess move generation and `push`/`pop`, which we cannot change; we can only reduce how often we call them (for example by generating the legal moves once per node instead of calling `is_checkmate()`, `is_game_over()` and the move generator separately).
- A further step would be **incremental evaluation** (update the score inside the search as moves are made and unmade instead of recomputing it), which is more complex.
- The evaluation still only knows material and square bonuses. The short Stockfish losses showed the bot opening with seven knight moves and leaving its king exposed. That led to v6 (development bonus + king safety).

## 7. Handy commands

```powershell
python profile_bot.py       # prints the 15 most expensive functions (tottime)
python compare_eval.py      # checks old and new evaluate agree on thousands of positions
```

If `profile_bot.py` says `name 'bot' is not defined`, check that it contains `import bot` (not `import my_bot`): the script adds the `my_bot` folder to the module path, so the file is imported as `bot`.

## 8. How to explain this version in 30 seconds

"We measured the bot with a profiler instead of guessing, and found that evaluating positions took more than half of the time, mostly because we asked the board about each piece one square at a time. Python-chess already stores each piece type as one 64-bit number, so we now read those directly and count the set bits. The scores are identical; we checked this on 2,400 positions. The evaluation became about 1.8 times faster, so the bot searches about 14% more positions per move, and it beat the previous version 13-7."
