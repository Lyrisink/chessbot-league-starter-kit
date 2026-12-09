# v7: trimmed per-node game-over checks

**File:** `bot_v7.py` (the backup was taken after the transposition table went in, so it also contains the v8 code; see the v8 notes)

## Why we did it
Profiling v6 at 0.25 s/move (`profile_bot.py`) showed where the time went:

| Part | Share of time |
|---|---|
| `evaluate` | ~29% |
| `ordered_moves` | ~20% |
| `is_game_over` / `outcome` called at every node | ~16% |
| `push` | ~11% |

The game-over checks were the cheapest big win: at every node we called `is_checkmate()` and `is_game_over()`, and each one repeats work (`is_check()`, a move generator, insufficient-material test).

## What changed
- One `is_check()` per node, reused for the check extension and for mate detection.
- Move generation happens **once**; an empty move list means checkmate or stalemate, so no separate game-over test is needed.
- Repetition is tested first and cheaply (`halfmove_clock >= 4` before `is_repetition(2)`).
- Insufficient-material and stalemate-at-the-leaf tests only run when 10 pieces or fewer are on the board.
- **`FAST_RULES` switch:** these shortcuts assume standard chess (no legal moves = mate or stalemate). They are only used when `type(board) is chess.Board`. For any other board class (the finals' rule change) the bot falls back to the original rule-agnostic checks. This keeps us safe if the rules change.

## Results (0.25 s/move)
| Test | v6 | v7 |
|---|---|---|
| Nodes per second | 35.4k | 41.9k and 42.4k (two runs) |
| Average completed depth | 3.29 | 3.43 and 3.50 |
| Match vs `bot_v6.py`, 20 games | | 11-9 for v7 |
| Slowest move | | 0.199 s, no crashes |

Fallback path check: with `--variant threecheck` the bot ran fine (2-0 vs level2).

## What we learned
- Cutting wasted work gives depth for free, but only ~0.2 ply here. The match score (11-9) is within noise for 20 games, so we should not claim a big strength gain, just a speed gain.
- Keeping a safe fallback for non-standard boards costs almost nothing and protects us in the finals.

## Known limits / next step
Depth is still only ~3.5. Next: a transposition table (v8), then pruning (null-move, LMR).
