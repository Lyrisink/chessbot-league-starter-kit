# v9: null-move pruning

**File:** `bot_v9_nullmove.py`

## Why we did it
By v8 we had cut wasted work (v7) and added a transposition table (v8), but the bot still searched only ~3.3 plies at 0.25 s/move and was stuck against stockfish1500. To find out which big ideas we were missing, we studied a much stronger, AI-generated reference bot (branch `gemini-reference`) and listed the search techniques it had and ours did not. Null-move pruning was the first one we ported, because it is simple and its effect can be measured cleanly.

## Idea
Normally a side is never worse off for having the move. So if we are already above `beta` and then "pass" (a null move), and the opponent, moving twice in a row, still cannot bring us below `beta`, then the real moves will certainly not be worse. We can stop searching this node. The check is a null-window search several plies shallower than normal, so it is cheap.

## What we built
- In `negamax`, after the TT lookup and before move generation: push `chess.Move.null()`, search at `depth - 1 - R` with the window `(-beta, -beta + 1)`, pop. If the result is `>= beta`, return it.
- `R = 2`, or 3 when `depth >= 6`.
- New parameter `allow_null` (False for the reply to a null move) so we never pass twice in a row.
- Safety conditions, each guarding a known failure:

| Condition | Why |
|---|---|
| not in check | passing in check is illegal |
| `depth >= 3` | too close to the leaves to save anything |
| `abs(beta) < MATE_BOUND` | do not prune around forced mates |
| side to move has a piece besides pawns and king | **zugzwang**: with only pawns and king, passing can be better than any move |
| `evaluate(board) >= beta` | only try when we already look good |

- A mate score from a reduced null search is not trusted: we return `beta` instead.
- Only on the standard board path (`FAST_RULES`). Non-standard boards (the finals' rule change) never use it.
- `USE_NULL_MOVE` switch at the top for A/B testing.

## Results
| Test | Result |
|---|---|
| `fixed_depth.py`, depth 4 | 89% of the nodes (129,333 to 114,625), 87% of the time |
| `fixed_depth.py`, depth 5 | 81% of the nodes (620,177 to 503,715), 75% of the time |
| Best move chosen | same in all 14 positions at both depths |
| `benchmark.py`, 0.25 s | average depth 3.29 to 3.36, nodes/s unchanged (~25.4k) |
| 40 games vs previous version (0.25 s) | 20.5 - 19.5 (17 wins, 7 draws, 16 losses) |

## What we learned
- The saving grows with depth (11% at depth 4, 19% at depth 5), so null-move pays off more once the search gets deeper.
- The 40-game result is within noise. That is not surprising: a gain of a tenth of a ply cannot be seen in 40 games. The fixed-depth node counts, which showed identical moves and fewer nodes, are the real evidence that it works.
- Our search had no null-window searches yet, so `evaluate >= beta` fires rarely at most nodes. PVS (v10) should make null-move more effective.

## Known limits / next step
Still ~3.4 plies at 0.25 s. Next: PVS and late-move reductions (v10), which should give the biggest jump in depth.

## How this version was made
The idea came from studying the reference bot. The code was written with AI assistance (Claude) into our own search, simplified (no TT-based refinement, no verification search), and tested by us with `fixed_depth.py`, `benchmark.py` and `play_local.py`.
