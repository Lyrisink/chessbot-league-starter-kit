# v11: leaner quiescence search

**File:** `bot_v11_qsearch.py`

## Why we did it
Counting calls in the fixed-depth runs showed that about 70% of all search calls are quiescence nodes (the "only look at captures" search at the leaves). So that is where cheap pruning pays most. The reference bot prunes there too (delta pruning and a full static exchange evaluation); we wrote a simpler version we can explain line by line.

## Idea
At a quiescence node we only try captures. Two kinds of captures almost never matter, so we skip them before pushing the move:
1. **Delta pruning.** If `stand_pat + value of the captured piece + margin` is still below `alpha`, then even winning that piece cannot save the position, so skip it.
2. **Losing captures ("SEE-lite").** If a clearly bigger piece takes a smaller one on a square the opponent still guards (rook takes a defended pawn), it just loses material, so skip it.

## What we built
- In `quiesce`, captures are scored once (victim and attacker are looked up once, same most-valuable-victim / least-valuable-attacker order as before) and checked before `push`.
- Delta pruning uses `DELTA_MARGIN = 200`. Losing-capture pruning uses `board.attackers_mask(enemy, square)` and `LOSING_MARGIN = 50` (so bishop takes knight, which is almost an even trade, is never skipped).
- Promotions are never pruned.
- Both rules are only used on the standard-board path (`FAST_RULES`). Non-standard boards use the old quiescence.
- `USE_QPRUNE = False` gives exactly v10 (we checked that the moves are identical).

## Known weakness of the simplification
`attackers_mask` is not a real static exchange evaluation: it ignores x-rays and does not notice that a defender is pinned. Both mistakes are rare and only make the bot skip a capture it should have looked at; they never make it play an illegal move.

## Results (measured in a Claude sandbox, python-chess 1.11.2, not on our laptop)
| Test | Result |
|---|---|
| Fixed depth 4, 14 random middlegame positions | 68% of v10's calls, 67% of the time |
| Fixed depth 5, same positions | 72% of the calls, 70% of the time |
| Best move chosen | same in 12 of 14 positions at both depths |
| `USE_QPRUNE = False` | identical moves to v10 |
| Non-standard boards (threecheck, king of the hill) | legal moves, fallback path used |
| 64 self-play games vs v10 at 0.12 s/move | **30.5 - 33.5** (47.7%) |

Our own numbers (fill in from `fixed_depth.py`, `benchmark.py` and a 40-game match vs `bot_v10_pvs_lmr.py`): _to be added_

## What we learned
- Saving about 30% of the calls at a fixed depth did **not** show up as extra strength in self-play: 30.5 of 64 is a coin flip. A node saving only becomes strength if it buys depth, and at 0.25 s we are limited by nodes per second.
- This is a good reminder that a pruning rule has a price (a few skipped good captures) and has to earn it in games, not only in node counts.

## Decision rule we used
Keep v11 only if our own 40-game match vs v10 is not clearly worse (18.5 of 40 or better); otherwise set `USE_QPRUNE = False` and say so in the README.

## Known limits / next step
The search is still shallow (~3.4 plies). Next: forward pruning near the leaves (reverse futility, futility) and a better use of the time budget.

## How this version was made
The idea came from studying the reference bot. The code was written with AI assistance (Claude) into our own quiescence search, simplified on purpose (no full SEE), and tested with a fixed-depth script and self-play games.
