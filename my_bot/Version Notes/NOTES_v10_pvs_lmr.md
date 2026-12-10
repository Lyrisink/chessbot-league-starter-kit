# v10: principal variation search (PVS) + late-move reductions (LMR)

**File:** `bot_v10_pvs_lmr.py`

## Why we did it
After v9 (null-move pruning) the bot still reached only ~3.3 plies at 0.25 s/move. In the reference bot we studied (branch `gemini-reference`) the biggest depth gains came from searching most moves with a cheap "yes/no" window and from searching late moves shallower. These two ideas work together, so we added them in one version, each behind its own switch (`USE_PVS`, `USE_LMR`).

## Idea
- **PVS:** with good move ordering the first move of a node is usually the best one. So the first move gets a normal full-window search. Every other move is first searched with a *null window* `(alpha, alpha + 1)`, which only answers "is this move better than the best so far?". That is much cheaper than finding its exact score. Only if the answer is "yes" do we search it again with the full window.
- **LMR:** moves late in the ordered list are rarely best. We search them one ply shallower first. If such a reduced search still beats alpha (a surprise), we do not trust it and search the move again at full depth.

## What we built
- In `negamax`, the move loop now has three steps for every move after the first: (1) null-window search, possibly reduced; (2) if a reduced search beat alpha, repeat it at full depth with the same null window; (3) if the move beats alpha but is not a cutoff, search it with the full window.
- LMR only reduces a move when: it is a quiet move (no capture, no promotion), it is the 4th or later move, it is not a killer move, it does not give check, we are not in check, and `depth >= 3`. Reduction is 1 ply, 2 plies for `depth >= 6` and the 8th+ move.
- The root search uses PVS too (null window first, full re-search only if the move beats alpha).
- LMR is only used on the standard-board path (`FAST_RULES`). On non-standard boards (the finals' rule change) there is no LMR, only plain PVS.
- Switches at the top: `USE_PVS = False` gives v9 exactly; `USE_LMR = False` gives PVS only.

## Results
| Test | Result |
|---|---|
| `fixed_depth.py`, depth 5 (our laptop) | 49% of v9's nodes (503,715 to 247,636), 59% of the time |
| Best move chosen | same in 11 of 14 positions (3 differ: expected, LMR is lossy) |
| `benchmark.py`, 0.25 s (our laptop) | average depth 3.36 (same as v9), ~23.1k nodes/s |
| 40 games vs v9 (0.25 s) | **22.5 - 17.5** (17 wins, 11 draws, 12 losses) |
| Independent check (Claude sandbox, 14 random positions) | depth 4: 66% of v9's calls, same move in 13 of 14 |

## What we learned
- Half the nodes for the same depth is the biggest single saving so far. It is the evidence that PVS + LMR work.
- The benchmark depth did not move (3.36). At 0.25 s the bot can only finish about 4k nodes, so depth 4 barely completes either way. The time budget and the nodes per second are now the limit, not the search shape. (Our laptop gave ~23k nodes/s in this run versus ~41k earlier, so the machine state matters a lot: plug in and use the high-performance power mode when measuring.)
- The match result (+5 over 40 games) is positive but still within noise; the node counts are the real proof.

## Known limits / next step
About 70% of all search calls are quiescence nodes, so the next cheap saving is a leaner quiescence search (v11).

## How this version was made
The idea came from studying the reference bot. The code was written with AI assistance (Claude) into our own search, simplified (no history-based reduction adjustments, no singular extensions), and tested with `fixed_depth.py`, `benchmark.py` and `play_local.py`.
