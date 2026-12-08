# Version 4: Quiescence search + repetition awareness

**File:** `bot_v4_quiesce.py` &nbsp;|&nbsp; **Previous version:** v3 (piece-square tables)
**What changed:** two additions to the search: (1) at the end of the search, keep playing out captures before evaluating; (2) treat a repeated position as a draw during the search.

---

## 1. One-sentence summary

The bot no longer judges a position in the middle of a capture sequence (it plays the captures out first), and it now knows that repeating a position counts as a draw, so it avoids repeating when ahead and goes for it when behind.

## 2. Where we were (v3) and the two problems

1. **The horizon problem.** When `depth == 0`, v3 called `evaluate()` immediately. Suppose the last move of the search is our queen capturing a pawn. The static score says "we are a pawn up". But the pawn was defended, and the recapture that wins our queen happens one ply beyond the horizon. The bot thinks it won a pawn and actually lost a queen.
2. **Blindness to repetition.** About half of the games against v2 ended in threefold repetition. python-chess's `board.is_game_over()` does **not** count threefold repetition by default (that has to be claimed), but the arena does count it as a draw. So the search had no idea that repeating moves leads to a draw.

## 3. The ideas

### 3.1 Quiescence search

A position is **quiet** when nothing is about to be captured. Only quiet positions can be evaluated reliably. So at depth 0, instead of evaluating, we continue searching **captures only** until things calm down, and then evaluate.

The key concept is **stand pat**: capturing is optional, so a position is worth *at least* its static evaluation (we can just stop capturing). This stops the bot being forced into bad captures and keeps the search small.

### 3.2 Repetition as a draw inside the search

If a position repeats once inside the search, the opponent could steer into repeating it again, so engines score it as a draw (0) straight away. That has the right effect:

- when we are **ahead**, 0 is worse than our advantage, so we avoid repeating;
- when we are **behind**, 0 is better than losing, so we happily repeat.

## 4. How it is coded

### 4.1 `ordered_captures`

```python
def ordered_captures(board):
    return sorted(board.generate_legal_captures(),
                  key=lambda m: move_score(board, m), reverse=True)
```

`generate_legal_captures()` is a python-chess method that yields only capturing moves (en passant included). We sort them with the same victim-first `move_score` as v3.

### 4.2 `quiesce`

```python
def quiesce(board, alpha, beta):
    if time.perf_counter() > DEADLINE:
        raise SearchTimeout
    stand_pat = evaluate(board)
    if stand_pat >= beta:
        return stand_pat
    if stand_pat > alpha:
        alpha = stand_pat
    best = stand_pat
    for move in ordered_captures(board):
        board.push(move)
        score = -quiesce(board, -beta, -alpha)
        board.pop()
        if score > best:
            best = score
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best
```

- The **time check** is the same alarm as in `negamax`; capture chains can be long, so quiescence needs it too.
- `stand_pat` is the score if we simply stop here.
- `if stand_pat >= beta: return` is the same cutoff as in alpha-beta: the position is already so good for the mover that the player above would never allow it, so don't search further.
- `best = stand_pat` starts the "best so far" from the do-nothing score (instead of `-MATE` as in `negamax`).
- The loop is the same alpha-beta loop as `negamax`, but over **captures only** and calling `quiesce`. It ends by itself when no captures remain, because material is finite.

### 4.3 The two changes in `negamax`

```python
if board.halfmove_clock >= 4 and board.is_repetition(2):
    return 0
if depth == 0:
    return quiesce(board, alpha, beta)      # was: evaluate(board)
```

- `board.is_repetition(2)` asks "has this position already occurred at least twice, counting now?" So it fires on the **first repeat**, not the third.
- `board.halfmove_clock` counts plies since the last capture or pawn move. A position cannot repeat in fewer than 4 plies, so the guard avoids the (slow) history scan at most nodes. It is purely a speed guard, though it assumes normal rules.
- `depth == 0` now calls `quiesce` instead of `evaluate`. Nothing else in the search changed.

## 5. Results

At 0.25 s per move:

| Opponent | Result |
|---|---|
| v3 (20 games, `bot_v3_pst.py`) | **20 - 0**, no draws |
| house level 2 (6 games) | **6 - 0** |

This was a bigger jump than adding the piece-square tables. The `depth reached` figure dropped to mostly 2 to 3 (each leaf is now more expensive), but play was clearly stronger: a shallower search that sees through trades beats a deeper one that does not.

Practice against Stockfish (practice only, never in the submission), 10 games each at 0.25 s:

| Opponent | Result |
|---|---|
| `stockfish-skill0` | 6.5 - 3.5 |
| `stockfish1320` | 4 - 6 |
| `stockfish1500` | 4.5 - 5.5 |

With 10 games the noise is about +/- 1.5 points, so the 1320 and 1500 scores are effectively the same. The README says secret house level 3 is roughly even with `stockfish1500`.

## 6. Limits / what came next

- Quiescence only searches captures. It ignores checks, so a forced mate that begins with a quiet check or a sacrifice can be missed (seen in a short loss: Nh6+ followed by Qxh8#).
- All mates score the same `-MATE`, so the bot cannot tell a mate in 1 from a mate in 5.
- `evaluate` is called at every quiescence node, so its speed now matters a lot. Profiling it led to v5.
- If the finals change the rules about draws or the move clock, the `halfmove_clock >= 4` guard in the repetition check should be revisited.

## 7. How to explain this version in 30 seconds

"At the end of the search the bot used to judge the position immediately, even in the middle of a trade, so it could think it had won a pawn when its queen was about to be taken. Now, at the end it first plays out all the captures, and only then judges a calm position; capturing is optional, so a position is worth at least its static score. We also made the search treat a repeated position as a draw, so the bot avoids repeating when it is ahead and allows it when it is behind."
