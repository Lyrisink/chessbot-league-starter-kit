# Version 2: Timer + iterative deepening

**File:** `bot_v2_timer.py` &nbsp;|&nbsp; **Previous version:** v1 (negamax + alpha-beta, fixed `DEPTH = 3`, material-only evaluation, no timer)
**What changed:** the search is now controlled by a clock. Everything else (evaluation, move ordering, negamax itself) is the same as v1 apart from one extra line at the top of `negamax`.

---

## 1. One-sentence summary

Instead of always searching exactly 3 moves deep, the bot searches depth 1, then 2, then 3, and so on until about 70% of the allowed time is used, and then plays the best move from the last depth it fully finished.

## 2. Where we were (v1) and why it could not be submitted

v1 searched a fixed `DEPTH = 3` and had no idea about time. The rules give a hard limit per move (0.25 s in Round 1) and **going over the limit is an instant loss**. A fixed depth is dangerous in both directions:

- in a busy position, depth 3 could take longer than 0.25 s, and we lose the game;
- in a quiet position, depth 3 might take 0.05 s, so we waste the time we were allowed to use.

## 3. The idea: iterative deepening

1. Search to depth 1 and remember the best move.
2. Search to depth 2 and remember the best move.
3. Keep going, one depth at a time.
4. When the deadline passes, **throw away the half-finished depth** and play the best move from the last *completed* one.

Why this works:

- **We always have a legal, reasonable move ready**, even if the clock runs out very early.
- **The bot uses the time it has.** A simple position reaches a deeper depth; a messy one stops sooner.
- **Re-searching the shallow depths costs almost nothing.** Each extra ply costs roughly 4 to 6 times more than the previous one, so depths 1 and 2 are tiny compared with depth 3 or 4.
- **It makes alpha-beta faster.** The best move found at depth *d* is tried first at depth *d+1*. Alpha-beta prunes the most when the best move comes first.

## 4. How it is coded, line by line

### 4.1 New names at the top of the file

```python
import time                  # standard-library module (not from `chess`)
MAX_DEPTH = 50               # a ceiling only; the clock stops us long before this
TIME_FRACTION = 0.7          # use 70% of time_limit, keep 30% as a safety margin
DEADLINE = 0.0               # set at the start of every get_move

class SearchTimeout(Exception):
    pass
```

- `time.perf_counter()` returns the current time in seconds as a float. Only *differences* mean anything, so we use it as "now".
- `DEADLINE` is a module-level (global) variable so `negamax` can read it without an extra parameter.
- `class SearchTimeout(Exception): pass` makes our **own** error type, like a named alarm. `(Exception)` means "behaves like a normal Python error" and `pass` means "nothing to add". Having our own type means `except SearchTimeout` catches only our alarm; a real bug would still crash loudly instead of being hidden.

### 4.2 The alarm inside `negamax`

```python
if time.perf_counter() > DEADLINE:
    raise SearchTimeout
```

Every call to `negamax` asks "is it past the deadline?". If so it **raises** an exception:

1. the current function stops immediately;
2. Python looks at the function that called it for a matching `try/except`; if there is none, that function stops too, and Python moves up another level;
3. this repeats until something catches it.

```
get_move                 <- has the try/except, catches it here
  negamax (depth 3)
    negamax (depth 2)
      negamax (depth 1)  <- raises here; all three negamax calls are abandoned at once
```

A plain `return` could not do this: it would exit only one level and hand a meaningless number to the caller, which would treat it as a real evaluation. The exception avoids returning anything at all. If nothing catches an exception the program crashes, which in the arena is an instant loss, so the `try/except` in `get_move` is mandatory.

### 4.3 `get_move`, line by line

```python
global DEADLINE
DEADLINE = time.perf_counter() + time_limit * TIME_FRACTION
```

In Python, a variable you **assign** inside a function is local by default. Without `global`, this line would create a new local variable, and `negamax` would still read the module-level `0.0`, so every clock check would say "out of time" and the bot would give up instantly. Rule: *reading* a global needs nothing, *assigning* needs `global`.

```python
start_len = len(board.move_stack)
```

`board.move_stack` is the list of all moves played so far. We remember its length before searching. When the alarm fires, some moves are still pushed (their `board.pop()` lines were skipped by the exception). Popping until the length is back to `start_len` restores the board exactly.

```python
moves = ordered_moves(board)
best_move = moves[0]            # safety net: never return None
if len(moves) == 1:
    return best_move            # forced move, nothing to think about
```

`sorted(...)` returns a normal Python **list**, which matters because we edit it later. `moves[0]` (counting starts at 0) is a legal move we can always fall back on.

```python
try:
    for depth in range(1, MAX_DEPTH + 1):
```

`range(1, 51)` gives 1, 2, ..., 50: the end value is excluded, hence the `+ 1`. `try:` means "if SearchTimeout is raised anywhere in here, including inside functions called from here, jump to the `except`".

```python
        alpha, beta = -MATE - 1, MATE + 1
        depth_best = None
        for move in moves:
            board.push(move)
            score = -negamax(board, depth - 1, -beta, -alpha)
            board.pop()
            if score > alpha:
                alpha = score
                depth_best = move
```

This is v1's root loop, run once per depth. The window is reset every depth because each depth is a fresh search. `depth_best = None` means "no best move found at this depth yet".

```python
        best_move = depth_best          # only reached if the whole depth finished
        depth_done = depth
        moves.remove(best_move)
        moves.insert(0, best_move)      # try this move first at the next depth
```

**Key trick:** these lines come *after* the inner loop, so they only run when the depth finished completely. If time runs out mid-depth, the exception jumps past them and `best_move` still holds the previous depth's answer. `remove` deletes an item from a list and `insert(0, x)` puts it at the front.

```python
except SearchTimeout:
    while len(board.move_stack) > start_len:
        board.pop()
```

Runs only when the alarm fired. Undo any half-played moves.

## 5. Results

- 4 games at 0.25 s against house level 1: **3 - 1** (2 wins, 2 draws).
- Thinking time averaged **0.176 s** per move (0.7 x 0.25 = 0.175 s plus a millisecond of overhead), maximum 0.180 s: the timer works and never exceeded the limit.
- Depth reached: mostly **3**, sometimes 4.

## 6. Problems seen / what came next

- Both draws were **threefold repetition** against the weakest opponent. With material as the only evaluation, every quiet move looks the same, so the bot shuffles pieces back and forth. This led to v3 (piece-square tables).
- Time is only checked at the start of `negamax`; positions with a huge number of moves are the main source of small overshoots. The 50 ms tolerance covers it, and `TIME_FRACTION = 0.7` leaves a deliberate margin because the arena machine may be slower than ours.

## 7. How to explain this version in 30 seconds

"The bot used to think a fixed 3 moves ahead, which could run out of time. Now it thinks 1 move ahead, then 2, then 3, and so on, until its time budget is nearly used. If the clock runs out in the middle of a deeper search, we throw that unfinished search away and play the answer from the last complete one. We stop the search with a custom exception that unwinds all the recursive calls at once, and each finished depth also gives the next one a good move to try first, which makes the pruning more effective."
