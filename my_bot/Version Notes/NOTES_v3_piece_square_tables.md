# Version 3: Piece-square tables + better capture ordering

**File:** `bot_v3_pst.py` &nbsp;|&nbsp; **Previous version:** v2 (iterative deepening + timer, material-only evaluation)
**What changed:** the evaluation function now knows *where* pieces stand, and capture ordering uses a victim-first rule. The search is untouched.

---

## 1. One-sentence summary

Every piece now gets a bonus or penalty depending on the square it stands on (knights like the centre, pawns like advancing, the king hides early and walks to the centre late), and captures are ordered "most valuable victim first".

## 2. Where we were (v2) and the problem

v2's evaluation was just material: add up piece values for each side. That means every quiet move (no capture) scores exactly the same, so the bot picked whichever move happened to sort first, often moving a piece out and back. In the first tests this produced **draws by threefold repetition** against level 1, the weakest opponent. The bot needed a reason to prefer useful moves.

## 3. The ideas

### 3.1 Piece-square tables (PSTs)

A PST is a lookup table of 64 numbers for one kind of piece: "a knight on e4 is worth +25 extra, a knight on a1 is worth -40". The bot adds these bonuses to the material value. With this it develops pieces, centralises knights and bishops and advances pawns, using nothing but numbers; no chess rules are programmed in.

We have **7 lists**: pawn, knight, bishop, rook, queen, and **two for the king**. Each is 64 numbers written as an 8x8 grid so it looks like a board, with rank 8 on the top row (as seen from White).

### 3.2 Two king tables and the "phase"

Early in the game the king is safest tucked in a corner; in an endgame, with queens and rooks gone, it is a strong piece that should come to the centre. We blend two tables with a **phase** number:

- Each non-pawn piece adds phase points: knight 1, bishop 1, rook 2, queen 4, for both sides together. The starting position has 24.
- King bonus = `(MIDDLEGAME[sq] * phase + ENDGAME[sq] * (24 - phase)) // 24`.

At phase 24 it is 100% middlegame table; at phase 0 it is 100% endgame; in between it is a smooth mix, so the score does not jump when one rook is traded. This is called a **tapered evaluation**.

### 3.3 Capture ordering: victim first

v2 ordered captures by `value(victim) - value(attacker)`. With values like knight 300 and bishop 320 that does not guarantee the victim dominates (a queen taking a pawn scores 100 - 900 = -800, below a quiet move). The fix:

```python
return 10 * victim - attacker      # victim and attacker are piece-type NUMBERS 1..6
```

`chess.PAWN` ... `chess.KING` are the numbers 1 to 6. Since the attacker is at most 6, `10 * victim` always dominates, giving **most valuable victim, least valuable attacker**. Ordering never changes *what* the bot decides, only how much alpha-beta can prune, so there is no number to "tune" here; it only needs to be big enough.

## 4. How it is coded

### 4.1 The tables

```python
KNIGHT_BONUS = [
    -40,-25,-15,-15,-15,-15,-25,-40,     # rank 8
    ...
    -40,-25,-15,-15,-15,-15,-25,-40,     # rank 1
]
```

They are our own hand-picked simple numbers. (Public PST tables are copied everywhere, and the code-similarity check compares against public engines, so we wrote our own.)

### 4.2 `build_tables()` runs once, at load time

```python
white[piece_type] = [value + bonus[sq ^ 56] for sq in range(64)]
black[piece_type] = [value + bonus[sq] for sq in range(64)]
```

This merges **material + position** into one number per (piece, square). Setup work like this is free: importing the file may take up to 5 seconds and does not count against move time. During the search, `evaluate` just does one list lookup per piece.

### 4.3 Why `sq ^ 56`?

python-chess numbers squares a1 = 0, b1 = 1, ..., h1 = 7, a2 = 8, ..., h8 = 63: rank 1 comes first. Our tables are drawn with rank 8 first, so for a **white** piece we must flip the rows. `^` is XOR; XOR with 56 flips exactly the three rank bits (rank 1 becomes 8, 2 becomes 7, ...) and leaves the file alone.

Worked example: a white knight on e4 is square 28. `28 ^ 56 = 36`. Index 36 of the table is row 4, column 4: the central entry (+25). A **black** piece sees the board upside-down, so its table needs no flip: a black knight on e5 (square 36) is used directly and gets the same +25. Mirror squares get mirror bonuses.

### 4.4 How `evaluate` flows

1. Loop over every piece with `board.piece_map().items()` (gives `(square, piece)` pairs).
2. Kings are skipped but remembered; for all other pieces add the phase points and add White's table value (or subtract Black's).
3. Cap phase at 24 (promotions can push it above).
4. Add the blended king terms.
5. Flip the sign if it is Black's turn: negamax needs the score from the **side to move's** point of view.

## 5. Results

At 0.25 s per move:

| Opponent | Result |
|---|---|
| house level 1 (4 games) | **4 - 0** |
| house level 2 (6 games) | **6 - 0** |
| v2 (10 games, `bot_v2_timer.py`) | **7.5 - 2.5** (5 wins, 5 draws, 0 losses) |

- Thinking time stayed at about 0.176 s average. One move reached 0.248 s (just under the 0.25 s limit), which is why `TIME_FRACTION` stays at 0.7 and not higher.
- Half of the games against v2 were still **threefold-repetition draws**, some after only 20 to 30 plies. That pointed at the next problem (v4).

## 6. Limits / what came next

- The numbers are hand-picked and untuned.
- The pawn table gives d- and e-pawns the biggest bonus, which is a standard-chess idea. In Chess960 the best opening pawn moves depend on the starting position, so the pawn table is only a rough guide.
- `evaluate` uses `board.piece_map()`, which turned out to be slow (fixed in v5).
- The search can still not "see" a recapture just beyond its depth (fixed in v4), and it does not know that repeating a position is a draw.

## 7. How to explain this version in 30 seconds

"Each piece gets a cheat sheet of 64 numbers saying how good each square is for it. The evaluation adds the piece's value plus its square bonus for both sides and subtracts. The king has two cheat sheets, one for the early game and one for the endgame, and we blend them depending on how much material is left on the board. We compute the combined material-plus-square numbers once when the file loads, so during the search evaluation is just table lookups. For move ordering, we try captures of the most valuable piece first by the cheapest attacker, because that lets alpha-beta cut off more."
