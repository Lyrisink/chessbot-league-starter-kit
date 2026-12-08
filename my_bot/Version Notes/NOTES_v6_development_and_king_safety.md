# Version 6: Development bonus + King pawn-shield

**File:** `bot.py` (v6) &nbsp;|&nbsp; **Previous version:** v5 (fast bitboard `evaluate`, saved as `bot_v5_fasteval.py`)
**What changed:** only the evaluation function (`evaluate`) and two small set-up tables. The search (negamax, alpha-beta, quiescence, timer, repetition check) is untouched.

---

## 1. One-sentence summary

The bot now gets a small bonus for every knight/bishop that has left its back rank, and a small bonus for every friendly pawn standing in front of its king, so it develops all its pieces and keeps its king sheltered instead of only moving knights.

## 2. Where we were (v5) and what the games showed

v5 scored 13-7 against the version before it, so it was a real step forward (mostly from speed). But in the Stockfish practice games, the shortest losses showed two kinds of problem:

| Game | What happened | Cause |
|---|---|---|
| Loss as White vs stockfish1320 | The bot's first **seven** moves were all knight moves (Nc3, Nb3, Ne4, Ng5, Nxh7, Ng5, Nf3). Its bishops and queen never moved, the king stayed in the centre, and knight checks harassed it until it was mated. | **Evaluation:** nothing rewards getting the *other* pieces out or keeping the king safe. |
| Loss as Black, 18 moves | White sacrificed a knight with check (Nh6+), and after `gxh6` the queen + bishop on the long diagonal mated on h8. | **Search:** we only look ~3 plies ahead and quiescence ignores checks. **Not fixed in this version** (planned for v7, a check extension). |

This version fixes the first problem only. One fix per version means we can measure each one separately.

## 3. The ideas

### 3.1 Development bonus

*Development* means moving your knights and bishops off the back rank, where they do nothing, into the game.

- For each side, count the knights and bishops that are **not** on their own back rank (rank 1 for White, rank 8 for Black).
- Give `DEVELOPMENT_BONUS = 12` points per such piece.

Why it is good for **Chess960**: in every Chess960 start, all the minor pieces are on the back rank. So "has it left the back rank?" is a rule that works for any starting position. We never have to say which squares are the good ones; the search finds the moves that get the pieces out.

Why it helps the knight-only problem: a knight that is already developed gets nothing extra for moving again, but an *undeveloped bishop* becomes worth +12 once it comes out. Now "free a bishop with a pawn move, then play the bishop" scores better than "move the same knight a fourth time".

### 3.2 King pawn-shield

A king is safest when pawns stand directly in front of it. For each king:

- look at the **three files** centred on the king (its own file and the two neighbours);
- count friendly pawns **one square in front** ("near"): `SHIELD_NEAR = 9` points each;
- count friendly pawns **two squares in front** ("far"): `SHIELD_FAR = 4` points each.

Example: White king on g1, pawns on f2, g2, h2: three near pawns = 3 x 9 = **27**. If the g-pawn moves to g3: 2 near + 1 far = 18 + 4 = **22**, so the shield cost 5 points. Pushing it to g4 (three squares ahead) costs the full 9. So the bot is nudged not to throw away the pawns around its king for no reason, but it can still do it when something better is on offer.

### 3.3 Both terms fade with the game phase

Both terms are multiplied by `phase / 24`, using the same *phase* number as the king tables (24 = full starting material, 0 = bare endgame). In the opening they count fully. As pieces are traded they shrink, because in an endgame you want your king active and pieces trade off anyway.

## 4. How it is coded

### 4.1 New constants

```python
DEVELOPMENT_BONUS = 12
SHIELD_NEAR = 9
SHIELD_FAR = 4
NOT_RANK_1 = chess.BB_ALL ^ chess.BB_RANK_1
NOT_RANK_8 = chess.BB_ALL ^ chess.BB_RANK_8
```

A **bitboard** is one 64-bit integer where bit *i* means "square *i*". Python-chess stores the board this way. `BB_RANK_1` has the eight bits of rank 1 set; `BB_ALL ^ BB_RANK_1` ("everything except rank 1") has the other 56 set.

Useful bitboard operations used here:

| Operation | Meaning |
|---|---|
| `a & b` | squares that are in **both** sets |
| `a \| b` | squares in **either** set |
| `x.bit_count()` | how many squares are in the set (number of 1 bits) |

So `(white_minors & NOT_RANK_1).bit_count()` = "how many white knights/bishops are *not* on rank 1".

### 4.2 `build_shield_masks()` runs once, at load time

For every one of the 64 possible king squares it precomputes a bitboard of the "near" squares and a bitboard of the "far" squares, separately for White (pawns in front = higher ranks) and Black (lower ranks). It builds four lists of 64 numbers: `WHITE_SHIELD_NEAR`, `WHITE_SHIELD_FAR`, `BLACK_SHIELD_NEAR`, `BLACK_SHIELD_FAR`.

This is the same trick as the piece-square tables: do the work once at import (we have 5 seconds), so each evaluation is just a table lookup.

### 4.3 Changes inside `evaluate`

1. While looping over piece types, we now also remember the pawn bitboards and merge the knight and bishop bitboards into `white_minors` / `black_minors`.
2. After the phase is known, **development**:

```python
dev_white = (white_minors & NOT_RANK_1).bit_count()
dev_black = (black_minors & NOT_RANK_8).bit_count()
score += DEVELOPMENT_BONUS * dev_white * phase // 24
score -= DEVELOPMENT_BONUS * dev_black * phase // 24
```

3. For each king, next to the existing king-table term, **shield**:

```python
shield = (SHIELD_NEAR * (white_pawns & WHITE_SHIELD_NEAR[white_king]).bit_count()
          + SHIELD_FAR * (white_pawns & WHITE_SHIELD_FAR[white_king]).bit_count())
score += shield * phase // 24
```

   (`white_pawns & mask` = "my pawns that sit on shield squares"; `.bit_count()` counts them.) Black does the same with its own masks and `score -=`.

### 4.4 Why each side is computed separately

Python's `//` rounds toward minus infinity, so `-7 // 2` is -4 but `7 // 2` is 3. If we added White's and Black's bonuses together *before* dividing, a position and its colour-swapped mirror could differ by 1 point. Computing each side's bonus on its own (always positive), then adding or subtracting, keeps the evaluation **exactly symmetric**: the same position with colours swapped scores the same for the side to move.

## 5. Checks run on this version

- **Symmetry test:** for 3,183 random Chess960 positions, `evaluate(board) == evaluate(board.mirror())`. Passed.
- **Balanced start:** `evaluate` returns 0 for several Chess960 start positions. Passed.
- **Speed:** the new `evaluate` took about 5.9 microseconds per call versus 5.4 for v5 in a quick benchmark (roughly 10% slower per call). Expect depth to stay about the same.
- **Legality and time:** `get_move` returned legal moves in 12 test positions, worst time 0.175 s at a 0.25 s limit. It still finds a mate in one.
- **Sanity from the normal start (position 518), White's point of view:** `1.Nf3` scores +52, `1.e4` +16, `1.a3` +2. The development bonus makes developing moves more attractive than pointless pawn moves. This is only one start position, so it shows the direction, not proof of strength.

**Not yet measured:** playing strength. That needs games (section 6).

## 6. How to test strength

Back up the previous version first, then run these:

```powershell
Copy-Item my_bot\bot.py my_bot\bot_v5_fasteval.py     # BEFORE replacing bot.py with v6
python play_local.py --vs my_bot/bot_v5_fasteval.py --games 20 --time 0.25 2>&1 | Select-String -NotMatch "depth reached"
python play_local.py --vs stockfish1320 --games 10 --time 0.25 --stockfish "<path to stockfish.exe>" --pgn v6_sf1320.pgn 2>&1 | Select-String -NotMatch "depth reached"
```

What to look for:

1. Score against v5. Twenty games is noisy (about +/- 2 points), so 11-9 means "no clear change", 13-7 or better means a real gain. If it is clearly below 9-11, the weights are probably too high.
2. In the PGNs: does the bot still make long runs of knight moves in the opening? Does it castle / keep pawns near its king?
3. Thinking time stays under 0.25 s.

## 7. Limits and what comes next

- **The weights (12, 9, 4) are guesses**, chosen so each term is worth about a tenth of a pawn per piece or pawn. They should be tuned by self-play; too large and the bot will sacrifice real material just to develop.
- The shield counts pawns only. It ignores open files, enemy pieces aiming at the king and attacks around the king. A full king-safety term is much more expensive in Python.
- The knight-sacrifice mate is **not** addressed here. That needs search: a **check extension** (search one extra ply when the side to move is in check). Planned as v7.

## 8. How to explain this version in 30 seconds

"Before, the bot only knew how much each piece is worth and which squares suit it, so in the opening it kept moving one knight around and left its king and other pieces at home. Now the evaluation also gives a small bonus for each knight or bishop that has left the back rank and for each pawn sheltering the king. Both bonuses fade out as pieces are traded off. We computed all the king-shield squares once when the file loads, so using them during the search costs almost nothing."
