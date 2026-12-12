# Chessbot League bot -- v12: full search, evaluation, and cache upgrade (final)
# Builds on v11 (iterative deepening + negamax/alpha-beta + quiescence + TT + NMP + PVS + LMR)
# Adds: fixed-size O(1) TT/eval/pawn caches, packed MG/EG PeSTO evaluation (mobility, pawn structure,
# threats, king safety, endgame scaling), real SEE + fast check filter, deferred TT-move generation,
# singular extensions, ProbCut, RFP/razoring/futility/LMP/SEE pruning, logarithmic history-modulated LMR,
# countermove + piece-to/continuation/capture history, aspiration windows, and variant-safe hooks.
# HOW THIS BOT WORKS
# get_move() is the entry point. It uses iterative deepening: search 1 move
# ahead, then 2, then 3... until the time budget is nearly spent, and always
# keeps the best move of the last finished depth.
# Each depth runs negamax (a compact form of minimax) with alpha-beta pruning,
# which skips branches that cannot change the final answer. When depth reaches
# 0 we call quiesce(), which keeps playing out captures so we never score a
# position in the middle of an exchange.
# evaluate() scores a position in centipawns (100 = one pawn) from the side-to-
# move's point of view.
# Everything else (transposition table, killers, history, pruning) only makes
# the search faster or better ordered. None of it changes the rules of chess.
# File layout: settings > lookup tables > evaluation > move ordering >
# quiescence > negamax > get_move.
import math
import time
from operator import itemgetter
import chess

# ---------- search, timing, and table sizes ----------
INF = 100_000
MATE = 30_000
MATE_BOUND = 29_000      # any score beyond this means "a forced mate was found"
NO_EVAL = -999_999

MAX_DEPTH = 50
MAX_PLY = 64
TIME_FRACTION = 0.74     # arena-safe cap on the referee's per-move clock
TIME_MARGIN = 0.055      # always leave at least 55 ms for board rebuild + Python overhead
MIN_TIME_BUDGET = 0.015
# Clock time at which the current search must stop (set in get_move).
DEADLINE = float("inf")

# Power-of-two fixed-size tables: O(1) lookup, bounded RAM, zero dict-clear spikes
# Stored-score types: EXACT = true score, LOWER = at least this (a beta
# cutoff), UPPER = at most this.
EXACT, LOWER, UPPER = 0, 1, 2
TT_SIZE = 65_536
TT_MASK = TT_SIZE - 1
EVAL_CACHE_SIZE = 32_768
EVAL_CACHE_MASK = EVAL_CACHE_SIZE - 1
PAWN_CACHE_SIZE = 8_192
PAWN_CACHE_MASK = PAWN_CACHE_SIZE - 1
MAX_HIST = 16_384

# Sort key: orders (score, ...) tuples by their score.
FIRST = itemgetter(0)

# ---------- feature switches (for A/B testing and ablation) ----------
USE_NULL_MOVE = True     # adaptive null-move pruning with deep zugzwang verification
USE_PVS = True           # principal variation search (null-window tests after first move)
USE_LMR = True           # logarithmic, history-modulated late-move reductions
USE_QPRUNE = True        # delta pruning + real SEE losing-capture pruning in quiescence
USE_FORWARD_PRUNE = True # reverse futility, razoring, futility, LMP, and SEE pruning
USE_PROBCUT = True       # shallow capture verification when well above beta
USE_SINGULAR = True      # extend a TT move that clearly dominates all alternatives
USE_ASPIRATION = True    # narrow root search window around the previous depth's score


# Raised deep inside the search when time runs out; get_move catches it and
# keeps the last good result.
class SearchTimeout(Exception):
    __slots__ = ()


# ---------- packed (middlegame, endgame) score helpers ----------
# Storing both middlegame and endgame weights in one integer lets us add both phases
# in a single operation inside the hot evaluation loops (mg fits in [-131072, 131071]).
PACK_SHIFT = 18
PACK_HALF = 1 << (PACK_SHIFT - 1)


# E.g. packScore(10, 20) is ONE integer holding mg=10 and eg=20, so adding two
# packed values adds both phases.
def packScore(mg: int, eg: int) -> int:
    return (eg << PACK_SHIFT) + mg


# ---------- bitboard constants and precomputed lookup tables ----------
# A bitboard is a 64-bit integer with one bit per square (bit 0 = a1 ... bit 63
# = h8). Bitwise AND/OR on whole boards is much faster than looping over
# squares.
FULL_BB = 0xFFFFFFFFFFFFFFFF
NOT_A_FILE = 0xFEFEFEFEFEFEFEFE
NOT_H_FILE = 0x7F7F7F7F7F7F7F7F
FILE_A = 0x0101010101010101
FILE_H = 0x8080808080808080
LIGHT_SQUARES = 0x55AA55AA55AA55AA
DARK_SQUARES = 0xAA55AA55AA55AA55
RANK_1 = 0x00000000000000FF
RANK_2 = 0x000000000000FF00
RANK_7 = 0x00FF000000000000
RANK_8 = 0xFF00000000000000
EDGE_RANKS = 0xFF000000000000FF
OUTPOST_WHITE = 0x0000FFFFFF000000   # ranks 4, 5, 6
OUTPOST_BLACK = 0x000000FFFFFF0000   # ranks 3, 4, 5
CENTER_4 = 0x0000001818000000        # d4, e4, d5, e5

# python-chess exposes precomputed sliding-attack tables; use them directly when available
HAS_FAST_ATTACKS = hasattr(chess, "BB_DIAG_ATTACKS")
if HAS_FAST_ATTACKS:
    KNIGHT_ATT = chess.BB_KNIGHT_ATTACKS
    KING_ATT = chess.BB_KING_ATTACKS
    DIAG_ATT = chess.BB_DIAG_ATTACKS
    DIAG_MASK = chess.BB_DIAG_MASKS
    FILE_ATT = chess.BB_FILE_ATTACKS
    FILE_MASK = chess.BB_FILE_MASKS
    RANK_ATT = chess.BB_RANK_ATTACKS
    RANK_MASK = chess.BB_RANK_MASKS
else:
    KNIGHT_ATT = [0] * 64
    KING_ATT = [0] * 64
    DIAG_ATT = DIAG_MASK = FILE_ATT = FILE_MASK = RANK_ATT = RANK_MASK = None

# Per-square lookup tables (index = square 0..63), filled once by
# buildBitboardTables() below.
WHITE_PAWN_ATT = [0] * 64
BLACK_PAWN_ATT = [0] * 64
WHITE_SHIELD_NEAR = [0] * 64
WHITE_SHIELD_FAR = [0] * 64
BLACK_SHIELD_NEAR = [0] * 64
BLACK_SHIELD_FAR = [0] * 64
WHITE_STORM_5 = [0] * 64
WHITE_STORM_6 = [0] * 64
BLACK_STORM_4 = [0] * 64
BLACK_STORM_3 = [0] * 64
WHITE_KING_ZONE = [0] * 64
BLACK_KING_ZONE = [0] * 64
WHITE_AHEAD_RAY = [0] * 64
BLACK_AHEAD_RAY = [0] * 64
WHITE_BEHIND_RAY = [0] * 64
BLACK_BEHIND_RAY = [0] * 64
QUEEN_RAYS = [0] * 64
CENTER_DIST = [0] * 64
CORNER_LIGHT = [0] * 64
CORNER_DARK = [0] * 64
CHEBYSHEV = [[0] * 64 for _ in range(64)]

FILE_BB = tuple(FILE_A << f for f in range(8))
ADJ_FILE_BITS = tuple(
    ((1 << (f - 1)) if f > 0 else 0) | ((1 << (f + 1)) if f < 7 else 0)
    for f in range(8)
)
KING_FILE_BITS = tuple((1 << f) | ADJ_FILE_BITS[f] for f in range(8))


def buildBitboardTables() -> None:
    """Runs ONCE when the file is loaded. Precomputes masks for king shields, pawn storms,
    attack zones, passed-pawn rays, distances, and check-detection rays."""
    for sq in range(64):
        r, f = sq >> 3, sq & 7
        CENTER_DIST[sq] = max(3 - f, f - 4) + max(3 - r, r - 4)
        CORNER_LIGHT[sq] = min((7 - r) + f, r + (7 - f))
        CORNER_DARK[sq] = min(r + f, (7 - r) + (7 - f))

        # Pawn attack squares from sq
        wa = 0
        if r < 7:
            if f > 0:
                wa |= 1 << (sq + 7)
            if f < 7:
                wa |= 1 << (sq + 9)
        WHITE_PAWN_ATT[sq] = wa

        ba = 0
        if r > 0:
            if f > 0:
                ba |= 1 << (sq - 9)
            if f < 7:
                ba |= 1 << (sq - 7)
        BLACK_PAWN_ATT[sq] = ba

        # File rays strictly ahead of and behind sq (for passed pawns and rooks behind passers)
        fmask = FILE_BB[f]
        below = (1 << sq) - 1
        above = (~((1 << (sq + 1)) - 1)) & FULL_BB
        WHITE_AHEAD_RAY[sq] = fmask & above
        WHITE_BEHIND_RAY[sq] = fmask & below
        BLACK_AHEAD_RAY[sq] = fmask & below
        BLACK_BEHIND_RAY[sq] = fmask & above

        if not HAS_FAST_ATTACKS:
            ka = 0
            for dr, df in (
                (-2, -1), (-2, 1), (-1, -2), (-1, 2),
                (1, -2), (1, 2), (2, -1), (2, 1),
            ):
                nr, nf = r + dr, f + df
                if 0 <= nr < 8 and 0 <= nf < 8:
                    ka |= 1 << ((nr << 3) | nf)
            KNIGHT_ATT[sq] = ka

            ga = 0
            for dr in (-1, 0, 1):
                for df in (-1, 0, 1):
                    if dr or df:
                        nr, nf = r + dr, f + df
                        if 0 <= nr < 8 and 0 <= nf < 8:
                            ga |= 1 << ((nr << 3) | nf)
            KING_ATT[sq] = ga

        # King danger zone: the king's 3x3 ring plus one rank forward
        kRing = KING_ATT[sq] | (1 << sq)
        WHITE_KING_ZONE[sq] = kRing | ((kRing << 8) & FULL_BB)
        BLACK_KING_ZONE[sq] = kRing | (kRing >> 8)

        # Pawn shield and enemy pawn storm masks (clamped off edges so a/h-file kings still use 3 files)
        cf = 1 if f == 0 else (6 if f == 7 else f)
        wsn = wsf = bsn = bsf = 0
        ws5 = ws6 = bs4 = bs3 = 0
        for df in (-1, 0, 1):
            nf = cf + df
            if r + 1 < 8:
                wsn |= 1 << (((r + 1) << 3) | nf)
            if r + 2 < 8:
                wsf |= 1 << (((r + 2) << 3) | nf)
            if r - 1 >= 0:
                bsn |= 1 << (((r - 1) << 3) | nf)
            if r - 2 >= 0:
                bsf |= 1 << (((r - 2) << 3) | nf)
            ws5 |= 1 << ((4 << 3) | nf)
            ws6 |= 1 << ((5 << 3) | nf)
            bs4 |= 1 << ((3 << 3) | nf)
            bs3 |= 1 << ((2 << 3) | nf)
        WHITE_SHIELD_NEAR[sq] = wsn
        WHITE_SHIELD_FAR[sq] = wsf
        BLACK_SHIELD_NEAR[sq] = bsn
        BLACK_SHIELD_FAR[sq] = bsf
        WHITE_STORM_5[sq] = ws5
        WHITE_STORM_6[sq] = ws6
        BLACK_STORM_4[sq] = bs4
        BLACK_STORM_3[sq] = bs3

        # Chebyshev distances + queen rays (used to detect possible discovered checks)
        qr = 0
        for sq2 in range(64):
            r2, f2 = sq2 >> 3, sq2 & 7
            dr = abs(r - r2)
            df = abs(f - f2)
            CHEBYSHEV[sq][sq2] = dr if dr >= df else df
            if sq != sq2 and (r == r2 or f == f2 or dr == df):
                qr |= 1 << sq2
        QUEEN_RAYS[sq] = qr


buildBitboardTables()

# ---------- evaluation weights and piece-square tables ----------
# Tapered material values (indexed by chess.PAWN=1 .. chess.KING=6) and SEE values.
MAT_MG = (0, 84, 336, 362, 480, 1020, 0)
MAT_EG = (0, 95, 282, 300, 514, 940, 0)
SEE_VALUES = (0, 100, 320, 335, 500, 950, 20_000)

# PeSTO-calibrated piece-square tables.
# Written from WHITE's side: the top row is rank 8, the bottom row is rank 1.
# A piece-square table (PST) rewards or penalises a piece for standing on a
# square, e.g. knights like the centre and dislike the rim.
RAW_PST_MG = {
    chess.PAWN: (
          0,   0,   0,   0,   0,   0,   0,   0,
         84,  90,  90,  82,  82,  90,  90,  84,
         12,  20,  28,  36,  36,  28,  20,  12,
         -4,   4,  12,  24,  24,  12,   4,  -4,
        -12,  -4,   4,  18,  18,   4,  -4, -12,
        -16,  -6,  -2,   4,   4,  -2,  -6, -16,
        -18,  -4,  -8, -14, -14,  -8,  -4, -18,
          0,   0,   0,   0,   0,   0,   0,   0,
    ),
    chess.KNIGHT: (
        -64, -42, -30, -24, -24, -30, -42, -64,
        -38, -14,   0,   6,   6,   0, -14, -38,
        -24,   8,  18,  28,  28,  18,   8, -24,
        -16,  10,  22,  32,  32,  22,  10, -16,
        -14,   6,  18,  24,  24,  18,   6, -14,
        -20,   2,  14,  16,  16,  14,   2, -20,
        -36, -18,  -6,   0,   0,  -6, -18, -36,
        -56, -34, -22, -16, -16, -22, -34, -56,
    ),
    chess.BISHOP: (
        -26, -14, -12, -10, -10, -12, -14, -26,
        -14,   4,   2,   4,   4,   2,   4, -14,
        -10,  12,  18,  16,  16,  18,  12, -10,
         -6,  10,  16,  24,  24,  16,  10,  -6,
         -6,  12,  14,  22,  22,  14,  12,  -6,
         -8,  14,  16,  14,  14,  16,  14,  -8,
        -10,  14,   4,   6,   6,   4,  14, -10,
        -22, -12, -10,  -8,  -8, -10, -12, -22,
    ),
    chess.ROOK: (
         10,  14,  16,  20,  20,  16,  14,  10,
         18,  24,  28,  32,  32,  28,  24,  18,
         -4,   2,   6,  10,  10,   6,   2,  -4,
         -8,  -2,   2,   8,   8,   2,  -2,  -8,
        -12,  -6,   0,   4,   4,   0,  -6, -12,
        -12,  -6,  -2,   4,   4,  -2,  -6, -12,
        -10,  -4,   2,   6,   6,   2,  -4, -10,
         -4,   0,   6,  12,  12,   6,   0,  -4,
    ),
    chess.QUEEN: (
        -24, -12,  -6,  -2,  -2,  -6, -12, -24,
        -12,   2,   6,  10,  10,   6,   2, -12,
         -6,   6,  12,  14,  14,  12,   6,  -6,
         -4,   4,  10,  14,  14,  10,   4,  -4,
         -4,   2,   8,  12,  12,   8,   2,  -4,
         -8,   4,   8,   8,   8,   8,   4,  -8,
        -14,  -2,   4,   6,   6,   4,  -2, -14,
        -22, -12,  -6,  -2,  -2,  -6, -12, -22,
    ),
    chess.KING: (
        -52, -42, -42, -52, -52, -42, -42, -52,
        -42, -36, -36, -46, -46, -36, -36, -42,
        -36, -30, -30, -40, -40, -30, -30, -36,
        -30, -25, -25, -35, -35, -25, -25, -30,
        -24, -20, -20, -28, -28, -20, -20, -24,
        -16, -12, -14, -20, -20, -14, -12, -16,
          4,   8,  -2, -14, -14,  -2,   8,   4,
         18,  28,  16, -10, -10,   6,  28,  18,
    ),
}

RAW_PST_EG = {
    chess.PAWN: (
          0,   0,   0,   0,   0,   0,   0,   0,
        148, 144, 136, 130, 130, 136, 144, 148,
         78,  76,  70,  64,  64,  70,  76,  78,
         38,  36,  30,  26,  26,  30,  36,  38,
         16,  14,  10,   8,   8,  10,  14,  16,
          2,   0,  -4,  -4,  -4,  -4,   0,   2,
         -4,  -6,  -8, -10, -10,  -8,  -6,  -4,
          0,   0,   0,   0,   0,   0,   0,   0,
    ),
    chess.KNIGHT: (
        -48, -32, -22, -16, -16, -22, -32, -48,
        -28, -14,  -4,   2,   2,  -4, -14, -28,
        -18,  -2,  12,  18,  18,  12,  -2, -18,
        -14,   2,  18,  24,  24,  18,   2, -14,
        -14,   2,  18,  24,  24,  18,   2, -14,
        -20,  -4,  10,  16,  16,  10,  -4, -20,
        -30, -16,  -6,   0,   0,  -6, -16, -30,
        -48, -34, -24, -18, -18, -24, -34, -48,
    ),
    chess.BISHOP: (
        -22, -12,  -8,  -6,  -6,  -8, -12, -22,
        -12,  -2,   4,   6,   6,   4,  -2, -12,
         -8,   4,  10,  14,  14,  10,   4,  -8,
         -6,   6,  14,  18,  18,  14,   6,  -6,
         -6,   6,  14,  18,  18,  14,   6,  -6,
         -8,   4,  10,  14,  14,  10,   4,  -8,
        -12,  -2,   4,   6,   6,   4,  -2, -12,
        -22, -12,  -8,  -6,  -6,  -8, -12, -22,
    ),
    chess.ROOK: (
          8,  10,  12,  14,  14,  12,  10,   8,
         12,  14,  16,  18,  18,  16,  14,  12,
          4,   6,   8,  10,  10,   8,   6,   4,
          0,   2,   4,   6,   6,   4,   2,   0,
         -4,  -2,   0,   2,   2,   0,  -2,  -4,
         -8,  -6,  -4,  -2,  -2,  -4,  -6,  -8,
        -10,  -8,  -6,  -4,  -4,  -6,  -8, -10,
        -12, -10,  -8,  -6,  -6,  -8, -10, -12,
    ),
    chess.QUEEN: (
        -24, -14, -10,  -6,  -6, -10, -14, -24,
        -14,  -2,   4,   8,   8,   4,  -2, -14,
        -10,   4,  14,  18,  18,  14,   4, -10,
         -6,   8,  18,  24,  24,  18,   8,  -6,
         -6,   8,  18,  24,  24,  18,   8,  -6,
        -10,   4,  14,  18,  18,  14,   4, -10,
        -16,  -4,   2,   6,   6,   2,  -4, -16,
        -26, -16, -12,  -8,  -8, -12, -16, -26,
    ),
    chess.KING: (
        -48, -32, -20, -14, -14, -20, -32, -48,
        -28, -10,   6,  14,  14,   6, -10, -28,
        -18,   4,  20,  30,  30,  20,   4, -18,
        -14,  10,  26,  38,  38,  26,  10, -14,
        -14,  10,  26,  38,  38,  26,  10, -14,
        -20,   2,  18,  28,  28,  18,   2, -20,
        -30, -12,   4,  12,  12,   4, -12, -30,
        -50, -34, -22, -16, -16, -22, -34, -50,
    ),
}


def buildPstTables():
    """Runs ONCE at load. Packs material + positional bonus for both phases into one lookup."""
    white = [None] * 7
    black = [None] * 7
    for pt in range(1, 7):
        mgTbl = RAW_PST_MG[pt]
        egTbl = RAW_PST_EG[pt]
        mMg = MAT_MG[pt]
        mEg = MAT_EG[pt]
        # python-chess numbers squares a1=0..h8=63; white flips rows via sq ^ 56
        white[pt] = tuple(packScore(mMg + mgTbl[sq ^ 56], mEg + egTbl[sq ^ 56]) for sq in range(64))
        black[pt] = tuple(packScore(mMg + mgTbl[sq], mEg + egTbl[sq]) for sq in range(64))
    return white, black


PST_WHITE, PST_BLACK = buildPstTables()
PST_WN, PST_WB, PST_WR, PST_WQ, PST_WK = (
    PST_WHITE[chess.KNIGHT], PST_WHITE[chess.BISHOP], PST_WHITE[chess.ROOK],
    PST_WHITE[chess.QUEEN], PST_WHITE[chess.KING],
)
PST_BN, PST_BB, PST_BR, PST_BQ, PST_BK = (
    PST_BLACK[chess.KNIGHT], PST_BLACK[chess.BISHOP], PST_BLACK[chess.ROOK],
    PST_BLACK[chess.QUEEN], PST_BLACK[chess.KING],
)

# Byte-indexed pawn rank tables: evaluates an entire rank of pawns in one table lookup
PAWN_RANK_WHITE = tuple(
    tuple(sum(PST_WHITE[chess.PAWN][(r << 3) | f] for f in range(8) if (b >> f) & 1) for b in range(256))
    for r in range(8)
)
PAWN_RANK_BLACK = tuple(
    tuple(sum(PST_BLACK[chess.PAWN][(r << 3) | f] for f in range(8) if (b >> f) & 1) for b in range(256))
    for r in range(8)
)

# Non-linear mobility tables indexed by count of safe target squares
MOBILITY_KNIGHT = (
    packScore(-42, -34), packScore(-24, -18), packScore(-10, -8), packScore(-2, -2),
    packScore(4, 4),     packScore(10, 8),    packScore(16, 12),  packScore(20, 14),
    packScore(24, 16),
)
MOBILITY_BISHOP = (
    packScore(-46, -40), packScore(-26, -22), packScore(-14, -12), packScore(-6, -4),
    packScore(2, 2),     packScore(8, 8),     packScore(14, 14),   packScore(20, 18),
    packScore(24, 22),   packScore(28, 26),   packScore(31, 29),   packScore(34, 32),
    packScore(36, 34),   packScore(38, 36),
)
MOBILITY_ROOK = (
    packScore(-30, -36), packScore(-18, -22), packScore(-10, -12), packScore(-4, -4),
    packScore(0, 4),     packScore(4, 10),    packScore(8, 16),    packScore(12, 22),
    packScore(15, 26),   packScore(18, 30),   packScore(20, 34),   packScore(22, 37),
    packScore(24, 40),   packScore(26, 42),   packScore(28, 44),
)
MOBILITY_QUEEN = tuple(
    packScore(
        min(26, -26 + i * 2) if i < 14 else min(28, 2 + (i - 14) * 2),
        min(44, -32 + i * 3) if i < 16 else min(46, 16 + (i - 16) * 2),
    )
    for i in range(28)
)

# Passed pawn bonuses by rank (0..7); PASSED_FREE values are even so `>> 1` halves both phases cleanly
PASSED_BONUS = (
    0,
    packScore(6, 12),
    packScore(12, 20),
    packScore(22, 38),
    packScore(42, 72),
    packScore(78, 128),
    packScore(130, 205),
    0,
)
PASSED_FREE = (
    0, 0, packScore(4, 8), packScore(8, 16),
    packScore(14, 28), packScore(24, 48), packScore(36, 72), 0,
)

# Quadratic king-zone danger scale (attacks compound rapidly once 2+ pieces aim at the king)
KING_DANGER = tuple(min(500, int(w * w * 1.45)) for w in range(64))

# Packed positional and tactical evaluation terms
BISHOP_PAIR = packScore(35, 55)
DOUBLED_PAWN = packScore(-12, -20)
ISOLATED_PAWN = packScore(-14, -16)
BACKWARD_PAWN = packScore(-10, -12)
PROTECTED_PAWN = packScore(11, 13)
PHALANX_PAWN = packScore(9, 11)
CONNECTED_PASSER = packScore(16, 30)
PAWN_CENTER_CTRL = packScore(6, 0)
ROOK_OPEN = packScore(24, 14)
ROOK_SEMI = packScore(13, 7)
ROOK_7TH = packScore(28, 38)
ROOK_CONNECTED = packScore(12, 8)
ROOK_BEHIND_PASS = packScore(8, 22)
KNIGHT_OUTPOST = packScore(26, 18)
BISHOP_OUTPOST = packScore(14, 10)
BAD_BISHOP_PAWN = packScore(-3, -4)
KNIGHT_PAWN_ADJ = packScore(4, 3)     # knights gain value with more pawns on the board
ROOK_PAWN_ADJ = packScore(-4, -5)     # rooks gain value as pawns disappear

THREAT_PAWN_MINOR = packScore(30, 24)
THREAT_PAWN_ROOK = packScore(44, 34)
THREAT_PAWN_QUEEN = packScore(56, 42)
THREAT_MINOR_ROOK = packScore(26, 22)
THREAT_MINOR_QUEEN = packScore(36, 28)
THREAT_ROOK_QUEEN = packScore(28, 24)
THREAT_HANGING = packScore(24, 20)

# Precomputed logarithmic LMR reduction table indexed by [depth][movesSearched]
# Late-move reduction: the deeper the search and the later the move in the
# list, the more we shorten it.
LMR_TABLE = tuple(
    tuple(
        0 if (d < 3 or m < 2) else int(0.72 + math.log(d) * math.log(m) / 2.20)
        for m in range(64)
    )
    for d in range(32)
)

# ---------- persistent search tables ----------
# Fixed-size arrays persist across moves in the same game without unbounded memory growth.
# History tables are decayed (>> 2) every move instead of wiped so prior ordering knowledge carries over.
# TT (transposition table) entry = (key, depth, scoreType, score, bestMove,
# generation). It remembers positions already searched, even when reached by a
# different move order.
TT = [None] * TT_SIZE
EVAL_CACHE = [None] * EVAL_CACHE_SIZE
PAWN_CACHE = [None] * PAWN_CACHE_SIZE

# Killers = quiet moves that recently caused a cutoff at this ply; tried early
# in sibling positions. The history tables below count how often a quiet move
# has been good, and are used to order moves.
KILLERS = [[None, None] for _ in range(MAX_PLY)]
HISTORY = [[0] * 4096, [0] * 4096]             # [colour][fromSq * 64 + toSq]
PIECE_HISTORY = [[0] * 384, [0] * 384]         # [colour][(piece_type - 1) * 64 + toSq]
CAPTURE_HISTORY = [[0] * 2688, [0] * 2688]     # [colour][((att - 1) * 64 + toSq) * 7 + victim]
CONT_HISTORY = [None] * 384                    # 1-ply continuation history: reply to previous piece-to
TOUCHED_CONT = set()                           # tracks active rows so per-move decay stays cheap
COUNTERMOVE = [None] * 384                     # best quiet reply to opponent's previous piece-to move
EVAL_STACK = [NO_EVAL] * MAX_PLY               # static eval at each ply (for the "improving" check)
PATH_COUNTS = {}                               # O(1) repetition counter for the current search path

# SEARCH_GEN grows each move so old TT entries can be overwritten; NODES counts
# positions visited; EXT_LIMIT caps how deep extensions may go.
SEARCH_GEN = 0
NODES = 0
EXT_LIMIT = 12

# FAST_RULES is True on a plain chess.Board (standard / Chess960 rules). Variant boards fall back
# to rule-agnostic terminal checks and enable variant-specific evaluation terms automatically.
FAST_RULES = True
HAS_VARIANT_END = False
CUSTOM_OUTCOME = False
HAS_REM_CHECKS = False
HAS_POCKETS = False
IS_KOTH = False


# ---------- bitboard helpers, SEE, and fast check filter ----------
# Returns 1..6 = pawn, knight, bishop, rook, queen, king (0 = empty square).
def pieceTypeAtBb(board: chess.Board, bb: int) -> int:
    """Faster than board.piece_type_at(sq): checks bitboards directly."""
    if board.pawns & bb:
        return 1
    if board.knights & bb:
        return 2
    if board.bishops & bb:
        return 3
    if board.rooks & bb:
        return 4
    if board.queens & bb:
        return 5
    if board.kings & bb:
        return 6
    return 0


def seeGe(board: chess.Board, move: chess.Move, threshold: int) -> bool:
    """Static Exchange Evaluation (replaces v11's SEE-lite): returns True if the capture
    sequence on move.to_square nets at least `threshold` centipawns. Handles x-ray
    recaptures behind moved pieces without modifying the board."""
    if move.drop is not None or not HAS_FAST_ATTACKS:
        return threshold <= 0

    fromSq = move.from_square
    toSq = move.to_square
    fromBb = 1 << fromSq
    toBb = 1 << toSq
    turn = board.turn
    occCo = board.occupied_co
    enemyOcc = occCo[not turn]

    pawns = board.pawns
    # v = value of the piece we capture first (pawn 100 ... king 20000); en
    # passant counts as a pawn.
    isEp = False
    if toBb & enemyOcc:
        if pawns & toBb:
            v = 100
        elif board.knights & toBb:
            v = 320
        elif board.bishops & toBb:
            v = 335
        elif board.rooks & toBb:
            v = 500
        elif board.queens & toBb:
            v = 950
        else:
            v = 20_000
    elif toSq == board.ep_square and (fromBb & pawns):
        isEp = True
        v = 100
    else:
        v = 0

    promo = move.promotion
    if promo:
        v += SEE_VALUES[promo] - 100

    # If even winning the target for free fails to beat threshold, stop immediately
    swap = v - threshold
    if swap < 0:
        return False

    if promo:
        attVal = SEE_VALUES[promo]
    elif pawns & fromBb:
        attVal = 100
    elif board.knights & fromBb:
        attVal = 320
    elif board.bishops & fromBb:
        attVal = 335
    elif board.rooks & fromBb:
        attVal = 500
    elif board.queens & fromBb:
        attVal = 950
    else:
        attVal = 20_000

    # If losing our attacker still leaves us >= threshold, no need to look for defenders
    swap = attVal - swap
    if swap <= 0:
        return True

    occ = board.occupied ^ fromBb
    if isEp:
        occ ^= 1 << (toSq - 8 if turn else toSq + 8)

    knights = board.knights
    bishops = board.bishops
    rooks = board.rooks
    queens = board.queens
    kings = board.kings
    diagS = bishops | queens
    orthS = rooks | queens

    diagAttSq = DIAG_ATT[toSq]
    diagMaskSq = DIAG_MASK[toSq]
    fileAttSq = FILE_ATT[toSq]
    fileMaskSq = FILE_MASK[toSq]
    rankAttSq = RANK_ATT[toSq]
    rankMaskSq = RANK_MASK[toSq]

    attackers = (
        (BLACK_PAWN_ATT[toSq] & pawns & occCo[1])
        | (WHITE_PAWN_ATT[toSq] & pawns & occCo[0])
        | (KNIGHT_ATT[toSq] & knights)
        | (KING_ATT[toSq] & kings)
        | (diagAttSq[occ & diagMaskSq] & diagS)
        | ((fileAttSq[occ & fileMaskSq] | rankAttSq[occ & rankMaskSq]) & orthS)
    ) & occ

    # Main loop: the sides take turns recapturing on this square with their
    # cheapest attacker. `swap` is the running material balance and `res` the
    # final yes/no answer.
    stm = turn
    res = 1

    # Simulate alternating recaptures with the least valuable available attacker
    while True:
        stm = not stm
        attackers &= occ
        stmAtt = attackers & occCo[stm]
        if not stmAtt:
            break

        res ^= 1

        # Pick the cheapest attacker (pawn, knight, bishop, rook, queen). Once
        # it is gone, sliders lined up behind it (x-rays) may join the attack.
        bb = stmAtt & pawns
        if bb:
            swap = 100 - swap
            if swap < res:
                break
            occ ^= bb & -bb
            attackers |= diagAttSq[occ & diagMaskSq] & diagS
            continue

        bb = stmAtt & knights
        if bb:
            swap = 320 - swap
            if swap < res:
                break
            occ ^= bb & -bb
            continue

        bb = stmAtt & bishops
        if bb:
            swap = 335 - swap
            if swap < res:
                break
            occ ^= bb & -bb
            attackers |= diagAttSq[occ & diagMaskSq] & diagS
            continue

        bb = stmAtt & rooks
        if bb:
            swap = 500 - swap
            if swap < res:
                break
            occ ^= bb & -bb
            attackers |= (
                fileAttSq[occ & fileMaskSq] | rankAttSq[occ & rankMaskSq]
            ) & orthS
            continue

        bb = stmAtt & queens
        if bb:
            swap = 950 - swap
            if swap < res:
                break
            occ ^= bb & -bb
            attackers |= (
                (diagAttSq[occ & diagMaskSq] & diagS)
                | ((fileAttSq[occ & fileMaskSq] | rankAttSq[occ & rankMaskSq]) & orthS)
            )
            continue

        # Only a king can recapture: allowed only if the opponent has no defenders left
        if attackers & occCo[not stm]:
            res ^= 1
        break

    return bool(res)


def mightGiveCheck(board: chess.Board, move: chess.Move, enemyKingSq: int) -> bool:
    """Fast conservative check test used before forward-pruning a move.
    Never returns False for a move that actually gives check."""
    if enemyKingSq < 0 or move.drop is not None or move.promotion is not None or not HAS_FAST_ATTACKS:
        return True

    fromSq = move.from_square
    toSq = move.to_square
    fromBb = 1 << fromSq

    # Castling or vacating a ray aligned with the enemy king could give a discovered check
    if (board.kings & fromBb) or (fromBb & QUEEN_RAYS[enemyKingSq]):
        return True

    # Otherwise: would the moved piece attack the enemy king from its new
    # square?
    enemyKingBb = 1 << enemyKingSq
    if board.pawns & fromBb:
        return bool((WHITE_PAWN_ATT[toSq] if board.turn else BLACK_PAWN_ATT[toSq]) & enemyKingBb)
    if board.knights & fromBb:
        return bool(KNIGHT_ATT[toSq] & enemyKingBb)

    occ = board.occupied ^ fromBb
    if board.bishops & fromBb:
        return bool(DIAG_ATT[toSq][occ & DIAG_MASK[toSq]] & enemyKingBb)
    if board.rooks & fromBb:
        return bool(
            (FILE_ATT[toSq][occ & FILE_MASK[toSq]] | RANK_ATT[toSq][occ & RANK_MASK[toSq]])
            & enemyKingBb
        )
    if board.queens & fromBb:
        return bool(
            (
                DIAG_ATT[toSq][occ & DIAG_MASK[toSq]]
                | FILE_ATT[toSq][occ & FILE_MASK[toSq]]
                | RANK_ATT[toSq][occ & RANK_MASK[toSq]]
            )
            & enemyKingBb
        )
    return True


def positionKey(board: chess.Board):
    """Lightweight hashable board key (faster than board._transposition_key())."""
    # A tuple of bitboards + side to move + castling rights identifies a
    # position (used for repetition detection and the TT).
    if FAST_RULES:
        return (
            board.pawns, board.knights, board.bishops,
            board.rooks, board.queens, board.kings,
            board.occupied_co[1], board.turn, board.castling_rights,
        )
    extra = []
    if HAS_REM_CHECKS:
        rc = board.remaining_checks
        extra.append((rc[0], rc[1]))
    if HAS_POCKETS:
        p = board.pockets
        extra.append((str(p[0]), str(p[1])))
    return (
        board.pawns, board.knights, board.bishops,
        board.rooks, board.queens, board.kings,
        board.occupied_co[1], board.turn, board.castling_rights,
        tuple(extra),
    )


# Score a finished variant game: 0 for a draw, else +/- a mate score (sooner
# mate = larger magnitude).
def variantOutcomeScore(board: chess.Board, ply: int) -> int:
    out = board.outcome(claim_draw=False)
    if out is None or out.winner is None:
        return 0
    return (MATE - ply) if out.winner == board.turn else (-MATE + ply)


# ---------- pawn structure evaluation (cached) ----------
# Pawn layouts change rarely across search nodes, so caching purely on (white_pawns, black_pawns)
# gives a very high hit rate and supplies open-file, attack-span, and passed-pawn bitboards for free.
def evaluatePawns(wp: int, bp: int) -> tuple:
    # Cached by pawn layout. Returns the pawn score plus bitboards (attacks,
    # passed pawns, open files) that evaluate() reuses.
    key = (wp, bp)
    pIdx = hash(key) & PAWN_CACHE_MASK
    cached = PAWN_CACHE[pIdx]
    if cached is not None and cached[0] == key:
        return cached[1]

    total = 0

    # Material + PST for all pawns via rank-byte lookup
    if wp:
        prw = PAWN_RANK_WHITE
        total += (
            prw[1][(wp >> 8) & 255]
            + prw[2][(wp >> 16) & 255]
            + prw[3][(wp >> 24) & 255]
            + prw[4][(wp >> 32) & 255]
            + prw[5][(wp >> 40) & 255]
            + prw[6][(wp >> 48) & 255]
        )
        if wp & EDGE_RANKS:
            total += prw[0][wp & 255] + prw[7][(wp >> 56) & 255]

    if bp:
        prb = PAWN_RANK_BLACK
        total -= (
            prb[1][(bp >> 8) & 255]
            + prb[2][(bp >> 16) & 255]
            + prb[3][(bp >> 24) & 255]
            + prb[4][(bp >> 32) & 255]
            + prb[5][(bp >> 40) & 255]
            + prb[6][(bp >> 48) & 255]
        )
        if bp & EDGE_RANKS:
            total -= prb[0][bp & 255] + prb[7][(bp >> 56) & 255]

    # Squares attacked by each side's pawns (shift diagonally, masking off the
    # board edges).
    wPAtt = (((wp & NOT_A_FILE) << 7) | ((wp & NOT_H_FILE) << 9)) & FULL_BB
    bPAtt = ((bp & NOT_A_FILE) >> 9) | ((bp & NOT_H_FILE) >> 7)

    # Central pawn control (d4, e4, d5, e5)
    total += ((wPAtt & CENTER_4).bit_count() - (bPAtt & CENTER_4).bit_count()) * PAWN_CENTER_CTRL

    # Front-fill bitboards: every square strictly ahead of any pawn of that colour
    wFront = (wp << 8) & FULL_BB
    wFront |= (wFront << 8) & FULL_BB
    wFront |= (wFront << 16) & FULL_BB
    wFront |= (wFront << 32) & FULL_BB

    bFront = bp >> 8
    bFront |= bFront >> 8
    bFront |= bFront >> 16
    bFront |= bFront >> 32

    # Doubled, protected, and side-by-side (phalanx) pawns
    total += ((wp & wFront).bit_count() - (bp & bFront).bit_count()) * DOUBLED_PAWN
    total += ((wp & wPAtt).bit_count() - (bp & bPAtt).bit_count()) * PROTECTED_PAWN
    total += (
        (wp & ((wp & NOT_H_FILE) << 1)).bit_count()
        - (bp & ((bp & NOT_H_FILE) << 1)).bit_count()
    ) * PHALANX_PAWN

    # Collapse pawn bitboards down to 8-bit file presence masks
    wf = wp | (wp >> 32)
    wf |= wf >> 16
    wf |= wf >> 8
    wf &= 255

    bf = bp | (bp >> 32)
    bf |= bf >> 16
    bf |= bf >> 8
    bf &= 255

    # Isolated pawns (no friendly pawn on either neighbouring file)
    wIsoFiles = wf & ~(((wf & 0xFE) >> 1) | ((wf & 0x7F) << 1))
    bIsoFiles = bf & ~(((bf & 0xFE) >> 1) | ((bf & 0x7F) << 1))
    wIsoBb = (wp & (wIsoFiles * FILE_A)) if wIsoFiles else 0
    bIsoBb = (bp & (bIsoFiles * FILE_A)) if bIsoFiles else 0
    if wIsoBb:
        total += wIsoBb.bit_count() * ISOLATED_PAWN
    if bIsoBb:
        total -= bIsoBb.bit_count() * ISOLATED_PAWN

    # Open and semi-open file masks (reused for rook and king-safety scoring)
    openF = (~(wf | bf) & 255) * FILE_A
    wSemiF = (~wf & bf) * FILE_A
    bSemiF = (~bf & wf) * FILE_A

    # Attack spans: squares that could ever be attacked by a friendly pawn pushing forward
    wAttSpan = ((wFront & NOT_A_FILE) >> 1) | ((wFront & NOT_H_FILE) << 1)
    bAttSpan = ((bFront & NOT_A_FILE) >> 1) | ((bFront & NOT_H_FILE) << 1)

    # Backward pawns: stop square is blocked or controlled by enemy pawns and no friendly pawn can guard it
    wStop = (wp << 8) & FULL_BB
    bStop = bp >> 8
    wBack = ((wStop & (bPAtt | bp) & ~wAttSpan) >> 8) & wp & ~wIsoBb
    bBack = ((bStop & (wPAtt | wp) & ~bAttSpan) << 8) & bp & ~bIsoBb
    if wBack or bBack:
        total += (wBack.bit_count() - bBack.bit_count()) * BACKWARD_PAWN

    # Passed pawns (no enemy pawn ahead on same or adjacent files, and not behind a friendly pawn)
    wPassed = wp & ~(bFront | bAttSpan | wFront)
    bPassed = bp & ~(wFront | wAttSpan | bFront)
    if wPassed:
        total += (wPassed & ((wPassed & NOT_H_FILE) << 1)).bit_count() * CONNECTED_PASSER
    if bPassed:
        total -= (bPassed & ((bPassed & NOT_H_FILE) << 1)).bit_count() * CONNECTED_PASSER

    res = (
        total, wPAtt, bPAtt, openF, wSemiF, bSemiF,
        wAttSpan, bAttSpan, wPassed, bPassed, wf, bf,
        wp.bit_count(), bp.bit_count(),
    )
    PAWN_CACHE[pIdx] = (key, res)
    return res


# ---------- evaluation ----------
def evaluate(board: chess.Board) -> int:
    """Tapered middlegame/endgame evaluation from the side-to-move's point of view."""
    pawns = board.pawns
    knights = board.knights
    bishops = board.bishops
    rooks = board.rooks
    queens = board.queens
    kings = board.kings
    wOcc = board.occupied_co[1]
    turn = board.turn
    cr = board.castling_rights
    crBits = (1 if (cr & RANK_1) else 0) | (2 if (cr & RANK_8) else 0)

    # Eval cache: the same pieces and castling rights give the same score, so
    # reuse it. Side to move and the 50-move clock are applied afterwards.
    if FAST_RULES:
        ekey = (pawns, knights, bishops, rooks, queens, kings, wOcc, crBits)
        eIdx = hash(ekey) & EVAL_CACHE_MASK
        cached = EVAL_CACHE[eIdx]
        if cached is not None and cached[0] == ekey:
            score = cached[1] if turn else -cached[1]
            hmc = board.halfmove_clock
            if hmc >= 40 and score != 0:
                score = (score * (100 - hmc)) // 60 if hmc < 100 else 0
            return score + 12

    # Cache miss: compute from scratch. `total` is white-positive; it is
    # flipped to the side-to-move's view at the end.
    bOcc = board.occupied_co[0]
    occ = board.occupied

    # Direct bitboard splits (much faster than calling board.pieces_mask)
    wp, bp = pawns & wOcc, pawns & bOcc
    wn, bn = knights & wOcc, knights & bOcc
    wb, blackBishops = bishops & wOcc, bishops & bOcc
    wr, br = rooks & wOcc, rooks & bOcc
    wq, bq = queens & wOcc, queens & bOcc
    wk, bk = kings & wOcc, kings & bOcc

    wkSq = wk.bit_length() - 1 if wk else -1
    bkSq = bk.bit_length() - 1 if bk else -1

    (
        total, wPAtt, bPAtt, openF, wSemiF, bSemiF,
        wAttSpan, bAttSpan, wPassed, bPassed, wf, bf,
        wpCnt, bpCnt,
    ) = evaluatePawns(wp, bp)

    # phase measures material left (24 = full middlegame, 0 = bare endgame) and
    # blends the mg/eg scores at the end. The *AttCnt/*AttWt counters add up
    # attacks on the enemy king's zone.
    phase = 0
    wSafe = ~(wOcc | bPAtt) & FULL_BB
    bSafe = ~(bOcc | wPAtt) & FULL_BB
    wkZone = WHITE_KING_ZONE[wkSq] if wkSq >= 0 else 0
    bkZone = BLACK_KING_ZONE[bkSq] if bkSq >= 0 else 0

    wAttCnt = wAttWt = 0
    bAttCnt = bAttWt = 0
    wAllAtt = wPAtt | (KING_ATT[wkSq] if wkSq >= 0 else 0)
    bAllAtt = bPAtt | (KING_ATT[bkSq] if bkSq >= 0 else 0)

    knAtt = KNIGHT_ATT
    fastAtt = HAS_FAST_ATTACKS
    dAtt, dMask = DIAG_ATT, DIAG_MASK
    fAtt, fMask = FILE_ATT, FILE_MASK
    rAtt, rMask = RANK_ATT, RANK_MASK
    mobN, mobB, mobR, mobQ = MOBILITY_KNIGHT, MOBILITY_BISHOP, MOBILITY_ROOK, MOBILITY_QUEEN

    # --- knights: PST, mobility, outposts, threats, king-zone pressure ---
    wNCnt = bNCnt = 0
    wOutpostMask = OUTPOST_WHITE & wPAtt & ~bAttSpan
    bOutpostMask = OUTPOST_BLACK & bPAtt & ~wAttSpan

    bb = wn
    pst = PST_WN
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        wNCnt += 1
        total += pst[sq]
        att = knAtt[sq]
        wAllAtt |= att
        total += mobN[(att & wSafe).bit_count()]
        if lsb & wOutpostMask:
            total += KNIGHT_OUTPOST
        if att & br:
            total += THREAT_MINOR_ROOK
        if att & bq:
            total += THREAT_MINOR_QUEEN
        if att & bkZone:
            wAttCnt += 1
            wAttWt += 2

    bb = bn
    pst = PST_BN
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        bNCnt += 1
        total -= pst[sq]
        att = knAtt[sq]
        bAllAtt |= att
        total -= mobN[(att & bSafe).bit_count()]
        if lsb & bOutpostMask:
            total -= KNIGHT_OUTPOST
        if att & wr:
            total -= THREAT_MINOR_ROOK
        if att & wq:
            total -= THREAT_MINOR_QUEEN
        if att & wkZone:
            bAttCnt += 1
            bAttWt += 2
    phase += wNCnt + bNCnt

    # --- bishops: PST, mobility, outposts, bishop pair / bad bishop ---
    wBCnt = bBCnt = 0
    bb = wb
    pst = PST_WB
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        wBCnt += 1
        total += pst[sq]
        if lsb & wOutpostMask:
            total += BISHOP_OUTPOST
        if fastAtt:
            att = dAtt[sq][occ & dMask[sq]]
            wAllAtt |= att
            total += mobB[(att & wSafe).bit_count()]
            if att & br:
                total += THREAT_MINOR_ROOK
            if att & bq:
                total += THREAT_MINOR_QUEEN
            if att & bkZone:
                wAttCnt += 1
                wAttWt += 2

    bb = blackBishops
    pst = PST_BB
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        bBCnt += 1
        total -= pst[sq]
        if lsb & bOutpostMask:
            total -= BISHOP_OUTPOST
        if fastAtt:
            att = dAtt[sq][occ & dMask[sq]]
            bAllAtt |= att
            total -= mobB[(att & bSafe).bit_count()]
            if att & wr:
                total -= THREAT_MINOR_ROOK
            if att & wq:
                total -= THREAT_MINOR_QUEEN
            if att & wkZone:
                bAttCnt += 1
                bAttWt += 2
    phase += wBCnt + bBCnt

    if wBCnt >= 2 and (wb & LIGHT_SQUARES) and (wb & DARK_SQUARES):
        total += BISHOP_PAIR
    elif wBCnt == 1 and wp:
        sameCol = (wp & LIGHT_SQUARES) if (wb & LIGHT_SQUARES) else (wp & DARK_SQUARES)
        total += sameCol.bit_count() * BAD_BISHOP_PAWN

    if bBCnt >= 2 and (blackBishops & LIGHT_SQUARES) and (blackBishops & DARK_SQUARES):
        total -= BISHOP_PAIR
    elif bBCnt == 1 and bp:
        sameCol = (bp & LIGHT_SQUARES) if (blackBishops & LIGHT_SQUARES) else (bp & DARK_SQUARES)
        total -= sameCol.bit_count() * BAD_BISHOP_PAWN

    # --- rooks: PST, mobility, connected rooks, open/semi-open files, 7th rank ---
    wRCnt = bRCnt = 0
    wRookConn = bRookConn = False

    bb = wr
    pst = PST_WR
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        wRCnt += 1
        total += pst[sq]
        if fastAtt:
            att = fAtt[sq][occ & fMask[sq]] | rAtt[sq][occ & rMask[sq]]
            wAllAtt |= att
            total += mobR[(att & wSafe).bit_count()]
            if att & wr:
                wRookConn = True
            if att & bq:
                total += THREAT_ROOK_QUEEN
            if att & bkZone:
                wAttCnt += 1
                wAttWt += 3

    bb = br
    pst = PST_BR
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        bRCnt += 1
        total -= pst[sq]
        if fastAtt:
            att = fAtt[sq][occ & fMask[sq]] | rAtt[sq][occ & rMask[sq]]
            bAllAtt |= att
            total -= mobR[(att & bSafe).bit_count()]
            if att & br:
                bRookConn = True
            if att & wq:
                total -= THREAT_ROOK_QUEEN
            if att & wkZone:
                bAttCnt += 1
                bAttWt += 3
    phase += (wRCnt + bRCnt) << 1

    if wRookConn:
        total += ROOK_CONNECTED
    if bRookConn:
        total -= ROOK_CONNECTED

    if wr:
        total += (wr & openF).bit_count() * ROOK_OPEN + (wr & wSemiF).bit_count() * ROOK_SEMI
        if (wr & RANK_7) and (bkSq >= 56 or (bp & RANK_7)):
            total += (wr & RANK_7).bit_count() * ROOK_7TH
    if br:
        total -= (br & openF).bit_count() * ROOK_OPEN + (br & bSemiF).bit_count() * ROOK_SEMI
        if (br & RANK_2) and (0 <= wkSq < 8 or (wp & RANK_2)):
            total -= (br & RANK_2).bit_count() * ROOK_7TH

    # --- queens: PST, mobility, king-zone pressure ---
    wQCnt = bQCnt = 0
    bb = wq
    pst = PST_WQ
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        wQCnt += 1
        total += pst[sq]
        if fastAtt:
            att = (
                dAtt[sq][occ & dMask[sq]]
                | fAtt[sq][occ & fMask[sq]]
                | rAtt[sq][occ & rMask[sq]]
            )
            wAllAtt |= att
            total += mobQ[(att & wSafe).bit_count()]
            if att & bkZone:
                wAttCnt += 1
                wAttWt += 5

    bb = bq
    pst = PST_BQ
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        bQCnt += 1
        total -= pst[sq]
        if fastAtt:
            att = (
                dAtt[sq][occ & dMask[sq]]
                | fAtt[sq][occ & fMask[sq]]
                | rAtt[sq][occ & rMask[sq]]
            )
            bAllAtt |= att
            total -= mobQ[(att & bSafe).bit_count()]
            if att & wkZone:
                bAttCnt += 1
                bAttWt += 5
    phase += (wQCnt + bQCnt) << 2

    # Material imbalance adjustment based on pawn count
    if wNCnt or wRCnt:
        total += (wNCnt * KNIGHT_PAWN_ADJ + wRCnt * ROOK_PAWN_ADJ) * (wpCnt - 5)
    if bNCnt or bRCnt:
        total -= (bNCnt * KNIGHT_PAWN_ADJ + bRCnt * ROOK_PAWN_ADJ) * (bpCnt - 5)

    # Kings PST
    if wkSq >= 0:
        total += PST_WK[wkSq]
    if bkSq >= 0:
        total -= PST_BK[bkSq]

    # --- tactical threats: pawn attacks on pieces + undefended hanging pieces ---
    if wPAtt:
        total += (
            (wPAtt & (bn | blackBishops)).bit_count() * THREAT_PAWN_MINOR
            + (wPAtt & br).bit_count() * THREAT_PAWN_ROOK
            + (wPAtt & bq).bit_count() * THREAT_PAWN_QUEEN
        )
    if bPAtt:
        total -= (
            (bPAtt & (wn | wb)).bit_count() * THREAT_PAWN_MINOR
            + (bPAtt & wr).bit_count() * THREAT_PAWN_ROOK
            + (bPAtt & wq).bit_count() * THREAT_PAWN_QUEEN
        )

    bNonP = bn | blackBishops | br | bq
    wNonP = wn | wb | wr | wq
    if bNonP:
        total += (wAllAtt & bNonP & ~bAllAtt).bit_count() * THREAT_HANGING
    if wNonP:
        total -= (bAllAtt & wNonP & ~wAllAtt).bit_count() * THREAT_HANGING

    # --- passed pawns: advance rank, blockade, clear path, Rule of the Square, rook behind ---
    egExtra = 0
    wNpCnt = wNCnt + wBCnt + wRCnt + wQCnt
    bNpCnt = bNCnt + bBCnt + bRCnt + bQCnt

    if wPassed:
        pp = wPassed
        while pp:
            lsb = pp & -pp
            sq = lsb.bit_length() - 1
            pp ^= lsb
            r = sq >> 3
            bonus = PASSED_BONUS[r]
            if lsb & wPAtt:
                bonus += packScore(r * 3, r * 6)
            ahead = WHITE_AHEAD_RAY[sq]
            stopSq = sq + 8
            if stopSq < 64 and ((1 << stopSq) & bOcc):
                egB = (bonus + PACK_HALF) >> PACK_SHIFT
                mgB = bonus - (egB << PACK_SHIFT)
                bonus = packScore(mgB >> 1, egB >> 1)
            elif not (ahead & occ):
                bonus += PASSED_FREE[r]
                if not (ahead & bAllAtt):
                    bonus += PASSED_FREE[r] >> 1
                # Rule of the Square: unstoppable passer when opponent has no pieces left
                if bNpCnt == 0 and bkSq >= 0:
                    pawnDist = 7 - r - (1 if r == 1 else 0)
                    if pawnDist < CHEBYSHEV[bkSq][56 | (sq & 7)] - 1:
                        egExtra += 440 + r * 35
            behind = WHITE_BEHIND_RAY[sq]
            if behind & wr:
                bonus += ROOK_BEHIND_PASS
            elif behind & br:
                bonus -= ROOK_BEHIND_PASS
            total += bonus
            if r >= 4 and wkSq >= 0 and bkSq >= 0 and stopSq < 64:
                egExtra += (CHEBYSHEV[bkSq][stopSq] * 6 - CHEBYSHEV[wkSq][stopSq] * 3) * (r - 2)

    if bPassed:
        pp = bPassed
        while pp:
            lsb = pp & -pp
            sq = lsb.bit_length() - 1
            pp ^= lsb
            r = 7 - (sq >> 3)
            bonus = PASSED_BONUS[r]
            if lsb & bPAtt:
                bonus += packScore(r * 3, r * 6)
            ahead = BLACK_AHEAD_RAY[sq]
            stopSq = sq - 8
            if stopSq >= 0 and ((1 << stopSq) & wOcc):
                egB = (bonus + PACK_HALF) >> PACK_SHIFT
                mgB = bonus - (egB << PACK_SHIFT)
                bonus = packScore(mgB >> 1, egB >> 1)
            elif not (ahead & occ):
                bonus += PASSED_FREE[r]
                if not (ahead & wAllAtt):
                    bonus += PASSED_FREE[r] >> 1
                if wNpCnt == 0 and wkSq >= 0:
                    pawnDist = 7 - r - (1 if r == 1 else 0)
                    if pawnDist < CHEBYSHEV[wkSq][sq & 7] - 1:
                        egExtra -= 440 + r * 35
            behind = BLACK_BEHIND_RAY[sq]
            if behind & br:
                bonus += ROOK_BEHIND_PASS
            elif behind & wr:
                bonus -= ROOK_BEHIND_PASS
            total -= bonus
            if r >= 4 and wkSq >= 0 and bkSq >= 0 and stopSq >= 0:
                egExtra -= (CHEBYSHEV[wkSq][stopSq] * 6 - CHEBYSHEV[bkSq][stopSq] * 3) * (r - 2)

    # Unpack accumulated (mg, eg) score
    egBase = (total + PACK_HALF) >> PACK_SHIFT
    mg = total - (egBase << PACK_SHIFT)
    eg = egBase + egExtra

    # --- king safety (middlegame): pawn shield, open king files, pawn storms, attacker danger ---
    if phase >= 7:
        if wkSq >= 0:
            wkf = wkSq & 7
            if wkSq < 16:
                mg += (
                    (wp & WHITE_SHIELD_NEAR[wkSq]).bit_count() * 14
                    + (wp & WHITE_SHIELD_FAR[wkSq]).bit_count() * 6
                )
                wNoP = KING_FILE_BITS[wkf] & ~wf
                if wNoP:
                    openNearW = (wNoP & ~bf).bit_count()
                    semiNearW = (wNoP & bf).bit_count()
                    mg -= openNearW * 20 + semiNearW * 11
                    if bAttCnt >= 1:
                        bAttWt += openNearW * 2 + semiNearW
                # Opposite-side castling pawn storm penalty
                if bkSq >= 48 and abs(wkf - (bkSq & 7)) >= 3:
                    mg -= (
                        (bp & BLACK_STORM_4[wkSq]).bit_count() * 8
                        + (bp & BLACK_STORM_3[wkSq]).bit_count() * 16
                    )
            if 2 <= wkf <= 5 and phase >= 12:
                if crBits & 1:
                    mg += 12
                elif wkSq < 16:
                    mg -= 16

        if bkSq >= 0:
            bkf = bkSq & 7
            if bkSq >= 48:
                mg -= (
                    (bp & BLACK_SHIELD_NEAR[bkSq]).bit_count() * 14
                    + (bp & BLACK_SHIELD_FAR[bkSq]).bit_count() * 6
                )
                bNoP = KING_FILE_BITS[bkf] & ~bf
                if bNoP:
                    openNearB = (bNoP & ~wf).bit_count()
                    semiNearB = (bNoP & wf).bit_count()
                    mg += openNearB * 20 + semiNearB * 11
                    if wAttCnt >= 1:
                        wAttWt += openNearB * 2 + semiNearB
                if 0 <= wkSq < 16 and abs(bkf - (wkSq & 7)) >= 3:
                    mg += (
                        (wp & WHITE_STORM_5[bkSq]).bit_count() * 8
                        + (wp & WHITE_STORM_6[bkSq]).bit_count() * 16
                    )
            if 2 <= bkf <= 5 and phase >= 12:
                if crBits & 2:
                    mg -= 12
                elif bkSq >= 48:
                    mg += 16

        # Two or more attackers near a king are far more dangerous than one, so
        # use the quadratic danger table (full value if the attacker has a
        # queen, half otherwise).
        if wAttCnt >= 2:
            dmg = KING_DANGER[wAttWt if wAttWt < 64 else 63]
            mg += dmg if wQCnt else (dmg >> 1)
        if bAttCnt >= 2:
            dmg = KING_DANGER[bAttWt if bAttWt < 64 else 63]
            mg -= dmg if bQCnt else (dmg >> 1)

    # --- endgame scaling, wrong-bishop fortresses, opposite bishops, and mop-up ---
    if phase <= 6 and wkSq >= 0 and bkSq >= 0:
        wNpMat = wNCnt * 320 + wBCnt * 335 + wRCnt * 500 + wQCnt * 950
        bNpMat = bNCnt * 320 + bBCnt * 335 + bRCnt * 500 + bQCnt * 950

        # Drawish pawnless endgames (single minor, two knights, or <= 1 minor advantage)
        if eg > 0 and not wp:
            if wNpMat <= 350:
                eg = 0
                mg = min(mg, 0)
            elif wNCnt == 2 and wNpMat == 640 and bNpMat == 0 and not bp:
                eg >>= 3
            elif wNpMat - bNpMat <= 350:
                eg >>= 1
        elif eg < 0 and not bp:
            if bNpMat <= 350:
                eg = 0
                mg = max(mg, 0)
            elif bNCnt == 2 and bNpMat == 640 and wNpMat == 0 and not wp:
                eg = -((-eg) >> 3)
            elif bNpMat - wNpMat <= 350:
                eg = -((-eg) >> 1)

        # Wrong-coloured bishop + rook-pawn corner fortress
        if wNpCnt == 1 and wBCnt == 1 and bNpCnt == 0 and not bp and wp:
            if not (wp & ~FILE_A) and not (wb & LIGHT_SQUARES) and CHEBYSHEV[bkSq][56] <= 1:
                eg >>= 3
            elif not (wp & ~FILE_H) and not (wb & DARK_SQUARES) and CHEBYSHEV[bkSq][63] <= 1:
                eg >>= 3
        elif bNpCnt == 1 and bBCnt == 1 and wNpCnt == 0 and not wp and bp:
            if not (bp & ~FILE_A) and not (blackBishops & DARK_SQUARES) and CHEBYSHEV[wkSq][0] <= 1:
                eg = -((-eg) >> 3)
            elif not (bp & ~FILE_H) and not (blackBishops & LIGHT_SQUARES) and CHEBYSHEV[wkSq][7] <= 1:
                eg = -((-eg) >> 3)

        # Opposite-coloured bishops are strongly drawish
        if wBCnt == 1 and bBCnt == 1 and wNCnt == 0 and bNCnt == 0 and wQCnt == 0 and bQCnt == 0:
            if bool(wb & LIGHT_SQUARES) != bool(blackBishops & LIGHT_SQUARES):
                if wRCnt == 0 and bRCnt == 0:
                    eg = (eg * 52) // 100
                elif wRCnt == bRCnt:
                    eg = (eg * 76) // 100

        # Mop-up: drive enemy king to the edge (or bishop's corner in KBN vs K) and close in
        if eg >= 250 and (wp or wQCnt or wRCnt or wBCnt >= 2 or (wBCnt and wNCnt)):
            if not wp and not wQCnt and not wRCnt and wBCnt == 1 and wNCnt == 1 and bNpCnt == 0:
                cdist = CORNER_LIGHT[bkSq] if (wb & LIGHT_SQUARES) else CORNER_DARK[bkSq]
                eg += (14 - cdist) * 18 + (7 - CHEBYSHEV[wkSq][bkSq]) * 10
            else:
                eg += CENTER_DIST[bkSq] * 12 + (7 - CHEBYSHEV[wkSq][bkSq]) * 10
        elif eg <= -250 and (bp or bQCnt or bRCnt or bBCnt >= 2 or (bBCnt and bNCnt)):
            if not bp and not bQCnt and not bRCnt and bBCnt == 1 and bNCnt == 1 and wNpCnt == 0:
                cdist = CORNER_LIGHT[wkSq] if (blackBishops & LIGHT_SQUARES) else CORNER_DARK[wkSq]
                eg -= (14 - cdist) * 18 + (7 - CHEBYSHEV[wkSq][bkSq]) * 10
            else:
                eg -= CENTER_DIST[wkSq] * 12 + (7 - CHEBYSHEV[wkSq][bkSq]) * 10

    # --- variant-specific terms (only active on non-standard boards) ---
    if not FAST_RULES:
        if HAS_REM_CHECKS:
            rc = board.remaining_checks
            diff = rc[False] - rc[True]
            mg += diff * 185
            eg += diff * 185
        if HAS_POCKETS:
            pw = board.pockets[chess.WHITE]
            pb = board.pockets[chess.BLACK]
            for pt in (1, 2, 3, 4, 5):
                d = pw.count(pt) - pb.count(pt)
                if d:
                    mg += d * (MAT_MG[pt] + 15)
                    eg += d * (MAT_EG[pt] + 10)
        if IS_KOTH and wkSq >= 0 and bkSq >= 0:
            mg += (CENTER_DIST[bkSq] - CENTER_DIST[wkSq]) * 24
            eg += (CENTER_DIST[bkSq] - CENTER_DIST[wkSq]) * 30

    # Tapered blend: lots of material leans on the middlegame score, little
    # material on the endgame score.
    if phase > 24:
        phase = 24
    whiteScore = (mg * phase + eg * (24 - phase)) // 24

    if FAST_RULES:
        EVAL_CACHE[eIdx] = (ekey, whiteScore)

    # Flip to the side-to-move's view; shrink toward 0 as the 50-move draw
    # nears; +12 is a tempo bonus.
    score = whiteScore if turn else -whiteScore
    hmc = board.halfmove_clock
    if hmc >= 40 and score != 0:
        score = (score * (100 - hmc)) // 60 if hmc < 100 else 0
    return score + 12    # small tempo bonus for having the move


# ---------- move ordering and history tables ----------
def recordQuietCutoff(
    turn: int,
    ply: int,
    depth: int,
    prevIdx: int,
    bestMove: chess.Move,
    bestPt: int,
    quietsTried: list,
) -> None:
    """Rewards the quiet move that caused a beta cutoff (killers, countermove, and gravity
    history) and penalises earlier quiet moves that failed to cut off."""
    # Killer move: remember it and demote the old killer to the second slot.
    if ply < MAX_PLY and bestMove != KILLERS[ply][0]:
        KILLERS[ply][1] = KILLERS[ply][0]
        KILLERS[ply][0] = bestMove

    # Countermove: remember this as a good reply to the opponent's previous
    # move.
    if prevIdx >= 0:
        COUNTERMOVE[prevIdx] = bestMove

    # Reward grows with depth^2 (a cutoff at higher depth is stronger
    # evidence). The (v * bonus) / MAX_HIST 'gravity' term keeps values
    # bounded.
    bonus = min(450, depth * depth * 12)
    histSide = HISTORY[turn]
    pieceHistSide = PIECE_HISTORY[turn]

    tsq = bestMove.to_square
    hIdx = (bestMove.from_square << 6) | tsq
    hv = histSide[hIdx]
    histSide[hIdx] = hv + bonus - (hv * bonus) // MAX_HIST

    ptTo = (bestPt - 1) * 64 + tsq if bestPt > 0 else tsq
    pv = pieceHistSide[ptTo]
    pieceHistSide[ptTo] = pv + bonus - (pv * bonus) // MAX_HIST

    contRow = None
    if prevIdx >= 0:
        contRow = CONT_HISTORY[prevIdx]
        if contRow is None:
            contRow = [0] * 384
            CONT_HISTORY[prevIdx] = contRow
        TOUCHED_CONT.add(prevIdx)
        cv = contRow[ptTo]
        contRow[ptTo] = cv + bonus - (cv * bonus) // MAX_HIST

    # Quiet moves tried before the cutoff move did NOT cut off, so they get a
    # matching penalty.
    for qm, qpt in quietsTried:
        qtsq = qm.to_square
        qhIdx = (qm.from_square << 6) | qtsq
        qv = histSide[qhIdx]
        histSide[qhIdx] = qv - bonus - (qv * bonus) // MAX_HIST

        qPtTo = (qpt - 1) * 64 + qtsq if qpt > 0 else qtsq
        pqv = pieceHistSide[qPtTo]
        pieceHistSide[qPtTo] = pqv - bonus - (pqv * bonus) // MAX_HIST

        if contRow is not None:
            cqv = contRow[qPtTo]
            contRow[qPtTo] = cqv - bonus - (cqv * bonus) // MAX_HIST


def recordCaptureCutoff(
    turn: int,
    depth: int,
    bestPt: int,
    bestTo: int,
    bestVic: int,
    capsTried: list,
) -> None:
    """Gravity history update for tactical captures."""
    bonus = min(400, depth * depth * 10)
    capHistSide = CAPTURE_HISTORY[turn]
    cidx = ((bestPt - 1) * 64 + bestTo) * 7 + bestVic if bestPt > 0 else bestTo * 7 + bestVic
    cv = capHistSide[cidx]
    capHistSide[cidx] = cv + bonus - (cv * bonus) // MAX_HIST

    for cpt, cto, cvic in capsTried:
        idx = ((cpt - 1) * 64 + cto) * 7 + cvic if cpt > 0 else cto * 7 + cvic
        v = capHistSide[idx]
        capHistSide[idx] = v - bonus - (v * bonus) // MAX_HIST


def orderedMoves(
    board: chess.Board,
    moves: list,
    ttMove,
    ply: int,
    prevIdx: int,
    skipTT: bool = False,
) -> list:
    """Orders legal moves best-first:
       TT move > good captures & queen promos > SEE>=0 captures > killers > countermove >
       quiet history (from-to + piece-to + continuation) > losing captures."""
    turn = board.turn
    enemyOcc = board.occupied_co[not turn]
    pawns = board.pawns
    knights = board.knights
    bishops = board.bishops
    rooks = board.rooks
    queens = board.queens
    epSq = board.ep_square

    histSide = HISTORY[turn]
    pieceHistSide = PIECE_HISTORY[turn]
    capHistSide = CAPTURE_HISTORY[turn]
    contRow = CONT_HISTORY[prevIdx] if prevIdx >= 0 else None
    killer1, killer2 = KILLERS[ply] if ply < MAX_PLY else (None, None)
    counterMove = COUNTERMOVE[prevIdx] if prevIdx >= 0 else None
    seeVal = SEE_VALUES

    # Each entry is (priority, isQuiet, attackerType, victimType, move). Higher
    # priority is searched first.
    scored = []
    for m in moves:
        if m == ttMove:
            if skipTT:
                continue
            fromSq = m.from_square
            toSq = m.to_square
            fromBb = 1 << fromSq
            toBb = 1 << toSq
            att = m.drop if m.drop else (
                1 if (pawns & fromBb) else (
                    2 if (knights & fromBb) else (
                        3 if (bishops & fromBb) else (
                            4 if (rooks & fromBb) else (
                                5 if (queens & fromBb) else 6
                            )
                        )
                    )
                )
            )
            isDirectCap = bool(toBb & enemyOcc)
            isCap = isDirectCap or (toSq == epSq and m.drop is None and att == 1)
            vic = pieceTypeAtBb(board, toBb) if isDirectCap else (1 if isCap else 0)
            scored.append((10_000_000, (not isCap) and (m.promotion is None), att, vic, m))
            continue

        toSq = m.to_square
        fromSq = m.from_square
        fromBb = 1 << fromSq
        toBb = 1 << toSq

        att = m.drop if m.drop else (
            1 if (pawns & fromBb) else (
                2 if (knights & fromBb) else (
                    3 if (bishops & fromBb) else (
                        4 if (rooks & fromBb) else (
                            5 if (queens & fromBb) else 6
                        )
                    )
                )
            )
        )

        isDirectCap = bool(toBb & enemyOcc)
        isCap = isDirectCap or (toSq == epSq and m.drop is None and att == 1)
        promo = m.promotion

        # Captures/promotions: MVV-LVA (big victim, small attacker first) plus
        # capture history. SEE separates good captures from losing ones.
        if isCap or promo is not None:
            if isDirectCap:
                vic = (
                    1 if (pawns & toBb) else (
                        2 if (knights & toBb) else (
                            3 if (bishops & toBb) else (
                                4 if (rooks & toBb) else (
                                    5 if (queens & toBb) else 6
                                )
                            )
                        )
                    )
                )
            else:
                vic = 1 if isCap else 0

            cidx = ((att - 1) * 64 + toSq) * 7 + vic
            ch = capHistSide[cidx] >> 4
            promoBonus = (promo * 200) if promo else 0
            mvvLva = vic * 256 - att * 4 + promoBonus + ch

            if promo == chess.QUEEN or seeVal[vic] >= seeVal[att]:
                scored.append((2_000_000 + mvvLva, False, att, vic, m))
            elif seeGe(board, m, 0):
                scored.append((1_900_000 + mvvLva, False, att, vic, m))
            else:
                scored.append((-500_000 + mvvLva, False, att, vic, m))
        else:
            # Quiet moves: killers first, then the countermove, then by history
            # score.
            if m == killer1:
                scored.append((950_000, True, att, 0, m))
            elif m == killer2:
                scored.append((850_000, True, att, 0, m))
            elif m == counterMove:
                scored.append((750_000, True, att, 0, m))
            else:
                ptTo = (att - 1) * 64 + toSq
                hScore = histSide[(fromSq << 6) | toSq] + pieceHistSide[ptTo]
                if contRow is not None:
                    hScore += contRow[ptTo]
                scored.append((hScore, True, att, 0, m))

    scored.sort(key=FIRST, reverse=True)
    return scored


# ---------- transposition-table helpers ----------
# Mate scores depend on distance from the root, so they are stored relative to
# the node and converted back when read at another ply.
def scoreToTT(score: int, ply: int) -> int:
    if score > MATE_BOUND:
        return score + ply
    if score < -MATE_BOUND:
        return score - ply
    return score


def scoreFromTT(score: int, ply: int) -> int:
    if score > MATE_BOUND:
        return score - ply
    if score < -MATE_BOUND:
        return score + ply
    return score


# ---------- quiescence search ----------
def quiesce(
    board: chess.Board,
    alpha: int,
    beta: int,
    ply: int = 0,
    qply: int = 0,
    inCheck: bool = False,
) -> int:
    """Tactical leaf search: resolves captures, quiet queen promotions, and check evasions.
    Uses TT lookups, delta pruning, and real SEE to skip hopeless captures."""
    global NODES
    NODES += 1
    # Read the clock only every 16 nodes (cheap); if time is up, abort the
    # whole search.
    if (NODES & 15) == 0 and time.perf_counter() >= DEADLINE:
        raise SearchTimeout

    if ply >= MAX_PLY - 1:
        return evaluate(board)

    if not FAST_RULES:
        if HAS_VARIANT_END and board.is_variant_end():
            return variantOutcomeScore(board, ply)
        if CUSTOM_OUTCOME:
            out = board.outcome(claim_draw=False)
            if out is not None:
                if out.winner is None:
                    return 0
                return (MATE - ply) if out.winner == board.turn else (-MATE + ply)

    pkey = positionKey(board)
    epSq = board.ep_square
    ttKey = pkey if epSq is None else (pkey, epSq)
    ttIdx = hash(ttKey) & TT_MASK
    isPv = (beta - alpha) > 1
    reqDepth = 0 if inCheck else -1

    ttHit = False
    ttMove = None
    ttFlag = UPPER
    ttScore = NO_EVAL
    entry = TT[ttIdx]
    if entry is not None and entry[0] == ttKey:
        ttHit = True
        _, ttDepth, ttFlag, ttScore, ttMove, _ = entry
        ttScore = scoreFromTT(ttScore, ply)
        if not isPv and ttDepth >= reqDepth:
            if ttFlag == EXACT:
                return ttScore
            if ttFlag == LOWER and ttScore >= beta:
                return ttScore
            if ttFlag == UPPER and ttScore <= alpha:
                return ttScore

    origAlpha = alpha

    # When in check, standing pat is illegal: search all legal evasions
    if inCheck and qply < 6:
        moves = list(board.legal_moves)
        if not moves:
            return (-MATE + ply) if FAST_RULES else variantOutcomeScore(board, ply)

        ordered = orderedMoves(board, moves, ttMove, ply, -1)
        best = -INF
        bestM = ordered[0][4]
        for _, _, _, _, m in ordered:
            board.push(m)
            try:
                childChk = board.is_check()
                score = -quiesce(board, -beta, -alpha, ply + 1, qply + 1, childChk)
            finally:
                board.pop()
            if score > best:
                best = score
                bestM = m
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        break

        flag = UPPER if best <= origAlpha else (LOWER if best >= beta else EXACT)
        old = TT[ttIdx]
        if old is None or old[5] < SEARCH_GEN or old[1] <= 0:
            TT[ttIdx] = (ttKey, 0, flag, scoreToTT(best, ply), bestM, SEARCH_GEN)
        return best

    # 'Stand pat': the side to move may simply stop capturing, so the static
    # eval is a floor for the score. If it already beats beta, cut off.
    standPat = evaluate(board)
    if ttHit and not inCheck:
        if (
            ttFlag == EXACT
            or (ttFlag == LOWER and ttScore > standPat)
            or (ttFlag == UPPER and ttScore < standPat)
        ):
            standPat = ttScore

    if standPat >= beta:
        return standPat
    if standPat > alpha:
        alpha = standPat
    if qply >= 10:
        return standPat

    turn = board.turn
    pawns = board.pawns
    promoRank = RANK_7 if turn else RANK_2
    promoPawns = pawns & board.occupied_co[turn] & promoRank

    # Big delta pruning: even winning a queen cannot reach alpha
    if USE_QPRUNE and FAST_RULES and not promoPawns and standPat + 1060 < alpha:
        return standPat

    # Only captures and queen promotions are searched here; quiet moves are
    # ignored.
    caps = list(board.generate_legal_captures())
    if promoPawns:
        for m in board.generate_legal_moves(from_mask=promoPawns, to_mask=~board.occupied):
            if m.promotion == chess.QUEEN:
                caps.append(m)

    if not caps:
        return standPat

    enemyOcc = board.occupied_co[not turn]
    knights = board.knights
    bishops = board.bishops
    rooks = board.rooks
    queens = board.queens
    seeVal = SEE_VALUES

    scoredCaps = []
    for m in caps:
        toBb = 1 << m.to_square
        if toBb & enemyOcc:
            vic = (
                1 if (pawns & toBb) else (
                    2 if (knights & toBb) else (
                        3 if (bishops & toBb) else (
                            4 if (rooks & toBb) else (
                                5 if (queens & toBb) else 6
                            )
                        )
                    )
                )
            )
        else:
            vic = 1 if m.promotion is None else 0

        if m.drop is None:
            fromBb = 1 << m.from_square
            att = (
                1 if (pawns & fromBb) else (
                    2 if (knights & fromBb) else (
                        3 if (bishops & fromBb) else (
                            4 if (rooks & fromBb) else (
                                5 if (queens & fromBb) else 6
                            )
                        )
                    )
                )
            )
        else:
            att = m.drop

        promo = m.promotion
        orderKey = (
            1_000_000 if m == ttMove else (vic * 64 - att + (600 if promo == chess.QUEEN else 0))
        )
        scoredCaps.append((orderKey, vic, att, m))
    scoredCaps.sort(key=FIRST, reverse=True)

    best = standPat
    bestM = None
    for _, vic, att, m in scoredCaps:
        if USE_QPRUNE and m.promotion is None:
            # 1) Delta pruning: capturing this piece still leaves us below alpha
            if FAST_RULES and standPat + seeVal[vic] + 185 < alpha:
                continue
            # 2) Real SEE pruning: skip captures that lose material after recaptures
            if seeVal[vic] < seeVal[att] and not seeGe(board, m, 0):
                continue

        board.push(m)
        try:
            childChk = board.is_check()
            score = -quiesce(board, -beta, -alpha, ply + 1, qply + 1, childChk)
        finally:
            board.pop()

        if score > best:
            best = score
            bestM = m
            if score > alpha:
                alpha = score
                if alpha >= beta:
                    break

    flag = UPPER if best <= origAlpha else (LOWER if best >= beta else EXACT)
    old = TT[ttIdx]
    if old is None or old[5] < SEARCH_GEN or old[1] <= -1:
        TT[ttIdx] = (ttKey, -1, flag, scoreToTT(best, ply), bestM, SEARCH_GEN)
    return best


# ---------- negamax search ----------
def negamax(
    board: chess.Board,
    depth: int,
    alpha: int,
    beta: int,
    ply: int,
    allowNull: bool = True,
    inCheck: bool = None,
    prevIdx: int = -1,
    excludedMove=None,
) -> int:
    """Alpha-beta negamax with PVS, deferred TT-move search, forward pruning, and LMR."""
    global NODES
    NODES += 1
    if (NODES & 15) == 0 and time.perf_counter() >= DEADLINE:
        raise SearchTimeout

    # Negamax: a position's value for me is minus its value for my opponent, so
    # one function serves both sides.
    if inCheck is None:
        inCheck = board.is_check()

    # Mate distance pruning: no line can beat a mate already found closer to the root
    if ply > 0:
        if -MATE + ply > alpha:
            alpha = -MATE + ply
        if MATE - ply - 1 < beta:
            beta = MATE - ply - 1
        if alpha >= beta:
            return alpha

    if ply >= MAX_PLY - 1:
        return evaluate(board)

    pkey = positionKey(board)

    # Draw and variant-end checks
    if ply > 0 and excludedMove is None:
        if not FAST_RULES:
            if HAS_VARIANT_END and board.is_variant_end():
                return variantOutcomeScore(board, ply)
            if CUSTOM_OUTCOME:
                out = board.outcome(claim_draw=False)
                if out is not None:
                    if out.winner is None:
                        return 0
                    return (MATE - ply) if out.winner == board.turn else (-MATE + ply)

        # Repetition: a position already seen on the current path is scored as
        # a draw (0).
        if PATH_COUNTS.get(pkey, 0) >= 1:
            return 0

        # Fifty-move rule, plus a game-length cap. In check with no legal moves
        # it is checkmate.
        if board.halfmove_clock >= 100 or board.ply() >= 200:
            if not inCheck:
                return 0
            if any(board.generate_legal_moves()):
                return 0
            return (-MATE + ply) if FAST_RULES else variantOutcomeScore(board, ply)

        # Fast insufficient material check (KvK, KvK+minor, same-coloured BvB)
        if FAST_RULES and not inCheck and not (board.pawns | board.rooks | board.queens):
            minors = board.knights | board.bishops
            mc = minors.bit_count()
            if mc <= 1:
                return 0
            if mc == 2 and not board.knights:
                if not (board.bishops & LIGHT_SQUARES) or not (board.bishops & DARK_SQUARES):
                    return 0

    # Check extension: when in check, search one ply deeper (replies are
    # forced, so it is cheap and important).
    if inCheck and ply < EXT_LIMIT:
        depth += 1

    # Horizon reached: use quiescence search instead of scoring a position mid-
    # capture.
    if depth <= 0:
        return quiesce(board, alpha, beta, ply, 0, inCheck)

    # isPv = principal-variation node (full window). Non-PV nodes can be pruned
    # more aggressively.
    isPv = (beta - alpha) > 1
    epSq = board.ep_square
    ttKey = pkey if epSq is None else (pkey, epSq)
    ttIdx = hash(ttKey) & TT_MASK

    # --- transposition table lookup ---
    ttMove = None
    ttDepth = -2
    ttFlag = UPPER
    ttScore = NO_EVAL
    if excludedMove is None:
        entry = TT[ttIdx]
        if entry is not None and entry[0] == ttKey:
            _, ttDepth, ttFlag, ttScore, ttMove, _ = entry
            ttScore = scoreFromTT(ttScore, ply)
            if not isPv and ttDepth >= depth:
                if ttFlag == EXACT:
                    return ttScore
                if ttFlag == LOWER and ttScore >= beta:
                    return ttScore
                if ttFlag == UPPER and ttScore <= alpha:
                    return ttScore

        # Internal Iterative Reduction: without a TT move to guide ordering, search 1 ply shallower
        if depth >= 4 and ttMove is None:
            depth -= 1

    # --- static evaluation and forward pruning (non-PV, not in check) ---
    staticEval = NO_EVAL
    evalScore = NO_EVAL
    improving = False

    if not inCheck:
        staticEval = evaluate(board)
        EVAL_STACK[ply] = staticEval
        # 'improving' = our eval is better than two plies ago; if so we prune
        # less.
        if ply >= 2 and EVAL_STACK[ply - 2] != NO_EVAL:
            improving = staticEval > EVAL_STACK[ply - 2]

        # Refine static eval using TT bound when available
        evalScore = staticEval
        if ttScore != NO_EVAL:
            if (
                ttFlag == EXACT
                or (ttFlag == LOWER and ttScore > evalScore)
                or (ttFlag == UPPER and ttScore < evalScore)
            ):
                evalScore = ttScore

        # Forward pruning: cheap tests that skip lines which look hopeless or
        # already too good. Risky, so only at non-PV nodes and never while in
        # check.
        if excludedMove is None and not isPv and abs(beta) < MATE_BOUND:
            if USE_FORWARD_PRUNE:
                # 1) Reverse Futility Pruning: already far enough above beta near the leaves
                if depth <= 4 and evalScore - (75 if improving else 92) * depth >= beta:
                    return evalScore

                # 2) Razoring: far below alpha near the leaves; confirm with quiescence
                if depth <= 2 and evalScore + 240 + 140 * (depth - 1) <= alpha:
                    qscore = quiesce(board, alpha, beta, ply, 0, False)
                    if qscore <= alpha:
                        return qscore

            # Null move idea: if even after passing our turn the opponent
            # cannot hold us below beta, this node is surely good. Skipped when
            # only pawns+king remain (zugzwang risk).
            # 3) Adaptive Null-Move Pruning (with deep zugzwang verification)
            if USE_NULL_MOVE and FAST_RULES and allowNull and depth >= 3 and evalScore >= beta:
                myOcc = board.occupied_co[board.turn]
                if myOcc & ~(board.pawns | board.kings):
                    red = 2 + (depth >= 5) + min(2, (evalScore - beta) // 180)
                    if red > depth - 1:
                        red = depth - 1
                    board.push(chess.Move.null())
                    try:
                        nullScore = -negamax(
                            board, depth - 1 - red, -beta, -beta + 1, ply + 1, False, False, -1
                        )
                    finally:
                        board.pop()
                    if nullScore >= beta:
                        if nullScore >= MATE_BOUND:
                            nullScore = beta
                        if depth < 10:
                            return nullScore
                        vScore = negamax(
                            board, depth - 1 - red, beta - 1, beta, ply, False, False, prevIdx
                        )
                        if vScore >= beta:
                            return nullScore

            # 4) ProbCut: if a winning capture already beats beta + margin at reduced depth, cut off
            if USE_PROBCUT and FAST_RULES and depth >= 5:
                pcBeta = beta + 185
                pcDepth = depth - 4
                pcThresh = max(1, pcBeta - staticEval)
                for cm in board.generate_legal_captures():
                    if time.perf_counter() >= DEADLINE:
                        raise SearchTimeout
                    if not seeGe(board, cm, pcThresh):
                        continue
                    cAtt = pieceTypeAtBb(board, 1 << cm.from_square)
                    cIdx = (cAtt - 1) * 64 + cm.to_square if cAtt > 0 else -1
                    board.push(cm)
                    try:
                        cChk = board.is_check()
                        pcScore = -quiesce(board, -pcBeta, -pcBeta + 1, ply + 1, 0, cChk)
                        if pcScore >= pcBeta:
                            pcScore = -negamax(
                                board, pcDepth, -pcBeta, -pcBeta + 1, ply + 1, True, cChk, cIdx
                            )
                    finally:
                        board.pop()
                    if pcScore >= pcBeta:
                        old = TT[ttIdx]
                        if old is None or old[5] < SEARCH_GEN or pcDepth + 1 >= old[1]:
                            TT[ttIdx] = (ttKey, pcDepth + 1, LOWER, pcScore, cm, SEARCH_GEN)
                        return pcScore
    else:
        EVAL_STACK[ply] = NO_EVAL

    # --- Main move loop setup. quietsTried/capsTried are remembered so they
    # can be penalised if a later move causes a cutoff.
    origAlpha = alpha
    bestScore = -INF
    bestMove = None
    movesSearched = 0
    quietsTried = []
    capsTried = []
    searchedTT = False

    turn = board.turn
    enemyOcc = board.occupied_co[not turn]
    enemyKingBb = board.kings & enemyOcc
    enemyKingSq = enemyKingBb.bit_length() - 1 if enemyKingBb else -1
    killer1, killer2 = KILLERS[ply] if ply < MAX_PLY else (None, None)
    counterMove = COUNTERMOVE[prevIdx] if prevIdx >= 0 else None

    # Mark this position as 'on the current path' (undone in the finally block
    # below).
    PATH_COUNTS[pkey] = PATH_COUNTS.get(pkey, 0) + 1
    try:
        # --- fast path: search the TT move BEFORE generating all legal moves ---
        if FAST_RULES and excludedMove is None and ttMove is not None and board.is_legal(ttMove):
            searchedTT = True
            ttFrom = ttMove.from_square
            ttTo = ttMove.to_square
            ttFromBb = 1 << ttFrom
            ttToBb = 1 << ttTo
            ttAtt = pieceTypeAtBb(board, ttFromBb)
            ttDirectCap = bool(ttToBb & enemyOcc)
            ttIsCap = ttDirectCap or (ttTo == epSq and ttAtt == 1)
            ttIsQuiet = (not ttIsCap) and (ttMove.promotion is None)
            ttVic = pieceTypeAtBb(board, ttToBb) if ttDirectCap else (1 if ttIsCap else 0)
            ttNextIdx = (ttAtt - 1) * 64 + ttTo if ttAtt > 0 else -1

            # Singular extension (and multi-cut): extend if no other move comes close to ttMove
            ext = 0
            if (
                USE_SINGULAR
                and depth >= 6
                and ply > 0
                and ttDepth >= depth - 3
                and ttFlag != UPPER
                and abs(ttScore) < MATE_BOUND
                and ply < EXT_LIMIT
            ):
                # Re-search all OTHER moves (excludedMove=ttMove) against a
                # lowered bound. If none reach it, the TT move is clearly best,
                # so it gets +1 depth.
                sBeta = max(-MATE_BOUND + 1, ttScore - 2 * depth)
                sDepth = (depth - 1) >> 1
                sScore = negamax(
                    board, sDepth, sBeta - 1, sBeta, ply, False, inCheck, prevIdx, ttMove
                )
                if sScore < sBeta:
                    ext = 1
                elif sBeta >= beta:
                    return sBeta
            elif ttAtt == 1 and ply < EXT_LIMIT and ((ttTo >= 48) if turn else (ttTo < 16)):
                ext = 1

            board.push(ttMove)
            try:
                childChk = board.is_check()
                score = -negamax(
                    board, depth - 1 + ext, -beta, -alpha, ply + 1, True, childChk, ttNextIdx
                )
            finally:
                board.pop()

            movesSearched = 1
            bestScore = score
            bestMove = ttMove

            if score > alpha:
                alpha = score
                if alpha >= beta:
                    if ttIsQuiet:
                        recordQuietCutoff(turn, ply, depth, prevIdx, ttMove, ttAtt, quietsTried)
                    elif ttIsCap:
                        recordCaptureCutoff(turn, depth, ttAtt, ttTo, ttVic, capsTried)
                    old = TT[ttIdx]
                    if old is None or old[5] < SEARCH_GEN or depth >= old[1] - 1:
                        TT[ttIdx] = (ttKey, depth, LOWER, scoreToTT(score, ply), ttMove, SEARCH_GEN)
                    return score

            if ttIsQuiet:
                quietsTried.append((ttMove, ttAtt))
            elif ttIsCap:
                capsTried.append((ttAtt, ttTo, ttVic))

        if time.perf_counter() >= DEADLINE:
            raise SearchTimeout

        # --- full move generation and ordering ---
        moves = list(board.legal_moves)
        if not moves:
            return (-MATE + ply) if (FAST_RULES and inCheck) else (
                0 if FAST_RULES else variantOutcomeScore(board, ply)
            )

        ordered = orderedMoves(board, moves, ttMove, ply, prevIdx, skipTT=searchedTT)
        if bestMove is None and ordered:
            bestMove = ordered[0][4]

        # Thresholds for skipping late quiet moves near the leaves: futility,
        # late-move pruning (LMP), SEE.
        futilityOk = (
            USE_FORWARD_PRUNE
            and not isPv
            and not inCheck
            and depth <= 3
            and abs(alpha) < MATE_BOUND
            and evalScore != NO_EVAL
            and evalScore + 125 * depth <= alpha
        )
        lmpLimit = (
            (5 + 3 * depth * depth)
            if (USE_FORWARD_PRUNE and not isPv and not inCheck and depth <= 3)
            else 999
        )
        seeCapThresh = -90 * depth
        seeQuietThresh = -55 * depth * depth
        histSide = HISTORY[turn]
        pieceHistSide = PIECE_HISTORY[turn]
        contRow = CONT_HISTORY[prevIdx] if prevIdx >= 0 else None

        for mOrdScore, isQuiet, att, vic, m in ordered:
            if m == excludedMove:
                continue

            toSq = m.to_square
            fromSq = m.from_square
            isPassPush = (att == 1) and ((toSq >= 48) if turn else (toSq < 16))

            # Move-loop pruning: futility, LMP, and SEE pruning (never prune checks or 7th-rank pushes)
            if USE_FORWARD_PRUNE and movesSearched > 0 and not isPassPush:
                if isQuiet:
                    if m != killer1 and m != killer2 and m != counterMove:
                        if (futilityOk or movesSearched >= lmpLimit) and not mightGiveCheck(
                            board, m, enemyKingSq
                        ):
                            continue
                        if (
                            FAST_RULES
                            and not isPv
                            and not inCheck
                            and depth <= 2
                            and not mightGiveCheck(board, m, enemyKingSq)
                            and not seeGe(board, m, seeQuietThresh)
                        ):
                            continue
                elif (
                    FAST_RULES
                    and not isPv
                    and not inCheck
                    and depth <= 4
                    and m.promotion is None
                    and mOrdScore < 0
                    and not mightGiveCheck(board, m, enemyKingSq)
                    and not seeGe(board, m, seeCapThresh)
                ):
                    continue

            # nextIdx names this (piece, to-square) for the child's
            # countermove/continuation history. Pawn pushes to the 7th rank are
            # extended.
            nextIdx = (att - 1) * 64 + toSq if att > 0 else -1
            ext = 1 if (isPassPush and ply < EXT_LIMIT) else 0

            board.push(m)
            try:
                givesCheck = board.is_check()

                # PVS: the first (best-ordered) move gets the full window.
                # Later moves are first tested with a cheap null window and re-
                # searched only if they beat alpha.
                if movesSearched == 0 or not USE_PVS:
                    score = -negamax(
                        board, depth - 1 + ext, -beta, -alpha, ply + 1, True, givesCheck, nextIdx
                    )
                else:
                    # LMR: moves late in the ordered list are probably bad, so
                    # search them shallower first; if one beats alpha it is re-
                    # searched at full depth below.
                    # Logarithmic, history-modulated Late-Move Reductions
                    red = 0
                    if (
                        USE_LMR
                        and depth >= 3
                        and movesSearched >= (4 if isPv else 2)
                        and not inCheck
                        and not givesCheck
                        and not isPassPush
                    ):
                        if isQuiet:
                            red = LMR_TABLE[depth if depth < 32 else 31][
                                movesSearched if movesSearched < 64 else 63
                            ]
                            if isPv:
                                red -= 1
                            if m == killer1 or m == killer2 or m == counterMove:
                                red -= 1
                            if not improving:
                                red += 1
                            ptTo = (att - 1) * 64 + toSq
                            histV = histSide[(fromSq << 6) | toSq] + pieceHistSide[ptTo] + (
                                contRow[ptTo] if contRow is not None else 0
                            )
                            if histV > 3500:
                                red -= 1
                            elif histV < -3500:
                                red += 1
                        elif mOrdScore < 0 and m.promotion is None:
                            red = 1 + (depth >= 6 and movesSearched >= 6)

                        if red < 0:
                            red = 0
                        elif red > depth - 2:
                            red = depth - 2

                    # 1) Reduced null-window search
                    if red > 0:
                        score = -negamax(
                            board, depth - 1 - red, -alpha - 1, -alpha, ply + 1, True, givesCheck, nextIdx
                        )
                    else:
                        score = alpha + 1

                    # 2) Full-depth null-window search if unreduced or if reduced search beat alpha
                    if score > alpha:
                        score = -negamax(
                            board, depth - 1 + ext, -alpha - 1, -alpha, ply + 1, True, givesCheck, nextIdx
                        )
                        # 3) Full-window re-search on PV nodes if it really sits inside (alpha, beta)
                        if alpha < score < beta and isPv:
                            score = -negamax(
                                board, depth - 1 + ext, -beta, -alpha, ply + 1, True, givesCheck, nextIdx
                            )
            finally:
                board.pop()

            movesSearched += 1

            if score > bestScore:
                bestScore = score
                bestMove = m
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        if excludedMove is None:
                            if isQuiet:
                                recordQuietCutoff(turn, ply, depth, prevIdx, m, att, quietsTried)
                            elif m.promotion is None:
                                recordCaptureCutoff(turn, depth, att, toSq, vic, capsTried)
                        break

            if isQuiet:
                quietsTried.append((m, att))
            elif m.promotion is None:
                capsTried.append((att, toSq, vic))
    finally:
        cnt = PATH_COUNTS[pkey] - 1
        if cnt <= 0:
            del PATH_COUNTS[pkey]
        else:
            PATH_COUNTS[pkey] = cnt

    # A singular-extension probe (excludedMove) must not write into the TT.
    if excludedMove is not None:
        return bestScore

    # --- store result in fixed-size TT (prefer newer generation or deeper search) ---
    flag = UPPER if bestScore <= origAlpha else (LOWER if bestScore >= beta else EXACT)
    old = TT[ttIdx]
    if (
        old is None
        or old[5] < SEARCH_GEN
        or depth >= old[1] - 1
        or (old[0] == ttKey and flag == EXACT)
    ):
        TT[ttIdx] = (ttKey, depth, flag, scoreToTT(bestScore, ply), bestMove, SEARCH_GEN)

    return bestScore


# ---------- root search and entry point ----------
# Searches every root move at one fixed depth. Returns (score, bestMove, per-
# move scores). bestHolder is updated live so get_move can still use a partial
# result if time runs out.
def searchRoot(
    board: chess.Board,
    rootMoves: list,
    depth: int,
    alpha: int,
    beta: int,
    inCheck: bool,
    bestHolder: list,
) -> tuple:
    pkey = positionKey(board)
    EVAL_STACK[0] = NO_EVAL if inCheck else evaluate(board)

    origAlpha = alpha
    bestScore = -INF
    bestMove = rootMoves[0]
    moveScores = []

    PATH_COUNTS[pkey] = PATH_COUNTS.get(pkey, 0) + 1
    try:
        for idx, m in enumerate(rootMoves):
            if (idx > 0 or depth > 1) and time.perf_counter() >= DEADLINE:
                raise SearchTimeout

            att = m.drop if m.drop else pieceTypeAtBb(board, 1 << m.from_square)
            nextIdx = (att - 1) * 64 + m.to_square if att > 0 else -1

            board.push(m)
            try:
                givesCheck = board.is_check()
                # Same PVS idea as in negamax: first move full window, the rest
                # null window then re-search if promising.
                if idx == 0 or not USE_PVS:
                    score = -negamax(board, depth - 1, -beta, -alpha, 1, True, givesCheck, nextIdx)
                else:
                    score = -negamax(board, depth - 1, -alpha - 1, -alpha, 1, True, givesCheck, nextIdx)
                    if alpha < score < beta:
                        score = -negamax(board, depth - 1, -beta, -alpha, 1, True, givesCheck, nextIdx)
            finally:
                board.pop()

            moveScores.append((score, m))
            if idx == 0:
                bestScore = score
                bestMove = m
                bestHolder[0] = m
                bestHolder[1] = score
                bestHolder[2] = True
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        break
            elif score > bestScore:
                bestScore = score
                bestMove = m
                bestHolder[0] = m
                bestHolder[1] = score
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        break
    finally:
        cnt = PATH_COUNTS[pkey] - 1
        if cnt <= 0:
            del PATH_COUNTS[pkey]
        else:
            PATH_COUNTS[pkey] = cnt

    epSq = board.ep_square
    ttKey = pkey if epSq is None else (pkey, epSq)
    flag = UPPER if bestScore <= origAlpha else (LOWER if bestScore >= beta else EXACT)
    TT[hash(ttKey) & TT_MASK] = (ttKey, depth, flag, bestScore, bestMove, SEARCH_GEN)

    return bestScore, bestMove, moveScores


# ENTRY POINT called by the arena: returns the best move found within
# time_limit seconds.
def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    global NODES, DEADLINE, SEARCH_GEN, EXT_LIMIT
    global FAST_RULES, HAS_VARIANT_END, CUSTOM_OUTCOME
    global HAS_REM_CHECKS, HAS_POCKETS, IS_KOTH

    startTime = time.perf_counter()

    # Only one legal move: nothing to think about.
    legalMoves = list(board.legal_moves)
    if len(legalMoves) == 1:
        return legalMoves[0]

    # Detect standard Chess/Chess960 vs custom variant board automatically
    btype = type(board)
    FAST_RULES = btype is chess.Board
    if not FAST_RULES:
        HAS_VARIANT_END = btype.is_variant_end is not chess.Board.is_variant_end
        CUSTOM_OUTCOME = (not HAS_VARIANT_END) and (
            btype.outcome is not chess.Board.outcome
            or btype.is_game_over is not chess.Board.is_game_over
        )
        HAS_REM_CHECKS = hasattr(board, "remaining_checks")
        HAS_POCKETS = hasattr(board, "pockets")
        IS_KOTH = "kingofthehill" in btype.__name__.lower()
    else:
        HAS_VARIANT_END = False
        CUSTOM_OUTCOME = False
        HAS_REM_CHECKS = False
        HAS_POCKETS = False
        IS_KOTH = False

    # Hard deadline leaves safety margin for the arena clock
    hardBudget = max(MIN_TIME_BUDGET, min(time_limit * TIME_FRACTION, time_limit - TIME_MARGIN))
    DEADLINE = startTime + hardBudget

    # Age TT generation and decay history tables (retains ordering memory across moves)
    SEARCH_GEN += 1
    NODES = 0

    HISTORY[0] = [x >> 2 for x in HISTORY[0]]
    HISTORY[1] = [x >> 2 for x in HISTORY[1]]
    PIECE_HISTORY[0] = [x >> 2 for x in PIECE_HISTORY[0]]
    PIECE_HISTORY[1] = [x >> 2 for x in PIECE_HISTORY[1]]
    CAPTURE_HISTORY[0] = [x >> 2 for x in CAPTURE_HISTORY[0]]
    CAPTURE_HISTORY[1] = [x >> 2 for x in CAPTURE_HISTORY[1]]

    if TOUCHED_CONT:
        for ridx in TOUCHED_CONT:
            crow = CONT_HISTORY[ridx]
            if crow is not None:
                CONT_HISTORY[ridx] = [x >> 2 for x in crow]
        TOUCHED_CONT.clear()

    # Killers are position-specific, so reset them every move.
    for p in range(MAX_PLY):
        KILLERS[p][0] = None
        KILLERS[p][1] = None

    # Populate repetition counts from reversible game history
    PATH_COUNTS.clear()
    # Temporarily undo the recent reversible moves to count earlier positions,
    # then replay them.
    nRev = min(board.halfmove_clock, len(board.move_stack))
    if nRev > 0:
        popped = []
        try:
            for _ in range(nRev):
                popped.append(board.pop())
                pk = positionKey(board)
                PATH_COUNTS[pk] = PATH_COUNTS.get(pk, 0) + 1
        finally:
            for m in reversed(popped):
                board.push(m)

    # Order root moves using TT move + SEE/MVV-LVA + history
    rootPkey = positionKey(board)
    rootTTKey = rootPkey if board.ep_square is None else (rootPkey, board.ep_square)
    ttEntry = TT[hash(rootTTKey) & TT_MASK]
    ttMove = ttEntry[4] if (ttEntry is not None and ttEntry[0] == rootTTKey) else None

    orderedRoot = orderedMoves(board, legalMoves, ttMove, 0, -1)
    rootMoves = [m for _, _, _, _, m in orderedRoot]

    # Fallback answer: the best-ordered move, so we always have something to
    # play.
    bestMove = rootMoves[0]
    bestScore = 0
    prevBestMove = None
    prevBestScore = 0
    rootInCheck = board.is_check()
    rootStackLen = len(board.move_stack)
    maxIterDepth = min(MAX_DEPTH, MAX_PLY - 4)

    # Iterative deepening with aspiration windows and volatility-aware soft time cutoff
    for depth in range(1, maxIterDepth + 1):
        if depth > 1:
            # Don't start a new depth late in the budget, but allow more time
            # if the best move or score just changed (the position is unclear).
            volatile = (bestMove != prevBestMove) or (
                depth >= 3 and bestScore < prevBestScore - 35
            )
            softRatio = 0.76 if volatile else 0.58
            if time.perf_counter() >= startTime + hardBudget * softRatio:
                break

        EXT_LIMIT = min(MAX_PLY - 6, depth * 2 + 2)
        partialBest = [None, -INF, False]

        try:
            if not USE_ASPIRATION or depth < 4 or abs(bestScore) >= MATE_BOUND:
                score, move, moveScores = searchRoot(
                    board, rootMoves, depth, -INF, INF, rootInCheck, partialBest
                )
            else:
                # Aspiration window: search a narrow band around the last score
                # (faster). If the result falls outside it, widen the band and
                # search again.
                delta = 30
                alpha = max(-INF, bestScore - delta)
                beta = min(INF, bestScore + delta)
                while True:
                    if time.perf_counter() >= DEADLINE:
                        raise SearchTimeout
                    partialBest = [None, -INF, False]
                    score, move, moveScores = searchRoot(
                        board, rootMoves, depth, alpha, beta, rootInCheck, partialBest
                    )
                    if score <= alpha:
                        beta = (alpha + beta) >> 1
                        alpha = max(-INF, score - delta)
                        delta += delta >> 1
                        if delta > 450:
                            alpha = -INF
                    elif score >= beta:
                        bestMove = move
                        if move in rootMoves:
                            rootMoves.remove(move)
                            rootMoves.insert(0, move)
                        beta = min(INF, score + delta)
                        delta += delta >> 1
                        if delta > 450:
                            beta = INF
                    else:
                        break

            # Depth finished: record the result and sort root moves best-first
            # for the next iteration.
            prevBestMove = bestMove
            prevBestScore = bestScore
            bestMove = move
            bestScore = score

            scoreMap = {m: s for s, m in moveScores}
            rootMoves.sort(
                key=lambda m: (1 if m == bestMove else 0, scoreMap.get(m, -INF - 1)),
                reverse=True,
            )

            # Forced mate found: no need to search deeper.
            if bestScore >= MATE - depth - 1:
                break

        # Out of time: undo any half-played moves and keep the previous depth's
        # result (or a safe partial result from this depth).
        except SearchTimeout:
            while len(board.move_stack) > rootStackLen:
                board.pop()
            if partialBest[0] is not None:
                if depth == 1 or (partialBest[2] and partialBest[0] != bestMove):
                    bestMove = partialBest[0]
            break

    # Safety net: never return an illegal move.
    if bestMove not in legalMoves:
        bestMove = legalMoves[0]
    return bestMove