# Chessbot League bot -- v12: full search, evaluation, and cache upgrade (final)
# Builds on v11 (iterative deepening + negamax/alpha-beta + quiescence + TT + NMP + PVS + LMR)
# Adds: fixed-size O(1) TT/eval/pawn caches, packed MG/EG PeSTO evaluation (mobility, pawn structure,
# threats, king safety, endgame scaling), real SEE + fast check filter, deferred TT-move generation,
# singular extensions, ProbCut, RFP/razoring/futility/LMP/SEE pruning, logarithmic history-modulated LMR,
# countermove + piece-to/continuation/capture history, aspiration windows, and variant-safe hooks.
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
DEADLINE = float("inf")

# Power-of-two fixed-size tables: O(1) lookup, bounded RAM, zero dict-clear spikes
EXACT, LOWER, UPPER = 0, 1, 2
TT_SIZE = 65_536
TT_MASK = TT_SIZE - 1
EVAL_CACHE_SIZE = 32_768
EVAL_CACHE_MASK = EVAL_CACHE_SIZE - 1
PAWN_CACHE_SIZE = 8_192
PAWN_CACHE_MASK = PAWN_CACHE_SIZE - 1
MAX_HIST = 16_384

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


class SearchTimeout(Exception):
    __slots__ = ()


# ---------- packed (middlegame, endgame) score helpers ----------
# Storing both middlegame and endgame weights in one integer lets us add both phases
# in a single operation inside the hot evaluation loops (mg fits in [-131072, 131071]).
PACK_SHIFT = 18
PACK_HALF = 1 << (PACK_SHIFT - 1)


def pack_score(mg: int, eg: int) -> int:
    return (eg << PACK_SHIFT) + mg


# ---------- bitboard constants and precomputed lookup tables ----------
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


def build_bitboard_tables() -> None:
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
        k_ring = KING_ATT[sq] | (1 << sq)
        WHITE_KING_ZONE[sq] = k_ring | ((k_ring << 8) & FULL_BB)
        BLACK_KING_ZONE[sq] = k_ring | (k_ring >> 8)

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


build_bitboard_tables()

# ---------- evaluation weights and piece-square tables ----------
# Tapered material values (indexed by chess.PAWN=1 .. chess.KING=6) and SEE values.
MAT_MG = (0, 84, 336, 362, 480, 1020, 0)
MAT_EG = (0, 95, 282, 300, 514, 940, 0)
SEE_VALUES = (0, 100, 320, 335, 500, 950, 20_000)

# PeSTO-calibrated piece-square tables.
# Written from WHITE's side: the top row is rank 8, the bottom row is rank 1.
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


def build_pst_tables():
    """Runs ONCE at load. Packs material + positional bonus for both phases into one lookup."""
    white = [None] * 7
    black = [None] * 7
    for pt in range(1, 7):
        mg_tbl = RAW_PST_MG[pt]
        eg_tbl = RAW_PST_EG[pt]
        m_mg = MAT_MG[pt]
        m_eg = MAT_EG[pt]
        # python-chess numbers squares a1=0..h8=63; white flips rows via sq ^ 56
        white[pt] = tuple(pack_score(m_mg + mg_tbl[sq ^ 56], m_eg + eg_tbl[sq ^ 56]) for sq in range(64))
        black[pt] = tuple(pack_score(m_mg + mg_tbl[sq], m_eg + eg_tbl[sq]) for sq in range(64))
    return white, black


PST_WHITE, PST_BLACK = build_pst_tables()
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
    pack_score(-42, -34), pack_score(-24, -18), pack_score(-10, -8), pack_score(-2, -2),
    pack_score(4, 4),     pack_score(10, 8),    pack_score(16, 12),  pack_score(20, 14),
    pack_score(24, 16),
)
MOBILITY_BISHOP = (
    pack_score(-46, -40), pack_score(-26, -22), pack_score(-14, -12), pack_score(-6, -4),
    pack_score(2, 2),     pack_score(8, 8),     pack_score(14, 14),   pack_score(20, 18),
    pack_score(24, 22),   pack_score(28, 26),   pack_score(31, 29),   pack_score(34, 32),
    pack_score(36, 34),   pack_score(38, 36),
)
MOBILITY_ROOK = (
    pack_score(-30, -36), pack_score(-18, -22), pack_score(-10, -12), pack_score(-4, -4),
    pack_score(0, 4),     pack_score(4, 10),    pack_score(8, 16),    pack_score(12, 22),
    pack_score(15, 26),   pack_score(18, 30),   pack_score(20, 34),   pack_score(22, 37),
    pack_score(24, 40),   pack_score(26, 42),   pack_score(28, 44),
)
MOBILITY_QUEEN = tuple(
    pack_score(
        min(26, -26 + i * 2) if i < 14 else min(28, 2 + (i - 14) * 2),
        min(44, -32 + i * 3) if i < 16 else min(46, 16 + (i - 16) * 2),
    )
    for i in range(28)
)

# Passed pawn bonuses by rank (0..7); PASSED_FREE values are even so `>> 1` halves both phases cleanly
PASSED_BONUS = (
    0,
    pack_score(6, 12),
    pack_score(12, 20),
    pack_score(22, 38),
    pack_score(42, 72),
    pack_score(78, 128),
    pack_score(130, 205),
    0,
)
PASSED_FREE = (
    0, 0, pack_score(4, 8), pack_score(8, 16),
    pack_score(14, 28), pack_score(24, 48), pack_score(36, 72), 0,
)

# Quadratic king-zone danger scale (attacks compound rapidly once 2+ pieces aim at the king)
KING_DANGER = tuple(min(500, int(w * w * 1.45)) for w in range(64))

# Packed positional and tactical evaluation terms
BISHOP_PAIR = pack_score(35, 55)
DOUBLED_PAWN = pack_score(-12, -20)
ISOLATED_PAWN = pack_score(-14, -16)
BACKWARD_PAWN = pack_score(-10, -12)
PROTECTED_PAWN = pack_score(11, 13)
PHALANX_PAWN = pack_score(9, 11)
CONNECTED_PASSER = pack_score(16, 30)
PAWN_CENTER_CTRL = pack_score(6, 0)
ROOK_OPEN = pack_score(24, 14)
ROOK_SEMI = pack_score(13, 7)
ROOK_7TH = pack_score(28, 38)
ROOK_CONNECTED = pack_score(12, 8)
ROOK_BEHIND_PASS = pack_score(8, 22)
KNIGHT_OUTPOST = pack_score(26, 18)
BISHOP_OUTPOST = pack_score(14, 10)
BAD_BISHOP_PAWN = pack_score(-3, -4)
KNIGHT_PAWN_ADJ = pack_score(4, 3)     # knights gain value with more pawns on the board
ROOK_PAWN_ADJ = pack_score(-4, -5)     # rooks gain value as pawns disappear

THREAT_PAWN_MINOR = pack_score(30, 24)
THREAT_PAWN_ROOK = pack_score(44, 34)
THREAT_PAWN_QUEEN = pack_score(56, 42)
THREAT_MINOR_ROOK = pack_score(26, 22)
THREAT_MINOR_QUEEN = pack_score(36, 28)
THREAT_ROOK_QUEEN = pack_score(28, 24)
THREAT_HANGING = pack_score(24, 20)

# Precomputed logarithmic LMR reduction table indexed by [depth][moves_searched]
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
TT = [None] * TT_SIZE
EVAL_CACHE = [None] * EVAL_CACHE_SIZE
PAWN_CACHE = [None] * PAWN_CACHE_SIZE

KILLERS = [[None, None] for _ in range(MAX_PLY)]
HISTORY = [[0] * 4096, [0] * 4096]             # [colour][from_sq * 64 + to_sq]
PIECE_HISTORY = [[0] * 384, [0] * 384]         # [colour][(piece_type - 1) * 64 + to_sq]
CAPTURE_HISTORY = [[0] * 2688, [0] * 2688]     # [colour][((att - 1) * 64 + to_sq) * 7 + victim]
CONT_HISTORY = [None] * 384                    # 1-ply continuation history: reply to previous piece-to
TOUCHED_CONT = set()                           # tracks active rows so per-move decay stays cheap
COUNTERMOVE = [None] * 384                     # best quiet reply to opponent's previous piece-to move
EVAL_STACK = [NO_EVAL] * MAX_PLY               # static eval at each ply (for the "improving" check)
PATH_COUNTS = {}                               # O(1) repetition counter for the current search path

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
def piece_type_at_bb(board: chess.Board, bb: int) -> int:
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


def see_ge(board: chess.Board, move: chess.Move, threshold: int) -> bool:
    """Static Exchange Evaluation (replaces v11's SEE-lite): returns True if the capture
    sequence on move.to_square nets at least `threshold` centipawns. Handles x-ray
    recaptures behind moved pieces without modifying the board."""
    if move.drop is not None or not HAS_FAST_ATTACKS:
        return threshold <= 0

    from_sq = move.from_square
    to_sq = move.to_square
    from_bb = 1 << from_sq
    to_bb = 1 << to_sq
    turn = board.turn
    occ_co = board.occupied_co
    enemy_occ = occ_co[not turn]

    pawns = board.pawns
    is_ep = False
    if to_bb & enemy_occ:
        if pawns & to_bb:
            v = 100
        elif board.knights & to_bb:
            v = 320
        elif board.bishops & to_bb:
            v = 335
        elif board.rooks & to_bb:
            v = 500
        elif board.queens & to_bb:
            v = 950
        else:
            v = 20_000
    elif to_sq == board.ep_square and (from_bb & pawns):
        is_ep = True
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
        att_val = SEE_VALUES[promo]
    elif pawns & from_bb:
        att_val = 100
    elif board.knights & from_bb:
        att_val = 320
    elif board.bishops & from_bb:
        att_val = 335
    elif board.rooks & from_bb:
        att_val = 500
    elif board.queens & from_bb:
        att_val = 950
    else:
        att_val = 20_000

    # If losing our attacker still leaves us >= threshold, no need to look for defenders
    swap = att_val - swap
    if swap <= 0:
        return True

    occ = board.occupied ^ from_bb
    if is_ep:
        occ ^= 1 << (to_sq - 8 if turn else to_sq + 8)

    knights = board.knights
    bishops = board.bishops
    rooks = board.rooks
    queens = board.queens
    kings = board.kings
    diag_s = bishops | queens
    orth_s = rooks | queens

    diag_att_sq = DIAG_ATT[to_sq]
    diag_mask_sq = DIAG_MASK[to_sq]
    file_att_sq = FILE_ATT[to_sq]
    file_mask_sq = FILE_MASK[to_sq]
    rank_att_sq = RANK_ATT[to_sq]
    rank_mask_sq = RANK_MASK[to_sq]

    attackers = (
        (BLACK_PAWN_ATT[to_sq] & pawns & occ_co[1])
        | (WHITE_PAWN_ATT[to_sq] & pawns & occ_co[0])
        | (KNIGHT_ATT[to_sq] & knights)
        | (KING_ATT[to_sq] & kings)
        | (diag_att_sq[occ & diag_mask_sq] & diag_s)
        | ((file_att_sq[occ & file_mask_sq] | rank_att_sq[occ & rank_mask_sq]) & orth_s)
    ) & occ

    stm = turn
    res = 1

    # Simulate alternating recaptures with the least valuable available attacker
    while True:
        stm = not stm
        attackers &= occ
        stm_att = attackers & occ_co[stm]
        if not stm_att:
            break

        res ^= 1

        bb = stm_att & pawns
        if bb:
            swap = 100 - swap
            if swap < res:
                break
            occ ^= bb & -bb
            attackers |= diag_att_sq[occ & diag_mask_sq] & diag_s
            continue

        bb = stm_att & knights
        if bb:
            swap = 320 - swap
            if swap < res:
                break
            occ ^= bb & -bb
            continue

        bb = stm_att & bishops
        if bb:
            swap = 335 - swap
            if swap < res:
                break
            occ ^= bb & -bb
            attackers |= diag_att_sq[occ & diag_mask_sq] & diag_s
            continue

        bb = stm_att & rooks
        if bb:
            swap = 500 - swap
            if swap < res:
                break
            occ ^= bb & -bb
            attackers |= (
                file_att_sq[occ & file_mask_sq] | rank_att_sq[occ & rank_mask_sq]
            ) & orth_s
            continue

        bb = stm_att & queens
        if bb:
            swap = 950 - swap
            if swap < res:
                break
            occ ^= bb & -bb
            attackers |= (
                (diag_att_sq[occ & diag_mask_sq] & diag_s)
                | ((file_att_sq[occ & file_mask_sq] | rank_att_sq[occ & rank_mask_sq]) & orth_s)
            )
            continue

        # Only a king can recapture: allowed only if the opponent has no defenders left
        if attackers & occ_co[not stm]:
            res ^= 1
        break

    return bool(res)


def might_give_check(board: chess.Board, move: chess.Move, ek_sq: int) -> bool:
    """Fast conservative check test used before forward-pruning a move.
    Never returns False for a move that actually gives check."""
    if ek_sq < 0 or move.drop is not None or move.promotion is not None or not HAS_FAST_ATTACKS:
        return True

    from_sq = move.from_square
    to_sq = move.to_square
    from_bb = 1 << from_sq

    # Castling or vacating a ray aligned with the enemy king could give a discovered check
    if (board.kings & from_bb) or (from_bb & QUEEN_RAYS[ek_sq]):
        return True

    ek_bb = 1 << ek_sq
    if board.pawns & from_bb:
        return bool((WHITE_PAWN_ATT[to_sq] if board.turn else BLACK_PAWN_ATT[to_sq]) & ek_bb)
    if board.knights & from_bb:
        return bool(KNIGHT_ATT[to_sq] & ek_bb)

    occ = board.occupied ^ from_bb
    if board.bishops & from_bb:
        return bool(DIAG_ATT[to_sq][occ & DIAG_MASK[to_sq]] & ek_bb)
    if board.rooks & from_bb:
        return bool(
            (FILE_ATT[to_sq][occ & FILE_MASK[to_sq]] | RANK_ATT[to_sq][occ & RANK_MASK[to_sq]])
            & ek_bb
        )
    if board.queens & from_bb:
        return bool(
            (
                DIAG_ATT[to_sq][occ & DIAG_MASK[to_sq]]
                | FILE_ATT[to_sq][occ & FILE_MASK[to_sq]]
                | RANK_ATT[to_sq][occ & RANK_MASK[to_sq]]
            )
            & ek_bb
        )
    return True


def position_key(board: chess.Board):
    """Lightweight hashable board key (faster than board._transposition_key())."""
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


def variant_outcome_score(board: chess.Board, ply: int) -> int:
    out = board.outcome(claim_draw=False)
    if out is None or out.winner is None:
        return 0
    return (MATE - ply) if out.winner == board.turn else (-MATE + ply)


# ---------- pawn structure evaluation (cached) ----------
# Pawn layouts change rarely across search nodes, so caching purely on (white_pawns, black_pawns)
# gives a very high hit rate and supplies open-file, attack-span, and passed-pawn bitboards for free.
def evaluate_pawns(wp: int, bp: int) -> tuple:
    key = (wp, bp)
    p_idx = hash(key) & PAWN_CACHE_MASK
    cached = PAWN_CACHE[p_idx]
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

    w_p_att = (((wp & NOT_A_FILE) << 7) | ((wp & NOT_H_FILE) << 9)) & FULL_BB
    b_p_att = ((bp & NOT_A_FILE) >> 9) | ((bp & NOT_H_FILE) >> 7)

    # Central pawn control (d4, e4, d5, e5)
    total += ((w_p_att & CENTER_4).bit_count() - (b_p_att & CENTER_4).bit_count()) * PAWN_CENTER_CTRL

    # Front-fill bitboards: every square strictly ahead of any pawn of that colour
    w_front = (wp << 8) & FULL_BB
    w_front |= (w_front << 8) & FULL_BB
    w_front |= (w_front << 16) & FULL_BB
    w_front |= (w_front << 32) & FULL_BB

    b_front = bp >> 8
    b_front |= b_front >> 8
    b_front |= b_front >> 16
    b_front |= b_front >> 32

    # Doubled, protected, and side-by-side (phalanx) pawns
    total += ((wp & w_front).bit_count() - (bp & b_front).bit_count()) * DOUBLED_PAWN
    total += ((wp & w_p_att).bit_count() - (bp & b_p_att).bit_count()) * PROTECTED_PAWN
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
    w_iso_files = wf & ~(((wf & 0xFE) >> 1) | ((wf & 0x7F) << 1))
    b_iso_files = bf & ~(((bf & 0xFE) >> 1) | ((bf & 0x7F) << 1))
    w_iso_bb = (wp & (w_iso_files * FILE_A)) if w_iso_files else 0
    b_iso_bb = (bp & (b_iso_files * FILE_A)) if b_iso_files else 0
    if w_iso_bb:
        total += w_iso_bb.bit_count() * ISOLATED_PAWN
    if b_iso_bb:
        total -= b_iso_bb.bit_count() * ISOLATED_PAWN

    # Open and semi-open file masks (reused for rook and king-safety scoring)
    open_f = (~(wf | bf) & 255) * FILE_A
    w_semi_f = (~wf & bf) * FILE_A
    b_semi_f = (~bf & wf) * FILE_A

    # Attack spans: squares that could ever be attacked by a friendly pawn pushing forward
    w_att_span = ((w_front & NOT_A_FILE) >> 1) | ((w_front & NOT_H_FILE) << 1)
    b_att_span = ((b_front & NOT_A_FILE) >> 1) | ((b_front & NOT_H_FILE) << 1)

    # Backward pawns: stop square is blocked or controlled by enemy pawns and no friendly pawn can guard it
    w_stop = (wp << 8) & FULL_BB
    b_stop = bp >> 8
    w_back = ((w_stop & (b_p_att | bp) & ~w_att_span) >> 8) & wp & ~w_iso_bb
    b_back = ((b_stop & (w_p_att | wp) & ~b_att_span) << 8) & bp & ~b_iso_bb
    if w_back or b_back:
        total += (w_back.bit_count() - b_back.bit_count()) * BACKWARD_PAWN

    # Passed pawns (no enemy pawn ahead on same or adjacent files, and not behind a friendly pawn)
    w_passed = wp & ~(b_front | b_att_span | w_front)
    b_passed = bp & ~(w_front | w_att_span | b_front)
    if w_passed:
        total += (w_passed & ((w_passed & NOT_H_FILE) << 1)).bit_count() * CONNECTED_PASSER
    if b_passed:
        total -= (b_passed & ((b_passed & NOT_H_FILE) << 1)).bit_count() * CONNECTED_PASSER

    res = (
        total, w_p_att, b_p_att, open_f, w_semi_f, b_semi_f,
        w_att_span, b_att_span, w_passed, b_passed, wf, bf,
        wp.bit_count(), bp.bit_count(),
    )
    PAWN_CACHE[p_idx] = (key, res)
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
    w_occ = board.occupied_co[1]
    turn = board.turn
    cr = board.castling_rights
    cr_bits = (1 if (cr & RANK_1) else 0) | (2 if (cr & RANK_8) else 0)

    if FAST_RULES:
        ekey = (pawns, knights, bishops, rooks, queens, kings, w_occ, cr_bits)
        e_idx = hash(ekey) & EVAL_CACHE_MASK
        cached = EVAL_CACHE[e_idx]
        if cached is not None and cached[0] == ekey:
            score = cached[1] if turn else -cached[1]
            hmc = board.halfmove_clock
            if hmc >= 40 and score != 0:
                score = (score * (100 - hmc)) // 60 if hmc < 100 else 0
            return score + 12

    b_occ = board.occupied_co[0]
    occ = board.occupied

    # Direct bitboard splits (much faster than calling board.pieces_mask)
    wp, bp = pawns & w_occ, pawns & b_occ
    wn, bn = knights & w_occ, knights & b_occ
    wb, bb_b = bishops & w_occ, bishops & b_occ
    wr, br = rooks & w_occ, rooks & b_occ
    wq, bq = queens & w_occ, queens & b_occ
    wk, bk = kings & w_occ, kings & b_occ

    wk_sq = wk.bit_length() - 1 if wk else -1
    bk_sq = bk.bit_length() - 1 if bk else -1

    (
        total, w_p_att, b_p_att, open_f, w_semi_f, b_semi_f,
        w_att_span, b_att_span, w_passed, b_passed, wf, bf,
        wp_cnt, bp_cnt,
    ) = evaluate_pawns(wp, bp)

    phase = 0
    w_safe = ~(w_occ | b_p_att) & FULL_BB
    b_safe = ~(b_occ | w_p_att) & FULL_BB
    wk_zone = WHITE_KING_ZONE[wk_sq] if wk_sq >= 0 else 0
    bk_zone = BLACK_KING_ZONE[bk_sq] if bk_sq >= 0 else 0

    w_att_cnt = w_att_wt = 0
    b_att_cnt = b_att_wt = 0
    w_all_att = w_p_att | (KING_ATT[wk_sq] if wk_sq >= 0 else 0)
    b_all_att = b_p_att | (KING_ATT[bk_sq] if bk_sq >= 0 else 0)

    kn_att = KNIGHT_ATT
    fast_att = HAS_FAST_ATTACKS
    d_att, d_mask = DIAG_ATT, DIAG_MASK
    f_att, f_mask = FILE_ATT, FILE_MASK
    r_att, r_mask = RANK_ATT, RANK_MASK
    mob_n, mob_b, mob_r, mob_q = MOBILITY_KNIGHT, MOBILITY_BISHOP, MOBILITY_ROOK, MOBILITY_QUEEN

    # --- knights: PST, mobility, outposts, threats, king-zone pressure ---
    w_n_cnt = b_n_cnt = 0
    w_outpost_mask = OUTPOST_WHITE & w_p_att & ~b_att_span
    b_outpost_mask = OUTPOST_BLACK & b_p_att & ~w_att_span

    bb = wn
    pst = PST_WN
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        w_n_cnt += 1
        total += pst[sq]
        att = kn_att[sq]
        w_all_att |= att
        total += mob_n[(att & w_safe).bit_count()]
        if lsb & w_outpost_mask:
            total += KNIGHT_OUTPOST
        if att & br:
            total += THREAT_MINOR_ROOK
        if att & bq:
            total += THREAT_MINOR_QUEEN
        if att & bk_zone:
            w_att_cnt += 1
            w_att_wt += 2

    bb = bn
    pst = PST_BN
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        b_n_cnt += 1
        total -= pst[sq]
        att = kn_att[sq]
        b_all_att |= att
        total -= mob_n[(att & b_safe).bit_count()]
        if lsb & b_outpost_mask:
            total -= KNIGHT_OUTPOST
        if att & wr:
            total -= THREAT_MINOR_ROOK
        if att & wq:
            total -= THREAT_MINOR_QUEEN
        if att & wk_zone:
            b_att_cnt += 1
            b_att_wt += 2
    phase += w_n_cnt + b_n_cnt

    # --- bishops: PST, mobility, outposts, bishop pair / bad bishop ---
    w_b_cnt = b_b_cnt = 0
    bb = wb
    pst = PST_WB
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        w_b_cnt += 1
        total += pst[sq]
        if lsb & w_outpost_mask:
            total += BISHOP_OUTPOST
        if fast_att:
            att = d_att[sq][occ & d_mask[sq]]
            w_all_att |= att
            total += mob_b[(att & w_safe).bit_count()]
            if att & br:
                total += THREAT_MINOR_ROOK
            if att & bq:
                total += THREAT_MINOR_QUEEN
            if att & bk_zone:
                w_att_cnt += 1
                w_att_wt += 2

    bb = bb_b
    pst = PST_BB
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        b_b_cnt += 1
        total -= pst[sq]
        if lsb & b_outpost_mask:
            total -= BISHOP_OUTPOST
        if fast_att:
            att = d_att[sq][occ & d_mask[sq]]
            b_all_att |= att
            total -= mob_b[(att & b_safe).bit_count()]
            if att & wr:
                total -= THREAT_MINOR_ROOK
            if att & wq:
                total -= THREAT_MINOR_QUEEN
            if att & wk_zone:
                b_att_cnt += 1
                b_att_wt += 2
    phase += w_b_cnt + b_b_cnt

    if w_b_cnt >= 2 and (wb & LIGHT_SQUARES) and (wb & DARK_SQUARES):
        total += BISHOP_PAIR
    elif w_b_cnt == 1 and wp:
        same_col = (wp & LIGHT_SQUARES) if (wb & LIGHT_SQUARES) else (wp & DARK_SQUARES)
        total += same_col.bit_count() * BAD_BISHOP_PAWN

    if b_b_cnt >= 2 and (bb_b & LIGHT_SQUARES) and (bb_b & DARK_SQUARES):
        total -= BISHOP_PAIR
    elif b_b_cnt == 1 and bp:
        same_col = (bp & LIGHT_SQUARES) if (bb_b & LIGHT_SQUARES) else (bp & DARK_SQUARES)
        total -= same_col.bit_count() * BAD_BISHOP_PAWN

    # --- rooks: PST, mobility, connected rooks, open/semi-open files, 7th rank ---
    w_r_cnt = b_r_cnt = 0
    w_rook_conn = b_rook_conn = False

    bb = wr
    pst = PST_WR
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        w_r_cnt += 1
        total += pst[sq]
        if fast_att:
            att = f_att[sq][occ & f_mask[sq]] | r_att[sq][occ & r_mask[sq]]
            w_all_att |= att
            total += mob_r[(att & w_safe).bit_count()]
            if att & wr:
                w_rook_conn = True
            if att & bq:
                total += THREAT_ROOK_QUEEN
            if att & bk_zone:
                w_att_cnt += 1
                w_att_wt += 3

    bb = br
    pst = PST_BR
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        b_r_cnt += 1
        total -= pst[sq]
        if fast_att:
            att = f_att[sq][occ & f_mask[sq]] | r_att[sq][occ & r_mask[sq]]
            b_all_att |= att
            total -= mob_r[(att & b_safe).bit_count()]
            if att & br:
                b_rook_conn = True
            if att & wq:
                total -= THREAT_ROOK_QUEEN
            if att & wk_zone:
                b_att_cnt += 1
                b_att_wt += 3
    phase += (w_r_cnt + b_r_cnt) << 1

    if w_rook_conn:
        total += ROOK_CONNECTED
    if b_rook_conn:
        total -= ROOK_CONNECTED

    if wr:
        total += (wr & open_f).bit_count() * ROOK_OPEN + (wr & w_semi_f).bit_count() * ROOK_SEMI
        if (wr & RANK_7) and (bk_sq >= 56 or (bp & RANK_7)):
            total += (wr & RANK_7).bit_count() * ROOK_7TH
    if br:
        total -= (br & open_f).bit_count() * ROOK_OPEN + (br & b_semi_f).bit_count() * ROOK_SEMI
        if (br & RANK_2) and (0 <= wk_sq < 8 or (wp & RANK_2)):
            total -= (br & RANK_2).bit_count() * ROOK_7TH

    # --- queens: PST, mobility, king-zone pressure ---
    w_q_cnt = b_q_cnt = 0
    bb = wq
    pst = PST_WQ
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        w_q_cnt += 1
        total += pst[sq]
        if fast_att:
            att = (
                d_att[sq][occ & d_mask[sq]]
                | f_att[sq][occ & f_mask[sq]]
                | r_att[sq][occ & r_mask[sq]]
            )
            w_all_att |= att
            total += mob_q[(att & w_safe).bit_count()]
            if att & bk_zone:
                w_att_cnt += 1
                w_att_wt += 5

    bb = bq
    pst = PST_BQ
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        b_q_cnt += 1
        total -= pst[sq]
        if fast_att:
            att = (
                d_att[sq][occ & d_mask[sq]]
                | f_att[sq][occ & f_mask[sq]]
                | r_att[sq][occ & r_mask[sq]]
            )
            b_all_att |= att
            total -= mob_q[(att & b_safe).bit_count()]
            if att & wk_zone:
                b_att_cnt += 1
                b_att_wt += 5
    phase += (w_q_cnt + b_q_cnt) << 2

    # Material imbalance adjustment based on pawn count
    if w_n_cnt or w_r_cnt:
        total += (w_n_cnt * KNIGHT_PAWN_ADJ + w_r_cnt * ROOK_PAWN_ADJ) * (wp_cnt - 5)
    if b_n_cnt or b_r_cnt:
        total -= (b_n_cnt * KNIGHT_PAWN_ADJ + b_r_cnt * ROOK_PAWN_ADJ) * (bp_cnt - 5)

    # Kings PST
    if wk_sq >= 0:
        total += PST_WK[wk_sq]
    if bk_sq >= 0:
        total -= PST_BK[bk_sq]

    # --- tactical threats: pawn attacks on pieces + undefended hanging pieces ---
    if w_p_att:
        total += (
            (w_p_att & (bn | bb_b)).bit_count() * THREAT_PAWN_MINOR
            + (w_p_att & br).bit_count() * THREAT_PAWN_ROOK
            + (w_p_att & bq).bit_count() * THREAT_PAWN_QUEEN
        )
    if b_p_att:
        total -= (
            (b_p_att & (wn | wb)).bit_count() * THREAT_PAWN_MINOR
            + (b_p_att & wr).bit_count() * THREAT_PAWN_ROOK
            + (b_p_att & wq).bit_count() * THREAT_PAWN_QUEEN
        )

    b_non_p = bn | bb_b | br | bq
    w_non_p = wn | wb | wr | wq
    if b_non_p:
        total += (w_all_att & b_non_p & ~b_all_att).bit_count() * THREAT_HANGING
    if w_non_p:
        total -= (b_all_att & w_non_p & ~w_all_att).bit_count() * THREAT_HANGING

    # --- passed pawns: advance rank, blockade, clear path, Rule of the Square, rook behind ---
    eg_extra = 0
    w_np_cnt = w_n_cnt + w_b_cnt + w_r_cnt + w_q_cnt
    b_np_cnt = b_n_cnt + b_b_cnt + b_r_cnt + b_q_cnt

    if w_passed:
        pp = w_passed
        while pp:
            lsb = pp & -pp
            sq = lsb.bit_length() - 1
            pp ^= lsb
            r = sq >> 3
            bonus = PASSED_BONUS[r]
            if lsb & w_p_att:
                bonus += pack_score(r * 3, r * 6)
            ahead = WHITE_AHEAD_RAY[sq]
            stop_sq = sq + 8
            if stop_sq < 64 and ((1 << stop_sq) & b_occ):
                eg_b = (bonus + PACK_HALF) >> PACK_SHIFT
                mg_b = bonus - (eg_b << PACK_SHIFT)
                bonus = pack_score(mg_b >> 1, eg_b >> 1)
            elif not (ahead & occ):
                bonus += PASSED_FREE[r]
                if not (ahead & b_all_att):
                    bonus += PASSED_FREE[r] >> 1
                # Rule of the Square: unstoppable passer when opponent has no pieces left
                if b_np_cnt == 0 and bk_sq >= 0:
                    pawn_dist = 7 - r - (1 if r == 1 else 0)
                    if pawn_dist < CHEBYSHEV[bk_sq][56 | (sq & 7)] - 1:
                        eg_extra += 440 + r * 35
            behind = WHITE_BEHIND_RAY[sq]
            if behind & wr:
                bonus += ROOK_BEHIND_PASS
            elif behind & br:
                bonus -= ROOK_BEHIND_PASS
            total += bonus
            if r >= 4 and wk_sq >= 0 and bk_sq >= 0 and stop_sq < 64:
                eg_extra += (CHEBYSHEV[bk_sq][stop_sq] * 6 - CHEBYSHEV[wk_sq][stop_sq] * 3) * (r - 2)

    if b_passed:
        pp = b_passed
        while pp:
            lsb = pp & -pp
            sq = lsb.bit_length() - 1
            pp ^= lsb
            r = 7 - (sq >> 3)
            bonus = PASSED_BONUS[r]
            if lsb & b_p_att:
                bonus += pack_score(r * 3, r * 6)
            ahead = BLACK_AHEAD_RAY[sq]
            stop_sq = sq - 8
            if stop_sq >= 0 and ((1 << stop_sq) & w_occ):
                eg_b = (bonus + PACK_HALF) >> PACK_SHIFT
                mg_b = bonus - (eg_b << PACK_SHIFT)
                bonus = pack_score(mg_b >> 1, eg_b >> 1)
            elif not (ahead & occ):
                bonus += PASSED_FREE[r]
                if not (ahead & w_all_att):
                    bonus += PASSED_FREE[r] >> 1
                if w_np_cnt == 0 and wk_sq >= 0:
                    pawn_dist = 7 - r - (1 if r == 1 else 0)
                    if pawn_dist < CHEBYSHEV[wk_sq][sq & 7] - 1:
                        eg_extra -= 440 + r * 35
            behind = BLACK_BEHIND_RAY[sq]
            if behind & br:
                bonus += ROOK_BEHIND_PASS
            elif behind & wr:
                bonus -= ROOK_BEHIND_PASS
            total -= bonus
            if r >= 4 and wk_sq >= 0 and bk_sq >= 0 and stop_sq >= 0:
                eg_extra -= (CHEBYSHEV[wk_sq][stop_sq] * 6 - CHEBYSHEV[bk_sq][stop_sq] * 3) * (r - 2)

    # Unpack accumulated (mg, eg) score
    eg_base = (total + PACK_HALF) >> PACK_SHIFT
    mg = total - (eg_base << PACK_SHIFT)
    eg = eg_base + eg_extra

    # --- king safety (middlegame): pawn shield, open king files, pawn storms, attacker danger ---
    if phase >= 7:
        if wk_sq >= 0:
            wkf = wk_sq & 7
            if wk_sq < 16:
                mg += (
                    (wp & WHITE_SHIELD_NEAR[wk_sq]).bit_count() * 14
                    + (wp & WHITE_SHIELD_FAR[wk_sq]).bit_count() * 6
                )
                w_no_p = KING_FILE_BITS[wkf] & ~wf
                if w_no_p:
                    open_near_w = (w_no_p & ~bf).bit_count()
                    semi_near_w = (w_no_p & bf).bit_count()
                    mg -= open_near_w * 20 + semi_near_w * 11
                    if b_att_cnt >= 1:
                        b_att_wt += open_near_w * 2 + semi_near_w
                # Opposite-side castling pawn storm penalty
                if bk_sq >= 48 and abs(wkf - (bk_sq & 7)) >= 3:
                    mg -= (
                        (bp & BLACK_STORM_4[wk_sq]).bit_count() * 8
                        + (bp & BLACK_STORM_3[wk_sq]).bit_count() * 16
                    )
            if 2 <= wkf <= 5 and phase >= 12:
                if cr_bits & 1:
                    mg += 12
                elif wk_sq < 16:
                    mg -= 16

        if bk_sq >= 0:
            bkf = bk_sq & 7
            if bk_sq >= 48:
                mg -= (
                    (bp & BLACK_SHIELD_NEAR[bk_sq]).bit_count() * 14
                    + (bp & BLACK_SHIELD_FAR[bk_sq]).bit_count() * 6
                )
                b_no_p = KING_FILE_BITS[bkf] & ~bf
                if b_no_p:
                    open_near_b = (b_no_p & ~wf).bit_count()
                    semi_near_b = (b_no_p & wf).bit_count()
                    mg += open_near_b * 20 + semi_near_b * 11
                    if w_att_cnt >= 1:
                        w_att_wt += open_near_b * 2 + semi_near_b
                if 0 <= wk_sq < 16 and abs(bkf - (wk_sq & 7)) >= 3:
                    mg += (
                        (wp & WHITE_STORM_5[bk_sq]).bit_count() * 8
                        + (wp & WHITE_STORM_6[bk_sq]).bit_count() * 16
                    )
            if 2 <= bkf <= 5 and phase >= 12:
                if cr_bits & 2:
                    mg -= 12
                elif bk_sq >= 48:
                    mg += 16

        if w_att_cnt >= 2:
            dmg = KING_DANGER[w_att_wt if w_att_wt < 64 else 63]
            mg += dmg if w_q_cnt else (dmg >> 1)
        if b_att_cnt >= 2:
            dmg = KING_DANGER[b_att_wt if b_att_wt < 64 else 63]
            mg -= dmg if b_q_cnt else (dmg >> 1)

    # --- endgame scaling, wrong-bishop fortresses, opposite bishops, and mop-up ---
    if phase <= 6 and wk_sq >= 0 and bk_sq >= 0:
        w_np_mat = w_n_cnt * 320 + w_b_cnt * 335 + w_r_cnt * 500 + w_q_cnt * 950
        b_np_mat = b_n_cnt * 320 + b_b_cnt * 335 + b_r_cnt * 500 + b_q_cnt * 950

        # Drawish pawnless endgames (single minor, two knights, or <= 1 minor advantage)
        if eg > 0 and not wp:
            if w_np_mat <= 350:
                eg = 0
                mg = min(mg, 0)
            elif w_n_cnt == 2 and w_np_mat == 640 and b_np_mat == 0 and not bp:
                eg >>= 3
            elif w_np_mat - b_np_mat <= 350:
                eg >>= 1
        elif eg < 0 and not bp:
            if b_np_mat <= 350:
                eg = 0
                mg = max(mg, 0)
            elif b_n_cnt == 2 and b_np_mat == 640 and w_np_mat == 0 and not wp:
                eg = -((-eg) >> 3)
            elif b_np_mat - w_np_mat <= 350:
                eg = -((-eg) >> 1)

        # Wrong-coloured bishop + rook-pawn corner fortress
        if w_np_cnt == 1 and w_b_cnt == 1 and b_np_cnt == 0 and not bp and wp:
            if not (wp & ~FILE_A) and not (wb & LIGHT_SQUARES) and CHEBYSHEV[bk_sq][56] <= 1:
                eg >>= 3
            elif not (wp & ~FILE_H) and not (wb & DARK_SQUARES) and CHEBYSHEV[bk_sq][63] <= 1:
                eg >>= 3
        elif b_np_cnt == 1 and b_b_cnt == 1 and w_np_cnt == 0 and not wp and bp:
            if not (bp & ~FILE_A) and not (bb_b & DARK_SQUARES) and CHEBYSHEV[wk_sq][0] <= 1:
                eg = -((-eg) >> 3)
            elif not (bp & ~FILE_H) and not (bb_b & LIGHT_SQUARES) and CHEBYSHEV[wk_sq][7] <= 1:
                eg = -((-eg) >> 3)

        # Opposite-coloured bishops are strongly drawish
        if w_b_cnt == 1 and b_b_cnt == 1 and w_n_cnt == 0 and b_n_cnt == 0 and w_q_cnt == 0 and b_q_cnt == 0:
            if bool(wb & LIGHT_SQUARES) != bool(bb_b & LIGHT_SQUARES):
                if w_r_cnt == 0 and b_r_cnt == 0:
                    eg = (eg * 52) // 100
                elif w_r_cnt == b_r_cnt:
                    eg = (eg * 76) // 100

        # Mop-up: drive enemy king to the edge (or bishop's corner in KBN vs K) and close in
        if eg >= 250 and (wp or w_q_cnt or w_r_cnt or w_b_cnt >= 2 or (w_b_cnt and w_n_cnt)):
            if not wp and not w_q_cnt and not w_r_cnt and w_b_cnt == 1 and w_n_cnt == 1 and b_np_cnt == 0:
                cdist = CORNER_LIGHT[bk_sq] if (wb & LIGHT_SQUARES) else CORNER_DARK[bk_sq]
                eg += (14 - cdist) * 18 + (7 - CHEBYSHEV[wk_sq][bk_sq]) * 10
            else:
                eg += CENTER_DIST[bk_sq] * 12 + (7 - CHEBYSHEV[wk_sq][bk_sq]) * 10
        elif eg <= -250 and (bp or b_q_cnt or b_r_cnt or b_b_cnt >= 2 or (b_b_cnt and b_n_cnt)):
            if not bp and not b_q_cnt and not b_r_cnt and b_b_cnt == 1 and b_n_cnt == 1 and w_np_cnt == 0:
                cdist = CORNER_LIGHT[wk_sq] if (bb_b & LIGHT_SQUARES) else CORNER_DARK[wk_sq]
                eg -= (14 - cdist) * 18 + (7 - CHEBYSHEV[wk_sq][bk_sq]) * 10
            else:
                eg -= CENTER_DIST[wk_sq] * 12 + (7 - CHEBYSHEV[wk_sq][bk_sq]) * 10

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
        if IS_KOTH and wk_sq >= 0 and bk_sq >= 0:
            mg += (CENTER_DIST[bk_sq] - CENTER_DIST[wk_sq]) * 24
            eg += (CENTER_DIST[bk_sq] - CENTER_DIST[wk_sq]) * 30

    if phase > 24:
        phase = 24
    white_score = (mg * phase + eg * (24 - phase)) // 24

    if FAST_RULES:
        EVAL_CACHE[e_idx] = (ekey, white_score)

    score = white_score if turn else -white_score
    hmc = board.halfmove_clock
    if hmc >= 40 and score != 0:
        score = (score * (100 - hmc)) // 60 if hmc < 100 else 0
    return score + 12    # small tempo bonus for having the move


# ---------- move ordering and history tables ----------
def record_quiet_cutoff(
    turn: int,
    ply: int,
    depth: int,
    prev_idx: int,
    best_move: chess.Move,
    best_pt: int,
    quiets_tried: list,
) -> None:
    """Rewards the quiet move that caused a beta cutoff (killers, countermove, and gravity
    history) and penalises earlier quiet moves that failed to cut off."""
    if ply < MAX_PLY and best_move != KILLERS[ply][0]:
        KILLERS[ply][1] = KILLERS[ply][0]
        KILLERS[ply][0] = best_move

    if prev_idx >= 0:
        COUNTERMOVE[prev_idx] = best_move

    bonus = min(450, depth * depth * 12)
    h_side = HISTORY[turn]
    p_side = PIECE_HISTORY[turn]

    tsq = best_move.to_square
    h_idx = (best_move.from_square << 6) | tsq
    hv = h_side[h_idx]
    h_side[h_idx] = hv + bonus - (hv * bonus) // MAX_HIST

    pt_to = (best_pt - 1) * 64 + tsq if best_pt > 0 else tsq
    pv = p_side[pt_to]
    p_side[pt_to] = pv + bonus - (pv * bonus) // MAX_HIST

    cont_row = None
    if prev_idx >= 0:
        cont_row = CONT_HISTORY[prev_idx]
        if cont_row is None:
            cont_row = [0] * 384
            CONT_HISTORY[prev_idx] = cont_row
        TOUCHED_CONT.add(prev_idx)
        cv = cont_row[pt_to]
        cont_row[pt_to] = cv + bonus - (cv * bonus) // MAX_HIST

    for qm, qpt in quiets_tried:
        qtsq = qm.to_square
        qh_idx = (qm.from_square << 6) | qtsq
        qv = h_side[qh_idx]
        h_side[qh_idx] = qv - bonus - (qv * bonus) // MAX_HIST

        q_pt_to = (qpt - 1) * 64 + qtsq if qpt > 0 else qtsq
        pqv = p_side[q_pt_to]
        p_side[q_pt_to] = pqv - bonus - (pqv * bonus) // MAX_HIST

        if cont_row is not None:
            cqv = cont_row[q_pt_to]
            cont_row[q_pt_to] = cqv - bonus - (cqv * bonus) // MAX_HIST


def record_capture_cutoff(
    turn: int,
    depth: int,
    best_pt: int,
    best_to: int,
    best_vic: int,
    caps_tried: list,
) -> None:
    """Gravity history update for tactical captures."""
    bonus = min(400, depth * depth * 10)
    c_side = CAPTURE_HISTORY[turn]
    cidx = ((best_pt - 1) * 64 + best_to) * 7 + best_vic if best_pt > 0 else best_to * 7 + best_vic
    cv = c_side[cidx]
    c_side[cidx] = cv + bonus - (cv * bonus) // MAX_HIST

    for cpt, cto, cvic in caps_tried:
        idx = ((cpt - 1) * 64 + cto) * 7 + cvic if cpt > 0 else cto * 7 + cvic
        v = c_side[idx]
        c_side[idx] = v - bonus - (v * bonus) // MAX_HIST


def ordered_moves(
    board: chess.Board,
    moves: list,
    tt_move,
    ply: int,
    prev_idx: int,
    skip_tt: bool = False,
) -> list:
    """Orders legal moves best-first:
       TT move > good captures & queen promos > SEE>=0 captures > killers > countermove >
       quiet history (from-to + piece-to + continuation) > losing captures."""
    turn = board.turn
    enemy_occ = board.occupied_co[not turn]
    pawns = board.pawns
    knights = board.knights
    bishops = board.bishops
    rooks = board.rooks
    queens = board.queens
    ep_sq = board.ep_square

    h_side = HISTORY[turn]
    p_side = PIECE_HISTORY[turn]
    c_side = CAPTURE_HISTORY[turn]
    cont_row = CONT_HISTORY[prev_idx] if prev_idx >= 0 else None
    k1, k2 = KILLERS[ply] if ply < MAX_PLY else (None, None)
    cm = COUNTERMOVE[prev_idx] if prev_idx >= 0 else None
    see_val = SEE_VALUES

    scored = []
    for m in moves:
        if m == tt_move:
            if skip_tt:
                continue
            from_sq = m.from_square
            to_sq = m.to_square
            from_bb = 1 << from_sq
            to_bb = 1 << to_sq
            att = m.drop if m.drop else (
                1 if (pawns & from_bb) else (
                    2 if (knights & from_bb) else (
                        3 if (bishops & from_bb) else (
                            4 if (rooks & from_bb) else (
                                5 if (queens & from_bb) else 6
                            )
                        )
                    )
                )
            )
            is_direct_cap = bool(to_bb & enemy_occ)
            is_cap = is_direct_cap or (to_sq == ep_sq and m.drop is None and att == 1)
            vic = piece_type_at_bb(board, to_bb) if is_direct_cap else (1 if is_cap else 0)
            scored.append((10_000_000, (not is_cap) and (m.promotion is None), att, vic, m))
            continue

        to_sq = m.to_square
        from_sq = m.from_square
        from_bb = 1 << from_sq
        to_bb = 1 << to_sq

        att = m.drop if m.drop else (
            1 if (pawns & from_bb) else (
                2 if (knights & from_bb) else (
                    3 if (bishops & from_bb) else (
                        4 if (rooks & from_bb) else (
                            5 if (queens & from_bb) else 6
                        )
                    )
                )
            )
        )

        is_direct_cap = bool(to_bb & enemy_occ)
        is_cap = is_direct_cap or (to_sq == ep_sq and m.drop is None and att == 1)
        promo = m.promotion

        if is_cap or promo is not None:
            if is_direct_cap:
                vic = (
                    1 if (pawns & to_bb) else (
                        2 if (knights & to_bb) else (
                            3 if (bishops & to_bb) else (
                                4 if (rooks & to_bb) else (
                                    5 if (queens & to_bb) else 6
                                )
                            )
                        )
                    )
                )
            else:
                vic = 1 if is_cap else 0

            cidx = ((att - 1) * 64 + to_sq) * 7 + vic
            ch = c_side[cidx] >> 4
            promo_bonus = (promo * 200) if promo else 0
            mvv_lva = vic * 256 - att * 4 + promo_bonus + ch

            if promo == chess.QUEEN or see_val[vic] >= see_val[att]:
                scored.append((2_000_000 + mvv_lva, False, att, vic, m))
            elif see_ge(board, m, 0):
                scored.append((1_900_000 + mvv_lva, False, att, vic, m))
            else:
                scored.append((-500_000 + mvv_lva, False, att, vic, m))
        else:
            if m == k1:
                scored.append((950_000, True, att, 0, m))
            elif m == k2:
                scored.append((850_000, True, att, 0, m))
            elif m == cm:
                scored.append((750_000, True, att, 0, m))
            else:
                pt_to = (att - 1) * 64 + to_sq
                h_score = h_side[(from_sq << 6) | to_sq] + p_side[pt_to]
                if cont_row is not None:
                    h_score += cont_row[pt_to]
                scored.append((h_score, True, att, 0, m))

    scored.sort(key=FIRST, reverse=True)
    return scored


# ---------- transposition-table helpers ----------
def score_to_tt(score: int, ply: int) -> int:
    if score > MATE_BOUND:
        return score + ply
    if score < -MATE_BOUND:
        return score - ply
    return score


def score_from_tt(score: int, ply: int) -> int:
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
    in_check: bool = False,
) -> int:
    """Tactical leaf search: resolves captures, quiet queen promotions, and check evasions.
    Uses TT lookups, delta pruning, and real SEE to skip hopeless captures."""
    global NODES
    NODES += 1
    if (NODES & 15) == 0 and time.perf_counter() >= DEADLINE:
        raise SearchTimeout

    if ply >= MAX_PLY - 1:
        return evaluate(board)

    if not FAST_RULES:
        if HAS_VARIANT_END and board.is_variant_end():
            return variant_outcome_score(board, ply)
        if CUSTOM_OUTCOME:
            out = board.outcome(claim_draw=False)
            if out is not None:
                if out.winner is None:
                    return 0
                return (MATE - ply) if out.winner == board.turn else (-MATE + ply)

    pkey = position_key(board)
    ep_sq = board.ep_square
    tt_key = pkey if ep_sq is None else (pkey, ep_sq)
    tt_idx = hash(tt_key) & TT_MASK
    is_pv = (beta - alpha) > 1
    req_depth = 0 if in_check else -1

    tt_hit = False
    tt_move = None
    tt_flag = UPPER
    tt_score = NO_EVAL
    entry = TT[tt_idx]
    if entry is not None and entry[0] == tt_key:
        tt_hit = True
        _, tt_depth, tt_flag, tt_score, tt_move, _ = entry
        tt_score = score_from_tt(tt_score, ply)
        if not is_pv and tt_depth >= req_depth:
            if tt_flag == EXACT:
                return tt_score
            if tt_flag == LOWER and tt_score >= beta:
                return tt_score
            if tt_flag == UPPER and tt_score <= alpha:
                return tt_score

    orig_alpha = alpha

    # When in check, standing pat is illegal: search all legal evasions
    if in_check and qply < 6:
        moves = list(board.legal_moves)
        if not moves:
            return (-MATE + ply) if FAST_RULES else variant_outcome_score(board, ply)

        ordered = ordered_moves(board, moves, tt_move, ply, -1)
        best = -INF
        best_m = ordered[0][4]
        for _, _, _, _, m in ordered:
            board.push(m)
            try:
                child_chk = board.is_check()
                score = -quiesce(board, -beta, -alpha, ply + 1, qply + 1, child_chk)
            finally:
                board.pop()
            if score > best:
                best = score
                best_m = m
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        break

        flag = UPPER if best <= orig_alpha else (LOWER if best >= beta else EXACT)
        old = TT[tt_idx]
        if old is None or old[5] < SEARCH_GEN or old[1] <= 0:
            TT[tt_idx] = (tt_key, 0, flag, score_to_tt(best, ply), best_m, SEARCH_GEN)
        return best

    stand_pat = evaluate(board)
    if tt_hit and not in_check:
        if (
            tt_flag == EXACT
            or (tt_flag == LOWER and tt_score > stand_pat)
            or (tt_flag == UPPER and tt_score < stand_pat)
        ):
            stand_pat = tt_score

    if stand_pat >= beta:
        return stand_pat
    if stand_pat > alpha:
        alpha = stand_pat
    if qply >= 10:
        return stand_pat

    turn = board.turn
    pawns = board.pawns
    promo_rank = RANK_7 if turn else RANK_2
    promo_pawns = pawns & board.occupied_co[turn] & promo_rank

    # Big delta pruning: even winning a queen cannot reach alpha
    if USE_QPRUNE and FAST_RULES and not promo_pawns and stand_pat + 1060 < alpha:
        return stand_pat

    caps = list(board.generate_legal_captures())
    if promo_pawns:
        for m in board.generate_legal_moves(from_mask=promo_pawns, to_mask=~board.occupied):
            if m.promotion == chess.QUEEN:
                caps.append(m)

    if not caps:
        return stand_pat

    enemy_occ = board.occupied_co[not turn]
    knights = board.knights
    bishops = board.bishops
    rooks = board.rooks
    queens = board.queens
    see_val = SEE_VALUES

    scored_caps = []
    for m in caps:
        to_bb = 1 << m.to_square
        if to_bb & enemy_occ:
            vic = (
                1 if (pawns & to_bb) else (
                    2 if (knights & to_bb) else (
                        3 if (bishops & to_bb) else (
                            4 if (rooks & to_bb) else (
                                5 if (queens & to_bb) else 6
                            )
                        )
                    )
                )
            )
        else:
            vic = 1 if m.promotion is None else 0

        if m.drop is None:
            from_bb = 1 << m.from_square
            att = (
                1 if (pawns & from_bb) else (
                    2 if (knights & from_bb) else (
                        3 if (bishops & from_bb) else (
                            4 if (rooks & from_bb) else (
                                5 if (queens & from_bb) else 6
                            )
                        )
                    )
                )
            )
        else:
            att = m.drop

        promo = m.promotion
        order_key = (
            1_000_000 if m == tt_move else (vic * 64 - att + (600 if promo == chess.QUEEN else 0))
        )
        scored_caps.append((order_key, vic, att, m))
    scored_caps.sort(key=FIRST, reverse=True)

    best = stand_pat
    best_m = None
    for _, vic, att, m in scored_caps:
        if USE_QPRUNE and m.promotion is None:
            # 1) Delta pruning: capturing this piece still leaves us below alpha
            if FAST_RULES and stand_pat + see_val[vic] + 185 < alpha:
                continue
            # 2) Real SEE pruning: skip captures that lose material after recaptures
            if see_val[vic] < see_val[att] and not see_ge(board, m, 0):
                continue

        board.push(m)
        try:
            child_chk = board.is_check()
            score = -quiesce(board, -beta, -alpha, ply + 1, qply + 1, child_chk)
        finally:
            board.pop()

        if score > best:
            best = score
            best_m = m
            if score > alpha:
                alpha = score
                if alpha >= beta:
                    break

    flag = UPPER if best <= orig_alpha else (LOWER if best >= beta else EXACT)
    old = TT[tt_idx]
    if old is None or old[5] < SEARCH_GEN or old[1] <= -1:
        TT[tt_idx] = (tt_key, -1, flag, score_to_tt(best, ply), best_m, SEARCH_GEN)
    return best


# ---------- negamax search ----------
def negamax(
    board: chess.Board,
    depth: int,
    alpha: int,
    beta: int,
    ply: int,
    allow_null: bool = True,
    in_check: bool = None,
    prev_idx: int = -1,
    excluded_move=None,
) -> int:
    """Alpha-beta negamax with PVS, deferred TT-move search, forward pruning, and LMR."""
    global NODES
    NODES += 1
    if (NODES & 15) == 0 and time.perf_counter() >= DEADLINE:
        raise SearchTimeout

    if in_check is None:
        in_check = board.is_check()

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

    pkey = position_key(board)

    # Draw and variant-end checks
    if ply > 0 and excluded_move is None:
        if not FAST_RULES:
            if HAS_VARIANT_END and board.is_variant_end():
                return variant_outcome_score(board, ply)
            if CUSTOM_OUTCOME:
                out = board.outcome(claim_draw=False)
                if out is not None:
                    if out.winner is None:
                        return 0
                    return (MATE - ply) if out.winner == board.turn else (-MATE + ply)

        if PATH_COUNTS.get(pkey, 0) >= 1:
            return 0

        if board.halfmove_clock >= 100 or board.ply() >= 200:
            if not in_check:
                return 0
            if any(board.generate_legal_moves()):
                return 0
            return (-MATE + ply) if FAST_RULES else variant_outcome_score(board, ply)

        # Fast insufficient material check (KvK, KvK+minor, same-coloured BvB)
        if FAST_RULES and not in_check and not (board.pawns | board.rooks | board.queens):
            minors = board.knights | board.bishops
            mc = minors.bit_count()
            if mc <= 1:
                return 0
            if mc == 2 and not board.knights:
                if not (board.bishops & LIGHT_SQUARES) or not (board.bishops & DARK_SQUARES):
                    return 0

    if in_check and ply < EXT_LIMIT:
        depth += 1

    if depth <= 0:
        return quiesce(board, alpha, beta, ply, 0, in_check)

    is_pv = (beta - alpha) > 1
    ep_sq = board.ep_square
    tt_key = pkey if ep_sq is None else (pkey, ep_sq)
    tt_idx = hash(tt_key) & TT_MASK

    # --- transposition table lookup ---
    tt_move = None
    tt_depth = -2
    tt_flag = UPPER
    tt_score = NO_EVAL
    if excluded_move is None:
        entry = TT[tt_idx]
        if entry is not None and entry[0] == tt_key:
            _, tt_depth, tt_flag, tt_score, tt_move, _ = entry
            tt_score = score_from_tt(tt_score, ply)
            if not is_pv and tt_depth >= depth:
                if tt_flag == EXACT:
                    return tt_score
                if tt_flag == LOWER and tt_score >= beta:
                    return tt_score
                if tt_flag == UPPER and tt_score <= alpha:
                    return tt_score

        # Internal Iterative Reduction: without a TT move to guide ordering, search 1 ply shallower
        if depth >= 4 and tt_move is None:
            depth -= 1

    # --- static evaluation and forward pruning (non-PV, not in check) ---
    static_eval = NO_EVAL
    eval_score = NO_EVAL
    improving = False

    if not in_check:
        static_eval = evaluate(board)
        EVAL_STACK[ply] = static_eval
        if ply >= 2 and EVAL_STACK[ply - 2] != NO_EVAL:
            improving = static_eval > EVAL_STACK[ply - 2]

        # Refine static eval using TT bound when available
        eval_score = static_eval
        if tt_score != NO_EVAL:
            if (
                tt_flag == EXACT
                or (tt_flag == LOWER and tt_score > eval_score)
                or (tt_flag == UPPER and tt_score < eval_score)
            ):
                eval_score = tt_score

        if excluded_move is None and not is_pv and abs(beta) < MATE_BOUND:
            if USE_FORWARD_PRUNE:
                # 1) Reverse Futility Pruning: already far enough above beta near the leaves
                if depth <= 4 and eval_score - (75 if improving else 92) * depth >= beta:
                    return eval_score

                # 2) Razoring: far below alpha near the leaves; confirm with quiescence
                if depth <= 2 and eval_score + 240 + 140 * (depth - 1) <= alpha:
                    qscore = quiesce(board, alpha, beta, ply, 0, False)
                    if qscore <= alpha:
                        return qscore

            # 3) Adaptive Null-Move Pruning (with deep zugzwang verification)
            if USE_NULL_MOVE and FAST_RULES and allow_null and depth >= 3 and eval_score >= beta:
                my_occ = board.occupied_co[board.turn]
                if my_occ & ~(board.pawns | board.kings):
                    red = 2 + (depth >= 5) + min(2, (eval_score - beta) // 180)
                    if red > depth - 1:
                        red = depth - 1
                    board.push(chess.Move.null())
                    try:
                        null_score = -negamax(
                            board, depth - 1 - red, -beta, -beta + 1, ply + 1, False, False, -1
                        )
                    finally:
                        board.pop()
                    if null_score >= beta:
                        if null_score >= MATE_BOUND:
                            null_score = beta
                        if depth < 10:
                            return null_score
                        v_score = negamax(
                            board, depth - 1 - red, beta - 1, beta, ply, False, False, prev_idx
                        )
                        if v_score >= beta:
                            return null_score

            # 4) ProbCut: if a winning capture already beats beta + margin at reduced depth, cut off
            if USE_PROBCUT and FAST_RULES and depth >= 5:
                pb_beta = beta + 185
                pb_depth = depth - 4
                pb_thresh = max(1, pb_beta - static_eval)
                for cm in board.generate_legal_captures():
                    if time.perf_counter() >= DEADLINE:
                        raise SearchTimeout
                    if not see_ge(board, cm, pb_thresh):
                        continue
                    c_att = piece_type_at_bb(board, 1 << cm.from_square)
                    c_idx = (c_att - 1) * 64 + cm.to_square if c_att > 0 else -1
                    board.push(cm)
                    try:
                        c_chk = board.is_check()
                        pb_score = -quiesce(board, -pb_beta, -pb_beta + 1, ply + 1, 0, c_chk)
                        if pb_score >= pb_beta:
                            pb_score = -negamax(
                                board, pb_depth, -pb_beta, -pb_beta + 1, ply + 1, True, c_chk, c_idx
                            )
                    finally:
                        board.pop()
                    if pb_score >= pb_beta:
                        old = TT[tt_idx]
                        if old is None or old[5] < SEARCH_GEN or pb_depth + 1 >= old[1]:
                            TT[tt_idx] = (tt_key, pb_depth + 1, LOWER, pb_score, cm, SEARCH_GEN)
                        return pb_score
    else:
        EVAL_STACK[ply] = NO_EVAL

    orig_alpha = alpha
    best_score = -INF
    best_move = None
    moves_searched = 0
    quiets_tried = []
    caps_tried = []
    searched_tt = False

    turn = board.turn
    enemy_occ = board.occupied_co[not turn]
    ek_bb = board.kings & enemy_occ
    ek_sq = ek_bb.bit_length() - 1 if ek_bb else -1
    k1, k2 = KILLERS[ply] if ply < MAX_PLY else (None, None)
    cm_move = COUNTERMOVE[prev_idx] if prev_idx >= 0 else None

    PATH_COUNTS[pkey] = PATH_COUNTS.get(pkey, 0) + 1
    try:
        # --- fast path: search the TT move BEFORE generating all legal moves ---
        if FAST_RULES and excluded_move is None and tt_move is not None and board.is_legal(tt_move):
            searched_tt = True
            t_from = tt_move.from_square
            t_to = tt_move.to_square
            t_from_bb = 1 << t_from
            t_to_bb = 1 << t_to
            t_att = piece_type_at_bb(board, t_from_bb)
            t_direct_cap = bool(t_to_bb & enemy_occ)
            t_is_cap = t_direct_cap or (t_to == ep_sq and t_att == 1)
            t_is_quiet = (not t_is_cap) and (tt_move.promotion is None)
            t_vic = piece_type_at_bb(board, t_to_bb) if t_direct_cap else (1 if t_is_cap else 0)
            t_next_idx = (t_att - 1) * 64 + t_to if t_att > 0 else -1

            # Singular extension (and multi-cut): extend if no other move comes close to tt_move
            ext = 0
            if (
                USE_SINGULAR
                and depth >= 6
                and ply > 0
                and tt_depth >= depth - 3
                and tt_flag != UPPER
                and abs(tt_score) < MATE_BOUND
                and ply < EXT_LIMIT
            ):
                s_beta = max(-MATE_BOUND + 1, tt_score - 2 * depth)
                s_depth = (depth - 1) >> 1
                s_score = negamax(
                    board, s_depth, s_beta - 1, s_beta, ply, False, in_check, prev_idx, tt_move
                )
                if s_score < s_beta:
                    ext = 1
                elif s_beta >= beta:
                    return s_beta
            elif t_att == 1 and ply < EXT_LIMIT and ((t_to >= 48) if turn else (t_to < 16)):
                ext = 1

            board.push(tt_move)
            try:
                child_chk = board.is_check()
                score = -negamax(
                    board, depth - 1 + ext, -beta, -alpha, ply + 1, True, child_chk, t_next_idx
                )
            finally:
                board.pop()

            moves_searched = 1
            best_score = score
            best_move = tt_move

            if score > alpha:
                alpha = score
                if alpha >= beta:
                    if t_is_quiet:
                        record_quiet_cutoff(turn, ply, depth, prev_idx, tt_move, t_att, quiets_tried)
                    elif t_is_cap:
                        record_capture_cutoff(turn, depth, t_att, t_to, t_vic, caps_tried)
                    old = TT[tt_idx]
                    if old is None or old[5] < SEARCH_GEN or depth >= old[1] - 1:
                        TT[tt_idx] = (tt_key, depth, LOWER, score_to_tt(score, ply), tt_move, SEARCH_GEN)
                    return score

            if t_is_quiet:
                quiets_tried.append((tt_move, t_att))
            elif t_is_cap:
                caps_tried.append((t_att, t_to, t_vic))

        if time.perf_counter() >= DEADLINE:
            raise SearchTimeout

        # --- full move generation and ordering ---
        moves = list(board.legal_moves)
        if not moves:
            return (-MATE + ply) if (FAST_RULES and in_check) else (
                0 if FAST_RULES else variant_outcome_score(board, ply)
            )

        ordered = ordered_moves(board, moves, tt_move, ply, prev_idx, skip_tt=searched_tt)
        if best_move is None and ordered:
            best_move = ordered[0][4]

        futility_ok = (
            USE_FORWARD_PRUNE
            and not is_pv
            and not in_check
            and depth <= 3
            and abs(alpha) < MATE_BOUND
            and eval_score != NO_EVAL
            and eval_score + 125 * depth <= alpha
        )
        lmp_limit = (
            (5 + 3 * depth * depth)
            if (USE_FORWARD_PRUNE and not is_pv and not in_check and depth <= 3)
            else 999
        )
        see_cap_thresh = -90 * depth
        see_quiet_thresh = -55 * depth * depth
        h_side = HISTORY[turn]
        p_side = PIECE_HISTORY[turn]
        cont_row = CONT_HISTORY[prev_idx] if prev_idx >= 0 else None

        for m_ord_score, is_quiet, att, vic, m in ordered:
            if m == excluded_move:
                continue

            to_sq = m.to_square
            from_sq = m.from_square
            is_pass_push = (att == 1) and ((to_sq >= 48) if turn else (to_sq < 16))

            # Move-loop pruning: futility, LMP, and SEE pruning (never prune checks or 7th-rank pushes)
            if USE_FORWARD_PRUNE and moves_searched > 0 and not is_pass_push:
                if is_quiet:
                    if m != k1 and m != k2 and m != cm_move:
                        if (futility_ok or moves_searched >= lmp_limit) and not might_give_check(
                            board, m, ek_sq
                        ):
                            continue
                        if (
                            FAST_RULES
                            and not is_pv
                            and not in_check
                            and depth <= 2
                            and not might_give_check(board, m, ek_sq)
                            and not see_ge(board, m, see_quiet_thresh)
                        ):
                            continue
                elif (
                    FAST_RULES
                    and not is_pv
                    and not in_check
                    and depth <= 4
                    and m.promotion is None
                    and m_ord_score < 0
                    and not might_give_check(board, m, ek_sq)
                    and not see_ge(board, m, see_cap_thresh)
                ):
                    continue

            next_idx = (att - 1) * 64 + to_sq if att > 0 else -1
            ext = 1 if (is_pass_push and ply < EXT_LIMIT) else 0

            board.push(m)
            try:
                gives_check = board.is_check()

                if moves_searched == 0 or not USE_PVS:
                    score = -negamax(
                        board, depth - 1 + ext, -beta, -alpha, ply + 1, True, gives_check, next_idx
                    )
                else:
                    # Logarithmic, history-modulated Late-Move Reductions
                    red = 0
                    if (
                        USE_LMR
                        and depth >= 3
                        and moves_searched >= (4 if is_pv else 2)
                        and not in_check
                        and not gives_check
                        and not is_pass_push
                    ):
                        if is_quiet:
                            red = LMR_TABLE[depth if depth < 32 else 31][
                                moves_searched if moves_searched < 64 else 63
                            ]
                            if is_pv:
                                red -= 1
                            if m == k1 or m == k2 or m == cm_move:
                                red -= 1
                            if not improving:
                                red += 1
                            pt_to = (att - 1) * 64 + to_sq
                            hist_v = h_side[(from_sq << 6) | to_sq] + p_side[pt_to] + (
                                cont_row[pt_to] if cont_row is not None else 0
                            )
                            if hist_v > 3500:
                                red -= 1
                            elif hist_v < -3500:
                                red += 1
                        elif m_ord_score < 0 and m.promotion is None:
                            red = 1 + (depth >= 6 and moves_searched >= 6)

                        if red < 0:
                            red = 0
                        elif red > depth - 2:
                            red = depth - 2

                    # 1) Reduced null-window search
                    if red > 0:
                        score = -negamax(
                            board, depth - 1 - red, -alpha - 1, -alpha, ply + 1, True, gives_check, next_idx
                        )
                    else:
                        score = alpha + 1

                    # 2) Full-depth null-window search if unreduced or if reduced search beat alpha
                    if score > alpha:
                        score = -negamax(
                            board, depth - 1 + ext, -alpha - 1, -alpha, ply + 1, True, gives_check, next_idx
                        )
                        # 3) Full-window re-search on PV nodes if it really sits inside (alpha, beta)
                        if alpha < score < beta and is_pv:
                            score = -negamax(
                                board, depth - 1 + ext, -beta, -alpha, ply + 1, True, gives_check, next_idx
                            )
            finally:
                board.pop()

            moves_searched += 1

            if score > best_score:
                best_score = score
                best_move = m
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        if excluded_move is None:
                            if is_quiet:
                                record_quiet_cutoff(turn, ply, depth, prev_idx, m, att, quiets_tried)
                            elif m.promotion is None:
                                record_capture_cutoff(turn, depth, att, to_sq, vic, caps_tried)
                        break

            if is_quiet:
                quiets_tried.append((m, att))
            elif m.promotion is None:
                caps_tried.append((att, to_sq, vic))
    finally:
        cnt = PATH_COUNTS[pkey] - 1
        if cnt <= 0:
            del PATH_COUNTS[pkey]
        else:
            PATH_COUNTS[pkey] = cnt

    if excluded_move is not None:
        return best_score

    # --- store result in fixed-size TT (prefer newer generation or deeper search) ---
    flag = UPPER if best_score <= orig_alpha else (LOWER if best_score >= beta else EXACT)
    old = TT[tt_idx]
    if (
        old is None
        or old[5] < SEARCH_GEN
        or depth >= old[1] - 1
        or (old[0] == tt_key and flag == EXACT)
    ):
        TT[tt_idx] = (tt_key, depth, flag, score_to_tt(best_score, ply), best_move, SEARCH_GEN)

    return best_score


# ---------- root search and entry point ----------
def search_root(
    board: chess.Board,
    root_moves: list,
    depth: int,
    alpha: int,
    beta: int,
    in_check: bool,
    best_holder: list,
) -> tuple:
    pkey = position_key(board)
    EVAL_STACK[0] = NO_EVAL if in_check else evaluate(board)

    orig_alpha = alpha
    best_score = -INF
    best_move = root_moves[0]
    move_scores = []

    PATH_COUNTS[pkey] = PATH_COUNTS.get(pkey, 0) + 1
    try:
        for idx, m in enumerate(root_moves):
            if (idx > 0 or depth > 1) and time.perf_counter() >= DEADLINE:
                raise SearchTimeout

            att = m.drop if m.drop else piece_type_at_bb(board, 1 << m.from_square)
            next_idx = (att - 1) * 64 + m.to_square if att > 0 else -1

            board.push(m)
            try:
                gives_check = board.is_check()
                if idx == 0 or not USE_PVS:
                    score = -negamax(board, depth - 1, -beta, -alpha, 1, True, gives_check, next_idx)
                else:
                    score = -negamax(board, depth - 1, -alpha - 1, -alpha, 1, True, gives_check, next_idx)
                    if alpha < score < beta:
                        score = -negamax(board, depth - 1, -beta, -alpha, 1, True, gives_check, next_idx)
            finally:
                board.pop()

            move_scores.append((score, m))
            if idx == 0:
                best_score = score
                best_move = m
                best_holder[0] = m
                best_holder[1] = score
                best_holder[2] = True
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        break
            elif score > best_score:
                best_score = score
                best_move = m
                best_holder[0] = m
                best_holder[1] = score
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

    ep_sq = board.ep_square
    tt_key = pkey if ep_sq is None else (pkey, ep_sq)
    flag = UPPER if best_score <= orig_alpha else (LOWER if best_score >= beta else EXACT)
    TT[hash(tt_key) & TT_MASK] = (tt_key, depth, flag, best_score, best_move, SEARCH_GEN)

    return best_score, best_move, move_scores


def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    global NODES, DEADLINE, SEARCH_GEN, EXT_LIMIT
    global FAST_RULES, HAS_VARIANT_END, CUSTOM_OUTCOME
    global HAS_REM_CHECKS, HAS_POCKETS, IS_KOTH

    start_time = time.perf_counter()

    legal_moves = list(board.legal_moves)
    if len(legal_moves) == 1:
        return legal_moves[0]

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
    hard_budget = max(MIN_TIME_BUDGET, min(time_limit * TIME_FRACTION, time_limit - TIME_MARGIN))
    DEADLINE = start_time + hard_budget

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

    for p in range(MAX_PLY):
        KILLERS[p][0] = None
        KILLERS[p][1] = None

    # Populate repetition counts from reversible game history
    PATH_COUNTS.clear()
    n_rev = min(board.halfmove_clock, len(board.move_stack))
    if n_rev > 0:
        popped = []
        try:
            for _ in range(n_rev):
                popped.append(board.pop())
                pk = position_key(board)
                PATH_COUNTS[pk] = PATH_COUNTS.get(pk, 0) + 1
        finally:
            for m in reversed(popped):
                board.push(m)

    # Order root moves using TT move + SEE/MVV-LVA + history
    root_pkey = position_key(board)
    root_tt_key = root_pkey if board.ep_square is None else (root_pkey, board.ep_square)
    tt_entry = TT[hash(root_tt_key) & TT_MASK]
    tt_move = tt_entry[4] if (tt_entry is not None and tt_entry[0] == root_tt_key) else None

    ordered_root = ordered_moves(board, legal_moves, tt_move, 0, -1)
    root_moves = [m for _, _, _, _, m in ordered_root]

    best_move = root_moves[0]
    best_score = 0
    prev_best_move = None
    prev_best_score = 0
    root_in_check = board.is_check()
    root_stack_len = len(board.move_stack)
    max_iter_depth = min(MAX_DEPTH, MAX_PLY - 4)

    # Iterative deepening with aspiration windows and volatility-aware soft time cutoff
    for depth in range(1, max_iter_depth + 1):
        if depth > 1:
            volatile = (best_move != prev_best_move) or (
                depth >= 3 and best_score < prev_best_score - 35
            )
            soft_ratio = 0.76 if volatile else 0.58
            if time.perf_counter() >= start_time + hard_budget * soft_ratio:
                break

        EXT_LIMIT = min(MAX_PLY - 6, depth * 2 + 2)
        partial_best = [None, -INF, False]

        try:
            if not USE_ASPIRATION or depth < 4 or abs(best_score) >= MATE_BOUND:
                score, move, move_scores = search_root(
                    board, root_moves, depth, -INF, INF, root_in_check, partial_best
                )
            else:
                delta = 30
                alpha = max(-INF, best_score - delta)
                beta = min(INF, best_score + delta)
                while True:
                    if time.perf_counter() >= DEADLINE:
                        raise SearchTimeout
                    partial_best = [None, -INF, False]
                    score, move, move_scores = search_root(
                        board, root_moves, depth, alpha, beta, root_in_check, partial_best
                    )
                    if score <= alpha:
                        beta = (alpha + beta) >> 1
                        alpha = max(-INF, score - delta)
                        delta += delta >> 1
                        if delta > 450:
                            alpha = -INF
                    elif score >= beta:
                        best_move = move
                        if move in root_moves:
                            root_moves.remove(move)
                            root_moves.insert(0, move)
                        beta = min(INF, score + delta)
                        delta += delta >> 1
                        if delta > 450:
                            beta = INF
                    else:
                        break

            prev_best_move = best_move
            prev_best_score = best_score
            best_move = move
            best_score = score

            score_map = {m: s for s, m in move_scores}
            root_moves.sort(
                key=lambda m: (1 if m == best_move else 0, score_map.get(m, -INF - 1)),
                reverse=True,
            )

            if best_score >= MATE - depth - 1:
                break

        except SearchTimeout:
            while len(board.move_stack) > root_stack_len:
                board.pop()
            if partial_best[0] is not None:
                if depth == 1 or (partial_best[2] and partial_best[0] != best_move):
                    best_move = partial_best[0]
            break

    if best_move not in legal_moves:
        best_move = legal_moves[0]
    return best_move