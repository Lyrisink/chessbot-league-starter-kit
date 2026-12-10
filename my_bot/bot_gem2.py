"""
Chessbot League 2026 — High-Performance Chess960 & Variant Engine (v2)
Pure Python 3.11 + python-chess (single file, no external dependencies).

Architecture:
- Iterative deepening negamax with aspiration windows, PVS, and volatility-aware
  per-move time management
- Deferred move generation (TT-move fast path), Singular Extensions, Multi-Cut,
  ProbCut, adaptive NMP with zugzwang verification, TT-refined RFP/Razoring/Futility,
  Passed-Pawn & Check Extensions, SEE pruning, LMP, and history-modulated LMR
- Transposition table with generational aging, mate-distance adjustment, and
  quiescence search TT integration
- Move ordering: TT move, early-exit SEE-filtered captures/promos with Capture
  History, 2 Killers, Piece-To Countermove, From-To + Piece-To + 1-Ply Continuation
  History with gravity updates
- Tapered MG/EG evaluation with Pawn Structure Hash Table & turn-independent Eval
  Cache: PeSTO-calibrated PSTs, non-linear mobility, tactical threats, backward &
  connected passers, Rule of the Square, Rook-behind-passer, Chess960 king safety &
  pawn storms, KBN-vs-K & wrong-bishop endgame knowledge, and 50-move decay
- Variant-safe terminal, rule, and outcome handling for Round 3 rule changes
"""

import math
import time
from operator import itemgetter
import chess

# ---------------------------------------------------------------------------
# Search, TT & Score Constants
# ---------------------------------------------------------------------------
INF = 100_000
MATE = 30_000
MATE_THRESHOLD = 29_000
MAX_PLY = 64
NO_EVAL = -999_999

TT_EXACT = 0
TT_LOWER = 1
TT_UPPER = 2
TT_MAX_ENTRIES = 135_000
EVAL_CACHE_MAX = 48_000
PAWN_CACHE_MAX = 16_384
MAX_HIST = 16_384

_FIRST = itemgetter(0)

# Packed (mg, eg) score arithmetic: mg in [-131072, 131071]
_SHIFT = 18
_HALF = 1 << (_SHIFT - 1)


def _pack(mg: int, eg: int) -> int:
    return (eg << _SHIFT) + mg


# ---------------------------------------------------------------------------
# Bitboard Constants & Precomputed Tables
# ---------------------------------------------------------------------------
_FULL_BB = 0xFFFFFFFFFFFFFFFF
_NOT_A_FILE = 0xFEFEFEFEFEFEFEFE
_NOT_H_FILE = 0x7F7F7F7F7F7F7F7F
_FILE_A = 0x0101010101010101
_FILE_H = 0x8080808080808080
_LIGHT_SQ = 0x55AA55AA55AA55AA
_DARK_SQ = 0xAA55AA55AA55AA55
_RANK_2 = 0x000000000000FF00
_RANK_7 = 0x00FF000000000000
_EDGE_RANKS = 0xFF000000000000FF
_OUTPOST_W = 0x0000FFFFFF000000  # Ranks 4, 5, 6
_OUTPOST_B = 0x000000FFFFFF0000  # Ranks 3, 4, 5
_CENTER_4 = 0x0000001818000000   # d4, e4, d5, e5
_RANK_1 = 0x00000000000000FF
_RANK_8 = 0xFF00000000000000

_HAS_FAST_ATTACKS = hasattr(chess, "BB_DIAG_ATTACKS")
if _HAS_FAST_ATTACKS:
    _KNIGHT_ATT = chess.BB_KNIGHT_ATTACKS
    _KING_ATT = chess.BB_KING_ATTACKS
    _DIAG_ATT = chess.BB_DIAG_ATTACKS
    _DIAG_MASK = chess.BB_DIAG_MASKS
    _FILE_ATT = chess.BB_FILE_ATTACKS
    _FILE_MASK = chess.BB_FILE_MASKS
    _RANK_ATT = chess.BB_RANK_ATTACKS
    _RANK_MASK = chess.BB_RANK_MASKS
else:
    _KNIGHT_ATT = [0] * 64
    _KING_ATT = [0] * 64
    _DIAG_ATT = None
    _DIAG_MASK = None
    _FILE_ATT = None
    _FILE_MASK = None
    _RANK_ATT = None
    _RANK_MASK = None

_W_PAWN_ATT = [0] * 64
_B_PAWN_ATT = [0] * 64
_W_SHIELD_NEAR = [0] * 64
_W_SHIELD_FAR = [0] * 64
_B_SHIELD_NEAR = [0] * 64
_B_SHIELD_FAR = [0] * 64
_W_STORM_5 = [0] * 64
_W_STORM_6 = [0] * 64
_B_STORM_4 = [0] * 64
_B_STORM_3 = [0] * 64
_W_KING_ZONE = [0] * 64
_B_KING_ZONE = [0] * 64
_W_AHEAD_RAY = [0] * 64
_B_AHEAD_RAY = [0] * 64
_W_BEHIND_RAY = [0] * 64
_B_BEHIND_RAY = [0] * 64
_QUEEN_RAYS = [0] * 64
_CENTER_DIST = [0] * 64
_CORNER_LIGHT = [0] * 64  # Distance to nearest light corner (a8 or h1)
_CORNER_DARK = [0] * 64   # Distance to nearest dark corner (a1 or h8)
_MANHATTAN = [[0] * 64 for _ in range(64)]
_CHEBYSHEV = [[0] * 64 for _ in range(64)]
_FILE_BB = tuple(_FILE_A << f for f in range(8))
_ADJ_FILE_BITS = tuple(
    ((1 << (f - 1)) if f > 0 else 0) | ((1 << (f + 1)) if f < 7 else 0)
    for f in range(8)
)
_KING_FILE_BITS = tuple((1 << f) | _ADJ_FILE_BITS[f] for f in range(8))


def _init_bitboard_tables() -> None:
    for sq in range(64):
        r, f = sq >> 3, sq & 7
        _CENTER_DIST[sq] = max(3 - f, f - 4) + max(3 - r, r - 4)
        # Light corners: a8 (7, 0) and h1 (0, 7); Dark corners: a1 (0, 0) and h8 (7, 7)
        _CORNER_LIGHT[sq] = min((7 - r) + f, r + (7 - f))
        _CORNER_DARK[sq] = min(r + f, (7 - r) + (7 - f))

        # Pawn attack masks from sq
        wa = 0
        if r < 7:
            if f > 0:
                wa |= 1 << (sq + 7)
            if f < 7:
                wa |= 1 << (sq + 9)
        _W_PAWN_ATT[sq] = wa

        ba = 0
        if r > 0:
            if f > 0:
                ba |= 1 << (sq - 9)
            if f < 7:
                ba |= 1 << (sq - 7)
        _B_PAWN_ATT[sq] = ba

        # Ahead/behind file rays for passed pawns & rook-behind-passer
        fmask = _FILE_BB[f]
        below = (1 << sq) - 1
        above = (~((1 << (sq + 1)) - 1)) & _FULL_BB
        _W_AHEAD_RAY[sq] = fmask & above
        _W_BEHIND_RAY[sq] = fmask & below
        _B_AHEAD_RAY[sq] = fmask & below
        _B_BEHIND_RAY[sq] = fmask & above

        if not _HAS_FAST_ATTACKS:
            ka = 0
            for dr, df in (
                (-2, -1), (-2, 1), (-1, -2), (-1, 2),
                (1, -2), (1, 2), (2, -1), (2, 1),
            ):
                nr, nf = r + dr, f + df
                if 0 <= nr < 8 and 0 <= nf < 8:
                    ka |= 1 << ((nr << 3) | nf)
            _KNIGHT_ATT[sq] = ka

            ga = 0
            for dr in (-1, 0, 1):
                for df in (-1, 0, 1):
                    if dr or df:
                        nr, nf = r + dr, f + df
                        if 0 <= nr < 8 and 0 <= nf < 8:
                            ga |= 1 << ((nr << 3) | nf)
            _KING_ATT[sq] = ga

        # King danger zones (king + ring + one rank forward)
        k_ring = _KING_ATT[sq] | (1 << sq)
        _W_KING_ZONE[sq] = k_ring | ((k_ring << 8) & _FULL_BB)
        _B_KING_ZONE[sq] = k_ring | (k_ring >> 8)

        # Pawn shields and enemy pawn storms (clamped to files b..g)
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
            # White pawns storming Black king (ranks 5 & 6 = indices 4 & 5)
            ws5 |= 1 << ((4 << 3) | nf)
            ws6 |= 1 << ((5 << 3) | nf)
            # Black pawns storming White king (ranks 4 & 3 = indices 3 & 2)
            bs4 |= 1 << ((3 << 3) | nf)
            bs3 |= 1 << ((2 << 3) | nf)
        _W_SHIELD_NEAR[sq] = wsn
        _W_SHIELD_FAR[sq] = wsf
        _B_SHIELD_NEAR[sq] = bsn
        _B_SHIELD_FAR[sq] = bsf
        _W_STORM_5[sq] = ws5
        _W_STORM_6[sq] = ws6
        _B_STORM_4[sq] = bs4
        _B_STORM_3[sq] = bs3

        qr = 0
        for sq2 in range(64):
            r2, f2 = sq2 >> 3, sq2 & 7
            dr = abs(r - r2)
            df = abs(f - f2)
            _MANHATTAN[sq][sq2] = dr + df
            _CHEBYSHEV[sq][sq2] = dr if dr >= df else df
            if sq != sq2 and (r == r2 or f == f2 or dr == df):
                qr |= 1 << sq2
        _QUEEN_RAYS[sq] = qr


_init_bitboard_tables()

# ---------------------------------------------------------------------------
# Tapered Evaluation Parameters & Piece-Square Tables (PeSTO-Calibrated)
# Visual layout: index 0..7 = Rank 8 (a8..h8), index 56..63 = Rank 1 (a1..h1)
# ---------------------------------------------------------------------------
_MAT_MG = (0, 84, 336, 362, 480, 1020, 0)
_MAT_EG = (0, 95, 282, 300, 514, 940, 0)
_SEE_VAL = (0, 100, 320, 335, 500, 950, 20_000)

_RAW_PST_MG = {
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

_RAW_PST_EG = {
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

# Packed PSTs indexed directly by python-chess square [0..63]
_PST_W = [None] * 7
_PST_B = [None] * 7
for _pt in range(1, 7):
    _mg_tbl = _RAW_PST_MG[_pt]
    _eg_tbl = _RAW_PST_EG[_pt]
    _m_mg = _MAT_MG[_pt]
    _m_eg = _MAT_EG[_pt]
    _PST_W[_pt] = tuple(
        _pack(_m_mg + _mg_tbl[sq ^ 56], _m_eg + _eg_tbl[sq ^ 56])
        for sq in range(64)
    )
    _PST_B[_pt] = tuple(
        _pack(_m_mg + _mg_tbl[sq], _m_eg + _eg_tbl[sq])
        for sq in range(64)
    )

_PST_WN = _PST_W[chess.KNIGHT]
_PST_WB = _PST_W[chess.BISHOP]
_PST_WR = _PST_W[chess.ROOK]
_PST_WQ = _PST_W[chess.QUEEN]
_PST_WK = _PST_W[chess.KING]

_PST_BN = _PST_B[chess.KNIGHT]
_PST_BB = _PST_B[chess.BISHOP]
_PST_BR = _PST_B[chess.ROOK]
_PST_BQ = _PST_B[chess.QUEEN]
_PST_BK = _PST_B[chess.KING]

# 256-entry per-rank packed lookup tables for pawns
_PAWN_RANK_W = tuple(
    tuple(
        sum(_PST_W[chess.PAWN][(r << 3) | f] for f in range(8) if (b >> f) & 1)
        for b in range(256)
    )
    for r in range(8)
)
_PAWN_RANK_B = tuple(
    tuple(
        sum(_PST_B[chess.PAWN][(r << 3) | f] for f in range(8) if (b >> f) & 1)
        for b in range(256)
    )
    for r in range(8)
)

# Non-linear mobility tables (penalize trapped Chess960 pieces sharply)
_MOB_N_TBL = (
    _pack(-42, -34), _pack(-24, -18), _pack(-10, -8), _pack(-2, -2),
    _pack(4, 4),     _pack(10, 8),    _pack(16, 12),  _pack(20, 14),
    _pack(24, 16),
)
_MOB_B_TBL = (
    _pack(-46, -40), _pack(-26, -22), _pack(-14, -12), _pack(-6, -4),
    _pack(2, 2),     _pack(8, 8),     _pack(14, 14),   _pack(20, 18),
    _pack(24, 22),   _pack(28, 26),   _pack(31, 29),   _pack(34, 32),
    _pack(36, 34),   _pack(38, 36),
)
_MOB_R_TBL = (
    _pack(-30, -36), _pack(-18, -22), _pack(-10, -12), _pack(-4, -4),
    _pack(0, 4),     _pack(4, 10),    _pack(8, 16),    _pack(12, 22),
    _pack(15, 26),   _pack(18, 30),   _pack(20, 34),   _pack(22, 37),
    _pack(24, 40),   _pack(26, 42),   _pack(28, 44),
)
_MOB_Q_TBL = tuple(
    _pack(min(26, -26 + i * 2) if i < 14 else min(28, 2 + (i - 14) * 2),
          min(44, -32 + i * 3) if i < 16 else min(46, 16 + (i - 16) * 2))
    for i in range(28)
)

# Passed pawn bonuses by relative rank [0..7]
_PASSED_PACK = (
    0,
    _pack(6, 12),
    _pack(12, 20),
    _pack(22, 38),
    _pack(42, 72),
    _pack(78, 128),
    _pack(130, 205),
    0,
)
_PASSED_FREE = (
    0, 0, _pack(4, 8), _pack(8, 16), _pack(14, 28), _pack(24, 48), _pack(36, 72), 0
)

# Smooth quadratic king danger table indexed by attack weight [0..63]
_KING_DANGER = tuple(min(500, int(w * w * 1.45)) for w in range(64))

# Packed positional & threat constants
_BISHOP_PAIR = _pack(35, 55)
_DOUBLED_PAWN = _pack(-12, -20)
_ISOLATED_PAWN = _pack(-14, -16)
_BACKWARD_PAWN = _pack(-10, -12)
_PROTECTED_PAWN = _pack(11, 13)
_PHALANX_PAWN = _pack(9, 11)
_CONN_PASSER = _pack(16, 30)
_PAWN_CENTER_CTRL = _pack(6, 0)
_ROOK_OPEN = _pack(24, 14)
_ROOK_SEMI = _pack(13, 7)
_ROOK_7TH = _pack(28, 38)
_ROOK_CONNECTED = _pack(12, 8)
_ROOK_BEHIND_PASS = _pack(8, 22)
_KNIGHT_OUTPOST = _pack(26, 18)
_BISHOP_OUTPOST = _pack(14, 10)
_BAD_BISHOP_PAWN = _pack(-3, -4)
_KNIGHT_PAWN_ADJ = _pack(4, 3)   # Knights like more pawns (closed)
_ROOK_PAWN_ADJ = _pack(-4, -5)   # Rooks like fewer pawns (open)

# Tactical threat terms
_THREAT_PAWN_MINOR = _pack(30, 24)
_THREAT_PAWN_ROOK = _pack(44, 34)
_THREAT_PAWN_QUEEN = _pack(56, 42)
_THREAT_MINOR_ROOK = _pack(26, 22)
_THREAT_MINOR_QUEEN = _pack(36, 28)
_THREAT_ROOK_QUEEN = _pack(28, 24)
_THREAT_HANGING = _pack(24, 20)

# LMR reduction tables (quiet & capture)
_LMR_QUIET = tuple(
    tuple(
        0 if (d < 3 or m < 2) else int(0.72 + math.log(d) * math.log(m) / 2.20)
        for m in range(64)
    )
    for d in range(32)
)

# ---------------------------------------------------------------------------
# Persistent Per-Game Engine State (survives between moves of one game)
# ---------------------------------------------------------------------------
_TT: dict = {}
_EVAL_CACHE: dict = {}
_PAWN_CACHE: dict = {}
_HISTORY = [[[0] * 64 for _ in range(64)] for _ in range(2)]
_PIECE_HIST = [[0] * 384 for _ in range(2)]
_CAP_HIST = [[0] * 2688 for _ in range(2)]
_CONT_HIST: list = [None] * 384   # Lazy-allocated 384-element rows
_TOUCHED_CONT: set = set()
_COUNTERMOVE = [None] * 384       # Indexed by (prev_pt - 1) * 64 + prev_to
_KILLERS = [[None, None] for _ in range(MAX_PLY)]
_EVAL_STACK = [NO_EVAL] * MAX_PLY
_PATH_COUNTS: dict = {}
_SEARCH_GEN = 0

# Per-move search context
_NODES = 0
_HARD_DEADLINE = 0.0
_IS_STANDARD = True
_HAS_VARIANT_END = False
_CUSTOM_OUTCOME = False
_HAS_REM_CHECKS = False
_HAS_POCKETS = False
_IS_KOTH = False
_EXT_LIMIT = 12


class _SearchTimeout(Exception):
    __slots__ = ()


# ---------------------------------------------------------------------------
# Fast Bitboard Helpers, Early-Exit SEE, and Check Detection
# ---------------------------------------------------------------------------
def _piece_type_at_bb(board: chess.Board, bb: int) -> int:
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


def _see_ge(board: chess.Board, move: chess.Move, threshold: int) -> bool:
    """Allocation-free Stockfish-style Static Exchange Evaluation (SEE >= threshold)."""
    if move.drop is not None or not _HAS_FAST_ATTACKS:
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
        v += _SEE_VAL[promo] - 100

    swap = v - threshold
    if swap < 0:
        return False

    if promo:
        att_val = _SEE_VAL[promo]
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

    diag_att_sq = _DIAG_ATT[to_sq]
    diag_mask_sq = _DIAG_MASK[to_sq]
    file_att_sq = _FILE_ATT[to_sq]
    file_mask_sq = _FILE_MASK[to_sq]
    rank_att_sq = _RANK_ATT[to_sq]
    rank_mask_sq = _RANK_MASK[to_sq]

    attackers = (
        (_B_PAWN_ATT[to_sq] & pawns & occ_co[1])
        | (_W_PAWN_ATT[to_sq] & pawns & occ_co[0])
        | (_KNIGHT_ATT[to_sq] & knights)
        | (_KING_ATT[to_sq] & kings)
        | (diag_att_sq[occ & diag_mask_sq] & diag_s)
        | ((file_att_sq[occ & file_mask_sq] | rank_att_sq[occ & rank_mask_sq]) & orth_s)
    ) & occ

    stm = turn
    res = 1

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
            lsb = bb & -bb
            occ ^= lsb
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

        # King capture: legal only if opponent has no remaining attackers
        if attackers & occ_co[not stm]:
            res ^= 1
        break

    return bool(res)


def _might_give_check(board: chess.Board, move: chess.Move, ek_sq: int) -> bool:
    """Fast conservative check filter (never returns False for an actual checking move)."""
    if ek_sq < 0 or move.drop is not None or move.promotion is not None or not _HAS_FAST_ATTACKS:
        return True

    from_sq = move.from_square
    to_sq = move.to_square
    from_bb = 1 << from_sq

    if (board.kings & from_bb) or (from_bb & _QUEEN_RAYS[ek_sq]):
        return True

    ek_bb = 1 << ek_sq
    if board.pawns & from_bb:
        return bool((_W_PAWN_ATT[to_sq] if board.turn else _B_PAWN_ATT[to_sq]) & ek_bb)
    if board.knights & from_bb:
        return bool(_KNIGHT_ATT[to_sq] & ek_bb)

    occ = board.occupied ^ from_bb
    if board.bishops & from_bb:
        return bool(_DIAG_ATT[to_sq][occ & _DIAG_MASK[to_sq]] & ek_bb)
    if board.rooks & from_bb:
        return bool(
            (_FILE_ATT[to_sq][occ & _FILE_MASK[to_sq]] | _RANK_ATT[to_sq][occ & _RANK_MASK[to_sq]])
            & ek_bb
        )
    if board.queens & from_bb:
        return bool(
            (
                _DIAG_ATT[to_sq][occ & _DIAG_MASK[to_sq]]
                | _FILE_ATT[to_sq][occ & _FILE_MASK[to_sq]]
                | _RANK_ATT[to_sq][occ & _RANK_MASK[to_sq]]
            )
            & ek_bb
        )
    return True


def _pos_key(board: chess.Board):
    if _IS_STANDARD:
        return (
            board.pawns,
            board.knights,
            board.bishops,
            board.rooks,
            board.queens,
            board.kings,
            board.occupied_co[1],
            board.turn,
            board.castling_rights,
        )
    extra = []
    if _HAS_REM_CHECKS:
        rc = board.remaining_checks
        extra.append((rc[0], rc[1]))
    if _HAS_POCKETS:
        p = board.pockets
        extra.append((str(p[0]), str(p[1])))
    return (
        board.pawns,
        board.knights,
        board.bishops,
        board.rooks,
        board.queens,
        board.kings,
        board.occupied_co[1],
        board.turn,
        board.castling_rights,
        tuple(extra),
    )


def _variant_outcome_score(board: chess.Board, ply: int) -> int:
    out = board.outcome(claim_draw=False)
    if out is None or out.winner is None:
        return 0
    return (MATE - ply) if out.winner == board.turn else (-MATE + ply)


# ---------------------------------------------------------------------------
# Cached Pawn Structure Evaluation
# ---------------------------------------------------------------------------
def _eval_pawns(wp: int, bp: int) -> tuple:
    key = (wp, bp)
    cached = _PAWN_CACHE.get(key)
    if cached is not None:
        return cached

    total = 0

    # 1. Material + PST via 256-entry rank tables
    if wp:
        prw = _PAWN_RANK_W
        total += (
            prw[1][(wp >> 8) & 255]
            + prw[2][(wp >> 16) & 255]
            + prw[3][(wp >> 24) & 255]
            + prw[4][(wp >> 32) & 255]
            + prw[5][(wp >> 40) & 255]
            + prw[6][(wp >> 48) & 255]
        )
        if wp & _EDGE_RANKS:
            total += prw[0][wp & 255] + prw[7][(wp >> 56) & 255]

    if bp:
        prb = _PAWN_RANK_B
        total -= (
            prb[1][(bp >> 8) & 255]
            + prb[2][(bp >> 16) & 255]
            + prb[3][(bp >> 24) & 255]
            + prb[4][(bp >> 32) & 255]
            + prb[5][(bp >> 40) & 255]
            + prb[6][(bp >> 48) & 255]
        )
        if bp & _EDGE_RANKS:
            total -= prb[0][bp & 255] + prb[7][(bp >> 56) & 255]

    # 2. Pawn attacks & center control
    w_p_att = (((wp & _NOT_A_FILE) << 7) | ((wp & _NOT_H_FILE) << 9)) & _FULL_BB
    b_p_att = ((bp & _NOT_A_FILE) >> 9) | ((bp & _NOT_H_FILE) >> 7)

    total += ((w_p_att & _CENTER_4).bit_count() - (b_p_att & _CENTER_4).bit_count()) * _PAWN_CENTER_CTRL

    # 3. Front spans (all squares strictly ahead of pawns)
    w_front = (wp << 8) & _FULL_BB
    w_front |= (w_front << 8) & _FULL_BB
    w_front |= (w_front << 16) & _FULL_BB
    w_front |= (w_front << 32) & _FULL_BB

    b_front = bp >> 8
    b_front |= b_front >> 8
    b_front |= b_front >> 16
    b_front |= b_front >> 32

    # Doubled, protected, and phalanx pawns
    total += ((wp & w_front).bit_count() - (bp & b_front).bit_count()) * _DOUBLED_PAWN
    total += ((wp & w_p_att).bit_count() - (bp & b_p_att).bit_count()) * _PROTECTED_PAWN
    total += (
        (wp & ((wp & _NOT_H_FILE) << 1)).bit_count()
        - (bp & ((bp & _NOT_H_FILE) << 1)).bit_count()
    ) * _PHALANX_PAWN

    # 4. File occupancy bytes (bits 0..7 = files a..h)
    wf = wp | (wp >> 32)
    wf |= wf >> 16
    wf |= wf >> 8
    wf &= 255

    bf = bp | (bp >> 32)
    bf |= bf >> 16
    bf |= bf >> 8
    bf &= 255

    # Isolated pawns
    w_iso_files = wf & ~(((wf & 0xFE) >> 1) | ((wf & 0x7F) << 1))
    b_iso_files = bf & ~(((bf & 0xFE) >> 1) | ((bf & 0x7F) << 1))
    w_iso_bb = (wp & (w_iso_files * _FILE_A)) if w_iso_files else 0
    b_iso_bb = (bp & (b_iso_files * _FILE_A)) if b_iso_files else 0
    if w_iso_bb:
        total += w_iso_bb.bit_count() * _ISOLATED_PAWN
    if b_iso_bb:
        total -= b_iso_bb.bit_count() * _ISOLATED_PAWN

    # Open & semi-open file masks
    open_f = (~(wf | bf) & 255) * _FILE_A
    w_semi_f = (~wf & bf) * _FILE_A
    b_semi_f = (~bf & wf) * _FILE_A

    # Pawn attack spans (all squares attackable now or after advancing)
    w_att_span = ((w_front & _NOT_A_FILE) >> 1) | ((w_front & _NOT_H_FILE) << 1)
    b_att_span = ((b_front & _NOT_A_FILE) >> 1) | ((b_front & _NOT_H_FILE) << 1)

    # Backward pawns (stop square controlled/blocked by enemy pawn, unprotectable by friendly pawns)
    w_stop = (wp << 8) & _FULL_BB
    b_stop = bp >> 8
    w_back = ((w_stop & (b_p_att | bp) & ~w_att_span) >> 8) & wp & ~w_iso_bb
    b_back = ((b_stop & (w_p_att | wp) & ~b_att_span) << 8) & bp & ~b_iso_bb
    if w_back or b_back:
        total += (w_back.bit_count() - b_back.bit_count()) * _BACKWARD_PAWN

    # Passed pawns & connected phalanx passers
    w_passed = wp & ~(b_front | b_att_span | w_front)
    b_passed = bp & ~(w_front | w_att_span | b_front)
    if w_passed:
        total += (w_passed & ((w_passed & _NOT_H_FILE) << 1)).bit_count() * _CONN_PASSER
    if b_passed:
        total -= (b_passed & ((b_passed & _NOT_H_FILE) << 1)).bit_count() * _CONN_PASSER

    res = (
        total, w_p_att, b_p_att, open_f, w_semi_f, b_semi_f,
        w_att_span, b_att_span, w_passed, b_passed, wf, bf,
        wp.bit_count(), bp.bit_count(),
    )
    if len(_PAWN_CACHE) < PAWN_CACHE_MAX:
        _PAWN_CACHE[key] = res
    return res


# ---------------------------------------------------------------------------
# Tapered Evaluation Function
# ---------------------------------------------------------------------------
def _evaluate(board: chess.Board) -> int:
    pawns = board.pawns
    knights = board.knights
    bishops = board.bishops
    rooks = board.rooks
    queens = board.queens
    kings = board.kings
    w_occ = board.occupied_co[1]
    turn = board.turn
    cr = board.castling_rights
    cr_bits = (1 if (cr & _RANK_1) else 0) | (2 if (cr & _RANK_8) else 0)

    if _IS_STANDARD:
        ekey = (pawns, knights, bishops, rooks, queens, kings, w_occ, cr_bits)
        cached = _EVAL_CACHE.get(ekey)
        if cached is not None:
            score = cached if turn else -cached
            hmc = board.halfmove_clock
            if hmc >= 40 and score != 0:
                score = (score * (100 - hmc)) // 60 if hmc < 100 else 0
            return score + 12

    b_occ = board.occupied_co[0]
    occ = board.occupied

    wp = pawns & w_occ
    bp = pawns & b_occ
    wn = knights & w_occ
    bn = knights & b_occ
    wb = bishops & w_occ
    bb_b = bishops & b_occ
    wr = rooks & w_occ
    br = rooks & b_occ
    wq = queens & w_occ
    bq = queens & b_occ
    wk = kings & w_occ
    bk = kings & b_occ

    wk_sq = wk.bit_length() - 1 if wk else -1
    bk_sq = bk.bit_length() - 1 if bk else -1

    # --- 1. Cached Pawn Structure ---
    (
        total, w_p_att, b_p_att, open_f, w_semi_f, b_semi_f,
        w_att_span, b_att_span, w_passed, b_passed, wf, bf,
        wp_cnt, bp_cnt,
    ) = _eval_pawns(wp, bp)

    phase = 0
    w_safe = ~(w_occ | b_p_att) & _FULL_BB
    b_safe = ~(b_occ | w_p_att) & _FULL_BB
    wk_zone = _W_KING_ZONE[wk_sq] if wk_sq >= 0 else 0
    bk_zone = _B_KING_ZONE[bk_sq] if bk_sq >= 0 else 0

    w_att_cnt = 0
    w_att_wt = 0
    b_att_cnt = 0
    b_att_wt = 0

    w_all_att = w_p_att | (_KING_ATT[wk_sq] if wk_sq >= 0 else 0)
    b_all_att = b_p_att | (_KING_ATT[bk_sq] if bk_sq >= 0 else 0)

    # Local bindings for fast loops
    kn_att = _KNIGHT_ATT
    fast_att = _HAS_FAST_ATTACKS
    d_att = _DIAG_ATT
    d_mask = _DIAG_MASK
    f_att = _FILE_ATT
    f_mask = _FILE_MASK
    r_att = _RANK_ATT
    r_mask = _RANK_MASK
    mob_n_tbl = _MOB_N_TBL
    mob_b_tbl = _MOB_B_TBL
    mob_r_tbl = _MOB_R_TBL
    mob_q_tbl = _MOB_Q_TBL

    # --- 2. Knights ---
    w_n_cnt = 0
    b_n_cnt = 0
    w_outpost_mask = _OUTPOST_W & w_p_att & ~b_att_span
    b_outpost_mask = _OUTPOST_B & b_p_att & ~w_att_span

    bb = wn
    pst = _PST_WN
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        w_n_cnt += 1
        total += pst[sq]
        att = kn_att[sq]
        w_all_att |= att
        total += mob_n_tbl[(att & w_safe).bit_count()]
        if lsb & w_outpost_mask:
            total += _KNIGHT_OUTPOST
        if att & br:
            total += _THREAT_MINOR_ROOK
        if att & bq:
            total += _THREAT_MINOR_QUEEN
        if att & bk_zone:
            w_att_cnt += 1
            w_att_wt += 2

    bb = bn
    pst = _PST_BN
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        b_n_cnt += 1
        total -= pst[sq]
        att = kn_att[sq]
        b_all_att |= att
        total -= mob_n_tbl[(att & b_safe).bit_count()]
        if lsb & b_outpost_mask:
            total -= _KNIGHT_OUTPOST
        if att & wr:
            total -= _THREAT_MINOR_ROOK
        if att & wq:
            total -= _THREAT_MINOR_QUEEN
        if att & wk_zone:
            b_att_cnt += 1
            b_att_wt += 2
    phase += w_n_cnt + b_n_cnt

    # --- 3. Bishops ---
    w_b_cnt = 0
    b_b_cnt = 0
    bb = wb
    pst = _PST_WB
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        w_b_cnt += 1
        total += pst[sq]
        if lsb & w_outpost_mask:
            total += _BISHOP_OUTPOST
        if fast_att:
            att = d_att[sq][occ & d_mask[sq]]
            w_all_att |= att
            total += mob_b_tbl[(att & w_safe).bit_count()]
            if att & br:
                total += _THREAT_MINOR_ROOK
            if att & bq:
                total += _THREAT_MINOR_QUEEN
            if att & bk_zone:
                w_att_cnt += 1
                w_att_wt += 2

    bb = bb_b
    pst = _PST_BB
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        b_b_cnt += 1
        total -= pst[sq]
        if lsb & b_outpost_mask:
            total -= _BISHOP_OUTPOST
        if fast_att:
            att = d_att[sq][occ & d_mask[sq]]
            b_all_att |= att
            total -= mob_b_tbl[(att & b_safe).bit_count()]
            if att & wr:
                total -= _THREAT_MINOR_ROOK
            if att & wq:
                total -= _THREAT_MINOR_QUEEN
            if att & wk_zone:
                b_att_cnt += 1
                b_att_wt += 2
    phase += w_b_cnt + b_b_cnt

    # Bishop pair & single bad-bishop penalty
    if w_b_cnt >= 2 and (wb & _LIGHT_SQ) and (wb & _DARK_SQ):
        total += _BISHOP_PAIR
    elif w_b_cnt == 1 and wp:
        same_col = (wp & _LIGHT_SQ) if (wb & _LIGHT_SQ) else (wp & _DARK_SQ)
        total += same_col.bit_count() * _BAD_BISHOP_PAWN

    if b_b_cnt >= 2 and (bb_b & _LIGHT_SQ) and (bb_b & _DARK_SQ):
        total -= _BISHOP_PAIR
    elif b_b_cnt == 1 and bp:
        same_col = (bp & _LIGHT_SQ) if (bb_b & _LIGHT_SQ) else (bp & _DARK_SQ)
        total -= same_col.bit_count() * _BAD_BISHOP_PAWN

    # --- 4. Rooks ---
    w_r_cnt = 0
    b_r_cnt = 0
    w_rook_conn = False
    b_rook_conn = False

    bb = wr
    pst = _PST_WR
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        w_r_cnt += 1
        total += pst[sq]
        if fast_att:
            att = f_att[sq][occ & f_mask[sq]] | r_att[sq][occ & r_mask[sq]]
            w_all_att |= att
            total += mob_r_tbl[(att & w_safe).bit_count()]
            if att & wr:
                w_rook_conn = True
            if att & bq:
                total += _THREAT_ROOK_QUEEN
            if att & bk_zone:
                w_att_cnt += 1
                w_att_wt += 3

    bb = br
    pst = _PST_BR
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        b_r_cnt += 1
        total -= pst[sq]
        if fast_att:
            att = f_att[sq][occ & f_mask[sq]] | r_att[sq][occ & r_mask[sq]]
            b_all_att |= att
            total -= mob_r_tbl[(att & b_safe).bit_count()]
            if att & br:
                b_rook_conn = True
            if att & wq:
                total -= _THREAT_ROOK_QUEEN
            if att & wk_zone:
                b_att_cnt += 1
                b_att_wt += 3
    phase += (w_r_cnt + b_r_cnt) << 1

    if w_rook_conn:
        total += _ROOK_CONNECTED
    if b_rook_conn:
        total -= _ROOK_CONNECTED

    if wr:
        total += (wr & open_f).bit_count() * _ROOK_OPEN + (wr & w_semi_f).bit_count() * _ROOK_SEMI
        if (wr & _RANK_7) and (bk_sq >= 56 or (bp & _RANK_7)):
            total += (wr & _RANK_7).bit_count() * _ROOK_7TH
    if br:
        total -= (br & open_f).bit_count() * _ROOK_OPEN + (br & b_semi_f).bit_count() * _ROOK_SEMI
        if (br & _RANK_2) and (0 <= wk_sq < 8 or (wp & _RANK_2)):
            total -= (br & _RANK_2).bit_count() * _ROOK_7TH

    # --- 5. Queens ---
    w_q_cnt = 0
    b_q_cnt = 0
    bb = wq
    pst = _PST_WQ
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
            total += mob_q_tbl[(att & w_safe).bit_count()]
            if att & bk_zone:
                w_att_cnt += 1
                w_att_wt += 5

    bb = bq
    pst = _PST_BQ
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
            total -= mob_q_tbl[(att & b_safe).bit_count()]
            if att & wk_zone:
                b_att_cnt += 1
                b_att_wt += 5
    phase += (w_q_cnt + b_q_cnt) << 2

    # Kaufman pawn-count adjustments (Knights like closed, Rooks like open)
    if w_n_cnt or w_r_cnt:
        w_p_diff = wp_cnt - 5
        total += (w_n_cnt * _KNIGHT_PAWN_ADJ + w_r_cnt * _ROOK_PAWN_ADJ) * w_p_diff
    if b_n_cnt or b_r_cnt:
        b_p_diff = bp_cnt - 5
        total -= (b_n_cnt * _KNIGHT_PAWN_ADJ + b_r_cnt * _ROOK_PAWN_ADJ) * b_p_diff

    # Kings PST
    if wk_sq >= 0:
        total += _PST_WK[wk_sq]
    if bk_sq >= 0:
        total -= _PST_BK[bk_sq]

    # --- 6. Tactical Threats (Pawn attacks & Hanging pieces) ---
    if w_p_att:
        total += (
            (w_p_att & (bn | bb_b)).bit_count() * _THREAT_PAWN_MINOR
            + (w_p_att & br).bit_count() * _THREAT_PAWN_ROOK
            + (w_p_att & bq).bit_count() * _THREAT_PAWN_QUEEN
        )
    if b_p_att:
        total -= (
            (b_p_att & (wn | wb)).bit_count() * _THREAT_PAWN_MINOR
            + (b_p_att & wr).bit_count() * _THREAT_PAWN_ROOK
            + (b_p_att & wq).bit_count() * _THREAT_PAWN_QUEEN
        )

    b_non_p = bn | bb_b | br | bq
    w_non_p = wn | wb | wr | wq
    if b_non_p:
        total += (w_all_att & b_non_p & ~b_all_att).bit_count() * _THREAT_HANGING
    if w_non_p:
        total -= (b_all_att & w_non_p & ~w_all_att).bit_count() * _THREAT_HANGING

    # --- 7. Passed Pawns (Rank, Path, Rook Behind, King Proximity, Rule of Square) ---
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
            bonus = _PASSED_PACK[r]
            if lsb & w_p_att:
                bonus += _pack(r * 3, r * 6)
            ahead = _W_AHEAD_RAY[sq]
            stop_sq = sq + 8
            if stop_sq < 64 and ((1 << stop_sq) & b_occ):
                eg_b = (bonus + _HALF) >> _SHIFT
                mg_b = bonus - (eg_b << _SHIFT)
                bonus = _pack(mg_b >> 1, eg_b >> 1)
            elif not (ahead & occ):
                bonus += _PASSED_FREE[r]
                if not (ahead & b_all_att):
                    bonus += _PASSED_FREE[r] >> 1
                # Rule of the Square (unstoppable passer with no enemy pieces)
                if b_np_cnt == 0 and bk_sq >= 0:
                    pawn_dist = 7 - r - (1 if r == 1 else 0)
                    if pawn_dist < _CHEBYSHEV[bk_sq][56 | (sq & 7)] - 1:
                        eg_extra += 440 + r * 35
            behind = _W_BEHIND_RAY[sq]
            if behind & wr:
                bonus += _ROOK_BEHIND_PASS
            elif behind & br:
                bonus -= _ROOK_BEHIND_PASS
            total += bonus
            if r >= 4 and wk_sq >= 0 and bk_sq >= 0 and stop_sq < 64:
                eg_extra += (
                    _CHEBYSHEV[bk_sq][stop_sq] * 6 - _CHEBYSHEV[wk_sq][stop_sq] * 3
                ) * (r - 2)

    if b_passed:
        pp = b_passed
        while pp:
            lsb = pp & -pp
            sq = lsb.bit_length() - 1
            pp ^= lsb
            r = 7 - (sq >> 3)
            bonus = _PASSED_PACK[r]
            if lsb & b_p_att:
                bonus += _pack(r * 3, r * 6)
            ahead = _B_AHEAD_RAY[sq]
            stop_sq = sq - 8
            if stop_sq >= 0 and ((1 << stop_sq) & w_occ):
                eg_b = (bonus + _HALF) >> _SHIFT
                mg_b = bonus - (eg_b << _SHIFT)
                bonus = _pack(mg_b >> 1, eg_b >> 1)
            elif not (ahead & occ):
                bonus += _PASSED_FREE[r]
                if not (ahead & w_all_att):
                    bonus += _PASSED_FREE[r] >> 1
                if w_np_cnt == 0 and wk_sq >= 0:
                    pawn_dist = 7 - r - (1 if r == 1 else 0)
                    if pawn_dist < _CHEBYSHEV[wk_sq][sq & 7] - 1:
                        eg_extra -= 440 + r * 35
            behind = _B_BEHIND_RAY[sq]
            if behind & br:
                bonus += _ROOK_BEHIND_PASS
            elif behind & wr:
                bonus -= _ROOK_BEHIND_PASS
            total -= bonus
            if r >= 4 and wk_sq >= 0 and bk_sq >= 0 and stop_sq >= 0:
                eg_extra -= (
                    _CHEBYSHEV[wk_sq][stop_sq] * 6 - _CHEBYSHEV[bk_sq][stop_sq] * 3
                ) * (r - 2)

    # Unpack MG and EG scores
    eg_base = (total + _HALF) >> _SHIFT
    mg = total - (eg_base << _SHIFT)
    eg = eg_base + eg_extra

    # --- 8. King Safety (Middlegame) ---
    if phase >= 7:
        if wk_sq >= 0:
            wkf = wk_sq & 7
            if wk_sq < 16:
                mg += (
                    (wp & _W_SHIELD_NEAR[wk_sq]).bit_count() * 14
                    + (wp & _W_SHIELD_FAR[wk_sq]).bit_count() * 6
                )
                # Open / semi-open files on & adjacent to White king
                kfb = _KING_FILE_BITS[wkf]
                w_no_p = kfb & ~wf
                if w_no_p:
                    open_near_w = (w_no_p & ~bf).bit_count()
                    semi_near_w = (w_no_p & bf).bit_count()
                    mg -= open_near_w * 20 + semi_near_w * 11
                    if b_att_cnt >= 1:
                        b_att_wt += open_near_w * 2 + semi_near_w
                # Opposite-wing pawn storm by Black
                if bk_sq >= 48 and abs(wkf - (bk_sq & 7)) >= 3:
                    mg -= (
                        (bp & _B_STORM_4[wk_sq]).bit_count() * 8
                        + (bp & _B_STORM_3[wk_sq]).bit_count() * 16
                    )
            # Chess960 central king castling-rights retention
            if 2 <= wkf <= 5 and phase >= 12:
                if cr_bits & 1:
                    mg += 12
                elif wk_sq < 16:
                    mg -= 16

        if bk_sq >= 0:
            bkf = bk_sq & 7
            if bk_sq >= 48:
                mg -= (
                    (bp & _B_SHIELD_NEAR[bk_sq]).bit_count() * 14
                    + (bp & _B_SHIELD_FAR[bk_sq]).bit_count() * 6
                )
                kfb = _KING_FILE_BITS[bkf]
                b_no_p = kfb & ~bf
                if b_no_p:
                    open_near_b = (b_no_p & ~wf).bit_count()
                    semi_near_b = (b_no_p & wf).bit_count()
                    mg += open_near_b * 20 + semi_near_b * 11
                    if w_att_cnt >= 1:
                        w_att_wt += open_near_b * 2 + semi_near_b
                if 0 <= wk_sq < 16 and abs(bkf - (wk_sq & 7)) >= 3:
                    mg += (
                        (wp & _W_STORM_5[bk_sq]).bit_count() * 8
                        + (wp & _W_STORM_6[bk_sq]).bit_count() * 16
                    )
            if 2 <= bkf <= 5 and phase >= 12:
                if cr_bits & 2:
                    mg -= 12
                elif bk_sq >= 48:
                    mg += 16

        if w_att_cnt >= 2:
            dmg = _KING_DANGER[w_att_wt if w_att_wt < 64 else 63]
            mg += dmg if w_q_cnt else (dmg >> 1)
        if b_att_cnt >= 2:
            dmg = _KING_DANGER[b_att_wt if b_att_wt < 64 else 63]
            mg -= dmg if b_q_cnt else (dmg >> 1)

    # --- 9. Endgame Scaling, Wrong-Bishop & Mop-Up ---
    if phase <= 6 and wk_sq >= 0 and bk_sq >= 0:
        w_np_mat = w_n_cnt * 320 + w_b_cnt * 335 + w_r_cnt * 500 + w_q_cnt * 950
        b_np_mat = b_n_cnt * 320 + b_b_cnt * 335 + b_r_cnt * 500 + b_q_cnt * 950

        # Insufficient mating material / drawish no-pawn endgames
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

        # Wrong-colored rook pawn endgame scaling (KB + a/h pawns vs K)
        if w_np_cnt == 1 and w_b_cnt == 1 and b_np_cnt == 0 and not bp and wp:
            if not (wp & ~_FILE_A) and not (wb & _LIGHT_SQ) and _CHEBYSHEV[bk_sq][56] <= 1:
                eg >>= 3
            elif not (wp & ~_FILE_H) and not (wb & _DARK_SQ) and _CHEBYSHEV[bk_sq][63] <= 1:
                eg >>= 3
        elif b_np_cnt == 1 and b_b_cnt == 1 and w_np_cnt == 0 and not wp and bp:
            if not (bp & ~_FILE_A) and not (bb_b & _DARK_SQ) and _CHEBYSHEV[wk_sq][0] <= 1:
                eg = -((-eg) >> 3)
            elif not (bp & ~_FILE_H) and not (bb_b & _LIGHT_SQ) and _CHEBYSHEV[wk_sq][7] <= 1:
                eg = -((-eg) >> 3)

        # Opposite-colored bishops endgame scaling
        if w_b_cnt == 1 and b_b_cnt == 1 and w_n_cnt == 0 and b_n_cnt == 0 and w_q_cnt == 0 and b_q_cnt == 0:
            if bool(wb & _LIGHT_SQ) != bool(bb_b & _LIGHT_SQ):
                if w_r_cnt == 0 and b_r_cnt == 0:
                    eg = (eg * 52) // 100
                elif w_r_cnt == b_r_cnt:
                    eg = (eg * 76) // 100

        # Mop-up evaluation (including KBN vs K mating corner guidance)
        if eg >= 250 and (wp or w_q_cnt or w_r_cnt or w_b_cnt >= 2 or (w_b_cnt and w_n_cnt)):
            if not wp and not w_q_cnt and not w_r_cnt and w_b_cnt == 1 and w_n_cnt == 1 and b_np_cnt == 0:
                cdist = _CORNER_LIGHT[bk_sq] if (wb & _LIGHT_SQ) else _CORNER_DARK[bk_sq]
                eg += (14 - cdist) * 18 + (7 - _CHEBYSHEV[wk_sq][bk_sq]) * 10
            else:
                eg += _CENTER_DIST[bk_sq] * 12 + (7 - _CHEBYSHEV[wk_sq][bk_sq]) * 10
        elif eg <= -250 and (bp or b_q_cnt or b_r_cnt or b_b_cnt >= 2 or (b_b_cnt and b_n_cnt)):
            if not bp and not b_q_cnt and not b_r_cnt and b_b_cnt == 1 and b_n_cnt == 1 and w_np_cnt == 0:
                cdist = _CORNER_LIGHT[wk_sq] if (bb_b & _LIGHT_SQ) else _CORNER_DARK[wk_sq]
                eg -= (14 - cdist) * 18 + (7 - _CHEBYSHEV[wk_sq][bk_sq]) * 10
            else:
                eg -= _CENTER_DIST[wk_sq] * 12 + (7 - _CHEBYSHEV[wk_sq][bk_sq]) * 10

    # --- 10. Variant-Specific Extras (inactive in standard Chess960) ---
    if not _IS_STANDARD:
        if _HAS_REM_CHECKS:
            rc = board.remaining_checks
            diff = rc[False] - rc[True]
            mg += diff * 185
            eg += diff * 185
        if _HAS_POCKETS:
            pw = board.pockets[chess.WHITE]
            pb = board.pockets[chess.BLACK]
            for pt in (1, 2, 3, 4, 5):
                d = pw.count(pt) - pb.count(pt)
                if d:
                    mg += d * (_MAT_MG[pt] + 15)
                    eg += d * (_MAT_EG[pt] + 10)
        if _IS_KOTH and wk_sq >= 0 and bk_sq >= 0:
            mg += (_CENTER_DIST[bk_sq] - _CENTER_DIST[wk_sq]) * 24
            eg += (_CENTER_DIST[bk_sq] - _CENTER_DIST[wk_sq]) * 30

    # Taper MG and EG
    if phase > 24:
        phase = 24
    white_score = (mg * phase + eg * (24 - phase)) // 24

    if _IS_STANDARD and len(_EVAL_CACHE) < EVAL_CACHE_MAX:
        _EVAL_CACHE[ekey] = white_score

    score = white_score if turn else -white_score
    hmc = board.halfmove_clock
    if hmc >= 40 and score != 0:
        score = (score * (100 - hmc)) // 60 if hmc < 100 else 0
    return score + 12


# ---------------------------------------------------------------------------
# Move Ordering & History Updates
# ---------------------------------------------------------------------------
def _update_hist(arr, idx: int, bonus: int) -> None:
    v = arr[idx]
    arr[idx] = v + bonus - (v * abs(bonus)) // MAX_HIST


def _record_quiet_cutoff(
    turn: int,
    ply: int,
    depth: int,
    prev_idx: int,
    best_m: chess.Move,
    best_pt: int,
    quiets_tried: list,
) -> None:
    if ply < MAX_PLY and best_m != _KILLERS[ply][0]:
        _KILLERS[ply][1] = _KILLERS[ply][0]
        _KILLERS[ply][0] = best_m

    if prev_idx >= 0:
        _COUNTERMOVE[prev_idx] = best_m

    bonus = min(450, depth * depth * 12)
    h_side = _HISTORY[turn]
    p_side = _PIECE_HIST[turn]

    fsq = best_m.from_square
    tsq = best_m.to_square
    h_row = h_side[fsq]
    hv = h_row[tsq]
    h_row[tsq] = hv + bonus - (hv * bonus) // MAX_HIST

    pt_to = (best_pt - 1) * 64 + tsq if best_pt > 0 else tsq
    pv = p_side[pt_to]
    p_side[pt_to] = pv + bonus - (pv * bonus) // MAX_HIST

    cont_row = None
    if prev_idx >= 0:
        cont_row = _CONT_HIST[prev_idx]
        if cont_row is None:
            cont_row = [0] * 384
            _CONT_HIST[prev_idx] = cont_row
        _TOUCHED_CONT.add(prev_idx)
        cv = cont_row[pt_to]
        cont_row[pt_to] = cv + bonus - (cv * bonus) // MAX_HIST

    # History malus on previously tried quiet moves that failed to cut off
    for qm, qpt in quiets_tried:
        q_row = h_side[qm.from_square]
        qtsq = qm.to_square
        qv = q_row[qtsq]
        q_row[qtsq] = qv - bonus - (qv * bonus) // MAX_HIST

        q_pt_to = (qpt - 1) * 64 + qtsq if qpt > 0 else qtsq
        pqv = p_side[q_pt_to]
        p_side[q_pt_to] = pqv - bonus - (pqv * bonus) // MAX_HIST

        if cont_row is not None:
            cqv = cont_row[q_pt_to]
            cont_row[q_pt_to] = cqv - bonus - (cqv * bonus) // MAX_HIST


def _record_cap_cutoff(
    turn: int,
    depth: int,
    best_pt: int,
    best_to: int,
    best_vic: int,
    caps_tried: list,
) -> None:
    bonus = min(400, depth * depth * 10)
    c_side = _CAP_HIST[turn]
    cidx = ((best_pt - 1) * 64 + best_to) * 7 + best_vic if best_pt > 0 else best_to * 7 + best_vic
    cv = c_side[cidx]
    c_side[cidx] = cv + bonus - (cv * bonus) // MAX_HIST

    for cpt, cto, cvic in caps_tried:
        idx = ((cpt - 1) * 64 + cto) * 7 + cvic if cpt > 0 else cto * 7 + cvic
        v = c_side[idx]
        c_side[idx] = v - bonus - (v * bonus) // MAX_HIST


def _order_moves(
    board: chess.Board,
    moves: list,
    tt_move,
    ply: int,
    prev_idx: int,
    skip_tt: bool = False,
) -> list:
    turn = board.turn
    enemy_occ = board.occupied_co[not turn]
    pawns = board.pawns
    knights = board.knights
    bishops = board.bishops
    rooks = board.rooks
    queens = board.queens
    ep_sq = board.ep_square

    h_side = _HISTORY[turn]
    p_side = _PIECE_HIST[turn]
    c_side = _CAP_HIST[turn]
    cont_row = _CONT_HIST[prev_idx] if prev_idx >= 0 else None
    k1, k2 = _KILLERS[ply] if ply < MAX_PLY else (None, None)
    cm = _COUNTERMOVE[prev_idx] if prev_idx >= 0 else None
    see_val = _SEE_VAL

    scored = []
    for m in moves:
        if m == tt_move:
            if skip_tt:
                continue
            from_sq = m.from_square
            to_sq = m.to_square
            from_bb = 1 << from_sq
            to_bb = 1 << to_sq
            is_cap = bool(to_bb & enemy_occ) or (
                to_sq == ep_sq and m.drop is None and bool(from_bb & pawns)
            )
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
            scored.append((10_000_000, (not is_cap) and (m.promotion is None), att, 0, m))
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
            elif _see_ge(board, m, 0):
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
                h_score = h_side[from_sq][to_sq] + p_side[pt_to]
                if cont_row is not None:
                    h_score += cont_row[pt_to]
                scored.append((h_score, True, att, 0, m))

    scored.sort(key=_FIRST, reverse=True)
    return scored


# ---------------------------------------------------------------------------
# Quiescence Search (with TT, In-Check Evasions, Fast Promotions & SEE)
# ---------------------------------------------------------------------------
def _qsearch(
    board: chess.Board,
    ply: int,
    alpha: int,
    beta: int,
    qply: int,
    in_check: bool,
) -> int:
    global _NODES
    _NODES += 1
    if (_NODES & 31) == 0 and time.perf_counter() >= _HARD_DEADLINE:
        raise _SearchTimeout

    if ply >= MAX_PLY - 1:
        return _evaluate(board)

    if not _IS_STANDARD:
        if _HAS_VARIANT_END and board.is_variant_end():
            return _variant_outcome_score(board, ply)
        if _CUSTOM_OUTCOME:
            out = board.outcome(claim_draw=False)
            if out is not None:
                if out.winner is None:
                    return 0
                return (MATE - ply) if out.winner == board.turn else (-MATE + ply)

    pkey = _pos_key(board)
    ep_sq = board.ep_square
    tt_key = pkey if ep_sq is None else (pkey, ep_sq)
    is_pv = (beta - alpha) > 1
    req_depth = 0 if in_check else -1

    # TT probe in QSearch
    tt_move = None
    entry = _TT.get(tt_key)
    if entry is not None:
        tt_depth, tt_flag, tt_score, tt_move, _ = entry
        if tt_score > MATE_THRESHOLD:
            tt_score -= ply
        elif tt_score < -MATE_THRESHOLD:
            tt_score += ply
        if not is_pv and tt_depth >= req_depth:
            if tt_flag == TT_EXACT:
                return tt_score
            if tt_flag == TT_LOWER and tt_score >= beta:
                return tt_score
            if tt_flag == TT_UPPER and tt_score <= alpha:
                return tt_score

    orig_alpha = alpha

    if in_check and qply < 6:
        moves = list(board.legal_moves)
        if not moves:
            return (-MATE + ply) if _IS_STANDARD else _variant_outcome_score(board, ply)

        ordered = _order_moves(board, moves, tt_move, ply, -1)
        best = -INF
        best_m = ordered[0][4]
        for _, _, _, _, m in ordered:
            board.push(m)
            try:
                child_chk = board.is_check()
                score = -_qsearch(board, ply + 1, -beta, -alpha, qply + 1, child_chk)
            finally:
                board.pop()
            if score > best:
                best = score
                best_m = m
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        break

        flag = TT_UPPER if best <= orig_alpha else (TT_LOWER if best >= beta else TT_EXACT)
        s_score = best + ply if best > MATE_THRESHOLD else (best - ply if best < -MATE_THRESHOLD else best)
        old = _TT.get(tt_key)
        if old is None or old[4] < _SEARCH_GEN or old[0] <= 0:
            _TT[tt_key] = (0, flag, s_score, best_m, _SEARCH_GEN)
        return best

    stand_pat = _evaluate(board)
    if entry is not None and not in_check:
        # Tighten stand-pat with TT bound
        if tt_flag == TT_EXACT or (tt_flag == TT_LOWER and tt_score > stand_pat) or (
            tt_flag == TT_UPPER and tt_score < stand_pat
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
    promo_rank = _RANK_7 if turn else _RANK_2
    promo_pawns = pawns & board.occupied_co[turn] & promo_rank

    # Big delta pruning (skip if we have a pawn ready to promote)
    if _IS_STANDARD and not promo_pawns and stand_pat + 1060 < alpha:
        return stand_pat

    # Generate captures + quiet queen promotions (without double-generating all legal moves!)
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
    see_val = _SEE_VAL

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
        key = (
            1_000_000 if m == tt_move else (vic * 64 - att + (600 if promo == chess.QUEEN else 0))
        )
        scored_caps.append((key, vic, att, m))
    scored_caps.sort(key=_FIRST, reverse=True)

    best = stand_pat
    best_m = None
    for _, vic, att, m in scored_caps:
        if m.promotion is None:
            if _IS_STANDARD and stand_pat + see_val[vic] + 185 < alpha:
                continue
            if see_val[vic] < see_val[att] and not _see_ge(board, m, 0):
                continue

        board.push(m)
        try:
            child_chk = board.is_check()
            score = -_qsearch(board, ply + 1, -beta, -alpha, qply + 1, child_chk)
        finally:
            board.pop()

        if score > best:
            best = score
            best_m = m
            if score > alpha:
                alpha = score
                if alpha >= beta:
                    break

    flag = TT_UPPER if best <= orig_alpha else (TT_LOWER if best >= beta else TT_EXACT)
    s_score = best + ply if best > MATE_THRESHOLD else (best - ply if best < -MATE_THRESHOLD else best)
    old = _TT.get(tt_key)
    if old is None or old[4] < _SEARCH_GEN or old[0] <= -1:
        _TT[tt_key] = (-1, flag, s_score, best_m, _SEARCH_GEN)
    return best


# ---------------------------------------------------------------------------
# Principal Variation Search (Negamax + Deferred Gen + Singular + ProbCut)
# ---------------------------------------------------------------------------
def _negamax(
    board: chess.Board,
    depth: int,
    ply: int,
    alpha: int,
    beta: int,
    allow_null: bool,
    in_check: bool,
    prev_idx: int,
    excluded_move=None,
) -> int:
    global _NODES
    _NODES += 1
    if (_NODES & 31) == 0 and time.perf_counter() >= _HARD_DEADLINE:
        raise _SearchTimeout

    # Mate distance pruning
    if ply > 0:
        if -MATE + ply > alpha:
            alpha = -MATE + ply
        if MATE - ply - 1 < beta:
            beta = MATE - ply - 1
        if alpha >= beta:
            return alpha

    if ply >= MAX_PLY - 1:
        return _evaluate(board)

    pkey = _pos_key(board)

    # Repetition & terminal checks (skip repetition when doing singular exclusion search)
    if ply > 0 and excluded_move is None:
        if not _IS_STANDARD:
            if _HAS_VARIANT_END and board.is_variant_end():
                return _variant_outcome_score(board, ply)
            if _CUSTOM_OUTCOME:
                out = board.outcome(claim_draw=False)
                if out is not None:
                    if out.winner is None:
                        return 0
                    return (MATE - ply) if out.winner == board.turn else (-MATE + ply)

        if _PATH_COUNTS.get(pkey, 0) >= 1:
            return 0

        if board.halfmove_clock >= 100 or board.ply() >= 200:
            if not in_check:
                return 0
            if any(board.generate_legal_moves()):
                return 0
            return (-MATE + ply) if _IS_STANDARD else _variant_outcome_score(board, ply)

        if _IS_STANDARD and not in_check and not (board.pawns | board.rooks | board.queens):
            minors = board.knights | board.bishops
            mc = minors.bit_count()
            if mc <= 1:
                return 0
            if mc == 2 and not board.knights:
                if not (board.bishops & _LIGHT_SQ) or not (board.bishops & _DARK_SQ):
                    return 0

    # Check extension
    if in_check and ply < _EXT_LIMIT:
        depth += 1

    if depth <= 0:
        return _qsearch(board, ply, alpha, beta, 0, in_check)

    is_pv = (beta - alpha) > 1
    ep_sq = board.ep_square
    tt_key = pkey if ep_sq is None else (pkey, ep_sq)

    # Transposition table probe
    tt_move = None
    tt_depth = -2
    tt_flag = TT_UPPER
    tt_score = NO_EVAL
    if excluded_move is None:
        entry = _TT.get(tt_key)
        if entry is not None:
            tt_depth, tt_flag, tt_score, tt_move, _ = entry
            if tt_score > MATE_THRESHOLD:
                tt_score -= ply
            elif tt_score < -MATE_THRESHOLD:
                tt_score += ply
            if not is_pv and tt_depth >= depth:
                if tt_flag == TT_EXACT:
                    return tt_score
                if tt_flag == TT_LOWER and tt_score >= beta:
                    return tt_score
                if tt_flag == TT_UPPER and tt_score <= alpha:
                    return tt_score

        # Internal Iterative Reduction (IIR)
        if depth >= 4 and tt_move is None:
            depth -= 1

    # Static evaluation & TT-refined eval
    static_eval = NO_EVAL
    eval_score = NO_EVAL
    improving = False

    if not in_check:
        static_eval = _evaluate(board)
        _EVAL_STACK[ply] = static_eval
        if ply >= 2 and _EVAL_STACK[ply - 2] != NO_EVAL:
            improving = static_eval > _EVAL_STACK[ply - 2]

        eval_score = static_eval
        if tt_score != NO_EVAL:
            if (
                tt_flag == TT_EXACT
                or (tt_flag == TT_LOWER and tt_score > eval_score)
                or (tt_flag == TT_UPPER and tt_score < eval_score)
            ):
                eval_score = tt_score

        if excluded_move is None and not is_pv and abs(beta) < MATE_THRESHOLD:
            # Reverse Futility Pruning (Static Null Move)
            if depth <= 4 and eval_score - (75 if improving else 92) * depth >= beta:
                return eval_score

            # Razoring
            if depth <= 2 and eval_score + 240 + 140 * (depth - 1) <= alpha:
                qscore = _qsearch(board, ply, alpha, beta, 0, False)
                if qscore <= alpha:
                    return qscore

            # Null Move Pruning (standard Chess960, non-pawn material required)
            if _IS_STANDARD and allow_null and depth >= 3 and eval_score >= beta:
                my_occ = board.occupied_co[board.turn]
                if my_occ & ~(board.pawns | board.kings):
                    red = 2 + (depth >= 5) + min(2, (eval_score - beta) // 180)
                    if red > depth - 1:
                        red = depth - 1
                    board.push(chess.Move.null())
                    try:
                        null_score = -_negamax(
                            board, depth - 1 - red, ply + 1, -beta, -beta + 1, False, False, -1
                        )
                    finally:
                        board.pop()
                    if null_score >= beta:
                        if null_score >= MATE_THRESHOLD:
                            null_score = beta
                        if depth < 10:
                            return null_score
                        # Zugzwang verification at high depth
                        v_score = _negamax(
                            board, depth - 1 - red, ply, beta - 1, beta, False, False, prev_idx
                        )
                        if v_score >= beta:
                            return null_score

            # ProbCut: shallow tactical verification for high-SEE captures
            if _IS_STANDARD and depth >= 5:
                pb_beta = beta + 185
                pb_depth = depth - 4
                pb_thresh = max(1, pb_beta - static_eval)
                for cm in board.generate_legal_captures():
                    if not _see_ge(board, cm, pb_thresh):
                        continue
                    c_att = _piece_type_at_bb(board, 1 << cm.from_square)
                    c_idx = (c_att - 1) * 64 + cm.to_square if c_att > 0 else -1
                    board.push(cm)
                    try:
                        c_chk = board.is_check()
                        pb_score = -_qsearch(board, ply + 1, -pb_beta, -pb_beta + 1, 0, c_chk)
                        if pb_score >= pb_beta:
                            pb_score = -_negamax(
                                board, pb_depth, ply + 1, -pb_beta, -pb_beta + 1, True, c_chk, c_idx
                            )
                    finally:
                        board.pop()
                    if pb_score >= pb_beta:
                        old = _TT.get(tt_key)
                        if old is None or old[4] < _SEARCH_GEN or pb_depth + 1 >= old[0]:
                            _TT[tt_key] = (pb_depth + 1, TT_LOWER, pb_score, cm, _SEARCH_GEN)
                        return pb_score
    else:
        _EVAL_STACK[ply] = NO_EVAL

    orig_alpha = alpha
    best_score = -INF
    best_move = None
    moves_searched = 0
    quiets_tried = []
    caps_tried = []
    searched_tt = False

    turn = board.turn
    enemy_occ = board.occupied_co[not turn]
    pawns = board.pawns
    ek_bb = board.kings & enemy_occ
    ek_sq = ek_bb.bit_length() - 1 if ek_bb else -1
    k1, k2 = _KILLERS[ply] if ply < MAX_PLY else (None, None)
    cm_move = _COUNTERMOVE[prev_idx] if prev_idx >= 0 else None

    _PATH_COUNTS[pkey] = _PATH_COUNTS.get(pkey, 0) + 1
    try:
        # --- Fast Path: Try TT Move BEFORE generating all legal moves ---
        if _IS_STANDARD and excluded_move is None and tt_move is not None and board.is_legal(tt_move):
            searched_tt = True
            t_from = tt_move.from_square
            t_to = tt_move.to_square
            t_from_bb = 1 << t_from
            t_to_bb = 1 << t_to
            t_att = _piece_type_at_bb(board, t_from_bb)
            t_direct_cap = bool(t_to_bb & enemy_occ)
            t_is_cap = t_direct_cap or (t_to == ep_sq and t_att == 1)
            t_is_quiet = (not t_is_cap) and (tt_move.promotion is None)
            t_vic = _piece_type_at_bb(board, t_to_bb) if t_direct_cap else (1 if t_is_cap else 0)
            t_next_idx = (t_att - 1) * 64 + t_to if t_att > 0 else -1

            # Singular Extension & Multi-Cut
            ext = 0
            if (
                depth >= 6
                and ply > 0
                and tt_depth >= depth - 3
                and tt_flag != TT_UPPER
                and abs(tt_score) < MATE_THRESHOLD
                and ply < _EXT_LIMIT
            ):
                s_beta = max(-MATE_THRESHOLD + 1, tt_score - 2 * depth)
                s_depth = (depth - 1) >> 1
                s_score = _negamax(
                    board, s_depth, ply, s_beta - 1, s_beta, False, in_check, prev_idx, tt_move
                )
                if s_score < s_beta:
                    ext = 1
                elif s_beta >= beta:
                    return s_beta
            elif t_att == 1 and ply < _EXT_LIMIT and ((t_to >= 48) if turn else (t_to < 16)):
                ext = 1

            board.push(tt_move)
            try:
                child_chk = board.is_check()
                score = -_negamax(
                    board, depth - 1 + ext, ply + 1, -beta, -alpha, True, child_chk, t_next_idx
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
                        _record_quiet_cutoff(turn, ply, depth, prev_idx, tt_move, t_att, quiets_tried)
                    elif t_is_cap:
                        _record_cap_cutoff(turn, depth, t_att, t_to, t_vic, caps_tried)

                    s_score = score + ply if score > MATE_THRESHOLD else (
                        score - ply if score < -MATE_THRESHOLD else score
                    )
                    old = _TT.get(tt_key)
                    if old is None or old[4] < _SEARCH_GEN or depth >= old[0] - 1:
                        _TT[tt_key] = (depth, TT_LOWER, s_score, tt_move, _SEARCH_GEN)
                    return score

            if t_is_quiet:
                quiets_tried.append((tt_move, t_att))
            elif t_is_cap:
                caps_tried.append((t_att, t_to, t_vic))

        # --- Full Move Generation & Ordering ---
        moves = list(board.legal_moves)
        if not moves:
            return (-MATE + ply) if (_IS_STANDARD and in_check) else (
                0 if _IS_STANDARD else _variant_outcome_score(board, ply)
            )

        ordered = _order_moves(board, moves, tt_move, ply, prev_idx, skip_tt=searched_tt)
        if best_move is None and ordered:
            best_move = ordered[0][4]

        futility_ok = (
            not is_pv
            and not in_check
            and depth <= 3
            and abs(alpha) < MATE_THRESHOLD
            and eval_score != NO_EVAL
            and eval_score + 125 * depth <= alpha
        )
        lmp_limit = (5 + 3 * depth * depth) if (not is_pv and not in_check and depth <= 3) else 999
        see_cap_thresh = -90 * depth
        see_quiet_thresh = -55 * depth * depth
        h_side = _HISTORY[turn]
        p_side = _PIECE_HIST[turn]
        cont_row = _CONT_HIST[prev_idx] if prev_idx >= 0 else None

        for m_ord_score, is_quiet, att, vic, m in ordered:
            if m == excluded_move:
                continue

            to_sq = m.to_square
            from_sq = m.from_square
            is_pass_push = (att == 1) and ((to_sq >= 48) if turn else (to_sq < 16))

            # Move-level pruning (after at least 1 move searched)
            if moves_searched > 0 and not is_pass_push:
                if is_quiet:
                    if m != k1 and m != k2 and m != cm_move:
                        if (futility_ok or moves_searched >= lmp_limit) and not _might_give_check(
                            board, m, ek_sq
                        ):
                            continue
                        if (
                            _IS_STANDARD
                            and not is_pv
                            and not in_check
                            and depth <= 2
                            and not _might_give_check(board, m, ek_sq)
                            and not _see_ge(board, m, see_quiet_thresh)
                        ):
                            continue
                elif (
                    _IS_STANDARD
                    and not is_pv
                    and not in_check
                    and depth <= 4
                    and m.promotion is None
                    and m_ord_score < 0
                    and not _might_give_check(board, m, ek_sq)
                    and not _see_ge(board, m, see_cap_thresh)
                ):
                    continue

            next_idx = (att - 1) * 64 + to_sq if att > 0 else -1
            ext = 1 if (is_pass_push and ply < _EXT_LIMIT) else 0

            board.push(m)
            try:
                gives_check = board.is_check()

                if moves_searched == 0:
                    score = -_negamax(
                        board, depth - 1 + ext, ply + 1, -beta, -alpha, True, gives_check, next_idx
                    )
                else:
                    # Late Move Reductions (LMR)
                    red = 0
                    if (
                        depth >= 3
                        and moves_searched >= (4 if is_pv else 2)
                        and not in_check
                        and not gives_check
                        and not is_pass_push
                    ):
                        if is_quiet:
                            red = _LMR_QUIET[depth if depth < 32 else 31][
                                moves_searched if moves_searched < 64 else 63
                            ]
                            if is_pv:
                                red -= 1
                            if m == k1 or m == k2 or m == cm_move:
                                red -= 1
                            if not improving:
                                red += 1
                            pt_to = (att - 1) * 64 + to_sq
                            hist_v = h_side[from_sq][to_sq] + p_side[pt_to] + (
                                cont_row[pt_to] if cont_row is not None else 0
                            )
                            if hist_v > 3500:
                                red -= 1
                            elif hist_v < -3500:
                                red += 1
                        elif m_ord_score < 0 and m.promotion is None:
                            # Mild LMR for losing captures
                            red = 1 + (depth >= 6 and moves_searched >= 6)

                        if red < 0:
                            red = 0
                        elif red > depth - 2:
                            red = depth - 2

                    if red > 0:
                        score = -_negamax(
                            board,
                            depth - 1 - red,
                            ply + 1,
                            -alpha - 1,
                            -alpha,
                            True,
                            gives_check,
                            next_idx,
                        )
                    else:
                        score = alpha + 1

                    if score > alpha:
                        score = -_negamax(
                            board,
                            depth - 1 + ext,
                            ply + 1,
                            -alpha - 1,
                            -alpha,
                            True,
                            gives_check,
                            next_idx,
                        )
                        if alpha < score < beta and is_pv:
                            score = -_negamax(
                                board,
                                depth - 1 + ext,
                                ply + 1,
                                -beta,
                                -alpha,
                                True,
                                gives_check,
                                next_idx,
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
                                _record_quiet_cutoff(
                                    turn, ply, depth, prev_idx, m, att, quiets_tried
                                )
                            elif m.promotion is None:
                                _record_cap_cutoff(turn, depth, att, to_sq, vic, caps_tried)
                        break

            if is_quiet:
                quiets_tried.append((m, att))
            elif m.promotion is None:
                caps_tried.append((att, to_sq, vic))
    finally:
        cnt = _PATH_COUNTS[pkey] - 1
        if cnt <= 0:
            del _PATH_COUNTS[pkey]
        else:
            _PATH_COUNTS[pkey] = cnt

    if excluded_move is not None:
        return best_score

    # Transposition table store
    if best_score <= orig_alpha:
        flag = TT_UPPER
    elif best_score >= beta:
        flag = TT_LOWER
    else:
        flag = TT_EXACT

    store_score = best_score
    if store_score > MATE_THRESHOLD:
        store_score += ply
    elif store_score < -MATE_THRESHOLD:
        store_score -= ply

    old = _TT.get(tt_key)
    if old is None or old[4] < _SEARCH_GEN or depth >= old[0] - 1 or flag == TT_EXACT:
        _TT[tt_key] = (depth, flag, store_score, best_move, _SEARCH_GEN)

    return best_score


# ---------------------------------------------------------------------------
# Root Search & Entry Point
# ---------------------------------------------------------------------------
def _search_root(
    board: chess.Board,
    root_moves: list,
    depth: int,
    alpha: int,
    beta: int,
    in_check: bool,
    best_holder: list,
) -> tuple:
    pkey = _pos_key(board)
    _EVAL_STACK[0] = NO_EVAL if in_check else _evaluate(board)

    orig_alpha = alpha
    best_score = -INF
    best_move = root_moves[0]
    move_scores = []

    _PATH_COUNTS[pkey] = _PATH_COUNTS.get(pkey, 0) + 1
    try:
        for idx, m in enumerate(root_moves):
            if idx > 0 and time.perf_counter() >= _HARD_DEADLINE:
                raise _SearchTimeout

            att = m.drop if m.drop else _piece_type_at_bb(board, 1 << m.from_square)
            next_idx = (att - 1) * 64 + m.to_square if att > 0 else -1

            board.push(m)
            try:
                gives_check = board.is_check()
                if idx == 0:
                    score = -_negamax(
                        board, depth - 1, 1, -beta, -alpha, True, gives_check, next_idx
                    )
                else:
                    score = -_negamax(
                        board, depth - 1, 1, -alpha - 1, -alpha, True, gives_check, next_idx
                    )
                    if alpha < score < beta:
                        score = -_negamax(
                            board, depth - 1, 1, -beta, -alpha, True, gives_check, next_idx
                        )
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
        cnt = _PATH_COUNTS[pkey] - 1
        if cnt <= 0:
            del _PATH_COUNTS[pkey]
        else:
            _PATH_COUNTS[pkey] = cnt

    ep_sq = board.ep_square
    tt_key = pkey if ep_sq is None else (pkey, ep_sq)
    flag = TT_UPPER if best_score <= orig_alpha else (TT_LOWER if best_score >= beta else TT_EXACT)
    _TT[tt_key] = (depth, flag, best_score, best_move, _SEARCH_GEN)

    return best_score, best_move, move_scores


def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    global _NODES, _HARD_DEADLINE, _SEARCH_GEN
    global _IS_STANDARD, _HAS_VARIANT_END, _CUSTOM_OUTCOME
    global _HAS_REM_CHECKS, _HAS_POCKETS, _IS_KOTH, _EXT_LIMIT

    start_time = time.perf_counter()

    legal_moves = list(board.legal_moves)
    if len(legal_moves) == 1:
        return legal_moves[0]

    # Detect standard Chess/Chess960 vs custom/variant board automatically
    btype = type(board)
    _IS_STANDARD = btype is chess.Board
    if not _IS_STANDARD:
        _HAS_VARIANT_END = btype.is_variant_end is not chess.Board.is_variant_end
        _CUSTOM_OUTCOME = (not _HAS_VARIANT_END) and (
            btype.outcome is not chess.Board.outcome
            or btype.is_game_over is not chess.Board.is_game_over
        )
        _HAS_REM_CHECKS = hasattr(board, "remaining_checks")
        _HAS_POCKETS = hasattr(board, "pockets")
        _IS_KOTH = "kingofthehill" in btype.__name__.lower()
    else:
        _HAS_VARIANT_END = False
        _CUSTOM_OUTCOME = False
        _HAS_REM_CHECKS = False
        _HAS_POCKETS = False
        _IS_KOTH = False

    # Per-move time management (safe under arena limits + 50ms tolerance)
    margin = max(0.030, min(0.11, time_limit * 0.14))
    hard_budget = max(0.015, time_limit - margin)
    _HARD_DEADLINE = start_time + hard_budget

    # Persistent table maintenance (bounded safely under 256 MB RAM)
    _SEARCH_GEN += 1
    _NODES = 0

    if len(_TT) > TT_MAX_ENTRIES:
        cutoff = _SEARCH_GEN - 2
        stale = [k for k, v in _TT.items() if v[4] < cutoff]
        for k in stale:
            del _TT[k]
        if len(_TT) > (TT_MAX_ENTRIES * 3) // 4:
            _TT.clear()

    if len(_EVAL_CACHE) > (EVAL_CACHE_MAX * 7) // 8:
        _EVAL_CACHE.clear()

    if len(_PAWN_CACHE) > (PAWN_CACHE_MAX * 7) // 8:
        _PAWN_CACHE.clear()

    for side in (0, 1):
        hs = _HISTORY[side]
        for fsq in range(64):
            row = hs[fsq]
            for tsq in range(64):
                row[tsq] >>= 2
        ps = _PIECE_HIST[side]
        for i in range(384):
            ps[i] >>= 2
        cs = _CAP_HIST[side]
        for i in range(2688):
            cs[i] >>= 2

    if _TOUCHED_CONT:
        for ridx in _TOUCHED_CONT:
            crow = _CONT_HIST[ridx]
            if crow is not None:
                for i in range(384):
                    crow[i] >>= 2
        _TOUCHED_CONT.clear()

    for p in range(MAX_PLY):
        _KILLERS[p][0] = None
        _KILLERS[p][1] = None

    # Populate path repetition counts from reversible game history
    _PATH_COUNTS.clear()
    n_rev = min(board.halfmove_clock, len(board.move_stack))
    if n_rev > 0:
        popped = []
        try:
            for _ in range(n_rev):
                popped.append(board.pop())
                pk = _pos_key(board)
                _PATH_COUNTS[pk] = _PATH_COUNTS.get(pk, 0) + 1
        finally:
            for m in reversed(popped):
                board.push(m)

    # Initial root move ordering (TT move + MVV-LVA/SEE + history)
    root_pkey = _pos_key(board)
    root_tt_key = root_pkey if board.ep_square is None else (root_pkey, board.ep_square)
    tt_entry = _TT.get(root_tt_key)
    tt_move = tt_entry[3] if tt_entry is not None else None

    ordered_root = _order_moves(board, legal_moves, tt_move, 0, -1)
    root_moves = [m for _, _, _, _, m in ordered_root]

    best_move = root_moves[0]
    best_score = 0
    prev_best_move = None
    prev_best_score = 0
    root_in_check = board.is_check()
    root_stack_len = len(board.move_stack)

    # Iterative deepening with aspiration windows & volatility-aware cutoff
    for depth in range(1, MAX_PLY - 4):
        if depth > 1:
            volatile = (best_move != prev_best_move) or (
                depth >= 3 and best_score < prev_best_score - 35
            )
            soft_ratio = 0.90 if volatile else 0.78
            if time.perf_counter() >= start_time + hard_budget * soft_ratio:
                break

        _EXT_LIMIT = min(MAX_PLY - 6, depth * 2 + 2)
        partial_best = [None, -INF, False]

        try:
            if depth < 4 or abs(best_score) >= MATE_THRESHOLD:
                score, move, move_scores = _search_root(
                    board, root_moves, depth, -INF, INF, root_in_check, partial_best
                )
            else:
                delta = 30
                alpha = max(-INF, best_score - delta)
                beta = min(INF, best_score + delta)
                while True:
                    partial_best = [None, -INF, False]
                    score, move, move_scores = _search_root(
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

            # Re-order root moves: PV move first, then by score descending
            score_map = {m: s for s, m in move_scores}
            root_moves.sort(
                key=lambda m: (1 if m == best_move else 0, score_map.get(m, -INF - 1)),
                reverse=True,
            )

            # Stop early if a forced mate is proven within current depth
            if best_score >= MATE - depth - 1:
                break

        except _SearchTimeout:
            while len(board.move_stack) > root_stack_len:
                board.pop()
            # Only adopt partial result on depth 1 or if move 0 completed & was beaten
            if partial_best[0] is not None:
                if depth == 1 or (partial_best[2] and partial_best[0] != best_move):
                    best_move = partial_best[0]
            break

    # Final safety verification
    if best_move not in legal_moves:
        best_move = legal_moves[0]
    return best_move