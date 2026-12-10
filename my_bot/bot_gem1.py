"""
Chessbot League 2026 — High-Performance Chess960 & Variant Engine
Pure Python 3.11 + python-chess (single file, no external dependencies).

Architecture:
- Iterative deepening negamax with aspiration windows & Principal Variation Search (PVS)
- Transposition table with generation-based aging and mate-distance adjustment
- Quiescence search with in-check evasions, quiet queen promotions, delta & SEE pruning
- Static Exchange Evaluation (SEE) with X-ray discovery (Chess960 & drop-safe)
- Null Move Pruning, Reverse Futility Pruning, Razoring, Quiet Futility Pruning,
  Internal Iterative Reductions (IIR), Check Extensions, and Late Move Reductions (LMR)
- Move ordering: TT move, SEE-filtered MVV-LVA captures/promos, 2 killers, countermove,
  and history heuristic with gravity
- Tapered MG/EG evaluation: 256-entry rank pawn tables, piece-square tables, bitboard
  pawn structure (passed/isolated/doubled/connected), piece mobility, outposts, open/7th
  rooks, king pawn shield & attack-zone danger, drawish-endgame scaling, and mop-up
- Variant-safe terminal & draw detection (Chess960, 200-ply rule, custom variants)
"""

import math
import time
import chess

# ---------------------------------------------------------------------------
# Search & Score Constants
# ---------------------------------------------------------------------------
INF = 100_000
MATE = 30_000
MATE_THRESHOLD = 29_000
MAX_PLY = 64
NO_EVAL = -999_999

TT_EXACT = 0
TT_LOWER = 1
TT_UPPER = 2
TT_MAX_ENTRIES = 120_000
EVAL_CACHE_MAX = 32_768
MAX_HIST = 16_384

# Packed (mg, eg) score arithmetic: mg in [-131072, 131071]
_SHIFT = 18
_HALF = 1 << (_SHIFT - 1)


def _pack(mg: int, eg: int) -> int:
    return (eg << _SHIFT) + mg


# ---------------------------------------------------------------------------
# Bitboard Constants & Attack Tables
# ---------------------------------------------------------------------------
_FULL_BB = 0xFFFFFFFFFFFFFFFF
_NOT_A_FILE = 0xFEFEFEFEFEFEFEFE
_NOT_H_FILE = 0x7F7F7F7F7F7F7F7F
_LIGHT_SQ = 0x55AA55AA55AA55AA
_DARK_SQ = 0xAA55AA55AA55AA55
_RANK_2 = 0x000000000000FF00
_RANK_7 = 0x00FF000000000000
_OUTPOST_W = 0x0000FFFFFF000000  # Ranks 4, 5, 6
_OUTPOST_B = 0x000000FFFFFF0000  # Ranks 3, 4, 5
_EDGE_RANKS = 0xFF000000000000FF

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
_W_KING_ZONE = [0] * 64
_B_KING_ZONE = [0] * 64
_QUEEN_RAYS = [0] * 64
_CENTER_DIST = [0] * 64
_MANHATTAN = [[0] * 64 for _ in range(64)]


def _init_bitboard_tables() -> None:
    for sq in range(64):
        r, f = sq >> 3, sq & 7
        _CENTER_DIST[sq] = max(3 - f, f - 4) + max(3 - r, r - 4)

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

        # Fallback knight/king attacks if python-chess internal tables unavailable
        if not _HAS_FAST_ATTACKS:
            ka = 0
            for dr, df in ((-2, -1), (-2, 1), (-1, -2), (-1, 2),
                           (1, -2), (1, 2), (2, -1), (2, 1)):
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

        # King zones (king + adjacent + one rank forward)
        k_ring = _KING_ATT[sq] | (1 << sq)
        _W_KING_ZONE[sq] = k_ring | ((k_ring << 8) & _FULL_BB)
        _B_KING_ZONE[sq] = k_ring | (k_ring >> 8)

        # King pawn shields (clamp file center to [1..6] for edge kings)
        cf = 1 if f == 0 else (6 if f == 7 else f)
        wsn = wsf = bsn = bsf = 0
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
        _W_SHIELD_NEAR[sq] = wsn
        _W_SHIELD_FAR[sq] = wsf
        _B_SHIELD_NEAR[sq] = bsn
        _B_SHIELD_FAR[sq] = bsf

        # Queen rays from sq (all squares on same rank, file, or diagonal)
        qr = 0
        for sq2 in range(64):
            r2, f2 = sq2 >> 3, sq2 & 7
            _MANHATTAN[sq][sq2] = abs(r - r2) + abs(f - f2)
            if sq != sq2 and (r == r2 or f == f2 or abs(r - r2) == abs(f - f2)):
                qr |= 1 << sq2
        _QUEEN_RAYS[sq] = qr


_init_bitboard_tables()

# ---------------------------------------------------------------------------
# Evaluation Parameters & Tapered Piece-Square Tables
# Visual layout: index 0..7 = Rank 8 (a8..h8), index 56..63 = Rank 1 (a1..h1)
# ---------------------------------------------------------------------------
_MAT_MG = (0, 86, 330, 355, 485, 1015, 0)
_MAT_EG = (0, 96, 285, 305, 520, 945, 0)
_SEE_VAL = (0, 100, 320, 335, 500, 950, 20_000)

_RAW_PST_MG = {
    chess.PAWN: (
          0,   0,   0,   0,   0,   0,   0,   0,
         78,  84,  86,  75,  75,  86,  84,  78,
         10,  18,  26,  34,  34,  26,  18,  10,
         -4,   4,  12,  24,  24,  12,   4,  -4,
        -12,  -4,   4,  16,  16,   4,  -4, -12,
        -16,  -6,  -2,   4,   4,  -2,  -6, -16,
        -18,  -4,  -8, -14, -14,  -8,  -4, -18,
          0,   0,   0,   0,   0,   0,   0,   0,
    ),
    chess.KNIGHT: (
        -60, -40, -28, -22, -22, -28, -40, -60,
        -38, -14,   0,   6,   6,   0, -14, -38,
        -24,   6,  18,  26,  26,  18,   6, -24,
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
        -10,  12,   4,   6,   6,   4,  12, -10,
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
        -50, -40, -40, -50, -50, -40, -40, -50,
        -40, -35, -35, -45, -45, -35, -35, -40,
        -35, -30, -30, -40, -40, -30, -30, -35,
        -30, -25, -25, -35, -35, -25, -25, -30,
        -24, -20, -20, -28, -28, -20, -20, -24,
        -16, -12, -14, -20, -20, -14, -12, -16,
          4,   8,  -4, -14, -14,  -4,   8,   4,
         18,  26,  14, -10, -10,   6,  28,  18,
    ),
}

_RAW_PST_EG = {
    chess.PAWN: (
          0,   0,   0,   0,   0,   0,   0,   0,
        140, 138, 132, 126, 126, 132, 138, 140,
         76,  74,  68,  62,  62,  68,  74,  76,
         38,  36,  30,  26,  26,  30,  36,  38,
         16,  14,  10,   8,   8,  10,  14,  16,
          2,   0,  -4,  -4,  -4,  -4,   0,   2,
         -4,  -6,  -8, -10, -10,  -8,  -6,  -4,
          0,   0,   0,   0,   0,   0,   0,   0,
    ),
    chess.KNIGHT: (
        -46, -32, -22, -16, -16, -22, -32, -46,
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

# Build packed PSTs indexed directly by python-chess square [0..63]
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

# 256-entry per-rank packed lookup tables for pawns (evaluates all 8 pawns in 6 lookups)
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

# Passed pawn rank bonuses (indexed by relative rank 0..7)
_PASSED_PACK = (
    0,
    _pack(5, 10),
    _pack(10, 18),
    _pack(20, 34),
    _pack(38, 66),
    _pack(72, 118),
    _pack(120, 190),
    0,
)

# Precomputed packed positional terms
_BISHOP_PAIR = _pack(32, 52)
_DOUBLED_PAWN = _pack(-12, -20)
_ISOLATED_PAWN = _pack(-14, -16)
_PROTECTED_PAWN = _pack(10, 12)
_PHALANX_PAWN = _pack(8, 10)
_ROOK_OPEN = _pack(22, 12)
_ROOK_SEMI = _pack(12, 6)
_ROOK_7TH = _pack(26, 36)
_KNIGHT_OUTPOST = _pack(24, 16)
_MOB_N = _pack(4, 4)
_MOB_B = _pack(5, 4)
_MOB_R = _pack(2, 4)
_MOB_Q = _pack(1, 2)

# LMR reduction table
_LMR_TABLE = tuple(
    tuple(
        0 if (d < 3 or m < 2) else int(0.70 + math.log(d) * math.log(m) / 2.25)
        for m in range(64)
    )
    for d in range(32)
)

# ---------------------------------------------------------------------------
# Persistent Per-Game Engine State (survives between moves of a game)
# ---------------------------------------------------------------------------
_TT: dict = {}
_EVAL_CACHE: dict = {}
_HISTORY = [[[0] * 64 for _ in range(64)] for _ in range(2)]
_COUNTERMOVE = [[None] * 64 for _ in range(64)]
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
_EXT_LIMIT = 12


class _SearchTimeout(Exception):
    __slots__ = ()


# ---------------------------------------------------------------------------
# Fast Bitboard Helpers, SEE, and Check Detection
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


def _attacks_to_sq(board: chess.Board, sq: int, occ: int, diag_s: int, orth_s: int) -> int:
    att = (
        (_B_PAWN_ATT[sq] & board.pawns & board.occupied_co[1])
        | (_W_PAWN_ATT[sq] & board.pawns & board.occupied_co[0])
        | (_KNIGHT_ATT[sq] & board.knights)
        | (_KING_ATT[sq] & board.kings)
    )
    if _HAS_FAST_ATTACKS:
        att |= _DIAG_ATT[sq][occ & _DIAG_MASK[sq]] & diag_s
        att |= (_FILE_ATT[sq][occ & _FILE_MASK[sq]] | _RANK_ATT[sq][occ & _RANK_MASK[sq]]) & orth_s
    return att


def _see(board: chess.Board, move: chess.Move) -> int:
    """Fast Static Exchange Evaluation (Chess960, en passant, and drop safe)."""
    if move.drop is not None or not _HAS_FAST_ATTACKS:
        return 0

    from_sq = move.from_square
    to_sq = move.to_square
    from_bb = 1 << from_sq
    to_bb = 1 << to_sq
    turn = board.turn
    enemy_occ = board.occupied_co[not turn]

    is_ep = False
    if to_bb & enemy_occ:
        vic_pt = _piece_type_at_bb(board, to_bb)
        gain0 = _SEE_VAL[vic_pt]
    elif to_sq == board.ep_square and (from_bb & board.pawns):
        is_ep = True
        gain0 = _SEE_VAL[1]
    elif move.promotion:
        gain0 = 0
    else:
        return 0

    att_pt = _piece_type_at_bb(board, from_bb)
    if move.promotion:
        gain0 += _SEE_VAL[move.promotion] - _SEE_VAL[1]
        att_pt = move.promotion

    occ = board.occupied ^ from_bb
    if is_ep:
        occ ^= 1 << (to_sq - 8 if turn else to_sq + 8)

    pawns = board.pawns
    knights = board.knights
    bishops = board.bishops
    rooks = board.rooks
    queens = board.queens
    kings = board.kings
    diag_s = bishops | queens
    orth_s = rooks | queens

    attackers = _attacks_to_sq(board, to_sq, occ, diag_s, orth_s) & occ
    gains = [gain0]
    side = not turn
    occ_co = board.occupied_co

    diag_att_sq = _DIAG_ATT[to_sq]
    diag_mask_sq = _DIAG_MASK[to_sq]
    file_att_sq = _FILE_ATT[to_sq]
    file_mask_sq = _FILE_MASK[to_sq]
    rank_att_sq = _RANK_ATT[to_sq]
    rank_mask_sq = _RANK_MASK[to_sq]

    while True:
        side_att = attackers & occ_co[side]
        if not side_att:
            break

        # Find least valuable attacker
        bb = side_att & pawns
        if bb:
            lva = 1
        else:
            bb = side_att & knights
            if bb:
                lva = 2
            else:
                bb = side_att & bishops
                if bb:
                    lva = 3
                else:
                    bb = side_att & rooks
                    if bb:
                        lva = 4
                    else:
                        bb = side_att & queens
                        if bb:
                            lva = 5
                        else:
                            bb = side_att & kings
                            if bb:
                                lva = 6
                            else:
                                break

        lsb = bb & -bb
        occ ^= lsb
        if lva == 1 or lva == 3 or lva == 5:
            attackers |= diag_att_sq[occ & diag_mask_sq] & diag_s
        if lva == 4 or lva == 5:
            attackers |= (file_att_sq[occ & file_mask_sq] | rank_att_sq[occ & rank_mask_sq]) & orth_s
        attackers &= occ

        gains.append(_SEE_VAL[att_pt] - gains[-1])
        att_pt = lva
        side = not side
        if len(gains) >= 16:
            break

    for i in range(len(gains) - 1, 0, -1):
        v = -gains[i - 1]
        if gains[i] > v:
            v = gains[i]
        gains[i - 1] = -v

    return gains[0]


def _might_give_check(board: chess.Board, move: chess.Move, ek_sq: int) -> bool:
    """Fast conservative check test (never returns False for an actual checking move)."""
    if ek_sq < 0 or move.drop is not None or move.promotion is not None or not _HAS_FAST_ATTACKS:
        return True

    from_sq = move.from_square
    to_sq = move.to_square
    from_bb = 1 << from_sq

    # King move (could be castling or discovered check) or piece on enemy king ray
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

    if _IS_STANDARD:
        ekey = (pawns, knights, bishops, rooks, queens, kings, w_occ, turn)
        cached = _EVAL_CACHE.get(ekey)
        if cached is not None:
            return cached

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

    total = 0
    phase = 0

    # --- 1. Pawns Material + PST via 256-entry rank tables ---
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

    # --- 2. Fast Bitboard Pawn Structure ---
    w_p_att = ((wp & _NOT_A_FILE) << 7) | ((wp & _NOT_H_FILE) << 9)
    b_p_att = ((bp & _NOT_A_FILE) >> 9) | ((bp & _NOT_H_FILE) >> 7)

    # Front spans (all squares strictly ahead of pawns)
    w_front = wp << 8
    w_front |= (w_front << 8) & _FULL_BB
    w_front |= (w_front << 16) & _FULL_BB
    w_front |= (w_front << 32) & _FULL_BB

    b_front = bp >> 8
    b_front |= b_front >> 8
    b_front |= b_front >> 16
    b_front |= b_front >> 32

    # Doubled pawns
    total += ((wp & w_front).bit_count() - (bp & b_front).bit_count()) * _DOUBLED_PAWN

    # Protected & phalanx pawns
    total += ((wp & w_p_att).bit_count() - (bp & b_p_att).bit_count()) * _PROTECTED_PAWN
    total += (
        (wp & ((wp & _NOT_H_FILE) << 1)).bit_count()
        - (bp & ((bp & _NOT_H_FILE) << 1)).bit_count()
    ) * _PHALANX_PAWN

    # File occupancy bytes (bits 0..7 = files a..h)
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
    if w_iso_files:
        total += (wp & (w_iso_files * 0x0101010101010101)).bit_count() * _ISOLATED_PAWN
    if b_iso_files:
        total -= (bp & (b_iso_files * 0x0101010101010101)).bit_count() * _ISOLATED_PAWN

    # Open & semi-open file masks
    open_f = (~(wf | bf) & 255) * 0x0101010101010101
    w_semi_f = (~wf & bf) * 0x0101010101010101
    b_semi_f = (~bf & wf) * 0x0101010101010101

    # Enemy pawn attack spans (for passed pawns & knight outposts)
    b_att_span = ((b_front & _NOT_A_FILE) >> 1) | ((b_front & _NOT_H_FILE) << 1)
    w_att_span = ((w_front & _NOT_A_FILE) >> 1) | ((w_front & _NOT_H_FILE) << 1)

    w_passed = wp & ~(b_front | b_att_span | w_front)
    b_passed = bp & ~(w_front | w_att_span | b_front)

    # --- 3. Pieces: Material, PST, Mobility, Outposts, Rooks, King Attackers ---
    w_safe = ~(w_occ | b_p_att) & _FULL_BB
    b_safe = ~(b_occ | w_p_att) & _FULL_BB

    wk_zone = _W_KING_ZONE[wk_sq] if wk_sq >= 0 else 0
    bk_zone = _B_KING_ZONE[bk_sq] if bk_sq >= 0 else 0

    w_att_cnt = 0
    w_att_wt = 0
    b_att_cnt = 0
    b_att_wt = 0

    # Local bindings for fast loops
    kn_att = _KNIGHT_ATT
    fast_att = _HAS_FAST_ATTACKS
    d_att = _DIAG_ATT
    d_mask = _DIAG_MASK
    f_att = _FILE_ATT
    f_mask = _FILE_MASK
    r_att = _RANK_ATT
    r_mask = _RANK_MASK

    # Knights
    w_n_cnt = 0
    b_n_cnt = 0
    bb = wn
    pst = _PST_WN
    w_outpost_mask = _OUTPOST_W & w_p_att & ~b_att_span
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        w_n_cnt += 1
        total += pst[sq]
        att = kn_att[sq]
        total += ((att & w_safe).bit_count() - 4) * _MOB_N
        if lsb & w_outpost_mask:
            total += _KNIGHT_OUTPOST
        if att & bk_zone:
            w_att_cnt += 1
            w_att_wt += 2

    bb = bn
    pst = _PST_BN
    b_outpost_mask = _OUTPOST_B & b_p_att & ~w_att_span
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        bb ^= lsb
        b_n_cnt += 1
        total -= pst[sq]
        att = kn_att[sq]
        total -= ((att & b_safe).bit_count() - 4) * _MOB_N
        if lsb & b_outpost_mask:
            total -= _KNIGHT_OUTPOST
        if att & wk_zone:
            b_att_cnt += 1
            b_att_wt += 2
    phase += w_n_cnt + b_n_cnt

    # Bishops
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
        if fast_att:
            att = d_att[sq][occ & d_mask[sq]]
            total += ((att & w_safe).bit_count() - 6) * _MOB_B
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
        if fast_att:
            att = d_att[sq][occ & d_mask[sq]]
            total -= ((att & b_safe).bit_count() - 6) * _MOB_B
            if att & wk_zone:
                b_att_cnt += 1
                b_att_wt += 2
    phase += w_b_cnt + b_b_cnt

    # Bishop pair
    if w_b_cnt >= 2 and (wb & _LIGHT_SQ) and (wb & _DARK_SQ):
        total += _BISHOP_PAIR
    if b_b_cnt >= 2 and (bb_b & _LIGHT_SQ) and (bb_b & _DARK_SQ):
        total -= _BISHOP_PAIR

    # Rooks
    w_r_cnt = 0
    b_r_cnt = 0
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
            total += ((att & w_safe).bit_count() - 7) * _MOB_R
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
            total -= ((att & b_safe).bit_count() - 7) * _MOB_R
            if att & wk_zone:
                b_att_cnt += 1
                b_att_wt += 3
    phase += (w_r_cnt + b_r_cnt) << 1

    # Rook open / semi-open files and 7th rank
    if wr:
        total += (wr & open_f).bit_count() * _ROOK_OPEN + (wr & w_semi_f).bit_count() * _ROOK_SEMI
        if (wr & _RANK_7) and (bk_sq >= 56 or (bp & _RANK_7)):
            total += (wr & _RANK_7).bit_count() * _ROOK_7TH
    if br:
        total -= (br & open_f).bit_count() * _ROOK_OPEN + (br & b_semi_f).bit_count() * _ROOK_SEMI
        if (br & _RANK_2) and (0 <= wk_sq < 8 or (wp & _RANK_2)):
            total -= (br & _RANK_2).bit_count() * _ROOK_7TH

    # Queens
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
            total += ((att & w_safe).bit_count() - 14) * _MOB_Q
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
            total -= ((att & b_safe).bit_count() - 14) * _MOB_Q
            if att & wk_zone:
                b_att_cnt += 1
                b_att_wt += 5
    phase += (w_q_cnt + b_q_cnt) << 2

    # Kings PST
    if wk_sq >= 0:
        total += _PST_WK[wk_sq]
    if bk_sq >= 0:
        total -= _PST_BK[bk_sq]

    # --- 4. Passed Pawns (rank, protection, blockade, king proximity) ---
    eg_extra = 0
    if w_passed:
        pp = w_passed
        while pp:
            lsb = pp & -pp
            sq = lsb.bit_length() - 1
            pp ^= lsb
            r = sq >> 3
            bonus = _PASSED_PACK[r]
            if lsb & w_p_att:
                bonus += _pack(r * 3, r * 5)
            stop_sq = sq + 8
            if stop_sq < 64 and ((1 << stop_sq) & b_occ):
                # Halve bonus if blockaded by enemy piece
                eg_b = (bonus + _HALF) >> _SHIFT
                mg_b = bonus - (eg_b << _SHIFT)
                bonus = _pack(mg_b >> 1, eg_b >> 1)
            total += bonus
            if r >= 4 and wk_sq >= 0 and bk_sq >= 0 and stop_sq < 64:
                eg_extra += (_MANHATTAN[bk_sq][stop_sq] * 4 - _MANHATTAN[wk_sq][stop_sq] * 2) * (r - 2)

    if b_passed:
        pp = b_passed
        while pp:
            lsb = pp & -pp
            sq = lsb.bit_length() - 1
            pp ^= lsb
            r = 7 - (sq >> 3)
            bonus = _PASSED_PACK[r]
            if lsb & b_p_att:
                bonus += _pack(r * 3, r * 5)
            stop_sq = sq - 8
            if stop_sq >= 0 and ((1 << stop_sq) & w_occ):
                eg_b = (bonus + _HALF) >> _SHIFT
                mg_b = bonus - (eg_b << _SHIFT)
                bonus = _pack(mg_b >> 1, eg_b >> 1)
            total -= bonus
            if r >= 4 and wk_sq >= 0 and bk_sq >= 0 and stop_sq >= 0:
                eg_extra -= (_MANHATTAN[wk_sq][stop_sq] * 4 - _MANHATTAN[bk_sq][stop_sq] * 2) * (r - 2)

    # Unpack MG and EG scores
    eg = ((total + _HALF) >> _SHIFT) + eg_extra
    mg = total - (((total + _HALF) >> _SHIFT) << _SHIFT)

    # --- 5. King Safety (Middlegame) ---
    if phase >= 8:
        if wk_sq >= 0 and wk_sq < 16:
            mg += (wp & _W_SHIELD_NEAR[wk_sq]).bit_count() * 14 + (wp & _W_SHIELD_FAR[wk_sq]).bit_count() * 6
            kf = wk_sq & 7
            if not (wf & (1 << kf)):
                mg -= 18 if (bf & (1 << kf)) else 28
        if bk_sq >= 48:
            mg -= (bp & _B_SHIELD_NEAR[bk_sq]).bit_count() * 14 + (bp & _B_SHIELD_FAR[bk_sq]).bit_count() * 6
            kf = bk_sq & 7
            if not (bf & (1 << kf)):
                mg += 18 if (wf & (1 << kf)) else 28

        if w_att_cnt >= 2 and w_q_cnt:
            mg += min(400, w_att_wt * w_att_wt * 2)
        elif w_att_cnt >= 2:
            mg += min(200, w_att_wt * w_att_wt)
        if b_att_cnt >= 2 and b_q_cnt:
            mg -= min(400, b_att_wt * b_att_wt * 2)
        elif b_att_cnt >= 2:
            mg -= min(200, b_att_wt * b_att_wt)

    # --- 6. Endgame Scaling & Mop-Up ---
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

        # Opposite-colored bishops endgame scaling
        if w_b_cnt == 1 and b_b_cnt == 1 and w_n_cnt == 0 and b_n_cnt == 0 and w_r_cnt == 0 and b_r_cnt == 0 and w_q_cnt == 0 and b_q_cnt == 0:
            if bool(wb & _LIGHT_SQ) != bool(bb_b & _LIGHT_SQ):
                eg = (eg * 55) // 100

        # Mop-up bonus to drive losing king to corner in winning endgames
        if eg >= 250 and (wp or w_q_cnt or w_r_cnt or w_b_cnt >= 2 or (w_b_cnt and w_n_cnt)):
            eg += _CENTER_DIST[bk_sq] * 12 + (14 - _MANHATTAN[wk_sq][bk_sq]) * 6
        elif eg <= -250 and (bp or b_q_cnt or b_r_cnt or b_b_cnt >= 2 or (b_b_cnt and b_n_cnt)):
            eg -= _CENTER_DIST[wk_sq] * 12 + (14 - _MANHATTAN[wk_sq][bk_sq]) * 6

    # --- 7. Variant-Specific Extras (inactive in standard Chess960) ---
    if not _IS_STANDARD:
        if _HAS_REM_CHECKS:
            rc = board.remaining_checks
            # rc[True]=White remaining checks needed, rc[False]=Black remaining checks needed
            # Lower remaining_checks for White means White is closer to winning
            diff = rc[False] - rc[True]
            mg += diff * 180
            eg += diff * 180
        if _HAS_POCKETS:
            pw = board.pockets[chess.WHITE]
            pb = board.pockets[chess.BLACK]
            for pt in (1, 2, 3, 4, 5):
                d = pw.count(pt) - pb.count(pt)
                if d:
                    mg += d * (_MAT_MG[pt] + 15)
                    eg += d * (_MAT_EG[pt] + 10)

    # Taper MG and EG
    if phase > 24:
        phase = 24
    score = (mg * phase + eg * (24 - phase)) // 24

    # Tempo bonus & side-to-move perspective
    if turn:
        res = score + 10
    else:
        res = -score + 10

    if _IS_STANDARD:
        if len(_EVAL_CACHE) < EVAL_CACHE_MAX:
            _EVAL_CACHE[ekey] = res
    return res


# ---------------------------------------------------------------------------
# Move Ordering
# ---------------------------------------------------------------------------
def _order_moves(
    board: chess.Board,
    moves: list,
    tt_move,
    ply: int,
    prev_move,
) -> list:
    turn = board.turn
    enemy_occ = board.occupied_co[not turn]
    pawns = board.pawns
    ep_sq = board.ep_square
    hist_side = _HISTORY[turn]
    k1, k2 = _KILLERS[ply] if ply < MAX_PLY else (None, None)
    cm = _COUNTERMOVE[prev_move.from_square][prev_move.to_square] if prev_move is not None else None

    scored = []
    for m in moves:
        if m == tt_move:
            scored.append((10_000_000, m))
            continue

        to_sq = m.to_square
        from_sq = m.from_square
        to_bb = 1 << to_sq
        is_cap = bool(to_bb & enemy_occ) or (
            to_sq == ep_sq and m.drop is None and bool((1 << from_sq) & pawns)
        )
        promo = m.promotion

        if is_cap or promo is not None:
            vic = _piece_type_at_bb(board, to_bb) if (to_bb & enemy_occ) else (1 if is_cap else 0)
            att = m.drop if m.drop else _piece_type_at_bb(board, 1 << from_sq)
            promo_bonus = (promo * 100) if promo else 0
            mvv_lva = vic * 64 - att + promo_bonus

            if promo == chess.QUEEN or _SEE_VAL[vic] >= _SEE_VAL[att]:
                scored.append((2_000_000 + mvv_lva, m))
            elif _see(board, m) >= 0:
                scored.append((1_900_000 + mvv_lva, m))
            else:
                scored.append((-500_000 + mvv_lva, m))
        else:
            if m == k1:
                scored.append((900_000, m))
            elif m == k2:
                scored.append((800_000, m))
            elif m == cm:
                scored.append((700_000, m))
            else:
                scored.append((hist_side[from_sq][to_sq], m))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


# ---------------------------------------------------------------------------
# Quiescence Search
# ---------------------------------------------------------------------------
def _qsearch(board: chess.Board, ply: int, alpha: int, beta: int, qply: int) -> int:
    global _NODES
    _NODES += 1
    if (_NODES & 63) == 0 and time.perf_counter() >= _HARD_DEADLINE:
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

    in_check = board.is_check()

    if in_check and qply < 6:
        moves = list(board.legal_moves)
        if not moves:
            return (-MATE + ply) if _IS_STANDARD else _variant_outcome_score(board, ply)

        ordered = _order_moves(board, moves, None, ply, None)
        best = -INF
        for _, m in ordered:
            board.push(m)
            try:
                score = -_qsearch(board, ply + 1, -beta, -alpha, qply + 1)
            finally:
                board.pop()
            if score > best:
                best = score
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        return best
        return best

    stand_pat = _evaluate(board)
    if stand_pat >= beta:
        return stand_pat
    if stand_pat > alpha:
        alpha = stand_pat
    if qply >= 10:
        return stand_pat

    turn = board.turn
    pawns = board.pawns
    my_pawns = pawns & board.occupied_co[turn]
    has_promo_pawn = bool(my_pawns & (_RANK_7 if turn else _RANK_2))

    # Big delta pruning (skip if a pawn is about to promote)
    if _IS_STANDARD and not has_promo_pawn and stand_pat + 1080 < alpha:
        return stand_pat

    # Generate captures + quiet queen promotions
    caps = list(board.generate_legal_captures())
    if has_promo_pawn:
        cap_set = set(caps)
        for m in board.legal_moves:
            if m.promotion == chess.QUEEN and m not in cap_set:
                caps.append(m)

    if not caps:
        return stand_pat

    enemy_occ = board.occupied_co[not turn]
    scored_caps = []
    for m in caps:
        to_bb = 1 << m.to_square
        vic = _piece_type_at_bb(board, to_bb) if (to_bb & enemy_occ) else (1 if m.promotion is None else 0)
        att = _piece_type_at_bb(board, 1 << m.from_square) if m.drop is None else m.drop
        promo = m.promotion
        key = vic * 64 - att + (600 if promo == chess.QUEEN else 0)
        scored_caps.append((key, vic, att, m))
    scored_caps.sort(key=lambda x: x[0], reverse=True)

    best = stand_pat
    for _, vic, att, m in scored_caps:
        if m.promotion is None:
            # Per-move delta pruning
            if _IS_STANDARD and stand_pat + _SEE_VAL[vic] + 190 < alpha:
                continue
            # SEE pruning for losing captures
            if _SEE_VAL[vic] < _SEE_VAL[att] and _see(board, m) < 0:
                continue

        board.push(m)
        try:
            score = -_qsearch(board, ply + 1, -beta, -alpha, qply + 1)
        finally:
            board.pop()

        if score > best:
            best = score
            if score > alpha:
                alpha = score
                if alpha >= beta:
                    return best
    return best


# ---------------------------------------------------------------------------
# Principal Variation Search (Negamax + Alpha-Beta + Pruning)
# ---------------------------------------------------------------------------
def _negamax(
    board: chess.Board,
    depth: int,
    ply: int,
    alpha: int,
    beta: int,
    allow_null: bool,
    prev_move,
) -> int:
    global _NODES
    _NODES += 1
    if (_NODES & 63) == 0 and time.perf_counter() >= _HARD_DEADLINE:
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

    # Repetition & terminal checks
    if ply > 0:
        if not _IS_STANDARD:
            if _HAS_VARIANT_END and board.is_variant_end():
                return _variant_outcome_score(board, ply)
            if _CUSTOM_OUTCOME:
                out = board.outcome(claim_draw=False)
                if out is not None:
                    if out.winner is None:
                        return 0
                    return (MATE - ply) if out.winner == board.turn else (-MATE + ply)

        # A previously seen position cannot be checkmate, so draw check is always safe
        if _PATH_COUNTS.get(pkey, 0) >= 1:
            return 0

    in_check = board.is_check()

    if ply > 0 and not in_check:
        if board.halfmove_clock >= 100 or board.ply() >= 200:
            return 0
        if _IS_STANDARD and not (board.pawns | board.rooks | board.queens):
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
        return _qsearch(board, ply, alpha, beta, 0)

    is_pv = (beta - alpha) > 1
    ep_sq = board.ep_square
    tt_key = pkey if ep_sq is None else (pkey, ep_sq)

    # Transposition table probe
    tt_move = None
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

    # Static evaluation & forward pruning
    static_eval = NO_EVAL
    improving = False
    if not in_check:
        static_eval = _evaluate(board)
        _EVAL_STACK[ply] = static_eval
        if ply >= 2 and _EVAL_STACK[ply - 2] != NO_EVAL:
            improving = static_eval > _EVAL_STACK[ply - 2]

        if not is_pv and abs(beta) < MATE_THRESHOLD:
            # Reverse Futility Pruning (Static Null Move)
            if depth <= 3 and static_eval - (80 if improving else 95) * depth >= beta:
                return static_eval

            # Razoring
            if depth == 1 and static_eval + 260 <= alpha:
                return _qsearch(board, ply, alpha, beta, 0)

            # Null Move Pruning (standard Chess960 only, non-pawn material required)
            if _IS_STANDARD and allow_null and depth >= 3 and static_eval >= beta:
                my_occ = board.occupied_co[board.turn]
                if my_occ & ~(board.pawns | board.kings):
                    red = 2 + (1 if depth >= 6 else 0) + (1 if static_eval - beta >= 200 else 0)
                    if red > depth - 1:
                        red = depth - 1
                    board.push(chess.Move.null())
                    try:
                        null_score = -_negamax(
                            board, depth - 1 - red, ply + 1, -beta, -beta + 1, False, None
                        )
                    finally:
                        board.pop()
                    if null_score >= beta:
                        return beta if null_score >= MATE_THRESHOLD else null_score
    else:
        _EVAL_STACK[ply] = NO_EVAL

    moves = list(board.legal_moves)
    if not moves:
        return (-MATE + ply) if (_IS_STANDARD and in_check) else (
            0 if _IS_STANDARD else _variant_outcome_score(board, ply)
        )

    ordered = _order_moves(board, moves, tt_move, ply, prev_move)

    orig_alpha = alpha
    best_score = -INF
    best_move = ordered[0][1]
    moves_searched = 0
    quiets_tried = []

    turn = board.turn
    enemy_occ = board.occupied_co[not turn]
    pawns = board.pawns
    ek_bb = board.kings & enemy_occ
    ek_sq = ek_bb.bit_length() - 1 if ek_bb else -1
    k1, k2 = _KILLERS[ply] if ply < MAX_PLY else (None, None)
    cm = _COUNTERMOVE[prev_move.from_square][prev_move.to_square] if prev_move is not None else None

    futility_ok = (
        not is_pv
        and not in_check
        and depth <= 2
        and abs(alpha) < MATE_THRESHOLD
        and static_eval != NO_EVAL
        and static_eval + 135 * depth <= alpha
    )
    lmp_limit = (6 + 4 * depth * depth) if (not is_pv and not in_check and depth <= 2) else 999

    _PATH_COUNTS[pkey] = _PATH_COUNTS.get(pkey, 0) + 1
    try:
        for _, m in ordered:
            to_sq = m.to_square
            from_sq = m.from_square
            to_bb = 1 << to_sq
            is_cap = bool(to_bb & enemy_occ) or (
                to_sq == ep_sq and m.drop is None and bool((1 << from_sq) & pawns)
            )
            is_quiet = (not is_cap) and (m.promotion is None)

            # Move-level futility pruning & Late Move Pruning (quiet non-checking moves)
            if moves_searched > 0 and is_quiet and m != k1 and m != k2 and m != cm:
                if (futility_ok or moves_searched >= lmp_limit) and not _might_give_check(board, m, ek_sq):
                    continue

            board.push(m)
            try:
                gives_check = board.is_check()

                if moves_searched == 0:
                    score = -_negamax(board, depth - 1, ply + 1, -beta, -alpha, True, m)
                else:
                    # Late Move Reductions (LMR)
                    red = 0
                    if (
                        depth >= 3
                        and moves_searched >= (4 if is_pv else 2)
                        and is_quiet
                        and not in_check
                        and not gives_check
                    ):
                        red = _LMR_TABLE[depth if depth < 32 else 31][
                            moves_searched if moves_searched < 64 else 63
                        ]
                        if is_pv:
                            red -= 1
                        if m == k1 or m == k2 or m == cm:
                            red -= 1
                        if not improving:
                            red += 1
                        if _HISTORY[turn][from_sq][to_sq] > 2048:
                            red -= 1
                        if red < 0:
                            red = 0
                        elif red > depth - 2:
                            red = depth - 2

                    if red > 0:
                        score = -_negamax(
                            board, depth - 1 - red, ply + 1, -alpha - 1, -alpha, True, m
                        )
                    else:
                        score = alpha + 1

                    if score > alpha:
                        score = -_negamax(board, depth - 1, ply + 1, -alpha - 1, -alpha, True, m)
                        if alpha < score < beta and is_pv:
                            score = -_negamax(board, depth - 1, ply + 1, -beta, -alpha, True, m)
            finally:
                board.pop()

            moves_searched += 1

            if score > best_score:
                best_score = score
                best_move = m
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        if is_quiet:
                            # Update killers
                            if ply < MAX_PLY and m != _KILLERS[ply][0]:
                                _KILLERS[ply][1] = _KILLERS[ply][0]
                                _KILLERS[ply][0] = m
                            # Update countermove
                            if prev_move is not None:
                                _COUNTERMOVE[prev_move.from_square][prev_move.to_square] = m
                            # Update history with gravity
                            bonus = min(400, depth * depth * 12)
                            h_row = _HISTORY[turn][from_sq]
                            h_val = h_row[to_sq]
                            h_row[to_sq] = h_val + bonus - (h_val * bonus) // MAX_HIST
                            for qm in quiets_tried:
                                q_row = _HISTORY[turn][qm.from_square]
                                q_val = q_row[qm.to_square]
                                q_row[qm.to_square] = q_val - bonus - (q_val * bonus) // MAX_HIST
                        break

            if is_quiet:
                quiets_tried.append(m)
    finally:
        cnt = _PATH_COUNTS[pkey] - 1
        if cnt <= 0:
            del _PATH_COUNTS[pkey]
        else:
            _PATH_COUNTS[pkey] = cnt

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
    if old is None or old[0] <= depth or old[4] < _SEARCH_GEN or flag == TT_EXACT:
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
    best_holder: list,
) -> tuple:
    pkey = _pos_key(board)
    in_check = board.is_check()
    _EVAL_STACK[0] = NO_EVAL if in_check else _evaluate(board)

    orig_alpha = alpha
    best_score = -INF
    best_move = root_moves[0]
    move_scores = []

    _PATH_COUNTS[pkey] = _PATH_COUNTS.get(pkey, 0) + 1
    try:
        for idx, m in enumerate(root_moves):
            board.push(m)
            try:
                if idx == 0:
                    score = -_negamax(board, depth - 1, 1, -beta, -alpha, True, m)
                else:
                    score = -_negamax(board, depth - 1, 1, -alpha - 1, -alpha, True, m)
                    if alpha < score < beta:
                        score = -_negamax(board, depth - 1, 1, -beta, -alpha, True, m)
            finally:
                board.pop()

            move_scores.append((score, m))
            if score > best_score:
                best_score = score
                best_move = m
                # Record partial best if it beats previous iteration or is first root move
                if best_holder[0] is None or score > best_holder[1]:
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

    # Store root result in TT
    ep_sq = board.ep_square
    tt_key = pkey if ep_sq is None else (pkey, ep_sq)
    flag = TT_UPPER if best_score <= orig_alpha else (TT_LOWER if best_score >= beta else TT_EXACT)
    _TT[tt_key] = (depth, flag, best_score, best_move, _SEARCH_GEN)

    return best_score, best_move, move_scores


def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    global _NODES, _HARD_DEADLINE, _SEARCH_GEN
    global _IS_STANDARD, _HAS_VARIANT_END, _CUSTOM_OUTCOME
    global _HAS_REM_CHECKS, _HAS_POCKETS, _EXT_LIMIT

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
    else:
        _HAS_VARIANT_END = False
        _CUSTOM_OUTCOME = False
        _HAS_REM_CHECKS = False
        _HAS_POCKETS = False

    # Strict, arena-safe time budgeting
    margin = max(0.032, min(0.10, time_limit * 0.14))
    hard_budget = max(0.015, time_limit - margin)
    soft_budget = hard_budget * 0.62
    _HARD_DEADLINE = start_time + hard_budget
    soft_deadline = start_time + soft_budget

    # Maintenance on persistent per-game tables (bounded well under 256 MB RAM)
    _SEARCH_GEN += 1
    _NODES = 0

    if len(_TT) > TT_MAX_ENTRIES:
        cutoff = _SEARCH_GEN - 2
        stale = [k for k, v in _TT.items() if v[4] < cutoff]
        for k in stale:
            del _TT[k]
        if len(_TT) > (TT_MAX_ENTRIES * 3) // 4:
            _TT.clear()

    if len(_EVAL_CACHE) > EVAL_CACHE_MAX:
        _EVAL_CACHE.clear()

    for side in (0, 1):
        hs = _HISTORY[side]
        for fsq in range(64):
            row = hs[fsq]
            for tsq in range(64):
                row[tsq] >>= 2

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

    # Initial root move ordering (TT move + MVV-LVA/SEE)
    root_pkey = _pos_key(board)
    root_tt_key = root_pkey if board.ep_square is None else (root_pkey, board.ep_square)
    tt_entry = _TT.get(root_tt_key)
    tt_move = tt_entry[3] if tt_entry is not None else None

    ordered_root = _order_moves(board, legal_moves, tt_move, 0, None)
    root_moves = [m for _, m in ordered_root]

    best_move = root_moves[0]
    best_score = 0
    root_stack_len = len(board.move_stack)

    # Iterative deepening with aspiration windows
    for depth in range(1, MAX_PLY - 4):
        if depth > 1 and time.perf_counter() >= soft_deadline:
            break

        _EXT_LIMIT = min(MAX_PLY - 6, depth * 2 + 2)
        partial_best = [None, -INF]

        try:
            if depth < 4 or abs(best_score) >= MATE_THRESHOLD:
                score, move, move_scores = _search_root(
                    board, root_moves, depth, -INF, INF, partial_best
                )
            else:
                delta = 35
                alpha = max(-INF, best_score - delta)
                beta = min(INF, best_score + delta)
                while True:
                    score, move, move_scores = _search_root(
                        board, root_moves, depth, alpha, beta, partial_best
                    )
                    if score <= alpha:
                        alpha = max(-INF, score - delta)
                        delta <<= 1
                        if delta > 450:
                            alpha = -INF
                    elif score >= beta:
                        best_move = move
                        beta = min(INF, score + delta)
                        delta <<= 1
                        if delta > 450:
                            beta = INF
                    else:
                        break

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
            # Guarantee board stack is cleanly restored
            while len(board.move_stack) > root_stack_len:
                board.pop()
            # Accept partial result if depth 1 aborted or a strictly better move finished
            if partial_best[0] is not None and (depth == 1 or partial_best[1] > best_score + 20):
                best_move = partial_best[0]
            break

    # Final safety verification
    if best_move not in legal_moves:
        best_move = legal_moves[0]
    return best_move