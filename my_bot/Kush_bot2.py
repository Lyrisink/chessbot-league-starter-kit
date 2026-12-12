"""Phase 4 Chess960 bot.

Fast bitboard evaluation (tapered, cached pawn structure) plus a PVS search:
iterative deepening, aspiration windows, transposition table, null-move pruning,
late-move reductions, futility pruning, SEE-ordered captures, killers + history.
Rules always come from python-chess; unknown rule variants fall back to a
generic (still legal) search path.
"""

import gc
import math
import time
from operator import itemgetter

import chess
import chess.variant

_perf = time.perf_counter

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
INF = 1_000_000
MATE = 100_000
MATE_BOUND = MATE - 1000
MAX_PLY = 96
TIME_FRACTION = 0.86          # of the per-move limit
TIME_RESERVE = 0.045          # always keep this many seconds spare
TT_MAX = 160_000
PAWN_CACHE_MAX = 40_000
USE_TT = True
EXACT, LOWER, UPPER = 0, 1, 2

BB_ALL = chess.BB_ALL
SQB = chess.BB_SQUARES
FILE_A = chess.BB_FILE_A
FILE_H = chess.BB_FILE_H
NOT_A = BB_ALL & ~FILE_A
NOT_H = BB_ALL & ~FILE_H

_DEBUG = False                # tests set True so bugs are not swallowed


def _pk(mg, eg):
    """Pack a middlegame/endgame pair into one int (linear, so sums just work)."""
    return mg + (eg << 16)


# --------------------------------------------------------------------------
# Precomputed tables
# --------------------------------------------------------------------------
MAT_MG = (0, 100, 320, 330, 500, 900, 0)
MAT_EG = (0, 115, 310, 325, 525, 930, 0)
SEE_VAL = (0, 100, 320, 330, 500, 900, 20000)
ORD_VAL = (0, 1, 3, 3, 5, 9, 10)

DIST = [[max(abs((a & 7) - (b & 7)), abs((a >> 3) - (b >> 3))) for b in range(64)]
        for a in range(64)]
CMD = [max(3 - (s & 7), (s & 7) - 4) + max(3 - (s >> 3), (s >> 3) - 4) for s in range(64)]


def _build_pst():
    adv_mg = (0, 0, 3, 9, 18, 32, 52, 0)
    adv_eg = (0, 0, 6, 16, 32, 56, 90, 0)
    pawn_file = (-6, -1, 3, 9, 9, 3, -1, -6)
    rook_file = (-4, -2, 2, 5, 5, 2, -2, -4)
    king_file = (4, 10, 22, -6, -18, 0, 22, 10)
    white = [[0] * 64 for _ in range(6)]
    for sq in range(64):
        f, r = sq & 7, sq >> 3
        c = 14 - abs(2 * f - 7) - abs(2 * r - 7)
        mg = [0] * 6
        eg = [0] * 6
        mg[0] = adv_mg[r] + (pawn_file[f] if 1 <= r <= 4 else 0)
        eg[0] = adv_eg[r]
        mg[1], eg[1] = (c - 8) * 5, (c - 8) * 4
        mg[2], eg[2] = (c - 8) * 2, (c - 8) * 2
        mg[3], eg[3] = rook_file[f], c - 6
        mg[4], eg[4] = c - 8, (c - 8) * 3
        mg[5] = king_file[f] if r == 0 else -r * 30 + king_file[f] // 2
        eg[5] = c * 7 - 48
        for k in range(6):
            white[k][sq] = _pk(mg[k] + MAT_MG[k + 1], eg[k] + MAT_EG[k + 1])
    black = [[white[k][sq ^ 56] for sq in range(64)] for k in range(6)]
    return (black, white)           # index with the colour bool: False=0, True=1


PST = _build_pst()


def _build_masks():
    front = [[0] * 64, [0] * 64]
    passed = [[0] * 64, [0] * 64]
    shield = [[0] * 64, [0] * 64]
    zone = [[0] * 64, [0] * 64]
    adj = [0] * 8
    for f in range(8):
        adj[f] = (chess.BB_FILES[f - 1] if f > 0 else 0) | (chess.BB_FILES[f + 1] if f < 7 else 0)
    for sq in range(64):
        f, r = sq & 7, sq >> 3
        for white in (True, False):
            if white:
                ahead = (BB_ALL << (8 * (r + 1))) & BB_ALL
            else:
                ahead = (1 << (8 * r)) - 1
            front[white][sq] = chess.BB_FILES[f] & ahead
            passed[white][sq] = (chess.BB_FILES[f] | adj[f]) & ahead
            rel = r if white else 7 - r
            if rel <= 2:
                if white:
                    two = ahead & ~((BB_ALL << (8 * (r + 3))) & BB_ALL)
                else:
                    two = ahead & ~((1 << (8 * max(r - 2, 0))) - 1)
                shield[white][sq] = (chess.BB_FILES[f] | adj[f]) & two
            ka = chess.BB_KING_ATTACKS[sq] | SQB[sq]
            fwd = ((ka << 8) & BB_ALL) if white else (ka >> 8)
            zone[white][sq] = ka | fwd
    rank_adj = [((SQB[s - 1] if (s & 7) > 0 else 0) | (SQB[s + 1] if (s & 7) < 7 else 0))
                for s in range(64)]
    return front, passed, shield, zone, adj, rank_adj


FRONT, PASSED, SHIELD, ZONE, ADJ_FILES, RANK_ADJ = _build_masks()
SEVENTH = {True: chess.BB_RANK_7, False: chess.BB_RANK_2}
BACKRANK = {True: chess.BB_RANK_1, False: chess.BB_RANK_8}

# packed (mg, eg) evaluation weights
PASSER = [_pk(m, e) for m, e in zip((0, 0, 6, 12, 24, 45, 80, 0), (0, 0, 10, 22, 45, 80, 140, 0))]
DOUBLED = _pk(-8, -18)
ISOLATED = _pk(-10, -14)
DEFENDED = _pk(5, 6)
PHALANX = _pk(4, 5)
PASSER_SUPPORT = _pk(6, 10)
MOB_N, MOB_B, MOB_R, MOB_Q = _pk(4, 4), _pk(4, 5), _pk(2, 4), _pk(1, 2)
BISHOP_PAIR = _pk(28, 45)
ROOK_OPEN, ROOK_SEMI, ROOK_7TH = _pk(18, 10), _pk(8, 6), _pk(12, 18)
UNDEVELOPED = _pk(-9, 0)
CASTLE_RIGHT = _pk(8, 0)
TEMPO = 10

_PAWN_CACHE = {}


def _pawn_eval(wp, bp):
    """White-POV packed pawn score plus the two passed-pawn bitboards."""
    total = 0
    passers = [0, 0]
    for white, own, enemy in ((True, wp, bp), (False, bp, wp)):
        s = 0
        pas = 0
        pst = PST[white][0]
        front = FRONT[white]
        passed = PASSED[white]
        att = chess.BB_PAWN_ATTACKS[not white]
        bb = own
        while bb:
            lsb = bb & -bb
            sq = lsb.bit_length() - 1
            bb ^= lsb
            s += pst[sq]
            if front[sq] & own:
                s += DOUBLED
            if not (ADJ_FILES[sq & 7] & own):
                s += ISOLATED
            defended = att[sq] & own
            if not (passed[sq] & enemy) and not (front[sq] & own):
                rel = (sq >> 3) if white else 7 - (sq >> 3)
                s += PASSER[rel]
                pas |= lsb
                if defended:
                    s += PASSER_SUPPORT
            if defended:
                s += DEFENDED
            elif RANK_ADJ[sq] & own:
                s += PHALANX
        total += s if white else -s
        passers[white] = pas
    return (total, passers[True], passers[False])


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
_MODE = 0            # 0 exact chess.Board, 1 other variant, 2 antichess family

_DA, _DM = chess.BB_DIAG_ATTACKS, chess.BB_DIAG_MASKS
_RA, _RM = chess.BB_RANK_ATTACKS, chess.BB_RANK_MASKS
_FA, _FM = chess.BB_FILE_ATTACKS, chess.BB_FILE_MASKS
_KN = chess.BB_KNIGHT_ATTACKS
_FILES = chess.BB_FILES


def _eval_anti(board):
    ow, ob = board.occupied_co[True], board.occupied_co[False]
    s = 0
    for bbs, v in ((board.pawns, 100), (board.knights, 300), (board.bishops, 300),
                   (board.rooks, 500), (board.queens, 900), (board.kings, 300)):
        s += v * ((bbs & ow).bit_count() - (bbs & ob).bit_count())
    return -s if board.turn else s


def _variant_extra(board):
    """White-POV extras for crazyhouse pockets and three-check counters."""
    extra = 0
    pockets = getattr(board, "pockets", None)
    if pockets is not None:
        for color, sign in ((True, 1), (False, -1)):
            for pt in range(1, 6):
                extra += sign * pockets[color].count(pt) * MAT_MG[pt] * 7 // 10
    rem = getattr(board, "remaining_checks", None)
    if rem is not None:
        bonus = {3: 0, 2: 50, 1: 250, 0: 5000}
        extra += bonus.get(rem[False], 0) - bonus.get(rem[True], 0)
    return extra


def evaluate(board):
    """Static evaluation in centipawns from the side to move's point of view."""
    if _MODE == 2:
        return _eval_anti(board)
    occ_w = board.occupied_co[True]
    occ_b = board.occupied_co[False]
    occ = occ_w | occ_b
    kn, bi, ro, qu, ki = board.knights, board.bishops, board.rooks, board.queens, board.kings
    pawns = board.pawns
    wp, bp = pawns & occ_w, pawns & occ_b

    pkey = (wp, bp)
    pe = _PAWN_CACHE.get(pkey)
    if pe is None:
        pe = _pawn_eval(wp, bp)
        if len(_PAWN_CACHE) > PAWN_CACHE_MAX:
            _PAWN_CACHE.clear()
        _PAWN_CACHE[pkey] = pe
    total = pe[0]

    wk, bk = ki & occ_w, ki & occ_b
    single_k = bool(wk and bk and not (wk & (wk - 1)) and not (bk & (bk - 1)))
    wksq = wk.bit_length() - 1
    bksq = bk.bit_length() - 1

    wpa = (((wp & NOT_H) << 9) | ((wp & NOT_A) << 7)) & BB_ALL
    bpa = ((bp & NOT_H) >> 7) | ((bp & NOT_A) >> 9)

    ks = 0                       # king-safety, white POV, middlegame only
    for white in (True, False):
        own = occ_w if white else occ_b
        own_p = wp if white else bp
        opp_p = bp if white else wp
        pst = PST[white]
        safe = ~((bpa if white else wpa) | own)
        ezone = ZONE[not white][bksq if white else wksq] if single_k else 0
        ebb = bk if white else wk
        seventh = SEVENTH[white]
        s = 0
        units = 0
        natt = 0

        bb = kn & own
        t = pst[1]
        while bb:
            lsb = bb & -bb
            sq = lsb.bit_length() - 1
            bb ^= lsb
            att = _KN[sq]
            s += t[sq] + (att & safe).bit_count() * MOB_N
            z = att & ezone
            if z:
                units += 2 * z.bit_count()
                natt += 1
        bb = bi & own
        t = pst[2]
        nb = 0
        while bb:
            lsb = bb & -bb
            sq = lsb.bit_length() - 1
            bb ^= lsb
            nb += 1
            att = _DA[sq][_DM[sq] & occ]
            s += t[sq] + (att & safe).bit_count() * MOB_B
            z = att & ezone
            if z:
                units += 2 * z.bit_count()
                natt += 1
        if nb >= 2:
            s += BISHOP_PAIR
        bb = ro & own
        t = pst[3]
        while bb:
            lsb = bb & -bb
            sq = lsb.bit_length() - 1
            bb ^= lsb
            att = _RA[sq][_RM[sq] & occ] | _FA[sq][_FM[sq] & occ]
            s += t[sq] + (att & safe).bit_count() * MOB_R
            z = att & ezone
            if z:
                units += 3 * z.bit_count()
                natt += 1
            fm = _FILES[sq & 7]
            if not (fm & own_p):
                s += ROOK_SEMI if (fm & opp_p) else ROOK_OPEN
            if (lsb & seventh) and ((opp_p | ebb) & seventh):
                s += ROOK_7TH
        bb = qu & own
        t = pst[4]
        while bb:
            lsb = bb & -bb
            sq = lsb.bit_length() - 1
            bb ^= lsb
            att = (_DA[sq][_DM[sq] & occ] | _RA[sq][_RM[sq] & occ] | _FA[sq][_FM[sq] & occ])
            s += t[sq] + (att & safe).bit_count() * MOB_Q
            z = att & ezone
            if z:
                units += 5 * z.bit_count()
                natt += 1
        bb = ki & own
        t = pst[5]
        while bb:
            lsb = bb & -bb
            s += t[lsb.bit_length() - 1]
            bb ^= lsb

        # Chess960-aware development / castling terms
        s += ((kn | bi) & own & BACKRANK[white]).bit_count() * UNDEVELOPED
        if board.castling_rights & BACKRANK[white]:
            s += CASTLE_RIGHT

        sk = 0
        if natt >= 2:
            danger = min(400, units * natt * 2)
            if not (qu & own):
                danger //= 2
            sk += danger
        if single_k:
            sk += 8 * min(3, (SHIELD[white][wksq if white else bksq] & own_p).bit_count())
        if white:
            total += s
            ks += sk
        else:
            total -= s
            ks -= sk

    eg = (total + 0x8000) >> 16
    mg = total - (eg << 16) + ks
    phase = (kn | bi).bit_count() + 2 * ro.bit_count() + 4 * qu.bit_count()
    if phase > 24:
        phase = 24

    # endgame-only terms: passed pawn / king distance, rule of the square, mop-up
    egx = 0
    if single_k:
        if phase <= 16:
            for white, pas in ((True, pe[1]), (False, pe[2])):
                if not pas:
                    continue
                sgn = 1 if white else -1
                esq = bksq if white else wksq
                osq = wksq if white else bksq
                defender_bare = not ((kn | bi | ro | qu) & (occ_b if white else occ_w))
                bb = pas
                while bb:
                    lsb = bb & -bb
                    sq = lsb.bit_length() - 1
                    bb ^= lsb
                    rel = (sq >> 3) if white else 7 - (sq >> 3)
                    stop = sq + 8 if white else sq - 8
                    egx += sgn * (DIST[esq][stop] - DIST[osq][stop]) * 2 * rel
                    if defender_bare:
                        d = 7 - rel - (1 if rel == 1 else 0)
                        promo = (sq & 7) + (56 if white else 0)
                        defender_to_move = board.turn != white
                        if DIST[esq][promo] > d + (1 if defender_to_move else 0):
                            egx += sgn * (380 + 12 * rel)
        for white, bare_enemy in ((True, not (occ_b ^ bk)), (False, not (occ_w ^ wk))):
            if bare_enemy:
                own = occ_w if white else occ_b
                if ((ro | qu) & own) or (((kn | bi) & own).bit_count() >= 2) or (wp if white else bp):
                    esq = bksq if white else wksq
                    egx += (1 if white else -1) * (10 * CMD[esq] + 6 * (7 - DIST[wksq][bksq]))

    score = (mg * phase + (eg + egx) * (24 - phase)) // 24
    if _MODE == 1:
        score += _variant_extra(board)
    return (score + TEMPO) if board.turn else (TEMPO - score)


# --------------------------------------------------------------------------
# Search state
# --------------------------------------------------------------------------
class _Timeout(Exception):
    """Raised inside the search to abandon an unfinished iteration."""


_deadline = 0.0
_nodes = 0
_qnodes = 0
_tt = {}
_hist = [0] * 8192
_killers = [[-1, -1] for _ in range(MAX_PLY + 2)]
_path = {}
_gcount = {}
_gen = 0
_best_move = None
_best_score = 0
_moves_made = 0
LAST_SEARCH_STATS = {"depth": 0, "nodes": 0, "qnodes": 0, "elapsed": 0.0, "move": None, "score": 0}

LMR = [[0] * 64 for _ in range(64)]
for _d in range(1, 64):
    for _n in range(1, 64):
        LMR[_d][_n] = int(0.6 + math.log(_d) * math.log(_n) / 2.2)
FUT_MARGIN = (0, 130, 260, 400)
LMP = (0, 8, 14, 22)
_NULL = chess.Move.null()


def _see(board, fr, to):
    """Static exchange evaluation of the capture fr->to (centipawns, mover's view)."""
    victim = board.piece_type_at(to)
    gains = [SEE_VAL[victim] if victim else 100]
    cur = SEE_VAL[board.piece_type_at(fr)]
    occ = board.occupied ^ SQB[fr]
    side = not board.turn
    pw, kn, bi, ro, qu, ki = (board.pawns, board.knights, board.bishops,
                              board.rooks, board.queens, board.kings)
    while True:
        att = board.attackers_mask(side, to, occ) & occ
        if not att:
            break
        for bbp, v in ((pw, 100), (kn, 320), (bi, 330), (ro, 500), (qu, 900), (ki, 20000)):
            sub = att & bbp
            if sub:
                break
        else:
            break
        gains.append(cur - gains[-1])
        if max(-gains[-2], gains[-1]) < 0:
            break
        cur = v
        occ ^= sub & -sub
        side = not side
    n = len(gains) - 1
    while n > 0:
        gains[n - 1] = -max(-gains[n - 1], gains[n])
        n -= 1
    return gains[0]


def _order(board, moves, ply, ttcode):
    """Return [(score, move, code, quiet)] best-first."""
    turn = board.turn
    enemy = board.occupied_co[not turn]
    ep = board.ep_square
    pawns = board.pawns
    pt_at = board.piece_type_at
    if ply < MAX_PLY:
        k0, k1 = _killers[ply]
    else:
        k0 = k1 = -1
    hoff = 4096 if turn else 0
    hist = _hist
    std = _MODE == 0
    out = []
    for m in moves:
        fr = m.from_square
        to = m.to_square
        promo = m.promotion
        code = fr | (to << 6) | ((promo or 0) << 12) | ((m.drop or 0) << 16)
        cap = (enemy >> to) & 1
        if not cap and ep is not None and to == ep and (pawns >> fr) & 1:
            cap = 2
        if cap:
            victim = pt_at(to) if cap == 1 else 1
            attacker = pt_at(fr) or 1
            vv = ORD_VAL[victim or 1]
            av = ORD_VAL[attacker]
            if std and av > vv and _see(board, fr, to) < 0:
                s = -200_000 + vv * 16 - av
            else:
                s = 1_000_000 + vv * 16 - av
            if promo == chess.QUEEN:
                s += 100_000
            quiet = False
        elif promo:
            s = 900_000 if promo == chess.QUEEN else -100_000
            quiet = False
        else:
            quiet = True
            if code == k0:
                s = 800_000
            elif code == k1:
                s = 790_000
            else:
                s = hist[hoff + (code & 4095)]
        if code == ttcode:
            s = 5_000_000
        out.append((s, m, code, quiet))
    out.sort(key=itemgetter(0), reverse=True)
    return out


def _outcome_score(board, ply):
    o = board.outcome()
    if o is None or o.winner is None:
        return 0
    return MATE - ply if o.winner == board.turn else -(MATE - ply)


def _qsearch(board, alpha, beta, ply, qply):
    global _nodes, _qnodes
    _nodes += 1
    _qnodes += 1
    if not (_nodes & 31) and _perf() >= _deadline:
        raise _Timeout
    if _MODE == 2:
        return evaluate(board)
    in_check = board.is_check()
    stand = -INF
    if in_check:
        moves = list(board.legal_moves)
        if not moves:
            return -(MATE - ply) if _MODE == 0 else _outcome_score(board, ply)
        if qply >= 8:
            return evaluate(board)
        best = -INF
    else:
        stand = evaluate(board)
        if stand >= beta:
            return stand
        if stand > alpha:
            alpha = stand
        best = stand
        if _MODE == 0:
            moves = list(board.generate_legal_captures())
        else:
            moves = [m for m in board.legal_moves if m.promotion or board.is_capture(m)]
        if not moves:
            return stand
    enemy = board.occupied_co[not board.turn]
    ep = board.ep_square
    pt_at = board.piece_type_at
    scored = []
    for m in moves:
        to = m.to_square
        if (enemy >> to) & 1:
            victim = pt_at(to)
        elif to == ep and ep is not None and (board.pawns >> m.from_square) & 1:
            victim = 1
        else:
            victim = 0
        vv = ORD_VAL[victim] if victim else 0
        av = ORD_VAL[pt_at(m.from_square) or 1]
        scored.append((vv * 16 - av + (50 if m.promotion else 0), m, victim, av))
    scored.sort(key=itemgetter(0), reverse=True)
    for _, m, victim, av in scored:
        if not in_check and victim:
            if stand + SEE_VAL[victim] + 160 < alpha and not m.promotion:
                continue
            if _MODE == 0 and av > ORD_VAL[victim] and _see(board, m.from_square, m.to_square) < 0:
                continue
        board.push(m)
        score = -_qsearch(board, -beta, -alpha, ply + 1, qply + 1)
        board.pop()
        if score > best:
            best = score
            if score > alpha:
                alpha = score
                if alpha >= beta:
                    break
    return best


def _search(board, depth, alpha, beta, ply, pv, can_null):
    global _nodes
    _nodes += 1
    if not (_nodes & 31) and _perf() >= _deadline:
        raise _Timeout
    in_check = board.is_check()
    if in_check and ply < MAX_PLY - 8:
        depth += 1
    if depth <= 0:
        return _qsearch(board, alpha, beta, ply, 0)

    h = hash(board._transposition_key())
    if h in _path or _gcount.get(h, 0) >= 2:
        return 0

    ttcode = -1
    if USE_TT:
        e = _tt.get(h)
        if e is not None:
            ttcode = e[3]
            if e[0] >= depth and not pv and board.halfmove_clock < 90:
                es = e[2]
                if es > MATE_BOUND:
                    es -= ply
                elif es < -MATE_BOUND:
                    es += ply
                f = e[1]
                if f == EXACT or (f == LOWER and es >= beta) or (f == UPPER and es <= alpha):
                    return es

    mode = _MODE
    if mode and board.is_variant_end():
        return _outcome_score(board, ply)
    moves = list(board.legal_moves)
    if not moves:
        if mode == 0:
            return -(MATE - ply) if in_check else 0
        return _outcome_score(board, ply)
    if board.halfmove_clock >= 100 or board.ply() >= 200:
        return 0
    if not (board.pawns | board.rooks | board.queens) and board.is_insufficient_material():
        return 0

    orig_alpha = alpha
    static = -INF
    if not in_check and mode != 2:
        static = evaluate(board)
        if not pv and abs(beta) < MATE_BOUND:
            if depth <= 3 and static - 110 * depth >= beta:
                return static
            if (mode == 0 and can_null and depth >= 3 and static >= beta
                    and (board.occupied_co[board.turn] & ~(board.pawns | board.kings))):
                R = 2 + (depth >= 6)
                board.push(_NULL)
                score = -_search(board, depth - 1 - R, -beta, -beta + 1, ply + 1, False, False)
                board.pop()
                if score >= beta:
                    return score if score < MATE_BOUND else beta

    if ttcode < 0 and depth >= 5 and pv:
        depth -= 1

    ordered = _order(board, moves, ply, ttcode)
    _path[h] = 1
    best = -INF
    best_code = -1
    n = 0
    turn_off = 4096 if board.turn else 0
    quiets_tried = []
    for s, m, code, quiet in ordered:
        if quiet and n > 0 and not pv and not in_check and best > -MATE_BOUND and mode != 2:
            if depth <= 3 and n >= LMP[depth] and s < 700_000:
                continue
            if depth <= 3 and static + FUT_MARGIN[depth] <= alpha and s < 700_000 \
                    and not board.gives_check(m):
                continue
        board.push(m)
        if n == 0:
            score = -_search(board, depth - 1, -beta, -alpha, ply + 1, pv, True)
        else:
            r = 0
            if depth >= 3 and n >= 3 and quiet and not in_check and s < 700_000:
                r = LMR[depth if depth < 64 else 63][n if n < 64 else 63]
                if pv:
                    r -= 1
                if s > 2000:
                    r -= 1
                if r > depth - 2:
                    r = depth - 2
                if r < 0:
                    r = 0
            score = -_search(board, depth - 1 - r, -alpha - 1, -alpha, ply + 1, False, True)
            if score > alpha and r > 0:
                score = -_search(board, depth - 1, -alpha - 1, -alpha, ply + 1, False, True)
            if pv and alpha < score < beta:
                score = -_search(board, depth - 1, -beta, -alpha, ply + 1, True, True)
        board.pop()
        n += 1
        if score > best:
            best = score
            best_code = code
            if score > alpha:
                alpha = score
                if alpha >= beta:
                    if quiet:
                        if ply < MAX_PLY:
                            k = _killers[ply]
                            if k[0] != code:
                                k[1] = k[0]
                                k[0] = code
                        bonus = depth * depth if depth < 12 else 144
                        idx = turn_off + (code & 4095)
                        _hist[idx] += bonus - _hist[idx] * bonus // 16384
                        for qc in quiets_tried:
                            qi = turn_off + (qc & 4095)
                            _hist[qi] -= bonus + _hist[qi] * bonus // 16384
                    break
        if quiet:
            quiets_tried.append(code)
    del _path[h]

    if USE_TT:
        if best <= orig_alpha:
            flag = UPPER
        elif best >= beta:
            flag = LOWER
        else:
            flag = EXACT
        stored = best
        if stored > MATE_BOUND:
            stored += ply
        elif stored < -MATE_BOUND:
            stored -= ply
        old = _tt.get(h)
        if old is None or old[4] != _gen or depth >= old[0] - 2:
            _tt[h] = (depth, flag, stored, best_code, _gen)
    return best


def _root(board, entries, depth, alpha, beta, rscores):
    global _best_move, _best_score
    best = -INF
    n = 0
    for s, m, code, quiet in entries:
        board.push(m)
        if n == 0:
            score = -_search(board, depth - 1, -beta, -alpha, 1, True, True)
        else:
            score = -_search(board, depth - 1, -alpha - 1, -alpha, 1, False, True)
            if alpha < score < beta:
                score = -_search(board, depth - 1, -beta, -alpha, 1, True, True)
        board.pop()
        n += 1
        rscores[code] = score
        if score > best:
            best = score
            if score > alpha or n == 1:
                _best_move = m
                _best_score = score
            if score > alpha:
                alpha = score
                if alpha >= beta:
                    break
    return best


def _prepare_history(board):
    """Count positions since the last irreversible move for repetition detection."""
    global _gcount
    _gcount = {}
    tmp = board.copy()
    _gcount[hash(tmp._transposition_key())] = 1
    for _ in range(min(board.halfmove_clock, len(tmp.move_stack))):
        tmp.pop()
        k = hash(tmp._transposition_key())
        _gcount[k] = _gcount.get(k, 0) + 1


def _think(board, legal, time_limit, t0):
    global _deadline, _nodes, _qnodes, _tt, _hist, _killers, _path, _gen, _MODE
    global _best_move, _best_score, LAST_SEARCH_STATS, _moves_made

    if type(board) is chess.Board:
        _MODE = 0
    elif isinstance(board, chess.variant.AntichessBoard):
        _MODE = 2
    else:
        _MODE = 1

    _moves_made += 1
    _gen = _moves_made
    if len(_tt) > TT_MAX:
        _tt = {}
    _hist = [v >> 1 for v in _hist]
    _killers = [[-1, -1] for _ in range(MAX_PLY + 2)]
    _prepare_history(board)
    work = board.copy(stack=False)
    rootkey = hash(work._transposition_key())
    _path = {rootkey: 1}

    _nodes = 0
    _qnodes = 0
    budget = min(time_limit * TIME_FRACTION, time_limit - TIME_RESERVE)
    if budget < 0.02:
        budget = max(time_limit * 0.5, 0.005)
    _deadline = t0 + budget

    e = _tt.get(rootkey)
    entries = _order(work, legal, 0, e[3] if e else -1)
    _best_move = entries[0][1]
    _best_score = 0
    completed = 0
    score = 0
    try:
        for depth in range(1, MAX_PLY):
            delta = 25
            if depth >= 4:
                alpha, beta = score - delta, score + delta
            else:
                alpha, beta = -INF, INF
            while True:
                rscores = {}
                score = _root(work, entries, depth, alpha, beta, rscores)
                if score <= alpha and alpha > -INF:
                    delta *= 3
                    alpha = -INF if delta > 400 else max(-INF, alpha - delta)
                elif score >= beta and beta < INF:
                    delta *= 3
                    beta = INF if delta > 400 else min(INF, beta + delta)
                else:
                    break
            completed = depth
            entries.sort(key=lambda en: rscores.get(en[2], -INF - 1), reverse=True)
            for i, en in enumerate(entries):
                if en[1] == _best_move:
                    entries.insert(0, entries.pop(i))
                    break
            if score >= MATE_BOUND and MATE - score <= depth:
                break
    except _Timeout:
        pass
    finally:
        LAST_SEARCH_STATS = {"depth": completed, "nodes": _nodes, "qnodes": _qnodes,
                             "elapsed": _perf() - t0, "move": _best_move.uci(),
                             "score": _best_score}
    return _best_move


def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    """Return the best legal move found within the time limit."""
    t0 = _perf()
    legal = list(board.legal_moves)
    if not legal:
        raise ValueError("no legal moves")
    move = None
    if len(legal) > 1:
        try:
            move = _think(board, legal, time_limit, t0)
        except Exception:
            if _DEBUG:
                raise
            move = None
    if move is None or move not in legal:
        move = legal[0]
    return move


gc.disable()
