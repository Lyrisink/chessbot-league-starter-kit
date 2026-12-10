# Chessbot League bot -- v11: leaner quiescence search (+ v10: PVS + LMR, v9: null-move pruning, v8: transposition table, v7: trimmed checks)
# (v6 evaluation unchanged; search: iterative deepening + negamax/alpha-beta + quiescence (delta + losing-capture pruning) + TT + null-move + PVS + LMR)
import time
import chess

# ---------- material ----------
PIECE_VALUES = {
    chess.PAWN: 100, chess.KNIGHT: 300, chess.BISHOP: 320,
    chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0,
}
MATE = 100000

# ---------- search / timing ----------
MAX_DEPTH = 50
TIME_FRACTION = 0.65     # was 0.7: the referee's clock also counts rebuilding the board, so keep a margin
DEADLINE = 0.0
MAX_PLY = 64             # size of the killer table (no search line gets this deep in 0.25 s)
EXTEND_UNTIL_PLY = 8     # check extension is switched off deeper than this, so it cannot run away

# ---------- null-move pruning (v9) ----------
# Idea: if we are ALREADY doing so well that even after passing our turn (a "null move") the
# opponent still cannot bring us below beta, then the real moves will surely do at least as well,
# so we can stop searching this node right away. We check this with a cheaper, shallower search.
USE_NULL_MOVE = True     # switch: set False to compare against v8 (A/B testing, fixed_depth.py)
NULL_MIN_DEPTH = 3       # do not bother with null-move pruning very close to the leaves
NULL_REDUCTION = 2       # the null-move search is this many plies shallower than a normal one

# ---------- principal variation search + late-move reductions (NEW in v10) ----------
# PVS: after the FIRST move of a node (the one we think is best) we search every other move with a
#      "null window" (alpha, alpha+1). That window only answers "is this move better than the best
#      so far, yes or no?", which is much cheaper than finding its exact score. Only if the answer
#      is yes do we search it again with the full window to get the real score.
# LMR: moves late in the ordered list are usually bad, so we first look at them one ply SHALLOWER.
#      If such a move still beats alpha (a surprise), we search it again at full depth.
USE_PVS = True           # switch: False = every move gets the full window (like v9)
USE_LMR = True           # switch: False = no reductions (needs USE_PVS, because it uses the null window)
LMR_MIN_DEPTH = 3        # no reductions close to the leaves
LMR_MIN_MOVES = 4        # the first 3 moves (table move, captures, killers...) are never reduced

# ---------- leaner quiescence search (NEW in v11) ----------
# Profiling the fixed-depth runs showed that about 70% of all calls are quiescence nodes, so that is
# where cheap pruning pays most. At a quiescence node we only look at captures, and we now skip two
# kinds of captures that almost never matter:
#   1) DELTA PRUNING: the capture wins a piece worth V, but even stand_pat + V + a safety margin is
#      still below alpha. Nothing we capture here can rescue the position, so do not look at it.
#   2) LOSING CAPTURES ("SEE-lite"): a bigger piece takes a clearly smaller one on a square the
#      opponent still guards (e.g. rook takes a defended pawn). It just loses material, so skip it.
# Promotions are never pruned, and both rules are off on non-standard boards (FAST_RULES False).
USE_QPRUNE = False        # switch: False = old quiescence (like v10), for A/B testing
DELTA_MARGIN = 200       # safety margin for delta pruning (about two pawns)
LOSING_MARGIN = 50       # a capture is "losing" only if victim + this is still worth less than the attacker

# ---------- move-ordering scores (bigger = tried earlier) ----------
CAPTURE_BASE = 1_000_000   # every capture beats every quiet move
PROMO_BASE = 900_000       # promotions (queen first)
KILLER_1 = 800_000         # quiet moves that caused a cutoff at this same ply recently
KILLER_2 = 700_000
# quiet moves without a killer status are ranked by HISTORY, which stays far below 700_000

# Both tables are re-created at the start of every get_move (see below).
KILLERS = [[None, None] for _ in range(MAX_PLY)]   # KILLERS[ply] = [newest, older]
HISTORY = [[0] * 4096, [0] * 4096]                 # HISTORY[colour][from_square*64 + to_square]

# ---------- transposition table ----------
# A memory of positions we have already searched. If the same position shows up again (reached by
# a different move order = a "transposition"), we reuse the old answer instead of searching again.
# Unlike KILLERS/HISTORY this is NOT wiped every move: positions from the last move's search are
# often still useful. It is only emptied when it grows past TT_MAX_ENTRIES (to cap memory).
TT = {}                    # TT[position_hash] = (depth, flag, score, best_move)
TT_MAX_ENTRIES = 300_000
EXACT, LOWER, UPPER = 0, 1, 2   # what a stored score means: the exact value / "at least" / "at most"
TT_MOVE = 2_000_000        # move-ordering score of the remembered best move: tried before everything
MATE_BOUND = MATE - 100    # any score beyond this means "a forced mate was found"


class SearchTimeout(Exception):
    pass


# ---------- evaluation weights (hand-picked, tune by self-play) ----------
DEVELOPMENT_BONUS = 12   # per knight/bishop that has left its back rank (full value in the opening)
SHIELD_NEAR = 9          # per friendly pawn directly in front of the king (3 files wide)
SHIELD_FAR = 4           # per friendly pawn two squares in front of the king

# ---------- piece-square tables ----------
# Each table is 64 numbers, written as an 8x8 grid so it looks like a board.
# Written from WHITE's side: the top row is rank 8, the bottom row is rank 1.

PAWN_BONUS = [
     0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    25, 25, 25, 30, 30, 25, 25, 25,
    10, 10, 15, 25, 25, 15, 10, 10,
     5,  5, 10, 20, 20, 10,  5,  5,
     2,  3,  5, 10, 10,  5,  3,  2,
     0,  0,  0, -5, -5,  0,  0,  0,
     0,  0,  0,  0,  0,  0,  0,  0,
]

KNIGHT_BONUS = [
    -40,-25,-15,-15,-15,-15,-25,-40,
    -25,-10,  0,  5,  5,  0,-10,-25,
    -15,  5, 15, 20, 20, 15,  5,-15,
    -15,  0, 20, 25, 25, 20,  0,-15,
    -15,  5, 20, 25, 25, 20,  5,-15,
    -15,  0, 15, 20, 20, 15,  0,-15,
    -25,-10,  0,  0,  0,  0,-10,-25,
    -40,-25,-15,-15,-15,-15,-25,-40,
]

BISHOP_BONUS = [
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10,  5, 10, 15, 15, 10,  5,-10,
    -10,  5, 10, 15, 15, 10,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
]

ROOK_BONUS = [
      0,  0,  0,  0,  0,  0,  0,  0,
     12, 12, 12, 12, 12, 12, 12, 12,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
      0,  0,  0,  4,  4,  0,  0,  0,
]

QUEEN_BONUS = [
    -15,-10,-10, -5, -5,-10,-10,-15,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
     -5,  0,  5, 10, 10,  5,  0, -5,
     -5,  0,  5, 10, 10,  5,  0, -5,
    -10,  0,  5,  5,  5,  5,  0,-10,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -15,-10,-10, -5, -5,-10,-10,-15,
]

# The king has TWO tables: hide in the corner early, walk to the centre late.
KING_MIDDLEGAME = [
    -50,-50,-50,-50,-50,-50,-50,-50,
    -50,-50,-50,-50,-50,-50,-50,-50,
    -40,-40,-45,-50,-50,-45,-40,-40,
    -35,-35,-40,-45,-45,-40,-35,-35,
    -30,-30,-35,-40,-40,-35,-30,-30,
    -20,-20,-25,-30,-30,-25,-20,-20,
     -5, -5,-10,-15,-15,-10, -5, -5,
     10, 15, 15, -5, -5,  5, 20, 10,
]

KING_ENDGAME = [
    -30,-20,-10,-10,-10,-10,-20,-30,
    -20, -5,  5, 10, 10,  5, -5,-20,
    -10,  5, 20, 25, 25, 20,  5,-10,
    -10, 10, 25, 35, 35, 25, 10,-10,
    -10, 10, 25, 35, 35, 25, 10,-10,
    -10,  5, 20, 25, 25, 20,  5,-10,
    -20, -5,  5, 10, 10,  5, -5,-20,
    -30,-20,-10,-10,-10,-10,-20,-30,
]

BONUS_TABLES = {
    chess.PAWN: PAWN_BONUS, chess.KNIGHT: KNIGHT_BONUS, chess.BISHOP: BISHOP_BONUS,
    chess.ROOK: ROOK_BONUS, chess.QUEEN: QUEEN_BONUS,
}

# How much each piece counts towards "how far into the middlegame are we".
# Full starting position = 24 phase points in total.
PHASE_WEIGHT = {
    chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 1,
    chess.ROOK: 2, chess.QUEEN: 4, chess.KING: 0,
}


def build_tables():
    """Runs ONCE when the file is loaded. Builds material + position lookup lists."""
    white, black = {}, {}
    for piece_type, bonus in BONUS_TABLES.items():
        value = PIECE_VALUES[piece_type]
        # python-chess numbers squares a1=0 ... h8=63 (rank 1 first); our tables are
        # drawn rank 8 first, so a white piece flips the row with sq ^ 56.
        white[piece_type] = [value + bonus[sq ^ 56] for sq in range(64)]
        black[piece_type] = [value + bonus[sq] for sq in range(64)]
    return white, black


WHITE_TABLE, BLACK_TABLE = build_tables()

# Bitboard masks (one 64-bit integer = a set of squares).
NOT_RANK_1 = chess.BB_ALL ^ chess.BB_RANK_1     # every square except the white back rank
NOT_RANK_8 = chess.BB_ALL ^ chess.BB_RANK_8     # every square except the black back rank


def build_shield_masks():
    """Runs ONCE at load. For every possible king square, the squares where a friendly
    pawn would shield it: 'near' = 1 square in front, 'far' = 2 squares in front,
    on the king's file and the two neighbouring files."""
    white_near, white_far, black_near, black_far = [], [], [], []
    for sq in range(64):
        f, r = chess.square_file(sq), chess.square_rank(sq)
        wn = wf = bn = bf = 0
        for ff in (f - 1, f, f + 1):
            if 0 <= ff <= 7:
                if r + 1 <= 7:
                    wn |= chess.BB_SQUARES[chess.square(ff, r + 1)]
                if r + 2 <= 7:
                    wf |= chess.BB_SQUARES[chess.square(ff, r + 2)]
                if r - 1 >= 0:
                    bn |= chess.BB_SQUARES[chess.square(ff, r - 1)]
                if r - 2 >= 0:
                    bf |= chess.BB_SQUARES[chess.square(ff, r - 2)]
        white_near.append(wn)
        white_far.append(wf)
        black_near.append(bn)
        black_far.append(bf)
    return white_near, white_far, black_near, black_far


WHITE_SHIELD_NEAR, WHITE_SHIELD_FAR, BLACK_SHIELD_NEAR, BLACK_SHIELD_FAR = build_shield_masks()

EVAL_PIECES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)


def evaluate(board: chess.Board) -> int:
    score = 0            # counted from WHITE's point of view first
    phase = 0            # how many "phase points" of non-pawn material are left
    white_pawns = black_pawns = 0
    white_minors = black_minors = 0      # knights + bishops, as bitboards

    for pt in EVAL_PIECES:
        # a bitboard is one 64-bit integer: bit i is set if a piece of this kind is on square i
        white_mask = board.pieces_mask(pt, chess.WHITE)
        black_mask = board.pieces_mask(pt, chess.BLACK)
        white_table = WHITE_TABLE[pt]
        black_table = BLACK_TABLE[pt]
        for sq in chess.scan_forward(white_mask):     # walks over the set bits = the squares
            score += white_table[sq]
        for sq in chess.scan_forward(black_mask):
            score -= black_table[sq]
        phase += PHASE_WEIGHT[pt] * (white_mask.bit_count() + black_mask.bit_count())
        if pt == chess.PAWN:
            white_pawns, black_pawns = white_mask, black_mask
        elif pt == chess.KNIGHT or pt == chess.BISHOP:
            white_minors |= white_mask
            black_minors |= black_mask

    if phase > 24:       # promotions can push the count above the starting 24
        phase = 24

    # --- NEW: development. Count minor pieces that have left their own back rank.
    # Computed per side and scaled by phase, so the opening matters most and the term
    # fades as pieces come off. (Per-side keeps the evaluation exactly symmetric.)
    dev_white = (white_minors & NOT_RANK_1).bit_count()
    dev_black = (black_minors & NOT_RANK_8).bit_count()
    score += DEVELOPMENT_BONUS * dev_white * phase // 24
    score -= DEVELOPMENT_BONUS * dev_black * phase // 24

    # --- kings: blended middlegame/endgame table + NEW pawn shield
    white_king = board.king(chess.WHITE)
    black_king = board.king(chess.BLACK)
    if white_king is not None:
        i = white_king ^ 56
        score += (KING_MIDDLEGAME[i] * phase + KING_ENDGAME[i] * (24 - phase)) // 24
        shield = (SHIELD_NEAR * (white_pawns & WHITE_SHIELD_NEAR[white_king]).bit_count()
                  + SHIELD_FAR * (white_pawns & WHITE_SHIELD_FAR[white_king]).bit_count())
        score += shield * phase // 24
    if black_king is not None:
        i = black_king
        score -= (KING_MIDDLEGAME[i] * phase + KING_ENDGAME[i] * (24 - phase)) // 24
        shield = (SHIELD_NEAR * (black_pawns & BLACK_SHIELD_NEAR[black_king]).bit_count()
                  + SHIELD_FAR * (black_pawns & BLACK_SHIELD_FAR[black_king]).bit_count())
        score -= shield * phase // 24

    # negamax wants the score from the side to move's point of view
    return score if board.turn == chess.WHITE else -score


# ---------- move ordering ----------
def ordered_moves(board, ply, tt_move=None):
    """All legal moves, best-looking first:
       table move > captures (victim first) > promotions > killer moves > quiet moves by history score."""
    k1, k2 = KILLERS[ply]
    hist = HISTORY[board.turn]
    scored = []
    for move in board.legal_moves:
        if move == tt_move:
            s = TT_MOVE                                    # the move the table remembers as best here
        elif board.is_capture(move):
            victim = board.piece_type_at(move.to_square) or chess.PAWN   # en passant
            attacker = board.piece_type_at(move.from_square)
            s = CAPTURE_BASE + 10 * victim - attacker      # most valuable victim, least valuable attacker
        elif move.promotion:
            s = PROMO_BASE + move.promotion
        elif move == k1:
            s = KILLER_1
        elif move == k2:
            s = KILLER_2
        else:
            s = hist[move.from_square * 64 + move.to_square]
        scored.append((s, move))
    scored.sort(key=lambda pair: pair[0], reverse=True)    # key on the score only (Move objects can't be compared)
    return [move for _, move in scored]


def ordered_captures(board):
    # same idea, but ONLY capturing moves (incl. en passant); used by quiescence search
    def key(m):
        victim = board.piece_type_at(m.to_square) or chess.PAWN
        return 10 * victim - board.piece_type_at(m.from_square)
    return sorted(board.generate_legal_captures(), key=key, reverse=True)


def remember_good_quiet_move(board, move, ply, depth):
    """Called when a quiet (non-capture) move caused a beta cutoff."""
    if board.is_capture(move):
        return
    killers = KILLERS[ply]
    if killers[0] != move:
        killers[1] = killers[0]
        killers[0] = move
    HISTORY[board.turn][move.from_square * 64 + move.to_square] += depth * depth


# ---------- transposition-table helpers ----------
# Mate scores are stored as "mate in N moves from THIS position", not "from the root", because
# the same position can be reached at different plies. These two functions convert back and forth.
def score_to_tt(score, ply):
    if score > MATE_BOUND:
        return score + ply
    if score < -MATE_BOUND:
        return score - ply
    return score


def score_from_tt(score, ply):
    if score > MATE_BOUND:
        return score - ply
    if score < -MATE_BOUND:
        return score + ply
    return score


# ---------- search ----------
# FAST_RULES is True when the board is a plain chess.Board (standard rules). Then we may use
# shortcuts that assume standard chess (no legal moves = mate or stalemate). For any other board
# class (e.g. the finals' rule variant) the bot falls back to the original rule-agnostic checks.
FAST_RULES = True
LOW_MATERIAL_PIECES = 10    # tests that need extra work (stalemate at a leaf, insufficient material)
                            # only run when at most this many pieces are on the board
_WARNED = False


def quiesce(board, alpha, beta):
    if time.perf_counter() > DEADLINE:
        raise SearchTimeout
    stand_pat = evaluate(board)          # score if we simply stop capturing here
    if stand_pat >= beta:                # already too good: the parent will never allow this
        return stand_pat
    if stand_pat > alpha:
        alpha = stand_pat
    best = stand_pat
    if not (USE_QPRUNE and FAST_RULES):
        # old behaviour (v10): try every capture, best victim / cheapest attacker first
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

    # --- NEW in v11: same search, but each capture is checked before we push it ---
    enemy = not board.turn
    values = PIECE_VALUES
    scored = []
    for move in board.generate_legal_captures():
        victim = board.piece_type_at(move.to_square) or chess.PAWN      # en passant: empty square, pawn victim
        attacker = board.piece_type_at(move.from_square)
        scored.append((10 * victim - attacker, values[victim], values[attacker], move))
    scored.sort(key=lambda item: item[0], reverse=True)                 # same MVV-LVA order as before

    for _, victim_value, attacker_value, move in scored:
        if move.promotion is None:
            # 1) delta pruning: even winning this piece cannot lift us up to alpha
            if stand_pat + victim_value + DELTA_MARGIN <= alpha:
                continue
            # 2) losing capture: a much bigger piece takes a smaller one that is still defended
            if (victim_value + LOSING_MARGIN < attacker_value
                    and board.attackers_mask(enemy, move.to_square)):
                continue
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


def negamax(board, depth, alpha, beta, ply, allow_null=True):
    # allow_null is False only for the reply to a null move, so we never pass twice in a row
    if time.perf_counter() > DEADLINE:
        raise SearchTimeout

    if FAST_RULES:
        # Cheap tests first. The old code called is_checkmate() and is_game_over() at every node;
        # each one re-did is_check() and started a move generator (about 16% of all the time).
        if board.halfmove_clock >= 4 and board.is_repetition(2):   # a repeat counts as a draw
            return 0
        in_check = board.is_check()
        if in_check and ply < EXTEND_UNTIL_PLY:
            depth += 1                     # check extension: look one move deeper when in check
        few_pieces = board.occupied.bit_count() <= LOW_MATERIAL_PIECES
        if few_pieces and board.is_insufficient_material():
            return 0
        if depth <= 0:
            if in_check:
                # only reachable deeper than EXTEND_UNTIL_PLY (no extension there): just don't miss a mate
                if not any(board.generate_legal_moves()):
                    return -MATE + ply
            elif few_pieces and not any(board.generate_legal_moves()):
                return 0                   # stalemate (only tested when few pieces are left)
            return quiesce(board, alpha, beta)

        # --- transposition table lookup (only here: standard rules, and not at quiescence leaves) ---
        key = hash(board._transposition_key())   # same position (pieces, turn, castling, en passant) = same key
        tt_move = None
        entry = TT.get(key)
        if entry is not None:
            tt_depth, tt_flag, tt_score, tt_move = entry
            if tt_depth >= depth:              # it was searched at least as deeply as we need now
                tt_score = score_from_tt(tt_score, ply)
                if tt_flag == EXACT:
                    return tt_score
                if tt_flag == LOWER and tt_score >= beta:    # "at least X", and X already refutes this line
                    return tt_score
                if tt_flag == UPPER and tt_score <= alpha:   # "at most X", and X is already too low to matter
                    return tt_score

        # --- null-move pruning (v9) ---
        # Conditions (each one protects against a known failure):
        #   allow_null           : no two null moves in a row
        #   not in_check         : passing while in check is illegal (the king would be captured)
        #   depth >= NULL_MIN_DEPTH : too close to the leaves, the saving is not worth the risk
        #   abs(beta) < MATE_BOUND  : do not prune when the window is about forced mates
        #   side to move has a piece other than pawns/king: ZUGZWANG guard. With only pawns and
        #       king, passing can really be BETTER than any move, and the idea breaks down.
        #   evaluate >= beta     : only try it when we already look good enough to cut
        if (USE_NULL_MOVE and allow_null and not in_check and depth >= NULL_MIN_DEPTH
                and abs(beta) < MATE_BOUND
                and board.occupied_co[board.turn] & ~(board.pawns | board.kings)
                and evaluate(board) >= beta):
            reduction = NULL_REDUCTION + (1 if depth >= 6 else 0)   # a bit deeper nodes: reduce more
            board.push(chess.Move.null())                           # "pass": the opponent moves twice
            score = -negamax(board, depth - 1 - reduction, -beta, -beta + 1, ply + 1, False)
            board.pop()
            if score >= beta:                                       # even after passing we are above beta
                # a mate score from a reduced search cannot be trusted, so return beta instead
                return beta if score >= MATE_BOUND else score

        moves = ordered_moves(board, ply, tt_move)  # generated ONCE; an empty list means the game is over
        if not moves:
            return -MATE + ply if in_check else 0   # mated sooner is worse: prefers the FASTEST mate
    else:
        # original rule-agnostic path (used for non-standard boards): no transposition table here,
        # because we cannot be sure the position key captures everything a rule variant cares about.
        # No null-move pruning and no LMR here either: a rule variant may change what they assume.
        key = None
        in_check = False
        if board.is_checkmate():
            return -MATE + ply
        if board.is_game_over():
            return 0
        if board.halfmove_clock >= 4 and board.is_repetition(2):
            return 0
        if ply < EXTEND_UNTIL_PLY and board.is_check():
            depth += 1
        if depth <= 0:
            return quiesce(board, alpha, beta)
        moves = ordered_moves(board, ply)

    best = -MATE
    best_move = None
    original_alpha = alpha                 # remembered so we can tell afterwards what kind of result this is
    moves_searched = 0                     # how many moves of this node we have already searched
    k1, k2 = KILLERS[ply]
    use_lmr = USE_LMR and USE_PVS and FAST_RULES and not in_check and depth >= LMR_MIN_DEPTH
    for move in moves:
        # decide BEFORE pushing whether this is a quiet move (LMR only reduces quiet moves)
        is_quiet = (not board.is_capture(move)) and move.promotion is None
        board.push(move)

        if moves_searched == 0 or not USE_PVS:
            # first move (or PVS switched off): normal full-window search
            score = -negamax(board, depth - 1, -beta, -alpha, ply + 1)
        else:
            # --- NEW in v10: PVS with late-move reductions ---
            reduction = 0
            if (use_lmr and moves_searched >= LMR_MIN_MOVES and is_quiet
                    and move != k1 and move != k2 and not board.is_check()):
                reduction = 1 + (1 if (depth >= 6 and moves_searched >= 8) else 0)
            # 1) null-window search (possibly reduced): "does this move beat alpha at all?"
            score = -negamax(board, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1)
            # 2) if a REDUCED search says yes, do not trust it: same null window, full depth
            if score > alpha and reduction > 0:
                score = -negamax(board, depth - 1, -alpha - 1, -alpha, ply + 1)
            # 3) it really does beat alpha but is not a cutoff: we need its exact score
            if alpha < score < beta:
                score = -negamax(board, depth - 1, -beta, -alpha, ply + 1)

        board.pop()
        moves_searched += 1
        if score > best:
            best = score
            best_move = move
        if best > alpha:
            alpha = best
        if alpha >= beta:
            remember_good_quiet_move(board, move, ply, depth)
            break

    # --- store the result in the transposition table (only reached if the search was not cut by time) ---
    if key is not None:
        if best <= original_alpha:
            flag = UPPER                   # nothing beat alpha: the true value is AT MOST best
        elif best >= beta:
            flag = LOWER                   # cutoff: the true value is AT LEAST best
        else:
            flag = EXACT                   # strictly between alpha and beta: best is the true value
        old = TT.get(key)
        if old is None or depth >= old[0]: # never overwrite a deeper search with a shallower one
            if len(TT) >= TT_MAX_ENTRIES:
                TT.clear()
            TT[key] = (depth, flag, score_to_tt(best, ply), best_move if flag != UPPER else None)
    return best


def get_move(board, time_limit):
    global DEADLINE, FAST_RULES, _WARNED
    DEADLINE = time.perf_counter() + time_limit * TIME_FRACTION

    # fast shortcuts only for the plain chess.Board; any variant board takes the safe path
    FAST_RULES = type(board) is chess.Board
    if not FAST_RULES and not _WARNED:
        print("bot: non-standard board class -> using the slow rule-agnostic path")
        _WARNED = True

    # fresh ordering memory for this move
    for entry in KILLERS:
        entry[0] = entry[1] = None
    HISTORY[0] = [0] * 4096
    HISTORY[1] = [0] * 4096

    start_len = len(board.move_stack)
    moves = ordered_moves(board, 0)
    best_move = moves[0]
    if len(moves) == 1:
        return best_move

    depth_best = None
    try:
        for depth in range(1, MAX_DEPTH + 1):
            alpha, beta = -MATE - 1, MATE + 1
            depth_best = None
            for i, move in enumerate(moves):
                board.push(move)
                if i == 0 or not USE_PVS:
                    score = -negamax(board, depth - 1, -beta, -alpha, 1)
                else:
                    # PVS at the root too: first test with a null window, re-search only if it beats alpha
                    score = -negamax(board, depth - 1, -alpha - 1, -alpha, 1)
                    if score > alpha:
                        score = -negamax(board, depth - 1, -beta, -alpha, 1)
                board.pop()
                if score > alpha:
                    alpha = score
                    depth_best = move
            best_move = depth_best
            moves.remove(best_move)
            moves.insert(0, best_move)
            if alpha > MATE - 100:         # a forced mate is already found: no need to search deeper
                break
    except SearchTimeout:
        while len(board.move_stack) > start_len:
            board.pop()
        # time ran out in the middle of a depth. depth_best is the best move among those
        # already searched at this depth (the previous best move was searched first), so use it.
        if depth_best is not None:
            best_move = depth_best

    return best_move