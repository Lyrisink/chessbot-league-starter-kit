# Chessbot League bot -- v6: development bonus + king pawn-shield
# (search: iterative deepening + negamax/alpha-beta + quiescence, timer, repetition-aware)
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
TIME_FRACTION = 0.7
DEADLINE = 0.0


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
def move_score(board, move):
    if board.is_capture(move):
        victim = board.piece_type_at(move.to_square) or chess.PAWN   # en passant
        attacker = board.piece_type_at(move.from_square)
        # piece types are numbers 1..6 (pawn..king): the x10 makes the victim
        # always matter more than the attacker (most valuable victim, least valuable attacker)
        return 10 * victim - attacker
    return 0


def ordered_moves(board):
    return sorted(board.legal_moves, key=lambda m: move_score(board, m), reverse=True)


def ordered_captures(board):
    # same idea as ordered_moves, but ONLY capturing moves (incl. en passant)
    return sorted(board.generate_legal_captures(),
                  key=lambda m: move_score(board, m), reverse=True)


# ---------- search ----------
def quiesce(board, alpha, beta):
    if time.perf_counter() > DEADLINE:
        raise SearchTimeout
    stand_pat = evaluate(board)          # score if we simply stop capturing here
    if stand_pat >= beta:                # already too good: the parent will never allow this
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


def negamax(board, depth, alpha, beta):
    if time.perf_counter() > DEADLINE:
        raise SearchTimeout
    if board.is_checkmate():
        return -MATE
    if board.is_game_over():
        return 0
    if board.halfmove_clock >= 4 and board.is_repetition(2):   # a repeat counts as a draw
        return 0
    if depth == 0:
        return quiesce(board, alpha, beta)
    best = -MATE
    for move in ordered_moves(board):
        board.push(move)
        score = -negamax(board, depth - 1, -beta, -alpha)
        board.pop()
        if score > best:
            best = score
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best


def get_move(board, time_limit):
    global DEADLINE
    DEADLINE = time.perf_counter() + time_limit * TIME_FRACTION

    start_len = len(board.move_stack)
    moves = ordered_moves(board)
    best_move = moves[0]
    if len(moves) == 1:
        return best_move

    depth_done = 0
    try:
        for depth in range(1, MAX_DEPTH + 1):
            alpha, beta = -MATE - 1, MATE + 1
            depth_best = None
            for move in moves:
                board.push(move)
                score = -negamax(board, depth - 1, -beta, -alpha)
                board.pop()
                if score > alpha:
                    alpha = score
                    depth_best = move
            best_move = depth_best
            depth_done = depth
            moves.remove(best_move)
            moves.insert(0, best_move)
    except SearchTimeout:
        while len(board.move_stack) > start_len:
            board.pop()

    print("depth reached:", depth_done)
    return best_move