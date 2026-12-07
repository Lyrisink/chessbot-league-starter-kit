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


# ---------- piece-square tables ----------
# Each table is 64 numbers, written as an 8x8 grid so it looks like a board.
# Written from WHITE's side: the top row is rank 8, the bottom row is rank 1.
# The number is a bonus (+) or penalty (-) for a piece standing on that square.

PAWN_BONUS = [
     0,  0,  0,  0,  0,  0,  0,  0,     # rank 8 (pawns never stand here)
    50, 50, 50, 50, 50, 50, 50, 50,     # rank 7: about to promote
    25, 25, 25, 30, 30, 25, 25, 25,     # rank 6
    10, 10, 15, 25, 25, 15, 10, 10,     # rank 5
     5,  5, 10, 20, 20, 10,  5,  5,     # rank 4
     2,  3,  5, 10, 10,  5,  3,  2,     # rank 3
     0,  0,  0, -5, -5,  0,  0,  0,     # rank 2: nudge d/e pawns to move
     0,  0,  0,  0,  0,  0,  0,  0,     # rank 1 (pawns never stand here)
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
     12, 12, 12, 12, 12, 12, 12, 12,    # rank 7: rooks love the 7th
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
     10, 15, 15, -5, -5,  5, 20, 10,    # c1 and g1 are where castling puts the king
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
# Full starting position = 2 knights + 2 bishops + 2 rooks + 1 queen per side = 24 in total.
PHASE_WEIGHT = {
    chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 1,
    chess.ROOK: 2, chess.QUEEN: 4, chess.KING: 0,
}


def build_tables():
    """Runs ONCE when the file is loaded. Builds material + position lookup lists."""
    white, black = {}, {}
    for piece_type, bonus in BONUS_TABLES.items():
        value = PIECE_VALUES[piece_type]
        # python-chess numbers squares a1=0 ... h1=7, a2=8 ... h8=63 (rank 1 first).
        # Our tables are written rank 8 first, so a white piece flips the row: sq ^ 56.
        white[piece_type] = [value + bonus[sq ^ 56] for sq in range(64)]
        # A black piece sees the board upside down, so its table needs no flip.
        black[piece_type] = [value + bonus[sq] for sq in range(64)]
    return white, black


WHITE_TABLE, BLACK_TABLE = build_tables()


def evaluate(board: chess.Board) -> int:
    score = 0            # counted from WHITE's point of view first
    phase = 0            # how many "phase points" of non-pawn material are left
    white_king = None
    black_king = None

    for sq, piece in board.piece_map().items():
        piece_type = piece.piece_type
        if piece_type == chess.KING:
            if piece.color == chess.WHITE:
                white_king = sq
            else:
                black_king = sq
            continue
        phase += PHASE_WEIGHT[piece_type]
        if piece.color == chess.WHITE:
            score += WHITE_TABLE[piece_type][sq]
        else:
            score -= BLACK_TABLE[piece_type][sq]

    if phase > 24:       # promotions can push the count above the starting 24
        phase = 24

    # Blend the two king tables: phase 24 = pure middlegame, phase 0 = pure endgame.
    if white_king is not None:
        i = white_king ^ 56
        score += (KING_MIDDLEGAME[i] * phase + KING_ENDGAME[i] * (24 - phase)) // 24
    if black_king is not None:
        i = black_king
        score -= (KING_MIDDLEGAME[i] * phase + KING_ENDGAME[i] * (24 - phase)) // 24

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


# ---------- search ----------
def negamax(board, depth, alpha, beta):
    if time.perf_counter() > DEADLINE:
        raise SearchTimeout
    if board.is_checkmate():
        return -MATE
    if board.is_game_over():
        return 0
    if depth == 0:
        return evaluate(board)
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