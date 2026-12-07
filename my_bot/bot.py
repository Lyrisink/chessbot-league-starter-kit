import time                      # NEW: for the clock
import chess

PIECE_VALUES = {
    chess.PAWN: 100, chess.KNIGHT: 300, chess.BISHOP: 320,
    chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0,
}
MATE = 100000
MAX_DEPTH = 50          # CHANGED: replaces DEPTH. Just a ceiling; the clock decides in practice
TIME_FRACTION = 0.7     # NEW: use 70% of the allowed time, keep the rest as safety margin
DEADLINE = 0.0          # NEW: set at the start of every get_move


class SearchTimeout(Exception):     # NEW: a custom "alarm" we raise when time is up
    pass


def evaluate(board: chess.Board) -> int:
    score = 0
    for piece in board.piece_map().values():
        value = PIECE_VALUES[piece.piece_type]
        score += value if piece.color == board.turn else -value
    return score


def move_score(board, move):
    if board.is_capture(move):
        victim = board.piece_type_at(move.to_square) or chess.PAWN   # en passant
        attacker = board.piece_type_at(move.from_square)
        return PIECE_VALUES[victim] - PIECE_VALUES[attacker]
    return 0


def ordered_moves(board):
    return sorted(board.legal_moves, key=lambda m: move_score(board, m), reverse=True)


def negamax(board, depth, alpha, beta):
    if time.perf_counter() > DEADLINE:      # NEW: out of time? abandon the whole search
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
    global DEADLINE                                         # NEW: we assign it, so Python needs this
    DEADLINE = time.perf_counter() + time_limit * TIME_FRACTION

    start_len = len(board.move_stack)                       # NEW: remember where the board started
    moves = ordered_moves(board)
    best_move = moves[0]                                    # safety net: never return None
    if len(moves) == 1:                                     # NEW: forced move, no need to think
        return best_move

    depth_done = 0
    try:
        for depth in range(1, MAX_DEPTH + 1):               # NEW: iterative deepening loop
            alpha, beta = -MATE - 1, MATE + 1
            depth_best = None
            for move in moves:
                board.push(move)
                score = -negamax(board, depth - 1, -beta, -alpha)
                board.pop()
                if score > alpha:
                    alpha = score
                    depth_best = move
            # only reached if this depth finished completely
            best_move = depth_best                          # NEW: commit the result
            depth_done = depth
            moves.remove(best_move)                         # NEW: search the best move first
            moves.insert(0, best_move)                      #      at the next depth
    except SearchTimeout:                                   # NEW: time ran out mid-depth
        while len(board.move_stack) > start_len:            # undo any half-played moves
            board.pop()

    print("depth reached:", depth_done)                     # NEW: debug, remove later
    return best_move