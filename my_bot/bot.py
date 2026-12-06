import time

import chess

PIECE_VALUES = {
    chess.PAWN: 100, chess.KNIGHT: 300, chess.BISHOP: 320,
    chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0,
}
MATE = 100000


class OutOfTime(Exception):
    pass


def evaluate(board: chess.Board) -> int:
    """Material score from the point of view of the side to move."""
    score = 0
    for piece in board.piece_map().values():
        value = PIECE_VALUES[piece.piece_type]
        score += value if piece.color == board.turn else -value
    return score


def negamax(board, depth, alpha, beta, ply, deadline):
    if time.perf_counter() > deadline:
        raise OutOfTime
    if board.is_game_over():
        if board.is_checkmate():
            return -MATE + ply      # I'm mated; later mates are less bad
        return 0                    # stalemate / draw
    if depth == 0:
        return evaluate(board)

    best = -MATE
    for move in board.legal_moves:
        board.push(move)
        score = -negamax(board, depth - 1, -beta, -alpha, ply + 1, deadline)
        board.pop()
        if score > best:
            best = score
        if best > alpha:
            alpha = best
        if alpha >= beta:           # opponent would never allow this line
            break
    return best


def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    deadline = time.perf_counter() + time_limit * 0.7
    moves = list(board.legal_moves)
    best_move = moves[0]            # always have a legal move ready
    reached = 0

    for depth in range(1, 64):
        try:
            alpha, beta = -MATE - 1, MATE + 1
            iter_best = None
            for move in moves:
                board.push(move)
                score = -negamax(board, depth - 1, -beta, -alpha, 1, deadline)
                board.pop()
                if score > alpha:
                    alpha, iter_best = score, move
        except OutOfTime:
            break                   # discard the unfinished depth
        best_move, reached = iter_best, depth
        moves.remove(iter_best)     # try the best move first next depth
        moves.insert(0, iter_best)
        if abs(alpha) > MATE - 100: # found a forced mate, stop searching
            break

    print(f"depth reached: {reached}")
    return best_move