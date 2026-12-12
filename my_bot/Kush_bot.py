"""Phase 3 Chess960 bot: evaluation, bounded search, and a reliable legal fallback."""

import time

import chess


PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}
WIN_SCORE = 100_000
CENTER_MASK = sum(chess.BB_SQUARES[sq] for sq in (chess.D4, chess.E4, chess.D5, chess.E5))
MOBILITY_WEIGHT = {
    chess.PAWN: 1,
    chess.KNIGHT: 4,
    chess.BISHOP: 3,
    chess.ROOK: 2,
    chess.QUEEN: 1,
    chess.KING: 1,
}


def _center_score(square: chess.Square) -> int:
    file_index = chess.square_file(square)
    rank_index = chess.square_rank(square)
    return 14 - abs(2 * file_index - 7) - abs(2 * rank_index - 7)


def _build_piece_square_tables():
    """Build compact, rank-mirrored middlegame/endgame piece-square tables."""
    middlegame = {piece_type: [0] * 64 for piece_type in PIECE_VALUES}
    endgame = {piece_type: [0] * 64 for piece_type in PIECE_VALUES}
    pawn_advance = (0, 4, 10, 18, 30, 48, 72, 0)

    for square in chess.SQUARES:
        rank_index = chess.square_rank(square)
        center = _center_score(square)
        middlegame[chess.PAWN][square] = pawn_advance[rank_index] + center
        endgame[chess.PAWN][square] = pawn_advance[rank_index] + center * 2
        middlegame[chess.KNIGHT][square] = center * 8
        endgame[chess.KNIGHT][square] = center * 7
        middlegame[chess.BISHOP][square] = center * 4
        endgame[chess.BISHOP][square] = center * 4
        middlegame[chess.ROOK][square] = (18 if rank_index == 6 else 0) + center
        endgame[chess.ROOK][square] = (12 if rank_index == 6 else 0) + center * 2
        middlegame[chess.QUEEN][square] = center * 2
        endgame[chess.QUEEN][square] = center * 3
        middlegame[chess.KING][square] = -center * 4
        endgame[chess.KING][square] = center * 7

    return middlegame, endgame


PST_MIDDLEGAME, PST_ENDGAME = _build_piece_square_tables()


def _pawn_structure(board: chess.Board, color: chess.Color) -> int:
    pawns = list(board.pieces(chess.PAWN, color))
    enemy_pawns = set(board.pieces(chess.PAWN, not color))
    file_counts = [0] * 8
    for square in pawns:
        file_counts[chess.square_file(square)] += 1

    score = -13 * sum(max(0, count - 1) for count in file_counts)
    for square in pawns:
        file_index = chess.square_file(square)
        rank_index = chess.square_rank(square)
        if not any(file_counts[f] for f in (file_index - 1, file_index + 1) if 0 <= f < 8):
            score -= 10

        relative_rank = rank_index if color == chess.WHITE else 7 - rank_index
        blocked = False
        for enemy_square in enemy_pawns:
            enemy_file = chess.square_file(enemy_square)
            enemy_rank = chess.square_rank(enemy_square)
            enemy_relative_rank = enemy_rank if color == chess.WHITE else 7 - enemy_rank
            if abs(enemy_file - file_index) <= 1 and enemy_relative_rank > relative_rank:
                blocked = True
                break
        if not blocked:
            score += 8 + relative_rank * 7

    return score


def _king_safety(board: chess.Board, color: chess.Color, middlegame_weight: int) -> int:
    king_square = board.king(color)
    if king_square is None:
        return 0

    sign = 1 if color == chess.WHITE else -1
    enemy = not color
    zone = chess.BB_KING_ATTACKS[king_square] | chess.BB_SQUARES[king_square]
    pressure = 0
    while zone:
        square = next(chess.scan_forward(zone))
        zone &= zone - 1
        pressure += board.attackers_mask(enemy, square).bit_count()

    king_file = chess.square_file(king_square)
    king_rank = chess.square_rank(king_square)
    forward = 1 if color == chess.WHITE else -1
    shelter = 0
    friendly_pawns = board.pieces(chess.PAWN, color)
    for file_index in range(max(0, king_file - 1), min(7, king_file + 1) + 1):
        for distance in (1, 2):
            rank_index = king_rank + forward * distance
            if 0 <= rank_index < 8 and chess.square(file_index, rank_index) in friendly_pawns:
                shelter += 1

    middlegame_score = shelter * 7 - pressure * 10
    endgame_score = _center_score(king_square) * 5
    return sign * ((middlegame_score * middlegame_weight
                    + endgame_score * (256 - middlegame_weight)) // 256)


def evaluate(board: chess.Board) -> int:
    """Evaluate from the side-to-move's perspective, in approximate centipawns."""
    pieces = board.piece_map()
    non_pawn_material = sum(
        PIECE_VALUES[piece.piece_type]
        for piece in pieces.values()
        if piece.piece_type not in (chess.PAWN, chess.KING)
    )
    middlegame_weight = min(256, non_pawn_material * 256 // 4_100)
    white_score = 0

    for square, piece in pieces.items():
        color = piece.color
        sign = 1 if color == chess.WHITE else -1
        relative_square = square if color == chess.WHITE else chess.square_mirror(square)
        pst = (PST_MIDDLEGAME[piece.piece_type][relative_square] * middlegame_weight
               + PST_ENDGAME[piece.piece_type][relative_square] * (256 - middlegame_weight)) // 256
        white_score += sign * (PIECE_VALUES[piece.piece_type] + pst)

        own_occupancy = board.occupied_co[color]
        attacks = board.attacks_mask(square)
        mobility = (attacks & ~own_occupancy).bit_count()
        center_control = (attacks & CENTER_MASK).bit_count()
        white_score += sign * (mobility * MOBILITY_WEIGHT[piece.piece_type] + center_control * 3)

        if piece.piece_type == chess.ROOK:
            file_index = chess.square_file(square)
            own_pawns_on_file = any(chess.square_file(p) == file_index
                                    for p in board.pieces(chess.PAWN, color))
            enemy_pawns_on_file = any(chess.square_file(p) == file_index
                                      for p in board.pieces(chess.PAWN, not color))
            if not own_pawns_on_file:
                white_score += sign * (6 if enemy_pawns_on_file else 14)

    white_score += _pawn_structure(board, chess.WHITE)
    white_score -= _pawn_structure(board, chess.BLACK)
    white_score += _king_safety(board, chess.WHITE, middlegame_weight)
    white_score += _king_safety(board, chess.BLACK, middlegame_weight)

    if board.is_check():
        white_score += -22 if board.turn == chess.WHITE else 22

    return white_score if board.turn == chess.WHITE else -white_score


INFINITY = 1_000_000
MATE_SCORE = 100_000
MAX_Q_PLY = 10
TIME_FRACTION = 0.70
MAX_GAME_PLIES = 200
MAX_SEARCH_PLY = 128

HASH_MASK = (1 << 64) - 1

_SEARCH_DEADLINE = 0.0
_NODES = 0
_Q_NODES = 0
_KILLERS = [[None, None] for _ in range(MAX_SEARCH_PLY)]
_HISTORY = [0] * (2 * 64 * 64)
_PREVIOUS_PV = {}
_ITERATION_PV = {}
_REP_COUNTS = {}
_REP_DIGEST = 0
_REP_STACK = []
LAST_SEARCH_STATS = {
    "depth": 0, "nodes": 0, "qnodes": 0, "elapsed": 0.0, "move": None,
}


class _SearchTimeout(Exception):
    """Raised internally to abandon an incomplete iteration safely."""


def _check_time() -> None:
    if time.perf_counter() >= _SEARCH_DEADLINE:
        raise _SearchTimeout


def _position_hash(board: chess.Board) -> int:
    """Hash python-chess's full position key, including legal EP and clean castling rights."""
    state = board._transposition_key()
    return hash((state, board.chess960, type(board).__module__, type(board).__qualname__)) & HASH_MASK


def _mix64(value: int) -> int:
    value &= HASH_MASK
    value ^= value >> 30
    value = (value * 0xBF58476D1CE4E5B9) & HASH_MASK
    value ^= value >> 27
    value = (value * 0x94D049BB133111EB) & HASH_MASK
    return (value ^ (value >> 31)) & HASH_MASK


def _rep_token(position_hash: int, count: int) -> int:
    return _mix64(position_hash ^ _mix64(count * 0x9E3779B97F4A7C15))


def _rep_add(position_hash: int) -> None:
    global _REP_DIGEST
    old_count = _REP_COUNTS.get(position_hash, 0)
    if old_count:
        _REP_DIGEST ^= _rep_token(position_hash, old_count)
    new_count = old_count + 1
    _REP_COUNTS[position_hash] = new_count
    _REP_DIGEST ^= _rep_token(position_hash, new_count)


def _rep_remove(position_hash: int) -> None:
    global _REP_DIGEST
    old_count = _REP_COUNTS[position_hash]
    _REP_DIGEST ^= _rep_token(position_hash, old_count)
    if old_count == 1:
        del _REP_COUNTS[position_hash]
    else:
        _REP_COUNTS[position_hash] = old_count - 1
        _REP_DIGEST ^= _rep_token(position_hash, old_count - 1)


def _reset_repetition_context(board: chess.Board) -> None:
    """Seed counts only since the last irreversible move, as repetition rules do."""
    global _REP_COUNTS, _REP_DIGEST, _REP_STACK
    _REP_COUNTS = {}
    _REP_DIGEST = 0
    _REP_STACK = []
    history_board = board.root()
    _rep_add(_position_hash(history_board))
    for move in board.move_stack:
        if history_board.is_irreversible(move):
            _REP_COUNTS = {}
            _REP_DIGEST = 0
        history_board.push(move)
        _rep_add(_position_hash(history_board))


def _search_position_key(board: chess.Board) -> int:
    """Key PV hints by position, 50-move clock, and distance to the 200-ply draw."""
    value = _position_hash(board)
    value ^= _mix64(board.halfmove_clock * 0xD6E8FEB86659FD93)
    value ^= _mix64(board.ply() * 0xA0761D6478BD642F)
    return _mix64(value)


def _pv_key(board: chess.Board) -> int:
    return _mix64(_search_position_key(board) ^ _REP_DIGEST)


def _push_search_move(board: chess.Board, move: chess.Move) -> None:
    global _REP_COUNTS, _REP_DIGEST
    irreversible = board.is_irreversible(move)
    _REP_STACK.append((_REP_COUNTS, _REP_DIGEST) if irreversible else None)
    if irreversible:
        _REP_COUNTS = {}
        _REP_DIGEST = 0
    board.push(move)
    _rep_add(_position_hash(board))


def _pop_search_move(board: chess.Board) -> None:
    global _REP_COUNTS, _REP_DIGEST
    _rep_remove(_position_hash(board))
    board.pop()
    previous_context = _REP_STACK.pop()
    if previous_context is not None:
        _REP_COUNTS, _REP_DIGEST = previous_context


def _terminal_score(board: chess.Board, legal_moves, ply: int):
    """Return a side-to-move score for a terminal position, or None."""
    if board.is_variant_end():
        outcome = board.outcome()
        if outcome is None or outcome.winner is None:
            return 0
        return MATE_SCORE - ply if outcome.winner == board.turn else -MATE_SCORE + ply

    if not legal_moves:
        return -MATE_SCORE + ply if board.is_check() else 0
    if board.is_insufficient_material():
        return 0
    if board.is_fifty_moves() or board.ply() >= MAX_GAME_PLIES:
        return 0
    if board.halfmove_clock >= 8 and board.is_repetition(3):
        return 0
    return None


def _move_order_score(board: chess.Board, move: chess.Move, ply: int,
                      pv_move=None) -> int:
    if move == pv_move:
        return 2_000_000
    if move.drop:
        return 120_000 + PIECE_VALUES[move.drop] // 10

    attacker = board.piece_at(move.from_square)
    attacker_value = PIECE_VALUES[attacker.piece_type] if attacker else 0
    if move.promotion:
        promotion_value = PIECE_VALUES[move.promotion]
        if board.is_capture(move):
            victim = board.piece_at(move.to_square)
            victim_value = PIECE_VALUES[victim.piece_type] if victim else PIECE_VALUES[chess.PAWN]
            return 1_600_000 + victim_value * 16 - attacker_value + promotion_value
        return 1_500_000 + promotion_value

    if board.is_capture(move):
        victim = board.piece_at(move.to_square)
        victim_value = PIECE_VALUES[victim.piece_type] if victim else PIECE_VALUES[chess.PAWN]
        score = victim_value * 16 - attacker_value
        if victim_value >= attacker_value:
            return 1_500_000 + score
        return -50_000 + score

    if ply < MAX_SEARCH_PLY:
        killers = _KILLERS[ply]
        if move == killers[0]:
            return 1_300_000
        if move == killers[1]:
            return 1_290_000

    color_index = 0 if board.turn == chess.WHITE else 1
    history_index = color_index * 4096 + move.from_square * 64 + move.to_square
    return 100_000 + _HISTORY[history_index]


def _ordered_moves(board: chess.Board, moves, ply: int = 0, pv_move=None):
    return sorted(moves,
                  key=lambda move: _move_order_score(board, move, ply, pv_move),
                  reverse=True)


def _record_quiet_cutoff(board: chess.Board, move: chess.Move, depth: int, ply: int) -> None:
    if board.is_capture(move) or move.promotion or move.drop:
        return
    if ply < MAX_SEARCH_PLY:
        killers = _KILLERS[ply]
        if move != killers[0]:
            killers[1] = killers[0]
            killers[0] = move
    color_index = 0 if board.turn == chess.WHITE else 1
    history_index = color_index * 4096 + move.from_square * 64 + move.to_square
    _HISTORY[history_index] = min(100_000, _HISTORY[history_index] + depth * depth)


def _quiescence(board: chess.Board, alpha: int, beta: int, ply: int, qply: int,
                legal_moves=None) -> int:
    global _Q_NODES
    _check_time()
    _Q_NODES += 1
    if legal_moves is None:
        legal_moves = list(board.legal_moves)

    terminal = _terminal_score(board, legal_moves, ply)
    if terminal is not None:
        return terminal

    in_check = board.is_check()
    if not in_check and qply >= MAX_Q_PLY:
        return evaluate(board)

    if in_check:
        best = -INFINITY
        candidates = _ordered_moves(board, legal_moves, ply)
    else:
        stand_pat = evaluate(board)
        _check_time()
        if stand_pat >= beta:
            return stand_pat
        best = stand_pat
        if stand_pat > alpha:
            alpha = stand_pat
        candidates = [move for move in legal_moves
                      if move.promotion or board.is_capture(move)]
        if not candidates:
            return best
        candidates = _ordered_moves(board, candidates, ply)

    for move in candidates:
        _check_time()
        _push_search_move(board, move)
        try:
            score = -_quiescence(board, -beta, -alpha, ply + 1, qply + 1)
        finally:
            _pop_search_move(board)
        if score > best:
            best = score
        if score > alpha:
            alpha = score
        if alpha >= beta:
            break
    return best


def _negamax(board: chess.Board, depth: int, alpha: int, beta: int, ply: int) -> int:
    global _NODES
    _check_time()
    _NODES += 1

    legal_moves = list(board.legal_moves)
    terminal = _terminal_score(board, legal_moves, ply)
    if terminal is not None:
        return terminal
    if depth <= 0:
        return _quiescence(board, alpha, beta, ply, 0, legal_moves)

    pv_move = _PREVIOUS_PV.get(_pv_key(board))
    best = -INFINITY
    best_move = None
    if pv_move not in legal_moves:
        pv_move = None
    for move in _ordered_moves(board, legal_moves, ply, pv_move):
        _check_time()
        _push_search_move(board, move)
        try:
            score = -_negamax(board, depth - 1, -beta, -alpha, ply + 1)
        finally:
            _pop_search_move(board)
        if score > best:
            best = score
            best_move = move
        if score > alpha:
            alpha = score
        if alpha >= beta:
            break

    if best_move is not None:
        _ITERATION_PV[_pv_key(board)] = best_move
    if best_move is not None and alpha >= beta:
        _record_quiet_cutoff(board, best_move, depth, ply)
    return best


def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    """Iteratively deepen negamax search while retaining a legal fallback."""
    global _SEARCH_DEADLINE, _NODES, _Q_NODES, LAST_SEARCH_STATS
    global _KILLERS, _HISTORY, _PREVIOUS_PV, _ITERATION_PV
    start = time.perf_counter()
    legal_moves = list(board.legal_moves)
    if not legal_moves:
        raise ValueError("get_move was called in a position with no legal moves")

    _reset_repetition_context(board)
    _KILLERS = [[None, None] for _ in range(MAX_SEARCH_PLY)]
    _HISTORY = [0] * (2 * 64 * 64)
    _PREVIOUS_PV = {}
    _ITERATION_PV = {}
    best_move = legal_moves[0]
    completed_depth = 0
    _NODES = 0
    _Q_NODES = 0
    _SEARCH_DEADLINE = start + max(0.0, time_limit * TIME_FRACTION)

    try:
        for depth in range(1, 64):
            _check_time()
            iteration_best = best_move
            iteration_score = -INFINITY
            alpha = -INFINITY
            beta = INFINITY

            root_pv_move = _PREVIOUS_PV.get(_pv_key(board))
            if root_pv_move not in legal_moves:
                root_pv_move = None

            for move in _ordered_moves(board, legal_moves, 0, root_pv_move):
                _check_time()
                _push_search_move(board, move)
                try:
                    score = -_negamax(board, depth - 1, -beta, -alpha, 1)
                finally:
                    _pop_search_move(board)
                if score > iteration_score:
                    iteration_score = score
                    iteration_best = move
                if score > alpha:
                    alpha = score

            best_move = iteration_best
            completed_depth = depth
            _ITERATION_PV[_pv_key(board)] = iteration_best
            _PREVIOUS_PV = _ITERATION_PV
            _ITERATION_PV = {}
            if iteration_score >= MATE_SCORE - depth:
                break
    except _SearchTimeout:
        pass
    finally:
        LAST_SEARCH_STATS = {
            "depth": completed_depth,
            "nodes": _NODES,
            "qnodes": _Q_NODES,
            "elapsed": time.perf_counter() - start,
            "move": best_move.uci(),
        }

    return best_move
