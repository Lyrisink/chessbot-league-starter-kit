# benchmark.py -- measures how fast and how deep a bot searches.
# Usage:  python benchmark.py                      (tests my_bot/bot.py at 0.25 s)
#         python benchmark.py --bot my_bot/bot_v6.py --time 0.5
#
# It counts calls to negamax() and quiesce() by wrapping them, so it works on any
# bot version that keeps those two function names, with ply as the 5th argument of
# negamax and the root calling negamax(..., ply=1). If you rename them later, update instrument().
# The wrapper adds a little overhead, so compare versions only with this same script.
import argparse
import importlib.util
import os
import random
import sys
import time

import chess

# (Chess960 position id 0-959, number of seeded random plies to play, seed)
OPENINGS = [
    (518, 0, 0), (100, 0, 0), (300, 0, 0), (600, 0, 0), (850, 0, 0),
    (42, 10, 1), (777, 10, 2), (333, 12, 3), (901, 12, 4),
    (205, 14, 5), (666, 14, 6), (480, 16, 7),
]
# A couple of simple endgames (searches go deeper here, which tests a different regime)
ENDGAMES = [
    ("rook endgame", "8/5pk1/6p1/3r4/8/6P1/5PK1/3R4 w - - 0 1"),
    ("K+R+P vs K+P", "4k3/8/4p3/8/3P4/8/4K3/7R w - - 0 1"),
]


def make_positions():
    positions = []
    for pos_id, plies, seed in OPENINGS:
        board = chess.Board.from_chess960_pos(pos_id)
        rng = random.Random(seed)
        for _ in range(plies):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        if board.is_game_over():
            continue
        positions.append((f"960#{pos_id}+{plies}r", board))
    for name, fen in ENDGAMES:
        positions.append((name, chess.Board(fen, chess960=True)))
    return positions


def load_bot(path):
    # a fresh module for every position, so each test starts with clean globals
    spec = importlib.util.spec_from_file_location("bot_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Stats:
    def __init__(self):
        self.nodes = 0          # negamax calls + quiesce calls
        self.finished = {}      # root depth -> number of root moves fully searched at that depth


def instrument(module, stats):
    orig_negamax = module.negamax
    orig_quiesce = module.quiesce

    def negamax(board, depth, alpha, beta, ply, *args, **kwargs):
        stats.nodes += 1
        result = orig_negamax(board, depth, alpha, beta, ply, *args, **kwargs)
        if ply == 1:                       # a root move finished: root depth = depth + 1
            d = depth + 1
            stats.finished[d] = stats.finished.get(d, 0) + 1
        return result

    def quiesce(*args, **kwargs):
        stats.nodes += 1
        return orig_quiesce(*args, **kwargs)

    module.negamax = negamax               # the bot's recursion looks these names up globally,
    module.quiesce = quiesce               # so every inner call goes through the wrappers


def main():
    parser = argparse.ArgumentParser()
    default_bot = "my_bot/bot.py" if os.path.exists("my_bot/bot.py") else "bot.py"
    parser.add_argument("--bot", default=default_bot, help="path to the bot file")
    parser.add_argument("--time", type=float, default=0.25, help="time limit per move (s)")
    args = parser.parse_args()

    positions = make_positions()
    print(f"bot: {args.bot}   time limit: {args.time}s   positions: {len(positions)}\n")
    print(f"{'position':<16}{'move':<8}{'depth':>6}{'nodes':>9}{'nodes/s':>10}{'ms':>7}")
    print("-" * 56)

    total_nodes, total_time, depths, worst_ms = 0, 0.0, [], 0.0
    for name, board in positions:
        module = load_bot(args.bot)
        stats = Stats()
        instrument(module, stats)

        n_legal = board.legal_moves.count()
        start = time.perf_counter()
        move = module.get_move(board.copy(), args.time)
        elapsed = time.perf_counter() - start

        if move not in board.legal_moves:
            print(f"{name:<16}ILLEGAL MOVE {move}  <-- this would lose the game")
            sys.exit(1)

        # completed depth = deepest root depth where every root move was searched
        done = [d for d, c in stats.finished.items() if c >= n_legal]
        depth = max(done) if done else 0
        ms = elapsed * 1000
        print(f"{name:<16}{board.san(move):<8}{depth:>6}{stats.nodes:>9}"
              f"{stats.nodes / elapsed:>10.0f}{ms:>7.0f}")
        total_nodes += stats.nodes
        total_time += elapsed
        depths.append(depth)
        worst_ms = max(worst_ms, ms)

    print("-" * 56)
    print(f"average nodes/s : {total_nodes / total_time:.0f}")
    print(f"average depth   : {sum(depths) / len(depths):.2f}   (min {min(depths)}, max {max(depths)})")
    print(f"slowest move    : {worst_ms:.0f} ms   (limit {args.time * 1000 + 50:.0f} ms incl. tolerance)")
    if worst_ms > args.time * 1000 + 50:
        print("WARNING: a move went over the limit")


if __name__ == "__main__":
    main()