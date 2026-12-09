# fixed_depth.py -- how many nodes (and seconds) does each bot need to finish a FIXED depth?
# Usage:  python fixed_depth.py my_bot/bot_v7.py my_bot/bot.py --depth 4
# The first bot is the reference; later bots are compared against it.
import argparse
import os
import time

from benchmark import make_positions, load_bot, Stats, instrument


def run(path, board, depth):
    module = load_bot(path)
    module.MAX_DEPTH = depth              # get_move stops after this many iterations
    stats = Stats()
    instrument(module, stats)
    start = time.perf_counter()
    move = module.get_move(board.copy(), 1000.0)   # huge time limit: depth is the only limit
    return board.san(move), stats.nodes, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bots", nargs="+", help="bot files to compare (first = reference)")
    parser.add_argument("--depth", type=int, default=4)
    args = parser.parse_args()

    names = [os.path.basename(p) for p in args.bots]
    positions = make_positions()
    print(f"fixed depth {args.depth}\n")
    print(f"{'position':<16}" + "".join(f"{n[:16]:>28}" for n in names))
    print(f"{'':<16}" + f"{'move':>10}{'nodes':>9}{'secs':>9}" * len(names))
    print("-" * (16 + 28 * len(names)))

    totals = [[0, 0.0] for _ in names]
    for name, board in positions:
        row = f"{name:<16}"
        for i, path in enumerate(args.bots):
            move, nodes, secs = run(path, board, args.depth)
            row += f"{move:>10}{nodes:>9}{secs:>9.2f}"
            totals[i][0] += nodes
            totals[i][1] += secs
        print(row)

    print("-" * (16 + 28 * len(names)))
    for i, n in enumerate(names):
        nodes, secs = totals[i]
        print(f"{n:<22} total nodes {nodes:>8}   total secs {secs:>7.1f}   "
              f"nodes vs first bot: {100.0 * nodes / totals[0][0]:.0f}%   "
              f"time vs first bot: {100.0 * secs / totals[0][1]:.0f}%")


if __name__ == "__main__":
    main()