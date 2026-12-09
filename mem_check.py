# mem_check.py -- self-play in ONE process so the transposition table fills up; reports memory.
# Usage:  python mem_check.py            (checks my_bot/bot.py)
import argparse
import os
import random
import tracemalloc

import chess

from benchmark import load_bot


def main():
    parser = argparse.ArgumentParser()
    default_bot = "my_bot/bot.py" if os.path.exists("my_bot/bot.py") else "bot.py"
    parser.add_argument("--bot", default=default_bot, help="path to the bot file")
    args = parser.parse_args()

    module = load_bot(args.bot)
    if not hasattr(module, "TT"):
        print("this bot has no TT yet")
        return

    rng = random.Random(1)
    tracemalloc.start()
    board = chess.Board.from_chess960_pos(518)
    for ply in range(150):
        if board.is_game_over():
            board = chess.Board.from_chess960_pos(rng.randrange(960))
        board.push(module.get_move(board.copy(), 0.25))
        if ply % 10 == 9:
            current, peak = tracemalloc.get_traced_memory()
            print(f"ply {ply + 1:>3}: TT entries {len(module.TT):>6}   "
                  f"now {current / 1e6:6.1f} MB   peak {peak / 1e6:6.1f} MB")
    print("\nAdd roughly 50 MB for Python + python-chess. The total must stay far below 256 MB.")


if __name__ == "__main__":
    main()