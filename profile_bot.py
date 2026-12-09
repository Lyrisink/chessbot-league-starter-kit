# profile_bot.py -- shows which functions eat the time during the benchmark searches.
# Usage:  python profile_bot.py                (profiles my_bot/bot.py at 0.25 s)
#         python profile_bot.py --bot my_bot/bot_v7.py
import argparse
import cProfile
import os
import pstats

from benchmark import make_positions, load_bot


def main():
    parser = argparse.ArgumentParser()
    default_bot = "my_bot/bot.py" if os.path.exists("my_bot/bot.py") else "bot.py"
    parser.add_argument("--bot", default=default_bot, help="path to the bot file")
    parser.add_argument("--time", type=float, default=0.25, help="time limit per move (s)")
    args = parser.parse_args()

    positions = make_positions()
    module = load_bot(args.bot)

    profiler = cProfile.Profile()
    profiler.enable()
    for name, board in positions:
        module.get_move(board.copy(), args.time)
    profiler.disable()

    # tottime = time spent inside the function itself (not in the functions it calls)
    pstats.Stats(profiler).sort_stats("tottime").print_stats(18)


if __name__ == "__main__":
    main()