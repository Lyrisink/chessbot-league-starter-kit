import cProfile
import pstats
import sys
import chess

sys.path.insert(0, "my_bot")
import bot

board = chess.Board.from_chess960_pos(518)       # 518 = the normal chess start
for uci in "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d3 f8c5".split():
    board.push_uci(uci)

cProfile.run("bot.get_move(board, 3.0)", "prof.out")
pstats.Stats("prof.out").sort_stats("tottime").print_stats(15)