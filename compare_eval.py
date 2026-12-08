import random
import sys
import chess

sys.path.insert(0, "my_bot")
import bot_v4_quiesce as old
import bot as new

random.seed(1)
checked = 0
for _ in range(30):
    board = chess.Board.from_chess960_pos(random.randrange(960))
    for _ply in range(80):
        moves = list(board.legal_moves)
        if not moves:
            break
        board.push(random.choice(moves))
        assert old.evaluate(board) == new.evaluate(board), board.fen()
        checked += 1
print("all equal,", checked, "positions checked")