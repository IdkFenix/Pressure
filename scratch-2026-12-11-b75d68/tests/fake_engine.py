"""Tiny stand-in UCI engine for testing: plays the capture that wins the most material,
otherwise the first legal move."""
import sys
import chess

VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
board = chess.Board()
for line in sys.stdin:
    cmd = line.split()
    if not cmd:
        continue
    if cmd[0] == "uci":
        print("id name FakeEngine\nuciok", flush=True)
    elif cmd[0] == "isready":
        print("readyok", flush=True)
    elif cmd[0] == "position":
        fen = " ".join(cmd[2:8]) if cmd[1] == "fen" else chess.STARTING_FEN
        board = chess.Board(fen)
    elif cmd[0] == "go":
        moves = list(board.legal_moves)
        best = max(moves, key=lambda m: VALUE[board.piece_type_at(m.to_square)]
                   if board.is_capture(m) and board.piece_type_at(m.to_square) else 0)
        print(f"info depth 1 score cp 0 pv {best.uci()}", flush=True)
        print(f"bestmove {best.uci()}", flush=True)
    elif cmd[0] == "quit":
        break
