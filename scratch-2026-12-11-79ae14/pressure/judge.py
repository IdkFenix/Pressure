"""Judging tools.

  python judge.py --fen "<FEN>"            show what Pressure considers in one position
  python judge.py --selfplay 2             play Pressure against itself, save games with notes
  python judge.py --selfplay 2 --white-rating 1900 --black-rating 1200 --aggression 90
"""
import argparse
import datetime
import os

import chess
import chess.pgn

from brain import HERE, Brain, describe


def show_position(brain, fen):
    board = chess.Board(fen)
    pick, rows = brain.choose(board)
    print(board, "\n")
    for r in sorted(rows, key=lambda r: -r["chance"]):
        print((">> " if r is pick else "   ") + describe(board, r))


def selfplay(args):
    path = os.path.join(HERE, "selfplay.pgn")
    white, black = Brain(), Brain()
    for brain, rating in ((white, args.white_rating), (black, args.black_rating)):
        brain.settings.update(Rating=rating, Aggression=args.aggression, Sloppiness=args.sloppiness)
    try:
        for n in range(1, args.selfplay + 1):
            board = chess.Board()
            game = chess.pgn.Game()
            game.headers.update(Event="Pressure self-play", Date=f"{datetime.date.today():%Y.%m.%d}",
                                White=f"Pressure {args.white_rating}", Black=f"Pressure {args.black_rating}",
                                Round=str(n))
            node = game
            while not board.is_game_over(claim_draw=True) and board.fullmove_number <= args.max_moves:
                brain = white if board.turn == chess.WHITE else black
                pick, rows = brain.choose(board)
                others = "; ".join(describe(board, r) for r in sorted(rows, key=lambda r: -r["chance"])
                                   if r is not pick)
                note = f"{describe(board, pick)} | also: {others}"
                node = node.add_variation(pick["move"], comment=note)
                board.push(pick["move"])
            game.headers["Result"] = board.result(claim_draw=True)
            with open(path, "a", encoding="utf-8") as f:
                print(game, file=f, end="\n\n")
            print(f"Game {n}: {game.headers['Result']} in {board.fullmove_number} moves -> {path}")
    finally:
        white.close()
        black.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fen")
    ap.add_argument("--selfplay", type=int, default=0)
    ap.add_argument("--white-rating", type=int, default=1500)
    ap.add_argument("--black-rating", type=int, default=1500)
    ap.add_argument("--aggression", type=int, default=60)
    ap.add_argument("--sloppiness", type=int, default=40)
    ap.add_argument("--max-moves", type=int, default=120)
    args = ap.parse_args()
    if args.selfplay:
        selfplay(args)
    else:
        brain = Brain()
        try:
            show_position(brain, args.fen or chess.STARTING_FEN)
        finally:
            brain.close()


if __name__ == "__main__":
    main()
