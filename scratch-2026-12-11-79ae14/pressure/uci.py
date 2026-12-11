"""UCI front end: lets chess programs (Arena, Cute Chess, En Croissant...) use Pressure
like any other engine. Every decision is also written to decisions.log for judging."""
import datetime
import os
import sys

import chess

from brain import HERE, Brain, describe

OPTIONS = [("Rating", 800, 2400), ("Aggression", 0, 100), ("Sloppiness", 0, 100), ("ThinkMs", 20, 5000)]


def out(text):
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def parse_position(parts):
    if "startpos" in parts:
        board = chess.Board()
    else:
        i = parts.index("fen")
        board = chess.Board(" ".join(parts[i + 1:i + 7]))
    if "moves" in parts:
        for uci in parts[parts.index("moves") + 1:]:
            board.push_uci(uci)
    return board


def think_time(parts, board, default_ms):
    """Per-search time: the ThinkMs setting, shortened when the clock is low."""
    args = dict(zip(parts[1::2], parts[2::2]))
    if "movetime" in args:
        return max(20, int(args["movetime"]) // 8)
    clock = args.get("wtime" if board.turn == chess.WHITE else "btime")
    if clock is None:
        return default_ms
    inc = int(args.get("winc" if board.turn == chess.WHITE else "binc", 0))
    budget = int(clock) / 40 + inc * 0.8
    return int(max(20, min(default_ms, budget / 8)))


def main():
    brain = Brain()
    board = chess.Board()
    log = open(os.path.join(HERE, "decisions.log"), "a", encoding="utf-8")
    for line in sys.stdin:
        parts = line.split()
        if not parts:
            continue
        cmd = parts[0]
        try:
            if cmd == "uci":
                out("id name Pressure (Maia + Patricia)")
                out("id author practice build")
                for name, lo, hi in OPTIONS:
                    out(f"option name {name} type spin default {brain.settings[name]} min {lo} max {hi}")
                out("uciok")
            elif cmd == "isready":
                brain.start()
                out("readyok")
            elif cmd == "setoption" and "name" in parts and "value" in parts:
                name = " ".join(parts[parts.index("name") + 1:parts.index("value")])
                value = parts[parts.index("value") + 1]
                for opt, lo, hi in OPTIONS:
                    if opt.lower() == name.lower():
                        brain.settings[opt] = max(lo, min(hi, int(value)))
            elif cmd == "ucinewgame":
                board = chess.Board()
                log.write(f"\n===== new game {datetime.datetime.now():%Y-%m-%d %H:%M} {brain.settings} =====\n")
            elif cmd == "position":
                board = parse_position(parts)
            elif cmd == "go":
                pick, rows = brain.choose(board, think_time(parts, board, int(brain.settings["ThinkMs"])))
                log.write(f"\nMove {board.fullmove_number} {'White' if board.turn else 'Black'}  {board.fen()}\n")
                for r in sorted(rows, key=lambda r: -r["chance"]):
                    mark = ">>" if r is pick else "  "
                    log.write(f"  {mark} {describe(board, r)}\n")
                    out("info string " + mark + " " + describe(board, r))
                log.flush()
                out(f"info depth 1 score cp {pick['eval']} pv {pick['move'].uci()}")
                out(f"bestmove {pick['move'].uci()}")
            elif cmd == "quit":
                break
        except Exception as exc:  # report, but keep the engine alive
            out(f"info string ERROR {type(exc).__name__}: {exc}")
            if cmd == "isready":
                out("readyok")
            elif cmd == "go":
                legal = list(board.legal_moves)
                if legal:
                    out(f"bestmove {legal[0].uci()}")
    brain.close()


if __name__ == "__main__":
    main()
