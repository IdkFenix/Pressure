"""Pressure practice app: play the humanized engine on its own board, with clocks.

    python app.py            (opens http://localhost:8765 in your browser)

The server owns the board and both clocks. The engine makes its own moves and uses
its own clock like a person would. Finished games are saved, with the engine's
notes on every move, in the games/ folder.
"""
import datetime
import json
import os
import random
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import chess
import chess.pgn

from brain import HERE, Brain

PORT = 8765
WEB = os.path.join(HERE, "web")
GAMES = os.path.join(HERE, "games")


class Game:
    def __init__(self):
        self.lock = threading.RLock()
        self.brain = Brain()
        self.brain_lock = threading.Lock()
        self.gen = 0
        self.error = ""
        self.new(dict(color="white", base=300, inc=0, rating=1500, aggression=60, sloppiness=40))

    # ---------- game flow ----------
    def new(self, opts):
        with self.lock:
            self.gen += 1
            color = opts.get("color", "white")
            if color == "random":
                color = random.choice(["white", "black"])
            self.human = {"white": chess.WHITE, "black": chess.BLACK}.get(color)  # None = watch mode
            self.opts = dict(opts, color=color)
            self.base, self.inc = float(opts["base"]), float(opts["inc"])
            self.clock = {chess.WHITE: self.base, chess.BLACK: self.base}
            self.bot_settings = dict(Rating=int(opts["rating"]), Aggression=int(opts["aggression"]),
                                     Sloppiness=int(opts["sloppiness"]))
            self.board = chess.Board()
            self.turn_start = time.monotonic()
            self.result, self.reason, self.saved = None, "", None
            self.notes = []
            self.thinking = False
            self.error = ""
        self.maybe_bot()

    def clock_running(self):
        # Like most sites: clocks start once both sides have made their first move.
        return len(self.board.move_stack) >= 2 and self.result is None

    def remaining(self, color):
        t = self.clock[color]
        if self.board.turn == color and self.clock_running():
            t -= time.monotonic() - self.turn_start
        return max(0.0, t)

    def finish(self, result, reason):
        self.result, self.reason = result, reason
        self.save_pgn()

    def check_flag(self):
        if self.result is None and self.remaining(self.board.turn) <= 0:
            loser = self.board.turn
            self.clock[loser] = 0.0
            if self.board.has_insufficient_material(not loser):
                self.finish("1/2-1/2", "time ran out, but the other side can't mate")
            else:
                self.finish("0-1" if loser == chess.WHITE else "1-0",
                            f"{'White' if loser == chess.WHITE else 'Black'} ran out of time")

    def push(self, move):
        color = self.board.turn
        if self.clock_running():
            self.clock[color] -= time.monotonic() - self.turn_start
            self.clock[color] += self.inc
        self.board.push(move)
        self.turn_start = time.monotonic()
        outcome = self.board.outcome(claim_draw=True)
        if outcome:
            self.finish(outcome.result(), outcome.termination.name.replace("_", " ").lower())

    def human_move(self, uci):
        with self.lock:
            self.check_flag()
            if self.result or self.human is None or self.board.turn != self.human:
                return "not your turn"
            try:
                move = chess.Move.from_uci(uci)
            except ValueError:
                return "bad move"
            if move not in self.board.legal_moves:
                return "illegal move"
            self.push(move)
        self.maybe_bot()
        return ""

    def resign(self):
        with self.lock:
            if self.result is None:
                if self.human is None:
                    self.finish("*", "stopped")
                else:
                    self.finish("0-1" if self.human == chess.WHITE else "1-0", "you resigned")

    # ---------- the engine's turn ----------
    def maybe_bot(self):
        with self.lock:
            if self.result or self.thinking:
                return
            if self.human is not None and self.board.turn == self.human:
                return
            self.thinking = True
            args = (self.gen, self.board.copy(), {"my": self.remaining(self.board.turn), "inc": self.inc},
                    dict(self.bot_settings))
        threading.Thread(target=self._bot, args=args, daemon=True).start()

    def _bot(self, gen, board, clock, settings):
        t0 = time.monotonic()
        try:
            with self.brain_lock:
                self.brain.settings.update(settings)
                pick, rows = self.brain.choose(board, clock=clock)
                meta = dict(self.brain.last)
        except Exception as exc:
            with self.lock:
                if self.gen == gen:
                    self.thinking = False
                    self.error = f"Engine problem: {type(exc).__name__}: {exc}"
            return
        end = t0 + meta["think"]
        while True:  # wait out the human-like think time; stop if the game changes
            with self.lock:
                if self.gen != gen:
                    return
                self.check_flag()
                if self.result:
                    self.thinking = False
                    return
                if time.monotonic() >= end:
                    self.thinking = False
                    self.notes.append(dict(
                        ply=len(board.move_stack), move_no=board.fullmove_number,
                        side="White" if board.turn else "Black", san=board.san(pick["move"]),
                        think=round(time.monotonic() - t0, 1), pressure=round(meta["pressure"] * 100),
                        rows=[dict(san=board.san(r["move"]), human=round(r["p"] * 100),
                                   eval=round(r["eval"] / 100, 2), chance=round(r["chance"] * 100),
                                   tags=r["tags"], picked=r is pick)
                              for r in sorted(rows, key=lambda r: -r["chance"])]))
                    self.push(pick["move"])
                    break
            time.sleep(0.05)
        self.maybe_bot()

    # ---------- reporting ----------
    def save_pgn(self):
        try:
            os.makedirs(GAMES, exist_ok=True)
            game = chess.pgn.Game.from_board(self.board)
            bot = f"Pressure {self.bot_settings['Rating']}"
            game.headers.update(
                Event=f"Pressure practice {int(self.base // 60)}+{int(self.inc)}",
                Date=f"{datetime.date.today():%Y.%m.%d}", Result=self.result,
                White="You" if self.human == chess.WHITE else bot,
                Black="You" if self.human == chess.BLACK else bot,
                Termination=self.reason)
            by_ply = {n["ply"]: n for n in self.notes}
            node, ply = game, 0
            while node.variations:
                node = node.variations[0]
                n = by_ply.get(ply)
                if n:
                    alts = "; ".join(f"{r['san']} {r['human']}% human, eval {r['eval']:+.2f}, "
                                     f"{r['chance']}% chance" for r in n["rows"])
                    node.comment = f"thought {n['think']}s, time pressure {n['pressure']}% | {alts}"
                ply += 1
            path = os.path.join(GAMES, f"{datetime.datetime.now():%Y-%m-%d_%H-%M-%S}.pgn")
            with open(path, "w", encoding="utf-8") as f:
                print(game, file=f)
            self.saved = os.path.relpath(path, HERE)
        except Exception as exc:
            self.error = f"Could not save the game: {exc}"

    def state(self):
        with self.lock:
            self.check_flag()
            b = self.board
            sans, tmp = [], chess.Board()
            for m in b.move_stack:
                sans.append(tmp.san(m))
                tmp.push(m)
            my_turn = self.result is None and self.human is not None and b.turn == self.human
            return dict(
                fen=b.fen(), turn="white" if b.turn else "black",
                human={chess.WHITE: "white", chess.BLACK: "black"}.get(self.human),
                last=b.peek().uci() if b.move_stack else None,
                check=chess.square_name(b.king(b.turn)) if b.is_check() else None,
                legal=[m.uci() for m in b.legal_moves] if my_turn else [],
                clocks={"white": self.remaining(chess.WHITE), "black": self.remaining(chess.BLACK)},
                running=self.clock_running(), thinking=self.thinking,
                result=self.result, reason=self.reason, saved=self.saved,
                moves=sans, note=self.notes[-1] if self.notes else None,
                opts=self.opts, error=self.error)


GAME = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(WEB, "index.html"), "rb") as f:
                self.send(200, f.read(), "text/html; charset=utf-8")
        elif self.path == "/state":
            self.send(200, GAME.state())
        elif self.path == "/notes":
            with GAME.lock:
                self.send(200, GAME.notes)
        else:
            self.send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/move":
            err = GAME.human_move(body.get("uci", ""))
            self.send(200 if not err else 400, {"error": err})
        elif self.path == "/new":
            GAME.new(body)
            self.send(200, {"ok": True})
        elif self.path == "/resign":
            GAME.resign()
            self.send(200, {"ok": True})
        else:
            self.send(404, {"error": "not found"})


def main():
    global GAME
    GAME = Game()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://localhost:{PORT}"
    print(f"Pressure is running at {url}  (close this window to stop it)")
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        GAME.brain.close()


if __name__ == "__main__":
    main()
