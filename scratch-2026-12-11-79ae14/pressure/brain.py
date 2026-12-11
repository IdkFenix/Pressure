"""Pressure: a humanized, aggressive practice engine.

Maia (run by Lc0) proposes the moves a human of the chosen rating would play.
Patricia judges each of them. A weighted random pick blends three things:
  - how human the move is   (Maia's probability)
  - how good it is          (Patricia's evaluation)
  - how aggressive it is    (checks, sacrifices, pieces and pawns heading for the king)
When a clock is given, low time makes it sloppier, and it decides how long a
human would spend on the move.
"""
import json
import logging
import math
import os
import random
import re

import chess
import chess.engine

logging.getLogger("chess.engine").setLevel(logging.ERROR)

HERE = os.path.dirname(os.path.abspath(__file__))
VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
# Lc0 "VerboseMoveStats" line, e.g.  "e2e4  (322 ) N: 0 (+ 0) (P: 12.34%) ..."
STAT_RE = re.compile(r"^\s*([a-h][1-8][a-h][1-8][qrbn]?)\s.*?\(P:\s*([\d.]+)%\)")
MATE = 10000
ELO_MIN, ELO_MAX = 800, 2400


def load_config():
    with open(os.path.join(HERE, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    for key in ("lc0", "maia_dir", "patricia"):
        cfg[key] = os.path.join(HERE, cfg[key])
    return cfg


def rel_rank(square, color):
    r = chess.square_rank(square)
    return r if color == chess.WHITE else 7 - r


def elo_profile(elo):
    """Elo -> (Maia net, extra sloppiness, weight on the human prior).
    Maia covers 1100-1900; outside that we push sloppiness / precision instead."""
    elo = max(ELO_MIN, min(ELO_MAX, int(elo)))
    net = max(1100, min(1900, int(round(elo / 100.0)) * 100))
    extra = 0.0
    human_w = 1.0
    if elo < 1100:
        extra = (1100 - elo) / 3.0           # 800 -> +100 sloppiness
    elif elo > 1900:
        extra = -(elo - 1900) / 10.0         # 2400 -> -50 sloppiness
        human_w = 1.0 - (elo - 1900) / 1000.0  # 2400 -> 0.5
    return net, extra, human_w


def time_pressure(board, clock):
    """0 = plenty of time, 1 = scrambling. Based on seconds per remaining move."""
    if not clock:
        return 0.0
    moves_left = max(12.0, 40 - board.fullmove_number * 0.5)
    per_move = clock["my"] / moves_left + clock["inc"]
    return max(0.0, min(1.0, 1 - per_move / 8.0))


def think_seconds(board, rows, pick, clock, rng):
    """How long a human would spend on this move."""
    my, inc = clock["my"], clock["inc"]
    moves_left = max(12.0, 40 - board.fullmove_number * 0.5)
    budget = my / moves_left + inc * 0.8
    top = max(r["chance"] for r in rows)
    if len(rows) == 1 or top > 0.9:
        factor = 0.25                       # obvious
    elif top > 0.6:
        factor = 0.7
    else:
        factor = 1.3                        # a real decision
    last = board.peek() if board.move_stack else None
    if last and board.is_capture(pick["move"]) and pick["move"].to_square == last.to_square:
        factor = min(factor, 0.4)           # recapture
    if factor >= 1.3 and rng.random() < 0.08:
        factor *= 3                         # sometimes sinks into a long think
    t = budget * factor * rng.lognormvariate(0, 0.45)
    if board.fullmove_number <= 10:         # opening: mostly familiar moves, played fast
        quick = max(0.5, min(budget * 0.12, 3.0)) * rng.lognormvariate(0, 0.5)
        if factor >= 1.3 and pick["p"] < 0.15 and rng.random() < 0.25:
            t = min(t, quick * 4, 20.0)     # an unusual move in a real decision: a short think
        else:
            t = min(t, quick)
    if my < 15:
        t = min(t, rng.uniform(0.4, 1.6))   # scramble mode
    floor = 0.35 if my > 20 else 0.15
    return max(floor, min(t, my * 0.25, 120.0))


def aggression(board, move):
    """A rough 'how attacking is this move' score, plus labels for the notes."""
    us, them = board.turn, not board.turn
    king = board.king(them)
    score, tags = 0.0, []

    after = board.copy(stack=False)
    after.push(move)
    if after.is_checkmate():
        return 3.0, ["checkmate"]
    if board.gives_check(move):
        score += 1.0
        tags.append("check")
    capture = board.is_capture(move)
    if capture:
        score += 0.4

    to = move.to_square
    moved = after.piece_at(to)
    val = VALUES[moved.piece_type]

    # Sacrifice: the piece lands where it can be taken at a loss.
    attackers = after.attackers(them, to)
    if attackers and moved.piece_type != chess.KING:
        defended = bool(after.attackers(us, to))
        cheapest = min(VALUES[after.piece_at(s).piece_type] for s in attackers)
        taken = board.piece_at(to)
        gained = VALUES[taken.piece_type] if taken else (1 if board.is_en_passant(move) else 0)
        if (not defended or cheapest < val) and val - gained >= 1:
            score += 1.5
            tags.append("sacrifice")

    if king is not None and moved.piece_type != chess.KING:
        if chess.square_distance(to, king) <= 2 < chess.square_distance(move.from_square, king):
            score += 0.8
            tags.append("toward king")
        king_file = chess.square_file(king)
        castled = king_file <= 2 or king_file >= 5
        if (moved.piece_type == chess.PAWN and not capture and castled
                and abs(chess.square_file(to) - king_file) <= 1 and rel_rank(to, us) >= 3):
            score += 0.6
            tags.append("pawn storm")

    if moved.piece_type not in (chess.PAWN, chess.KING) and not capture:
        if rel_rank(to, us) < rel_rank(move.from_square, us):
            score -= 0.4
            tags.append("retreat")
    return score, tags


class Brain:
    def __init__(self, cfg=None, seed=None):
        self.cfg = cfg or load_config()
        self.settings = dict(self.cfg["defaults"])
        self.maia = None
        self.patricia = None
        self._net_loaded = None
        self.rng = random.Random(seed)
        self.last = {}

    # ---------- engines ----------
    def start(self):
        if self.patricia is None:
            self.patricia = chess.engine.SimpleEngine.popen_uci(self.cfg["patricia"])
        if self.maia is None:
            self.maia = chess.engine.SimpleEngine.popen_uci(self.cfg["lc0"])
        net, _, _ = elo_profile(self.settings["Rating"])
        if net != self._net_loaded:
            path = os.path.join(self.cfg["maia_dir"], f"maia-{net}.pb.gz")
            self.maia.configure({"WeightsFile": path, "VerboseMoveStats": True})
            self._net_loaded = net

    def close(self):
        for eng in (self.maia, self.patricia):
            if eng is not None:
                try:
                    eng.quit()
                except Exception:
                    pass
        self.maia = self.patricia = None
        self._net_loaded = None

    # ---------- the three opinions ----------
    def maia_policy(self, board):
        """Maia's chance (0..1) for every legal move, from a 1-node search."""
        probs = {}
        with self.maia.analysis(board, chess.engine.Limit(nodes=1)) as analysis:
            for info in analysis:
                text = info.get("string")
                m = STAT_RE.match(text) if text else None
                if not m:
                    continue
                try:
                    mv = board.parse_uci(m.group(1))
                except ValueError:
                    continue
                probs[mv] = float(m.group(2)) / 100.0
            if not probs:  # verbose stats missing: trust Maia's single choice
                best = analysis.wait().move
                if best:
                    probs[best] = 1.0
        return probs

    def evaluate(self, board, move, ms):
        """Patricia's score for `move`, in centipawns, from the mover's side."""
        mover = board.turn
        after = board.copy()
        after.push(move)
        if after.is_checkmate():
            return MATE
        if after.is_game_over(claim_draw=True):
            return 0
        info = self.patricia.analyse(after, chess.engine.Limit(time=ms / 1000.0))
        return info["score"].pov(mover).score(mate_score=MATE)

    # ---------- the decision ----------
    def choose(self, board, ms=None, clock=None):
        """Return (picked_row, all_rows). Each row: move, p, eval, aggr, tags, chance.
        clock = {"my": seconds left, "inc": increment seconds} turns on time behaviour;
        self.last then also holds 'pressure' and 'think' (seconds a human would use)."""
        self.start()
        s = self.settings
        _, elo_slop, human_w = elo_profile(s["Rating"])
        pressure = time_pressure(board, clock)
        ms = int((ms or int(s["ThinkMs"])) * (1 - 0.7 * pressure))
        ms = max(20, ms)
        legal = list(board.legal_moves)
        if len(legal) == 1:
            row = dict(move=legal[0], p=1.0, eval=0, aggr=0.0, tags=["only move"], chance=1.0)
            self.last = dict(pressure=pressure,
                             think=think_seconds(board, [row], row, clock, self.rng) if clock else 0.0)
            return row, [row]

        probs = self.maia_policy(board)
        cands, total = [], 0.0
        for mv, p in sorted(probs.items(), key=lambda kv: -kv[1]):
            cands.append(mv)
            total += p
            if len(cands) >= 6 or (total >= 0.9 and len(cands) >= 3):
                break

        # Give Patricia's own favourite a seat at the table (often the sharp move).
        info = self.patricia.analyse(board, chess.engine.Limit(time=ms / 1000.0))
        pv = info.get("pv")
        if pv and pv[0] not in cands:
            cands.append(pv[0])
        if not cands:
            cands = legal

        rows = []
        for mv in cands:
            ag, tags = aggression(board, mv)
            rows.append(dict(move=mv, p=probs.get(mv, 0.005), eval=self.evaluate(board, mv, ms),
                             aggr=ag, tags=tags, chance=0.0))

        best = max(r["eval"] for r in rows)
        slop = max(0.0, min(100.0, float(s["Sloppiness"]) + elo_slop))
        slop += (100 - slop) * 0.6 * pressure          # low clock -> sloppier
        slop /= 100.0
        agg_k = float(s["Aggression"]) / 100.0 * 1.2
        temp = 25 + 150 * slop          # how much a lost centipawn matters
        cap = 120 + 400 * slop          # never give away more than this (if anything else exists)
        for r in rows:
            loss = best - r["eval"]
            if "sacrifice" in r["tags"] and loss > 120:   # unsound sac: no bonus
                r["aggr"] -= 1.5
                r["tags"] = [t if t != "sacrifice" else "bad sacrifice" for t in r["tags"]]
            r["allowed"] = loss <= cap
            # Quick searches are noisy: moves within 30cp of the best count as equal,
            # so among them Maia's human taste (and aggression) decides.
            r["logw"] = (human_w * math.log(max(r["p"], 0.005)) - max(0, loss - 30) / temp
                         + agg_k * r["aggr"])

        pool = [r for r in rows if r["allowed"]] or rows
        top = max(r["logw"] for r in pool)
        weights = [math.exp(r["logw"] - top) for r in pool]
        total_w = sum(weights)
        for r, w in zip(pool, weights):
            r["chance"] = w / total_w
        pick = self.rng.choices(pool, weights=weights)[0]
        self.last = dict(pressure=pressure,
                         think=think_seconds(board, rows, pick, clock, self.rng) if clock else 0.0)
        return pick, rows


def describe(board, row):
    tags = ", ".join(row["tags"]) or "-"
    return (f"{board.san(row['move']):7} human {row['p']:5.0%}  eval {row['eval'] / 100:+6.2f}  "
            f"picked-chance {row['chance']:4.0%}  [{tags}]")
