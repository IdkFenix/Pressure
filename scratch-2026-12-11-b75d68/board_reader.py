"""Board reader: turns a still image of a chess board into a FEN position string,
and (optionally) asks a UCI engine for the best move and draws it as an arrow.

One-time setup, with a screenshot of the STARTING position in the board theme you use:
    python board_reader.py calibrate start.png

Then, for any board image in the same theme:
    python board_reader.py read board.png
    python board_reader.py read board.png --turn b --orient black
    python board_reader.py read board.png --engine "C:/path/to/engine.exe" --time 2

Works on still images only (book diagrams, video frames, finished games, screenshots).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_fill_holes, gaussian_filter

import chess
import chess.engine

HERE = Path(__file__).resolve().parent
TEMPLATE_FILE = HERE / "templates.npz"
CONFIG_FILE = HERE / "config.json"

CELL = 48          # every square is resized to CELL x CELL before comparing
INSET = 0.08       # ignore this much of each square's edge (coordinate labels live there)
FG_DIST = 36.0     # a pixel this far from the square's colour counts as "piece"
BLUR = 1.5         # softening before comparing, in pixels of the CELL-sized square

# Starting position as seen with white at the bottom, top row first.
START_ROWS = ["rnbqkbnr", "pppppppp", "........", "........",
              "........", "........", "PPPPPPPP", "RNBQKBNR"]


# ---------------------------------------------------------------- board finding

def _near(arr, color, tol):
    return np.abs(arr - np.asarray(color, dtype=np.float32)).max(axis=2) <= tol


def _longest_run(flags, gap=3):
    """Longest stretch of True values, allowing short gaps of False."""
    best, start, last = (0, 0), None, None
    for i, f in enumerate(flags):
        if f:
            if start is None or i - last > gap + 1:
                start = i
            last = i
            if last - start > best[1] - best[0]:
                best = (start, last)
    return best


def _try_pair(arr, a, b, tol=18):
    """Look for an 8x8 checkerboard made of colours a and b. Returns (score, box) or None."""
    mask = _near(arr, a, tol) | _near(arr, b, tol)
    rows, cols = mask.sum(axis=1), mask.sum(axis=0)
    if rows.max() < 40:
        return None
    y0, y1 = _longest_run(rows >= 0.2 * rows.max())
    x0, x1 = _longest_run(cols >= 0.2 * cols.max())
    w, h = x1 - x0 + 1, y1 - y0 + 1
    if w < 80 or h < 80 or abs(w - h) > 0.1 * max(w, h):
        return None
    cw, ch = w / 8, h / 8
    hits = [0, 0]
    for r in range(8):
        for c in range(8):
            # sample near the square's top-left corner, where pieces rarely reach
            px = arr[int(y0 + (r + 0.14) * ch), int(x0 + (c + 0.14) * cw)]
            light_first = (r + c) % 2 == 0
            for k, (first, second) in enumerate(((a, b), (b, a))):
                want = first if light_first else second
                if np.abs(px - np.asarray(want, dtype=np.float32)).max() <= tol:
                    hits[k] += 1
    score = max(hits)
    if score < 44:
        return None
    return score, (x0, y0, x1 + 1, y1 + 1)


def find_board(img, colors=None):
    """Return (x0, y0, x1, y1, light, dark) of the board in image pixels."""
    scale = min(1.0, 900 / max(img.size))
    small = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))))
    arr = np.asarray(small, dtype=np.float32)

    pairs = []
    if colors:
        pairs.append(tuple(map(tuple, colors)))
    q = (arr // 8 * 8 + 4).reshape(-1, 3).astype(np.int32)
    keys, counts = np.unique(q[:, 0] * 65536 + q[:, 1] * 256 + q[:, 2], return_counts=True)
    top = [((k >> 16) & 255, (k >> 8) & 255, k & 255) for k in keys[np.argsort(-counts)][:10]]
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            if max(abs(top[i][n] - top[j][n]) for n in range(3)) > 24:
                pairs.append((top[i], top[j]))

    best = None
    for a, b in pairs:
        found = _try_pair(arr, a, b)
        if found and (best is None or found[0] > best[0][0]
                      or (found[0] == best[0][0] and _area(found[1]) > _area(best[0][1]))):
            best = (found, a, b)
        if best and colors and best[0][0] >= 60:
            break  # calibrated colours worked well, no need to search further
    if best is None:
        raise SystemExit("Could not find a chess board in this image. "
                         "Try cropping closer to the board.")
    (_, (x0, y0, x1, y1)), a, b = best
    # light squares are the brighter of the two colours
    light, dark = (a, b) if sum(a) > sum(b) else (b, a)
    return (int(x0 / scale), int(y0 / scale), int(x1 / scale), int(y1 / scale),
            list(map(int, light)), list(map(int, dark)))


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


# ---------------------------------------------------------------- squares

def read_squares(img, box):
    """Cut the 64 squares (screen order, top-left first), resize each to CELL x CELL.

    Returns a dict of arrays, one row per square, edges trimmed off:
      pix   - the square, slightly blurred (so 1-pixel misalignments don't matter)
      bg    - the square's own colour
      piece - blurred (piece pixels only, rest black)   } together these let a piece
      cover - blurred piece mask (0..1)                 } be pasted on any square colour
      fg    - unblurred piece mask
    """
    x0, y0, x1, y1 = box
    cw, ch = (x1 - x0) / 8, (y1 - y0) / 8
    lo, hi = int(CELL * INSET), CELL - int(CELL * INSET)
    out = {k: [] for k in ("pix", "bg", "piece", "cover", "fg")}
    blur = lambda x: gaussian_filter(x, sigma=(BLUR, BLUR, 0))[lo:hi, lo:hi].ravel()
    for r in range(8):
        for c in range(8):
            cell = img.crop((round(x0 + c * cw), round(y0 + r * ch),
                             round(x0 + (c + 1) * cw), round(y0 + (r + 1) * ch)))
            a = np.asarray(cell.resize((CELL, CELL), Image.LANCZOS), dtype=np.float32)
            ring = np.concatenate([a[:2].reshape(-1, 3), a[-2:].reshape(-1, 3),
                                   a[:, :2].reshape(-1, 3), a[:, -2:].reshape(-1, 3)])
            bg = np.median(ring, axis=0)          # the square's own colour (handles highlights)
            # Piece = pixels unlike the square colour, plus anything they enclose
            # (so a white piece on a light square keeps its white middle).
            fg = binary_fill_holes(np.linalg.norm(a - bg, axis=2) > FG_DIST)
            m3 = np.repeat(fg[:, :, None], 3, axis=2).astype(np.float32)
            out["pix"].append(blur(a))
            out["bg"].append(bg)
            out["piece"].append(blur(a * m3))
            out["cover"].append(blur(m3))
            out["fg"].append(m3[lo:hi, lo:hi].ravel() > 0)
    return {k: np.stack(v) for k, v in out.items()}


def classify(sq, tmpl, tmpl_labels):
    """Each learned piece is pasted onto the square's own colour, then compared
    with what is really there; the closest one wins."""
    labels = []
    for v, bg in zip(sq["pix"], sq["bg"]):
        comp = tmpl["piece"] + (1 - tmpl["cover"]) * np.tile(bg, v.size // 3)
        d = np.abs(comp - v).mean(axis=1)
        labels.append(tmpl_labels[int(d.argmin())])
    return labels


def white_at_bottom_guess(grid):
    """grid: 8 strings, screen order. Guess orientation from pawn and king rows."""
    def rows(ch):
        return [r for r in range(8) for c in range(8) if grid[r][c] == ch]
    for w, b in (("P", "p"), ("K", "k")):
        wr, br = rows(w), rows(b)
        if wr and br and np.mean(wr) != np.mean(br):
            return np.mean(wr) > np.mean(br)
    return True


# ---------------------------------------------------------------- commands

def cmd_calibrate(args):
    img = Image.open(args.image).convert("RGB")
    *box, light, dark = find_board(img)
    sq = read_squares(img, box)

    # Work out which way up the starting position is: white pieces are brighter.
    def brightness(rows):
        idx = [r * 8 + c for r in rows for c in range(8)]
        return sq["pix"][idx][sq["fg"][idx]].mean()
    white_bottom = brightness([6, 7]) > brightness([0, 1])
    if args.orient:
        white_bottom = args.orient == "white"
    rows = START_ROWS if white_bottom else [row[::-1] for row in START_ROWS[::-1]]
    labels = [rows[r][c] for r in range(8) for c in range(8)]

    np.savez_compressed(TEMPLATE_FILE, piece=sq["piece"], cover=sq["cover"],
                        labels=np.array(labels),
                        colors=np.array([light, dark]))
    print(f"Board found at {box}, squares {light} / {dark}, "
          f"{'white' if white_bottom else 'black'} at the bottom.")
    print(f"Saved piece templates to {TEMPLATE_FILE.name}.")


def load_config():
    if CONFIG_FILE.exists():
        return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    return {}


def cmd_read(args):
    if not TEMPLATE_FILE.exists():
        raise SystemExit("Run 'calibrate' first with a screenshot of the starting position.")
    t = np.load(TEMPLATE_FILE)
    img = Image.open(args.image).convert("RGB")
    *box, _, _ = find_board(img, t["colors"].tolist())
    labels = classify(read_squares(img, box), t, [str(x) for x in t["labels"]])
    grid = ["".join(labels[r * 8:(r + 1) * 8]) for r in range(8)]

    if args.orient:
        white_bottom = args.orient == "white"
        how = "as told"
    else:
        white_bottom = white_at_bottom_guess(grid)
        how = "guessed - use --orient to override"
    ranks = grid if white_bottom else [row[::-1] for row in grid[::-1]]

    board = chess.Board(None)
    board.set_board_fen("/".join(_compress(r) for r in ranks))
    board.turn = chess.WHITE if args.turn == "w" else chess.BLACK
    board.set_castling_fen(_castling(board))

    print(board.fen())
    print(f"({'white' if white_bottom else 'black'} at the bottom, {how}; "
          f"{'white' if board.turn else 'black'} to move)")
    if not board.is_valid():
        print(f"Warning: position looks illegal ({board.status().name}). "
              "Check the image or the side to move.", file=sys.stderr)

    cfg = load_config()
    engine_path = args.engine or cfg.get("engine_path")
    if not engine_path:
        return
    think = args.time or cfg.get("think_time", 1.0)
    with chess.engine.SimpleEngine.popen_uci(engine_path) as engine:
        info = engine.analyse(board, chess.engine.Limit(time=think))
    move = info["pv"][0]
    score = info.get("score")
    print(f"Best move: {board.san(move)} ({move.uci()})"
          + (f", eval {score.white()}" if score else ""))

    out = Path(args.image).with_name(Path(args.image).stem + "_best.png")
    draw_arrow(img, box, move, white_bottom).save(out)
    print(f"Arrow drawn on {out.name}")
    if not args.no_open and hasattr(os, "startfile"):
        os.startfile(out)


def _compress(row):
    out, n = "", 0
    for ch in row:
        if ch == ".":
            n += 1
        else:
            out += (str(n) if n else "") + ch
            n = 0
    return out + (str(n) if n else "")


def _castling(board):
    s = ""
    def at(sq, sym):
        p = board.piece_at(sq)
        return p is not None and p.symbol() == sym
    if at(chess.E1, "K"):
        s += "K" if at(chess.H1, "R") else ""
        s += "Q" if at(chess.A1, "R") else ""
    if at(chess.E8, "k"):
        s += "k" if at(chess.H8, "r") else ""
        s += "q" if at(chess.A8, "r") else ""
    return s or "-"


def draw_arrow(img, box, move, white_bottom):
    x0, y0, x1, y1 = box
    cw, ch = (x1 - x0) / 8, (y1 - y0) / 8

    def centre(sq):
        f, r = chess.square_file(sq), chess.square_rank(sq)
        col, row = (f, 7 - r) if white_bottom else (7 - f, r)
        return np.array([x0 + (col + 0.5) * cw, y0 + (row + 0.5) * ch])

    a, b = centre(move.from_square), centre(move.to_square)
    out = img.convert("RGBA")
    layer = Image.new("RGBA", out.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    v = b - a
    v = v / (np.linalg.norm(v) or 1)
    n = np.array([-v[1], v[0]])
    head = 0.45 * cw
    shaft_end = b - v * head
    d.line([tuple(a), tuple(shaft_end)], fill=(255, 140, 0, 200), width=max(4, int(cw * 0.18)))
    d.polygon([tuple(b), tuple(shaft_end + n * head * 0.6), tuple(shaft_end - n * head * 0.6)],
              fill=(255, 140, 0, 200))
    return Image.alpha_composite(out, layer).convert("RGB")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calibrate", help="learn the pieces from a starting-position screenshot")
    c.add_argument("image")
    c.add_argument("--orient", choices=["white", "black"], help="which colour is at the bottom")
    c.set_defaults(func=cmd_calibrate)

    r = sub.add_parser("read", help="read a board image and print its FEN")
    r.add_argument("image")
    r.add_argument("--turn", choices=["w", "b"], default="w", help="side to move (default w)")
    r.add_argument("--orient", choices=["white", "black"], help="which colour is at the bottom")
    r.add_argument("--engine", help="path to a UCI engine (or set engine_path in config.json)")
    r.add_argument("--time", type=float, help="engine thinking time in seconds (default 1)")
    r.add_argument("--no-open", action="store_true", help="don't open the arrow picture")
    r.set_defaults(func=cmd_read)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
