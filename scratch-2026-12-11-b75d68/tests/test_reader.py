"""Draws fake board screenshots and checks board_reader reads them back correctly.
Run:  python tests/test_reader.py
"""
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import chess

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import board_reader as br  # noqa: E402

OUT = ROOT / "tests" / "out"
OUT.mkdir(parents=True, exist_ok=True)
LIGHT, DARK, PAGE = (235, 236, 208), (115, 149, 82), (49, 46, 43)
HILITE = {True: (245, 246, 130), False: (185, 202, 67)}
GLYPH = {"k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟"}


def render(board, white_bottom=True, sq=80, last=None, page=(1200, 820), offset=(90, 50)):
    img = Image.new("RGB", page, PAGE)
    d = ImageDraw.Draw(img)
    d.rectangle((offset[0] + 8 * sq + 40, 60, page[0] - 30, 400), fill=(38, 36, 33))  # side panel
    font = ImageFont.truetype("seguisym.ttf", int(sq * 0.82))
    small = ImageFont.truetype("arial.ttf", max(9, sq // 7))
    for row in range(8):
        for col in range(8):
            f, r = (col, 7 - row) if white_bottom else (7 - col, row)
            s = chess.square(f, r)
            light = (row + col) % 2 == 0
            color = HILITE[light] if last and s in last else (LIGHT if light else DARK)
            x, y = offset[0] + col * sq, offset[1] + row * sq
            d.rectangle((x, y, x + sq - 1, y + sq - 1), fill=color)
            label_col = DARK if light else LIGHT
            if col == 0:
                d.text((x + 3, y + 1), str(r + 1), font=small, fill=label_col)
            if row == 7:
                d.text((x + sq - sq // 7, y + sq - sq // 5), "abcdefgh"[f], font=small, fill=label_col)
            p = board.piece_at(s)
            if p:
                fill = (250, 250, 250) if p.color else (40, 40, 40)
                d.text((x + sq / 2, y + sq / 2 + sq * 0.03), GLYPH[p.symbol().lower()], font=font,
                       fill=fill, anchor="mm", stroke_width=max(1, sq // 40), stroke_fill=(0, 0, 0))
    return img


def random_position(rng):
    b = chess.Board()
    last = None
    for _ in range(rng.randint(6, 70)):
        moves = list(b.legal_moves)
        if not moves:
            break
        m = rng.choice(moves)
        b.push(m)
        last = {m.from_square, m.to_square}
    return b, last


def main():
    rng = random.Random(7)
    start = OUT / "start.png"
    render(chess.Board()).save(start)
    subprocess.run([sys.executable, str(ROOT / "board_reader.py"), "calibrate", str(start)], check=True)

    t = np.load(br.TEMPLATE_FILE)
    colors = t["colors"].tolist()
    tmpl = {"piece": t["piece"], "cover": t["cover"]}
    tl = [str(x) for x in t["labels"]]

    wrong_squares = wrong_orient = 0
    n = 40
    for i in range(n):
        board, last = random_position(rng)
        wb = rng.random() < 0.5
        img = render(board, wb, last=last)
        scale = rng.uniform(0.6, 1.3)
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
        path = OUT / f"pos{i:02d}.png"
        img.save(path)

        *box, _, _ = br.find_board(img, colors)
        labels = br.classify(br.read_squares(img, box), tmpl, tl)
        grid = ["".join(labels[r * 8:(r + 1) * 8]) for r in range(8)]
        if br.white_at_bottom_guess(grid) != wb:
            wrong_orient += 1
        ranks = grid if wb else [row[::-1] for row in grid[::-1]]
        got = "/".join(br._compress(r) for r in ranks)
        want = board.board_fen()
        if got != want:
            wrong_squares += 1
            print(f"pos{i:02d} MISMATCH (scale {scale:.2f}, white_bottom={wb})\n  want {want}\n  got  {got}")
    print(f"\n{n - wrong_squares}/{n} boards read perfectly; "
          f"orientation guess wrong on {wrong_orient}/{n}.")


if __name__ == "__main__":
    main()
