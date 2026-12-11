# Board reader

Turns a still picture of a chess board into a FEN position string, and can ask
your UCI engine for the best move and draw it as an orange arrow on a copy of the picture.

## One-time setup
1. Take a screenshot of a board in the **starting position**, in the board theme you use.
2. Run:
   ```
   python board_reader.py calibrate start.png
   ```
   This saves `templates.npz`. Redo it if you change board theme or piece set.

## Reading a board
```
python board_reader.py read board.png
```
Options:
- `--turn b` if it's black to move (default: white)
- `--orient black` if black is at the bottom (it guesses otherwise and tells you)
- `--engine "C:/path/to/engine.exe"` to get the best move + arrow picture
- `--time 2` engine thinking time in seconds

To avoid typing the engine path each time, create `config.json` next to the script:
```json
{ "engine_path": "C:/path/to/engine.exe", "think_time": 1.0 }
```

## Limits
- The picture can't show castling rights or en passant; castling is guessed from
  king/rook home squares, en passant is left off.
- Needs: Python with Pillow, numpy, scipy, python-chess.

## Test
`python tests/test_reader.py` draws 40 fake boards and checks every square.
