# Calibration boards

Boards to show full screen on a monitor (PNG) or to print (PDF), each with its MVIS board file. Every file here
is written by `mvis board make --shipped DIR`; a test regenerates them and compares.

| board | screen (2560 x 1440) | print | MVIS `board_type` |
|---|---|---|---|
| Circle grid, 7 rows of 5 dots | `dotboard_5x7_2560x1440.png` | `dotboard_5x7_A4.pdf` | `dotboard` ([doc/board_dotboard.md](../../doc/board_dotboard.md)) |
| Circle grid with big dots, 7 rows of 5 | `dotboard_5x7_big_2560x1440.png` | `dotboard_5x7_big_A4.pdf` | `dotboard` |
| Chessboard, 10 x 7 squares | `chessboard_10x7_2560x1440.png` | `chessboard_10x7_A4.pdf` | `chessboard` (rows and cols count inner corners: 6 and 9) |
| AprilGrid, 6 x 6 tags (Kalibr layout) | `aprilgrid_6x6_2560x1440.png` | `aprilgrid_6x6_A3.pdf` | `apriltag` |
| ChArUco, 14 x 9 squares (DICT_5X5_250) | `charuco_14x9_2560x1440.png` | `charuco_14x9_A3.pdf` | `charuco` |
| Coded dot board, 20 x 11 dots | `coded_dotboard_20x11_2560x1440.png` | `coded_dotboard_20x11_A3.pdf` | `coded_dotboard` ([doc/board_coded_dotboard.md](../../doc/board_coded_dotboard.md)) |
| Coded dot board, 15 x 8 dots | `coded_dotboard_15x8_2560x1440.png` | `coded_dotboard_15x8_A3.pdf` | `coded_dotboard` |
| Coded dot board, 12 x 7 dots | `coded_dotboard_12x7_2560x1440.png` | `coded_dotboard_12x7_A3.pdf` | `coded_dotboard` |
| Hollow coded dot board, 20 x 11 dots | `coded_dotboard_hollow_20x11_2560x1440.png` | `coded_dotboard_hollow_20x11_A3.pdf` | `coded_dotboard` with `code_kind: hollow` |
| Hollow coded dot board, 15 x 8 dots | `coded_dotboard_hollow_15x8_2560x1440.png` | `coded_dotboard_hollow_15x8_A3.pdf` | `coded_dotboard` with `code_kind: hollow` |
| Hollow coded dot board, 12 x 7 dots | `coded_dotboard_hollow_12x7_2560x1440.png` | `coded_dotboard_hollow_12x7_A3.pdf` | `coded_dotboard` with `code_kind: hollow` |

Which to use: start with the hollow coded dot board, 12 x 7 dots, on a screen; the hollow 15 x 8 and 20 x 11
boards work too (more dots per frame, for a camera close to the board). The size-coded 12 x 7, 15 x 8 and 20 x 11 boards
stay supported. This rests on one take per size with two cameras and no ground truth; it is not shown to be more
accurate than the other boards ([doc/board_coded_dotboard.md](../../doc/board_coded_dotboard.md), "Which board").
Keep a second copy of the board, such as a phone showing the camera's live preview, out of view.

Next to each image: `<name>_mvis.yaml`, its `board:` block with sizes in metres, and for the chessboard and the
AprilGrid `<name>_kalibr.yaml`, Kalibr's target file.

On a screen:
- Show the PNG at 100 %, full screen, with no OS display scaling, so one image pixel is one screen pixel. A
  borderless window that fills the screen works. Use a flat (not curved) screen, at a brightness where the pattern
  stays sharp in your camera.
- The sizes in the board file assume a 0.2716875 mm pixel pitch (a 27 inch 2560 x 1440 monitor). On another
  monitor, measure the distance the board file's "Ruler check" line names and run
  `mvis board check <name>_mvis.yaml --measured ACROSS,DOWN` (mm): it prints the block with every size rescaled,
  and refuses if across and down scale differently (the image is stretched).
- Each screen image has a small grey text line in its margin: OpenMVIS, the guide's address, the board in
  pixels, the name of its board file, and the command for another screen. It lies in the white margin, away from
  the pattern, and the shipped boards are found the same with it (a test checks). `--no-caption` leaves it out.
- The circle grids carry white marks in three dots for the ruler (a cross top-left, a line top-right and
  bottom-left). The marks leave the dot centre black, so they don't move a detected centre.
- Coded dot boards: a frame that shows part of the board counts, so the board can leave the image at the edges
  and corners. Fewer, larger dots (12 x 7) are read from farther away; more dots (20 x 11) give more points per
  frame up close. The hollow board has dots of one size; a dot with a white hole is the other code value. The white marks sit in the three corner dots that are large on every shipped code.
- Small or big dots: the big-dot circle grid is found from about 1.3 to 1.6 times farther away (synthetic test) with
  the same 35 points; its dots sit closer together, so keep the camera in focus.

On paper:
- Print the PDF at 100 % (actual size, no "fit to page") and check both scale bars measure 100 mm. If they do not,
  measure and rescale with `mvis board check` as above. Mount the print flat.

Another screen size, page, board size or board type (also ArUco grids, and coded dot boards from Calibu's presets
or your own code):
`mvis board make TYPE --cols C --rows R --screen WxH [--mm-per-px P]` or `... --print A4 --square-size 0.02`;
`mvis board list` shows the types and their sizes.

A worked example with the circle grid: [examples/configs/looper_dotboard](../configs/looper_dotboard/README.md);
with a coded dot board: [examples/configs/looper_coded_dotboard](../configs/looper_coded_dotboard/README.md);
with a hollow coded dot board: [examples/configs/looper_hollow_dotboard](../configs/looper_hollow_dotboard/README.md).
