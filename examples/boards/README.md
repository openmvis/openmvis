# Screen calibration boards

Boards to show full screen on a monitor, with their MVIS board files.

| file | board |
|---|---|
| `dotboard_5x7_2560x1440.png` | circle grid (OpenCV's asymmetric circles grid), 7 rows of 5 dots, for a 2560 x 1440 monitor |
| `dotboard_5x7_2560x1440_mvis.yaml` | its MVIS `board:` block (`board_type: dotboard`, [doc/board_dotboard.md](../../doc/board_dotboard.md)) |

How to show a screen board:
- Show the PNG at 100 %, full screen, with no OS display scaling, so one image pixel is one screen pixel. A
  borderless window that fills the screen works.
- The sizes in the board file assume a 0.2716875 mm pixel pitch. On another monitor, multiply `square_size` and
  `dot_diameter` by (your pitch / 0.2716875). The panel's data sheet gives the pitch.
- Check with a ruler: three dots carry small white marks (a cross top-left, a line top-right and bottom-left).
  On the 0.2716875 mm monitor, cross to top-right line is 371.7 mm and cross to bottom-left line 278.8 mm; scale
  `square_size` by your measured distance / 371.7 mm. The marks keep a black gap at the dot centre, so they don't
  move a detected centre.
- Use a flat (not curved) screen, and turn its brightness to a level where the dots stay sharp in your camera.

A worked example with this board: [examples/configs/looper_dotboard](../configs/looper_dotboard/README.md).
