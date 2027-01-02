# Making and checking boards: `mvis board`

`mvis board` makes a calibration board for a screen or for print, writes the MVIS board file that goes with it,
checks a board file, and rescales it from a ruler measurement. Ready-made boards are in
[examples/boards](../examples/boards/README.md).

```bash
mvis board list                                   # board types, their sizes, shipped codes and presets
mvis board make dotboard --cols 5 --rows 7 --screen 2560x1440 --mm-per-px 0.2716875 --out boards/
mvis board make chessboard --cols 10 --rows 7 --print A4 --square-size 0.018 --out boards/
mvis board check boards/dotboard_5x7_2560x1440_mvis.yaml --measured 371.7,278.8
mvis board check boards/dotboard_5x7_2560x1440_mvis.yaml --image frame.png
```

## Board types

`mvis board make TYPE` draws these. `--cols` and `--rows` count what the table says; the board file MVIS reads
is written for you.

| TYPE | `--cols` x `--rows` count | board file `board_type` | sizes on screen (px) | sizes in print (m) |
|---|---|---|---|---|
| `dotboard` | dots per row x rows (rows odd) | `dotboard` ([board_dotboard.md](board_dotboard.md)) | `--spacing-px`, `--dot-px` | `--square-size`, `--dot-diameter` |
| `chessboard` | squares | `chessboard` (rows, cols = inner corners) | `--square-px` | `--square-size` |
| `apriltag` | tags | `apriltag` (Kalibr's AprilGrid, t36h11, spacing 0.3) | `--px-per-bit` | `--tag-size` |
| `charuco` | squares | `charuco` ([board_charuco.md](board_charuco.md)) | `--square-px`, `--marker-px` | `--square-size`, `--marker-size` |
| `aruco` | markers | `aruco` | `--marker-px`, `--separation-px` | `--marker-size`, `--marker-separation` |
| `coded_dotboard` | from the code | `coded_dotboard` (below) | `--spacing-px`, `--large-px`, `--small-px` (hollow: `--dot-px`, `--hole-px`) | `--square-size`, `--dot-diameter`, `--dot-diameter-small` (hollow: `--hole-diameter`) |

Sizes you leave out are fitted to the screen, or derived in print (dot 0.5 and marker 0.75 of the spacing).
A chessboard needs one odd and one even side, and a circle grid an odd row count: otherwise the board matches
itself when turned and point ids can flip. `mvis board make` refuses those.

The board files look like this (sizes in metres):

```yaml
board:
  board_type: dotboard
  rows: 7
  cols: 5
  square_size: 0.0464586
  dot_diameter: 0.0233651
```

```yaml
board:
  board_type: chessboard
  rows: 6
  cols: 9
  square_size: 0.04347
```

```yaml
board:
  board_type: apriltag
  rows: 6
  cols: 6
  tag_size: 0.04347
  tag_spacing: 0.3
  tag_family: t36h11
```

```yaml
board:
  board_type: charuco
  rows: 9
  cols: 14
  square_size: 0.039123
  marker_size: 0.0293423
  aruco_dict: DICT_5X5_250
```

```yaml
board:
  board_type: aruco
  rows: 4
  cols: 5
  marker_size: 0.025
  marker_separation: 0.00625
  aruco_dict: DICT_6X6_250
```

## On a screen

- `--screen WxH` draws a PNG on whole pixels: every dot, square or tag cell is a whole number of pixels, so
  nothing is resampled. Show it at 100 %, full screen, with no OS display scaling.
- `--mm-per-px` is the screen's pixel pitch (its data sheet gives it). Without it the board file's sizes assume
  96 dpi and the file says `SIZES NOT MEASURED`: measure and rescale as below before you calibrate.
- The circle grids carry white ruler marks in three dots (a cross top-left, a line top-right and bottom-left);
  `--bold-marks` draws them wider, `--no-marks` leaves them out. The marks leave each dot's centre black and are
  symmetric, so a detected centre does not move.
- Text line: a screen image gets one small grey line in its white margin: OpenMVIS, the guide's address, the
  board in pixels, the name of its board file and the command for another screen. It lies under the pattern, or
  turned into the left margin when the bottom margin is thin, at least 36 px from the pattern; when no margin has
  room it is left out. `--no-caption` leaves it out.

## On paper

- `--print PAGE` writes a PDF at true scale (`--svg` adds an SVG). PAGE is A4 to A0, letter, tabloid, or `WxH` in
  mm; the page is turned if the board fits better that way, and a board that does not fit is refused.
- The page has a white quiet zone around the board, corner ticks, a 100 mm scale bar across and one down, and a
  footer with the board's sizes and the ruler distances.
- Print at 100 % (actual size, no "fit to page"), check both scale bars measure 100 mm, and mount the print flat.

## Check with a ruler

Every board file starts with a `Ruler check` line: two distances in mm, across and down. Dot boards are measured
between the centres of the corner dots (the marks), the others across the whole pattern, outer edge to outer edge.

```bash
mvis board check BOARD_mvis.yaml --measured ACROSS,DOWN
```

prints the board block with every size scaled by measured / nominal (and Kalibr's target file for a chessboard or
an AprilGrid). If across and down scale differently by more than 0.5 %, the image is stretched: it refuses, and
you show or print at 100 % and measure again. One distance (`--measured ACROSS`) is enough when you trust the
aspect ratio.

`mvis board check BOARD_mvis.yaml --image FRAME.png` runs MVIS's detector on a photo (or on the board image
itself) and reports how many points it finds and which ids are missing.

## Coded dot boards

A coded dot board (`board_type: coded_dotboard`) is a square grid of large and small dots. The large/small pattern
is a code in which every block of dots appears only once in any of the board's four rotations, so a view of part
of the board can tell which dots it shows. The idea and its presets come from Calibu
(https://github.com/arpg/Calibu, ARPG / George Washington University).

MVIS detects the dots, reads each as large or small and finds which dots they are from the code, also when only
part of the board is in view ([board_coded_dotboard.md](board_coded_dotboard.md)). The board file:

```yaml
board:
  board_type: coded_dotboard
  rows: 4
  cols: 6
  square_size: 0.02            # metres, the FULL centre-to-centre spacing (unlike dotboard)
  dot_diameter: 0.013          # the large dot (code bit 1)
  dot_diameter_small: 0.008    # the small dot (bit 0)
  code: |-                     # row 0 is the top row as seen from the front
    110101
    011010
    100111
    101001
```

- The code comes from exactly one of: `code` (as above), `pattern_file` (a text file of 0/1 rows, read from the
  working folder), `calibu_seed` with `rows` and `cols` (Calibu's seed boards; note Calibu's command line swaps
  rows and cols), or `calibu_preset` (`small`, `letter`, `medium`, `large`, which sets rows, cols and sizes).
- Point id = r * cols + c, at (c, r) * `square_size`.
- `min_block` is the smallest k x k block of dots that may identify the board. Its default is the smallest block
  whose every instance differs from every other by at least 3 dots, so one misread dot is corrected:
  `mvis board code tables --calibu-preset small` shows the numbers for a code.
- `mvis board make coded_dotboard --code own:20x11 --screen 2560x1440` uses one of the codes shipped with MVIS
  (`mvis board list`); `mvis board code search --rows R --cols C` finds a new one.
- **Hollow boards** (`code_kind: hollow`): every dot has one size, `dot_diameter`; code bit 1 is a ring (the dot
  with a round hole of `hole_diameter` in its middle), bit 0 a solid dot. The file has `hole_diameter` and no
  `dot_diameter_small`:

  ```yaml
  board:
    board_type: coded_dotboard
    code_kind: hollow
    rows: 7
    cols: 12
    square_size: 0.0556959
    dot_diameter: 0.0369495      # every dot
    hole_diameter: 0.0184748     # the hole of the ring dots (code bit 1)
    code: |-
      ...
  ```

  `mvis board make coded_dotboard --code own:12x7 --code-kind hollow --screen 2560x1440` draws one
  (`--dot-px`, `--hole-px` or `--hole-ratio`, default 0.5; for print `--dot-diameter`, `--hole-diameter`). The
  hole is drawn on whole pixels with the dot's parity, so a ring and a solid dot have the same centre. A hollow
  board's ruler marks are black cross arms in the holes of its three corner rings: a cross top-left, vertical
  arms top-right, horizontal arms bottom-left. The arms run from the ring inward and stop short of the centre,
  because the bit is read there; measure between the centres the arms point at. With `--no-marks`, or when the
  hole is too small for arms, there are none: measure from the left edge of the top-left
  dot to the left edge of the top-right dot, and from top edge to top edge down the first column. After printing,
  measure the hole and write it in the file.
- `mvis board import-calibu target.pdf` reads a Calibu board file (PDF, EPS or SVG) into a board file with the
  code written out. It takes the sizes from the file's drawing, so measure your print and rescale.
