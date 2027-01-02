# Coded dot boards

A coded dot board (`board_type: coded_dotboard`) is a square grid of dark dots in two sizes on a light background.
The large/small pattern is a code: every block of dots appears only once in any of the board's four rotations. A
frame that shows part of the board can therefore tell which dots it shows, and counts. The calibration points are
the dot centres, one point per id. The idea and its presets come from Calibu (https://github.com/arpg/Calibu,
ARPG / George Washington University); the detector here is MVIS's own.

```yaml
board:
  board_type: coded_dotboard
  rows: 7
  cols: 12
  square_size: 0.0556959       # metres, the FULL centre-to-centre spacing (unlike dotboard)
  dot_diameter: 0.0369495      # the large dot (code bit 1)
  dot_diameter_small: 0.0228218   # the small dot (bit 0)
  code: |-                     # row 0 is the top row as seen from the front
    101110001001
    000110011000
    000011000110
    010100101111
    010000010101
    011111111101
    111000100011
```

This is the 12 x 7 size-code board of [examples/boards](../examples/boards/README.md)
(`coded_dotboard_12x7_2560x1440_mvis.yaml`). Which board to start with: see [Which board](#which-board) below.

Making a board, the other code sources (`pattern_file`, `calibu_seed`, `calibu_preset`), the ruler check and
`mvis board import-calibu` are in [board_generator.md](board_generator.md).

- **Layout.** Dot (r, c) sits at (c, r) * `square_size`; point id = r * cols + c. The board is read in any of
  its four rotations, never mirrored.
- **How a frame is read.** Dots are found as on the dot board ([board_dotboard.md](board_dotboard.md)): dark
  elliptical blobs on the image over its local white, each centre the centroid of the dot's darkness. A cut
  dot's centre is off, so a dot that touches the image border is left out, and so is one cut inside the image
  (by paper over the board, a bright patch, the white outside a lens' image circle): a whole dot's image is
  point-symmetric and a cut one's is not. Dots are then linked to their four grid neighbours, each predicted
  from the links already made, so the grid follows lens distortion. Two dots are linked only when the image is
  white between them: something dark there is a dot that was not found, and the link would skip its place. A dot's own
  blurred edge is not counted: the dark run just past the dot, as long as it keeps brightening and is no longer
  than half the dot's width.
  Each dot's area
  over its grid cell's area says large or small, against the two values the board file's sizes give; a dot between
  the two stays unknown. The pattern is matched to the code in every rotation and position. A dot is reported
  only when it is a corner of a full 2 x 2 square of the dots read: a dot alone at the end of a row is not.
- **Partial views.** A connected piece of the board is accepted when it holds a full `min_block` x `min_block`
  block of dots, at least 12 of its dots have a known size, its best place on the code is clear of the second
  best, and at most a tenth of its dots are misread. A thin piece with no such block is not read. `min_block`
  defaults to the smallest block whose every instance differs from every other by 3 dots or more (4 for the
  15 x 8, 12 x 7 and 10 x 6 codes, 5 for 20 x 11, 6 for Calibu's small preset). Several pieces of one
  frame are kept when they do not claim the same dots. The board itself needs at least 3 rows, 3 columns and
  12 dots. In a camera-only run the pose filter keeps a frame with a fifth of 60 points (12) by default, not a
  fifth of the board; a larger `min_pose_tag_fraction` raises that limit (0.5 gives 30 dots).
- **Sizes matter.** The detector uses the ratio of `dot_diameter` and `dot_diameter_small` to `square_size` to
  tell the two sizes apart. A board file whose three sizes are all scaled by one factor reads the same; one with
  a wrong ratio does not.
- **Dot centre bias.** As on the dot board, the measured point is the centre of the dot's image, not the
  projection of the dot's centre; under a tilt or lens distortion the two differ, more for the large dots than
  the small ones (it grows with the square of the dot's width in the image). Not corrected. Measured in
  December 2026 on our own device at about 0.4 m from a screen board: 0.2 px for a large dot on a 330 px fisheye
  camera and 0.45 px on a 770 px camera, and 0.07 and 0.17 px for a small dot. (That board had 10 x 6 dots of
  43 and 27 mm and is no longer shipped. The 12 x 7 board's dots are 37 and 23 mm; its bias was not measured.)
  Keep `estimate.board_points` on: the board's shape then
  takes the bias up (the large dots come out about 0.4 mm off the small ones, which is the bias and not the
  board), and the lens values, positions and time offsets stay within what repeated takes give. Farther from
  the board the bias falls with the square of the distance.

## Hollow boards (`code_kind: hollow`)

Every dot has the same outer size. Code bit 1 is a ring: the dot with a round hole of `hole_diameter` in its
middle. Bit 0 is a solid dot. The board file has `hole_diameter` and no `dot_diameter_small`
([board_generator.md](board_generator.md)).

- **What stays the same.** Dots are found, linked into a grid, identified from the code and checked against their
  neighbours exactly as on the size board. A ring's outline is found and filled like a solid dot's, so a ring and
  a solid dot have the same centre.
- **How the bit is read.** At the dot's centre: the local white minus the mean of a patch one fifth of the dot
  wide, over the largest dot contrast among the dot and its grid neighbours (a solid neighbour gives the black
  level; a ring's own ink fades under blur before a solid dot's does). Both are taken relative to each dot's own
  local white, so a shadow or a lamp across the board does not change the bits. Below 0.6 the dot is a ring, from
  0.75 a solid dot, between the two unknown.
- **One dot size.** A blob over 1.6 times the dot's area (measured against its grid cell) is two dots merged, one
  under half of it a fragment of a ring; neither is used.
- **Why use it.** There is no step between two kinds of dot in the dot centre bias, so none in the estimated board
  shape. On rendered images it also reads smaller dots than the size board (whole boards from about 7 to 9 px
  dots against 10 to 12 px, blur up to 1 px), because no dot is a small dot.
- **What it costs.**
  - Motion blur longer than about half the dot's width splits a ring into two arcs; the frame is then not read,
    where the size board still is. Use it for slow or still takes.
  - Every dot is a large dot, so the mean dot centre bias is that of the size board's large dot. With one dot
    size the solve does not see this bias as a board shape step: it goes into the camera poses and the
    intrinsics. In a rendered camera-only solve from very close partial views (dots about 100 px wide, bias 1 px)
    the focal length came out 1.2 to 1.8 px low at a residual of 0.05 px; the size board in the same test was 0.9
    px low at 0.34 px. Keep the dots small in the image (work farther away, or use a finer board).
  - A bright reflection in the middle of a solid dot reads as a hole. A few are absorbed by the code's margin;
    many refuse the frame. Glare that clips the sensor over a wide area can do the same.
- **Sizes.** `hole_diameter` from 0.4 to 0.6 of `dot_diameter` reads best (0.3 to 0.7 is accepted, with a
  warning outside 0.4 to 0.6): a small hole closes at range, a thin ring breaks under blur and tilt. Keep the dot
  at least 12 px wide in the farthest, most tilted view.
- **Status.** On rendered images: 0 frames with a wrong id in 600 rendered frames (two boards, pinhole and
  fisheye, tilt to 50 degrees, blur, paper cover, glare). With real cameras (December 2026, boards on a screen,
  camera moved by hand): the three shipped sizes were each recorded with a stereo camera that also has a colour
  camera and an IMU, and with a two-lens 360° camera. One take per size and camera, except 12 x 7 on the stereo
  camera, which has five takes over two days. Every take gave a camera + IMU solve; the numbers are under
  [Which board](#which-board).

## Which board

Start with the hollow-coded dot board 12 x 7 on a screen. Hollow-coded 15 x 8 and 20 x 11 work too: more dots per
frame, for a camera close to the board. The size-coded boards 12 x 7, 15 x 8 and 20 x 11 stay supported. Recorded with a
stereo camera and a 360° camera, on a screen, one take per size; not shown to be more accurate than the other
boards.

What this rests on (reprojection RMS of the camera + IMU solve; December 2026 and January 2027):

| board | stereo camera with colour camera and IMU | two-lens 360° camera |
|---|---|---|
| hollow 12 x 7 | 0.24 px (five takes over two days: 0.20 to 0.26 px, focal length of the stereo pair within 0.3 px) | 0.71 px |
| hollow 15 x 8 | 0.19 px | 0.74 px |
| hollow 20 x 11 | 0.19 px | 2.22 px (a few points with large errors on one lens, 3.22 px; the other lens 0.79 px; median 0.36 px) |
| size-coded 12 x 7 | 0.24 px | 1.09 px (one stray point of 224 px on one lens; the other lens 0.80 px) |
| size-coded 15 x 8 | 0.23 px | 2.68 px (two frames with one wrongly read dot each; median 0.31 px) |
| size-coded 20 x 11 | 0.21 px | 0.93 px |

Limits:
- One take per size per camera (12 x 7 hollow on the stereo camera aside). A second take could change the order.
- No ground truth: a low RMS says the solve fits its own take, not that the values are right.
- The hollow and the size-coded boards are not told apart by these numbers, and neither is shown to be more
  accurate than an AprilGrid or a ChArUco board. The hollow board is the default because it has no step between
  two kinds of dot (see "Why use it" above) and has the most takes.
- Not tested: fast motion, glare, a printed hollow board.
- **Keep every second copy of the board out of view**, for example a phone that shows the camera's live preview.
  The detector reads the small copy as the board, and the solve breaks: three 360° takes with such a phone in view
  ended at 5.8 px to over 300 px, and takes of the same boards without the phone at 0.6 to 2.2 px.
  Every coded dot board has this limit; nothing filters a second copy out yet.
