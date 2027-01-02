# Dot boards

A dot board is OpenCV's asymmetric circles grid (`board_type: dotboard`): dark dots on a
light background, every second row shifted by one spacing. The calibration points are the
dot centres, one point per id.

`mvis board make dotboard` draws one for a screen or for print, and ready-made ones (also with dots twice as
big) are in [examples/boards](../examples/boards/README.md); see [board_generator.md](board_generator.md).

```yaml
board:
  board_type: dotboard
  rows: 7                  # rows of dots; must be odd
  cols: 5                  # dots per row
  square_size: 0.0464586   # metres, OpenCV's spacing: dots in a row are 2 x this apart
  dot_diameter: 0.0233651  # metres; written to the results, not used by the detector
```

- **Layout follows OpenCV.** Dot (r, c) sits at ((2c + r % 2) * s, r * s) with
  s = `square_size`, the value OpenCV's `calibrateCamera` sample calls `squareSize`. Dots
  in a row are 2s apart, diagonal neighbours s * sqrt(2). Point id = r * cols + c. The
  pattern size OpenCV takes is (cols, rows).
- **Rows must be odd.** With an odd row count the board looks different after a 180
  degree turn, so the dot ids stay on their dots at any roll. With an even count they can
  flip, which breaks multi-camera and camera-IMU solves. MVIS refuses even counts.
- **The whole board must be in view.** A frame with any dot missing or cut by the image
  edge gives no detection, as on a plain chessboard. Expect weaker coverage of the image
  corners than with an AprilGrid or ChArUco board.
- **How dots are found.** The image is first divided by its local white, so a grey or
  unevenly lit screen (darker toward one side, white well below 255) needs no global
  threshold. Dots are dark blobs at 0.5, 0.65 and 0.8 of the local white that pass shape
  tests (solid, elliptical, area close to the fitted ellipse's); a dot merged with
  something dark fails them and is left out rather than measured off-centre. Each centre
  is the centroid of the dot's darkness against the white around it. `cv2.findCirclesGrid`
  (asymmetric grid, then the clustering finder) only puts the found dots in order: every
  point it returns must be one of them, as it can otherwise snap to a nearby speck or add
  a point where it expects a dot. A last check drops a dot more than 0.05 spacing off a
  cubic fit of its 20 nearest dots (it follows lens distortion and rolling shutter; with
  fewer than 10 neighbours, as on a 3 x 3 board, a homography, which doesn't follow
  distortion); if more than a third would go, the frame gives no detection. The grid
  finder is given at most 300 blobs (or twice the dot count, if more): on more it can take
  seconds. On clutter only the dots of one size band are tried; past the cap, no detection.
- **Dot centre bias.** The detector measures the centre of the dot's image, an ellipse;
  the solver models the projection of the dot's centre. Under tilt and lens distortion
  they differ. The bias grows with the square of the dot's size in the image: keep dots
  small in the image (about 10 px or less at 45 degrees for f = 600 px keeps it under
  0.05 px). MVIS does not correct it.
- **All points are used.** `corner_subsample` thins AprilGrid tags (four corners per tag);
  on a dot board it has nothing to thin, so MVIS uses `all` and warns if another mode was
  asked for.
- **Screen boards.** A dot board shown full screen on a flat monitor works: draw every dot
  with the same whole-pixel pattern, show it at 100 % with no OS scaling, and take
  `square_size` from the measured pixel pitch (pixels per spacing x mm per pixel).
- `mvis doctor` checks the layout (at least 3 x 3, odd rows) and the sizes (metres,
  `dot_diameter` below `square_size`).
- Results files store dot board detections as chessboard rows (one point per id), with
  each point's own position, so the shifted rows survive.
- Kalibr reads asymmetric circle grids (`circlegrid`); Basalt and mrcal have no dot target.
