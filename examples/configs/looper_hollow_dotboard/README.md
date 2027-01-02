# Looper Insight 9 on a hollow coded dot board

A worked example for a hollow coded dot board, `board_type: coded_dotboard` with `code_kind: hollow`
([doc/board_coded_dotboard.md](../../../doc/board_coded_dotboard.md)): a Looper Insight 9 (global-shutter stereo
pair, rolling-shutter colour camera, IMU) moved by hand in front of the 12 x 7 hollow board shown full screen on a
monitor ([examples/boards](../../boards/README.md), `coded_dotboard_hollow_12x7_2560x1440.png`). Every dot has the
same size; a ring (a dot with a round hole) is one code value and a solid dot the other. The pattern says which
dots a frame shows, so frames with part of the board count: push the board out of the image edges and corners while
you record.

What differs from the size-code example ([looper_coded_dotboard](../looper_coded_dotboard/README.md)) is the
`board:` block only: `code_kind: hollow` and `hole_diameter` take the place of `dot_diameter_small`.

There is no public recording of this board yet. The configs expect your own take as a EuRoC folder
(`data/hollow_dotboard_01/mav0` with `cam0`, `cam1`, `cam2` and `imu0`), the colour camera turned into sensor
orientation so its rows are the readout direction.

Before you run: show the PNG at 100 %, measure the two distances the board file's "Ruler check" line names (between
the crosses in the corner rings), and put your sizes into the `board:` block of all four configs:

```bash
mvis board check <path to MVIS>/examples/boards/coded_dotboard_hollow_12x7_2560x1440_mvis.yaml --measured ACROSS,DOWN   # mm
```

The recipe is the one of the circle grid example ([looper_dotboard](../looper_dotboard/README.md)): each camera on
its own, the three results merged, then one camera + IMU solve with the camera intrinsics left free.

```bash
E=<path to MVIS>/examples/configs/looper_hollow_dotboard    # this folder

mvis cam -c $E/cam_only_cam0.yaml
mvis cam -c $E/cam_only_cam1.yaml
mvis cam -c $E/cam_only_cam2.yaml                     # colour camera, rolling shutter (readout estimated)
python $E/../looper_dotboard/merge_cam_only.py -o out/hollow-dotboard-01/camera_input.yaml \
  out/hollow-dotboard-01/cam_only_cam0.yaml out/hollow-dotboard-01/cam_only_cam1.yaml out/hollow-dotboard-01/cam_only_cam2.yaml
mvis cam-imu -c $E/cam_imu.yaml                       # -> out/hollow-dotboard-01/cam_imu.json + report
```

Notes:
- A frame counts when it shows a full 4 x 4 block of whole dots and at least 12 dots read as ring or solid. Dots cut
  by the image border are left out.
- Keep the dots small in the image (stay back from the screen): with one dot size the dot-centre bias of a close
  view goes into the poses and the intrinsics instead of showing in the residual.
- Fast motion blurs a ring's hole shut; such frames are left out, they are not misread. Move slowly.
- On our own unit one take of this board, run with these configs, gives a reprojection RMS of 0.20 px; five takes
  over two days give 0.20 to 0.26 px. The size-code 12 x 7 board on the same unit: 0.24 px; the circle grid:
  0.24 px. These differences are inside the spread between takes.
- Keep a second copy of the board out of view (a phone that shows the camera's live preview): the detector reads
  it as the board and the solve breaks.
- Another camera: keep the `board:` block, change the camera names, lens models and IMU noise values.
