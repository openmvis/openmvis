# Looper Insight 9 on a coded dot board

A worked example for `board_type: coded_dotboard` ([doc/board_coded_dotboard.md](../../../doc/board_coded_dotboard.md)):
a Looper Insight 9 (global-shutter stereo pair, rolling-shutter colour camera, IMU) moved by hand in front of the
12 x 7 coded dot board shown full screen on a monitor
([examples/boards](../../boards/README.md), `coded_dotboard_12x7_2560x1440.png`). The large/small dot pattern says
which dots a frame shows, so frames with part of the board count: push the board out of the image edges and
corners while you record.

There is no public recording of this board yet. The configs expect your own take as a EuRoC folder
(`data/coded_dotboard_01/mav0` with `cam0`, `cam1`, `cam2` and `imu0`), the colour camera turned into sensor
orientation so its rows are the readout direction.

Before you run: show the PNG at 100 %, measure the two distances the board file's "Ruler check" line names, and put
your sizes into the `board:` block of all four configs:

```bash
mvis board check <path to MVIS>/examples/boards/coded_dotboard_12x7_2560x1440_mvis.yaml --measured ACROSS,DOWN   # mm
```

The recipe is the one of the circle grid example ([looper_dotboard](../looper_dotboard/README.md)): each camera on
its own, the three results merged, then one camera + IMU solve with the camera intrinsics left free.

```bash
E=<path to MVIS>/examples/configs/looper_coded_dotboard    # this folder

mvis cam -c $E/cam_only_cam0.yaml
mvis cam -c $E/cam_only_cam1.yaml
mvis cam -c $E/cam_only_cam2.yaml                     # colour camera, rolling shutter (readout estimated)
python $E/../looper_dotboard/merge_cam_only.py -o out/coded-dotboard-01/camera_input.yaml \
  out/coded-dotboard-01/cam_only_cam0.yaml out/coded-dotboard-01/cam_only_cam1.yaml out/coded-dotboard-01/cam_only_cam2.yaml
mvis cam-imu -c $E/cam_imu.yaml                       # -> out/coded-dotboard-01/cam_imu.json + report
```

Notes:
- A frame counts when it shows a full 4 x 4 block of whole dots and at least 12 dots of known size. Dots cut by the
  image border are left out.
- Another camera: keep the `board:` block, change the camera names, lens models and IMU noise values.
