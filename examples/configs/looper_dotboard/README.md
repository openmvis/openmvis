# Looper Insight 9 on a circle grid (dot board)

A worked example for `board_type: dotboard` ([doc/board_dotboard.md](../../../doc/board_dotboard.md)): our own
Looper Insight 9 (global-shutter stereo pair at 20 Hz, rolling-shutter colour camera at 10 Hz, IMU at 400 Hz,
firmware 2.1.6), moved by hand in front of the 5 x 7 circle grid shown full screen on a monitor
([examples/boards](../../boards/README.md)). Three takes of the board and one chessboard take for comparison are on
the Hugging Face Hub in [`calibench-vi/community`](https://huggingface.co/datasets/calibench-vi/community/tree/main/looper-insight9)
under `looper-insight9/`, CC BY 4.0. These configs run take 01; for take 02 or 03 change `01` to `02` or `03` in
the bag name and the output paths.

The recipe is the one we use for this device: each camera on its own first (camera only), the three results merged
into one file, then one camera + IMU solve with the camera intrinsics left free.

```bash
pip install "pymvis[ros1]>=0.5.2"     # ros1: reads the bag
hf download calibench-vi/community --repo-type dataset \
  --include "looper-insight9/data/looper_dotboard_01.bag" --local-dir .
cd looper-insight9
E=<path to MVIS>/examples/configs/looper_dotboard    # this folder

mvis cam -c $E/cam_only_cam0.yaml                     # left stereo camera
mvis cam -c $E/cam_only_cam1.yaml                     # right stereo camera
mvis cam -c $E/cam_only_cam2.yaml                     # colour camera, rolling shutter (readout estimated)
python $E/merge_cam_only.py -o out/dotboard-01/camera_input.yaml \
  out/dotboard-01/cam_only_cam0.yaml out/dotboard-01/cam_only_cam1.yaml out/dotboard-01/cam_only_cam2.yaml
mvis cam-imu -c $E/cam_imu.yaml                       # -> out/dotboard-01/cam_imu.json + report
```

| file | what |
|---|---|
| `cam_only_cam{0,1,2}.yaml` | camera only, one camera each, from the bag; equidistant lens model; the board's dot positions refined (`board_points`) |
| `merge_cam_only.py` | puts the three camera-only results into the one intrinsics file `camera_input.path` reads |
| `cam_imu.yaml` | three cameras + IMU: extrinsics, time offsets, the colour camera's readout, IMU intrinsics (`calyx`), gravity-to-accelerometer delay `t_ga` |

The Hub folder holds the same configs under `config/dotboard-01/` and our results under `results/dotboard-01/`, so
you can compare your run with ours; there `camera_input.yaml` is our merged camera-only result: point `camera_input.path` at
`config/dotboard-01/camera_input.yaml` to start at the camera + IMU step.

Notes:
- The stereo frames were recorded as JPEG quality 95 and are stored decoded in the bag; the colour camera is turned
  into sensor orientation (its rows are the readout direction) and stored grey.
- Firmware 2.1.6 changed the device's timing: `t_ga` is about -0.9 ms here, against about -5.3 ms in the earlier
  2.1.0 takes in the same Hub folder. Compare numbers within one firmware.
- The whole board must be in view for a frame to count, so the image corners get fewer points than with an
  AprilGrid.
