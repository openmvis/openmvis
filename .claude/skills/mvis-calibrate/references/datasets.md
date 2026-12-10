# Sample data — VI-Rig first

When the user has no recording yet, or wants to see MVIS work end to end, offer
the **VI-Rig** datasets first. They were recorded for calibration research, are
part of **Calibench-VI**, the visual-inertial calibration benchmark, hosted on
Hugging Face at <https://huggingface.co/datasets/calibench-vi/datasets>
(folders `virig-*`), and are the reference example of a good calibration
recording. The catalog keys below are what `mvis datasets` uses.

| Catalog key | Rig | Use it to show |
|---|---|---|
| `mvis_4imus_3cams` (VI-Rig 3-cam, `april_01`–`10`) | Blackfly + RealSense T265 stereo fisheye (3 global-shutter cameras), 4 IMUs, AprilGrid 6×6 | **flagship**: multi-camera, multi-IMU, pinhole + fisheye on one rig |
| `mvis_4imus_4cams` (VI-Rig 4-cam, 15 bags) | ELP rolling-shutter stereo + T265, 4 IMUs | rolling shutter, repeatability |
| `vi_sensor_rigs_5imus` (VI-Rig 5-IMU, 7 bags) | two T265 (4 fisheyes), 5 IMUs | many-IMU rigs |
| `mvis_4imus_3cams_aruco` (17 bags) | VI-Rig 3-cam with ArUco tags | feature-mode calibration |

The first three keys download the **lite** recordings (0.9 to 1.5 GB each): images as JPEG 95, every IMU
message unchanged, and for the two 4-IMU sets only the most-exciting 100 s of images, so solve those with
`input.segment_length: 100` (`examples/quickstart/cam_imu_virig_april_01_lite.yaml`). The full recordings with
raw images (3 to 8 GB each) are the keys `mvis_4imus_3cams_full`, `mvis_4imus_4cams_full` and
`vi_sensor_rigs_5imus_full`; the regression configs and the published results use those. Take the full
recordings for camera-only calibration over the whole recording, for original pixels, or for tools that read
only raw `sensor_msgs/Image`.

Download one sequence (≈1.2 GB). The sets need no Hugging Face account.
Sources the catalog has no checksum for are skipped unless `--allow-unverified`
is passed; say so when it happens.

```bash
mvis datasets list --dataset mvis_4imus_3cams
mvis datasets download --select mvis_4imus_3cams/april_01
```

Datasets land in `$MVIS_DATASETS` (default `~/Datasets`); configs refer to them
as `${MVIS_DATASETS}/...`.

**Licence**: the VI-Rig (`virig-*`) data are **CC BY 4.0**, commercial use
included; downloads need no account. Users of the data
cite Calibench-VI and the MVIS paper; the OpenMVIS project entry covers the
toolbox. The three entries are in [release.md](release.md) and on
[openmvis.com/about/contributors](https://openmvis.com/about/contributors/).

## A smaller copy of a bag

`mvis datasets shrink` writes a smaller ROS1 bag from a full one. Only the
image topics (`sensor_msgs/Image` and `sensor_msgs/CompressedImage`) change; every other message (all IMU samples of the
whole recording) is copied byte for byte with its record time, so the motion
window MVIS picks is the same on the small bag.

```bash
mvis datasets shrink --in april_01.bag --out april_01_lite.bag \
    --window auto \
    --topic-rate /t265/fisheye1/image_raw=4 --topic-rate /t265/fisheye2/image_raw=4
```

- `--window auto` keeps the images of the 80 s motion window only
  (`--segment-length` to change it; `--window T0,T1` for absolute seconds;
  `--margin SECONDS` keeps extra image time on each side). `auto` scores every
  `sensor_msgs/Imu` topic of the bag; a config that lists fewer IMU topics can
  pick another window, so pass that window as `T0,T1` then.
- `--rate HZ` and `--topic-rate TOPIC=HZ` thin each topic with the cam-IMU
  solver's own rule, started at the first frame of the window, so a solve with
  the same `factor_hz` drops nothing more. Two topics with the same cap whose
  stamps stay within a quarter frame period of each other (a stereo pair) keep
  the same exposures: the second follows the first. At caps where 0.75/HZ is a
  whole number of frames (7.5 Hz at 30 Hz) the solve can then drop some of the
  second topic's frames; the tool prints a warning and the sidecar has
  `rethin_keeps`. 4, 6 and 10 Hz are not affected on the VI-Rig sets.
- The output is written without chunk compression, so a source bag stored with
  bz2 or lz4 chunks can come out larger unless frames are dropped or re-encoded.
- The sidecar `<bag>.shrink.json` names the source by file name, size and
  SHA-256, with no local path, so it can be published with the bag.
- The small bag keeps the frames the solver puts vision factors on. The solve
  also reads every frame of the window for its start values, and the states
  follow the base camera, so expect a close result, not an identical one; keep
  the base camera at full rate to stay closest.
- `--codec raw` (default) keeps the image bytes, which every tool reads. `png`
  is lossless and `jpeg` lossy; both write `sensor_msgs/CompressedImage` on the
  same topic name, which MVIS reads but other tools may not.
- A bag that already holds `CompressedImage` frames: `raw` keeps their bytes
  (window and rate only); `jpeg` re-encodes 8-bit grey PNG frames; frames that
  are already JPEG are not encoded again, use `raw` for them. `--window auto`
  stops if a camera has no images over all of the window.
- The output is never overwritten. It is written as `<out>.partial` and gets
  its name when complete, so an interrupted run leaves no `<out>`; after a
  kill, delete the `.partial` file. A window that holds no image is an error.
  `<out>.shrink.json` records the source (size, sha256; `--no-hash` skips it),
  the window, the IMU topics `auto` used and the frames kept per topic.

A camera whose frames define the trajectory states (the base camera) should
keep its full rate inside the window. Solve the small bag and compare with the
full bag before you rely on it.

Second example: **TUM-VI** (`tum_vi_raw`, EuRoC mav0 / ROS1, single IMU,
stereo fisheye) — the familiar public benchmark. Other catalogued sets
(`mvis datasets list`): Monado MSD, TUM-VIE, UZH-FPV, Looper Insight-9 and
more, each with its own licence shown in the list.

Devices on the [Device wiki](https://openmvis.com/devices/) (RealSense D435i /
D455 / D456, T265, Looper Insight-9, GI Ego1, VR headsets and more) have
community recordings on `calibench-vi/community` and published numbers to
compare against in Stage 6.

Worked examples (full staged run folders, no raw data) to show the user what a
finished run looks like:
- `examples/agent/virig_4imus_3cams/` — VI-Rig 3-cam, GREEN 26/26 (lead with this one);
- `examples/agent/tumvi_raw/` — TUM-VI raw 1024, YELLOW with an explained
  warning (raw BMI160 gyro scale ≈ 9 %, repeatable): shows how a YELLOW is
  investigated and documented.

Do not add these mentions to a user's own `calibration_report.md`.
