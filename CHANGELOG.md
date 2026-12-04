# Changelog

All notable changes to MVIS are recorded here. Versions follow
[Semantic Versioning](https://semver.org/); 0.x releases may change the config schema.

## [Unreleased]

### Fixed

- **Quick start config runs from the public repository:** `examples/quickstart/cam_imu_virig_april_01_lite.yaml`
  was missing from the public tree in 0.4.4, and it read its camera prior from a folder that is not published.
  The prior now sits beside it (`examples/quickstart/mvis_4imus_3cams_calib.yaml`, same values).

## [0.4.4] — 2026-12-03

Changes since 0.4.3: the VI-Rig datasets download as small "lite" recordings by default, a tool to make such copies,
fisheye edge views, gap-fill states for multi-camera camera + IMU solves, and a fix to the motion window. Results
of a multi-camera camera + IMU solve can differ from 0.4.3 where gap-fill states are added (see Changed); set
`solve.fill_state_gaps: false` for the 0.4.3 behaviour.

### Changed

- The VI-Rig catalog keys `mvis_4imus_3cams`, `mvis_4imus_4cams` and `vi_sensor_rigs_5imus` now download the lite
  recordings (0.9 to 1.5 GB each instead of 3 to 8 GB: images as JPEG 95, every IMU message unchanged; the two 4-IMU
  sets keep the most-exciting 100 s of images, so solve them with `input.segment_length: 100`). They are saved next
  to the full recordings as `<name>_lite.bag`. The full recordings moved to the new keys `mvis_4imus_3cams_full`,
  `mvis_4imus_4cams_full` and `vi_sensor_rigs_5imus_full` (on the Hub under `<dataset>/full/`); the regression
  configs still read them. New quick-start config `examples/quickstart/cam_imu_virig_april_01_lite.yaml`.
- Camera + IMU gap-fill states (`solve.fill_state_gaps`, on by default, no effect with one camera): states are added
  at the other cameras' frames inside gaps of the base camera longer than `max_interp_dt` and before / after its
  frames, where those frames were dropped before.
- Camera-only: the extrinsic initialisation pairs same-instant frames before hand-eye, and the diverged-pose checks
  judge each pose on its observed corners.
- Camera + IMU runs with `window_mode: motion` warn when a camera's board detections span less than 90 % of the
  chosen window. The window comes from the IMU data alone, so on a recording that holds images for only part of it
  (a lite bag solved with another `segment_length`) the solve used fewer frames than asked, without a message.

### Added

- Fisheye edge views (`board.detection.edge_views`, off by default; `doc/fisheye_edge_views.md`): AprilGrid
  detection at the rim of fisheye cameras (75-100+ deg off-axis) through virtual pinhole views, for every fisheye
  model MVIS supports, with the `l2pro` preset, per-camera overrides and `mvis check` checks. The views reach the
  lens model's valid range within the frame (optional cap `views.theta_max_deg`); there is no lens image circle.
- Process-pool detection for the cam-IMU loaders and camera-only runs (`board.detection.workers`: `auto` =
  physical cores); used by default only with edge views on. Same detections as the serial path.
- `board.detection.large_image_threshold` (aprilgrid's LIT) and `board.detection.fast_paths`: bit-identical
  aprilgrid fast paths (OpenCV threshold, numpy contour filter, packed-code decode), on by default.
  With the defaults, detections and detection-cache file names are unchanged.
- `mvis datasets shrink --in SRC.bag --out DST.bag` writes a smaller copy of a ROS1 bag for calibration. Only the
  `sensor_msgs/Image` topics change: `--window auto` (or `T0,T1`) keeps the images of the motion window, `--rate` and
  `--topic-rate TOPIC=HZ` thin frames with the cam-IMU solver's own rule (a synchronised stereo pair with the same cap keeps the same
  exposures), and
  `--codec png|jpeg` writes `sensor_msgs/CompressedImage` on the same topic (`raw`, the default, keeps the image
  bytes). Every other message is copied byte for byte with its record time. The source is never changed, the output
  never overwritten, and `DST.bag.shrink.json` records the source, the window and the frames kept. Also importable
  as `mvis.datasets.converters.rosbag_shrink.shrink_rosbag`.

### Fixed

- The motion window (`window_mode: motion`) no longer starts before the recording when the first IMU messages carry
  stale header stamps (VI-Rig `/t265/imu`: 160–270 s early). On two VI-Rig 4-camera recordings a 100 s window began
  31 s and 53 s before the first image. A window that was already inside the data is unchanged: all published
  80 s rows of the VI-Rig sets keep their window.

## [0.4.3] — 2026-12-01

Changes since 0.4.2: the dataset downloader works again, and needs no Hugging Face account. No change to any solver;
the same config gives the same calibration as on 0.4.2.

### Changed

- The Calibench-VI datasets on Hugging Face (`calibench-vi/datasets`, `calibench-vi/community`) need no account
  since 2026-12-01. The README, licence note, agent docs and dataset cards no longer ask for a login, and the
  downloader's 401/403 message now speaks of a gated or private repository in general.

### Fixed

- `mvis datasets download` failed with "404 Not Found" for every recording hosted in `calibench-vi/datasets` (59
  files): the catalog pointed at a Hub commit that no longer exists since the repository's history was squashed on
  2026-11-14. The links now point at the current commit (`22e307a3`); sizes and SHA-256 are unchanged.

## [0.4.2] — 2026-11-30

Changes since 0.4.1. The same config gives the same calibration as on 0.4.1 (the full regression suite, re-run on
this code with fresh corner detection, matches the published results); a cam-IMU run now also keeps its
detection database next to its summary.

### Added

- A cam-IMU run with no `input.cache_dir` saves `<summary stem>.mvisdb` next to the summary, with the run
  attached, so the run can be read again later (for example to build a digital twin of it). Switch:
  `output.save_mvisdb`, default on. The file is replaced by each run and removed when a run fails; it is never
  read as a detection cache. `cam_imu.json` `mvisdb.relative_to` says whether its path is relative to
  `cache_dir` or to the summary.
- `DatabaseManager(read_only=True)` opens a `.mvisdb` without changing the file, its folder or its schema
  version; an older file is migrated in memory only. It works in a folder that is not writable.
- `Twin.from_mvisdb(summary=...)` resolves both kinds of path, and a twin read from a `.mvisdb` records its
  source (file name, run id, content hash, config hash and MVIS commit).

### Changed

- Dataset licence: every recording hosted in `calibench-vi/datasets` and `calibench-vi/community` is
  CC BY 4.0, commercial use included. Access stays gated. The licence of every dataset is listed at
  https://openmvis.com/about/license/#datasets; the catalog, `COMMERCIAL-LICENSE.md`, the agent docs, the
  generated dataset cards and the example config comments follow it. Third-party recipe datasets and the code
  licence (GPL-3.0-only plus a commercial licence) are unchanged.
- The simulator examples `virig_4imus_3cams`, `elp_t265`, `guide06c_60` and `guide60b` are CC BY 4.0,
  commercial use included.

### Fixed

- A EuRoC IMU stream stored under its folder name (`imu0`) matches a config topic `/imu0`.

## [0.4.1] — 2026-11-25

Changes since 0.4.0. The same config gives the same solve as on 0.4.0; the example configs now set the
local `gravity:`, and the report names the place given in its comment.

### Added

- The cam-IMU report names the place from the comment after `gravity:`: `gravity: 9.8013   # m/s², Newark,
  Delaware` gives "9.8013 m/s² — set in config for Newark, Delaware; vs 9.81: -0.09 %" (HTML, text, and
  `cam_imu.json` `gravity_place`; `mvis check` shows it too). A leading unit is dropped and the place ends at
  the first `;`. With `site:` the site name is used, as before.

### Changed

- Configs people copy now set the local gravity first: `gravity: 9.8013   # m/s², Newark, Delaware`.
  `doc/local_gravity.md` leads with `gravity:` and explains `site:` in the text; the run-log hint, the
  mvis-calibrate cam-IMU template and `examples/configs/example_estimate.yaml` do the same, and the agent
  asks where the data was recorded.
- The published cam-IMU example configs set `gravity:` at the local value (VI-Rig and T265: Newark 9.8013;
  TUM-VI: Garching 9.8077; UZH-FPV: Dübendorf 9.8070; WHUVID ZED2: Wuhan 9.7936), as do the two agent
  examples. Results published from these configs before this change were solved at 9.81: their
  accelerometer scale differs by 0.02-0.17 % from a re-solve. Regression configs are unchanged.

## [0.4.0] — 2026-11-24

Changes since 0.3.0. A config that ran on 0.3.0 runs unchanged: without `gravity:` or `site:`
the solve keeps 9.81, as before.

### Added

- Cam-IMU report (HTML, text, `cam_imu.json` `gravity_site`) names the gravity used and its site: city,
  latitude, longitude, altitude. `site:` accepts `longitude_deg` (a label; g ignores it). Regression rows that
  keep 9.81 (VI-Rig, ELP, ELP+T265, TUM-VI) now give `gravity: 9.81` plus their site, so g is unchanged.
- Local gravity in camera + IMU solves: `gravity:` (m/s²) or `site: {latitude_deg, altitude_m}`
  (WGS84 normal gravity). The accelerometer scale absorbs g_true / g_used, so the fixed 9.81
  read it 0.23 % high in Shenzhen and up to 0.30 % at the equator. Neither key: 9.81, results
  unchanged. The value used is recorded in the results, the calibration YAML, the report and
  the run database (whose world frame used to say 9.80665). Without either key the run log
  warns that 9.81 is in use (`mvis check` still passes). `doc/local_gravity.md` lists latitude and altitude
  for common recording places.
- Regression families T13 and T14, the first on a ChArUco board: ALG Tech's AVS111C-Y
  global-shutter and AVS115D-Y rolling-shutter stereo modules with their IMU, one
  recording each, camera + IMU in both IMU models, at Shenzhen's gravity (`site:`). They
  are full tier only (`Family.seed_level`), so the fast and mid gates are unchanged; full
  grows from 176 to 180 rows. Kalibr and Basalt have no comparison rows for them.
- Regression family T11 (Looper Insight-9, recorded in Shenzhen) runs at the local gravity
  (`site:`); its 20 baselines were re-blessed. Unlike T13 / T14, where only the accelerometer
  scale moved (by exactly 9.7879 / 9.81), the Looper rig's weak focal / depth constraint lets
  gravity reach the focal lengths too: fx -0.11 %, lever up to +0.4 mm, accel scale x 0.9977-0.9988;
  reprojection unchanged. A 9.81 control on the same code reproduced the old baselines.
- Regression family T12 (Monado MGC, HP Reverb G2) runs at Córdoba's gravity (`site:`; the recording
  place, confirmed by the dataset's first author); its 8 baselines were re-blessed. Accel scale
  x 0.9984-0.9992; focal length <= 0.04 px, lever <= 0.05 mm, td <= 0.006 ms; reprojection unchanged.
- Board and multi-camera cam-IMU runs report failed init checks (`g_norm_ok`, `scale_ok`): a log
  warning, a line in the text report, and an `init_gates` block in `cam_imu.json` (gravity norm, scale,
  pass/fail per check). They judge the seed, not the solve, so `ok` still follows the solve only.

### Fixed

- Gyro-only auxiliary IMUs: the time offset was applied twice (the window was already shifted by the
  seed td), so a 50 ms offset came out as 0.35 ms; it now comes out as 49.85 ms. No example or
  regression config uses `gyro_only`.
- Cam-IMU report: the bias values labelled "mean" are the first state's and now say so; the bias
  evolution plot shows the per-state biases, each axis minus its own mean (in the legend), instead of
  a straight first-to-last line.

## [0.3.0] — 2026-11-22

Changes since 0.2.0. A config that ran on 0.2.0 runs unchanged.

### Added

- ChArUco boards (`board_type: charuco`): chessboard corners named by ArUco markers, so
  partly visible boards are used. `rows`/`cols` count squares; the dictionary
  (`aruco_dict`, or OpenCV's `dictionary`) is required. Corners are refined with
  `cornerSubPix` (`charuco_refine`, on by default), since OpenCV's own are about 0.49 px
  off. All corners are used (`corner_subsample` has nothing to thin). `mvis doctor`
  checks the board block. The full results YAML records the ChArUco layout. Needs
  OpenCV >= 4.7 (the `aruco` extra now asks for it). See `doc/board_charuco.md`.

## [0.2.0] — 2026-11-19

Changes since 0.1.0. Results files gain fields; nothing is removed or renamed, and a
config that ran on 0.1.0 runs unchanged.

### Added

- ROS2 bags are read with `rosbags`, with no ROS install: the bag folder, or one
  `.db3` / `.mcap` file, in camera-only (`source_type: ros2bag`) and cam-IMU
  (`input.format: ros2`) runs, and `mvis inspect` lists their streams. Times are
  the header stamps, as for ROS1. `mvis roundtrip` and `apply-calib` stay
  ROS1-only. The `ros1` extra needs `rosbags>=0.11.6`, which reads ROS2 bags whose
  type hashes are empty (bags written by converters, such as the Hilti-Trimble
  2026 calibration bags).
- Reprojection statistics per camera and overall: mean, median, standard
  deviation, P90, P95 and max, also for the inlier population (corners within
  3 px), in the results (`cam_imu.json`, the camera-only result) and both reports.
- Camera-only runs with `estimate.board_points` on a corner subsample warn that the
  dropped corners keep their prior heights; `corner_subsample: all` estimates every
  corner at about 1.8x the solve time.
- The Kalibr `camchain-imucam` export names the topic each camera was read from
  (`rostopic`), not `/cam<N>/image_raw`.
- Dataset catalog: the Hilti-Trimble SLAM Challenge 2026 calibration (recipe only).
- Examples: WHUVID ZED2 configs (camera-only and cam-IMU, global and rolling shutter).

### Changed

- Reports redesigned, camera-only and cam-IMU alike: a Summary with "Calibration
  parameters by sensor" folds, per-camera tabs, graded cells, aligned numeric
  columns with one precision per unit, a lettered and closed Appendix, a print /
  PDF view, a Board Shape section whenever the board shape was estimated, and IMU
  Residuals per state block (rotation, position, velocity, gyro and accel bias
  steps). The rig table shows reprojection median and P95; the calyx `Dw` shows as
  R · U; a σ that rounds to zero (a pinned parameter) is left out; a sub-µs readout
  shows as global shutter. The "Within 3.0 px" table is gone.
- Reports name the installed version (they said v0.1.0 whatever the version).
- AprilGrid detection skips the upscale pass when the native pass already decodes
  the board, counting only this board's tags.

### Fixed

- A camera-only solve that runs out of iterations, or stops at its damping cap,
  with most of its cost still predicted to go is solved again with diagonal damping
  from its start, as the cam-IMU solve does after a stuck stop
  (`mvis.calibration.lm_rescue`); every other solve is unchanged. The rescue report
  is written to the result as `lm_rescue`, and `mvis verdict` grades a result RED
  when LM is still stuck after the rescue (`lm_rescue.failed`).
- `mvis roundtrip` runs `apply-calib` through the interpreter it runs in, not the
  `mvis` found on `PATH`.

## [0.1.0] — 2026-11-15

First public release of MVIS, the calibration toolbox of the OpenMVIS project,
as the Python package `pymvis` (import and CLI `mvis`). Linux and macOS,
Python 3.11 and 3.12. Everything below describes the toolbox as it ships; there
is no earlier public version to compare against.

### Calibration

- Camera calibration (`mvis cam`, `mvis run` with `mode: cam`): single- and
  multi-camera intrinsics, distortion, extrinsics, camera-camera time offset and
  rolling-shutter readout, on a GTSAM factor graph with analytical Jacobians,
  quality gating, an outlier-driven second pass with a pathology guardrail, and
  a `corner_accounting` block in every result (corners used, past the fold,
  otherwise invalid, frames without a pose, outliers, largest incidence angle).
- Camera-IMU calibration (`mvis cam-imu`, `mode: cam-imu`): joint discrete solve
  for camera-IMU extrinsics, time offset, readout, camera intrinsics, IMU
  intrinsics (`kalibr`, `rpng` or `calyx` model; `Dw`/`Da`, optional `Tg`),
  biases, the base IMU's gyro-accel time offset `t_ga`, and aux-IMU extrinsics and
  time offsets, for single or multi cam/IMU rigs. Per-IMU `gyro_only` mode for an
  IMU with an unreliable accelerometer. `input.bags` calibrates a whole dataset
  family from one config.
- Eight camera models, usable in both modes and mixed within one rig: `radtan`,
  `equidistant`, `kb4`, `fov`, `double_sphere`, `eucm`, `ucm` and `omni_radtan`
  (experimental). `kb4` (Kannala-Brandt, theta from atan2) is valid past 90 deg up
  to its first fold and is what `fisheye` and `kannala_brandt` mean; name
  `equidistant` for the gtsam model that stops at 90 deg. `kb4` exports to Kalibr
  as `pinhole` + `equidistant` (same polynomial; the export warns when the fit used
  corners past 90 deg). `equidistant` does not project points at z <= 0 and warns
  to switch to `kb4` when a fit has such corners.
- `estimate:` block (see `doc/estimate_config.md`) to choose what is solved and
  what is pinned, including the board shape (`board_points`), on both modes. With
  `board_points` off the board is held at its given shape.
- Defaults: camera-only `corner_subsample: two_anti` (two diagonal corners per
  AprilTag; one corner moves the principal point by up to 0.8 px), cam-IMU `all`;
  `estimate_t_ga: true` in cam-IMU runs; the `mvis` CLI pins BLAS to one thread
  (`doc/blas_threads.md`).

### Input and output

- Inputs: image folders, timestamped images, ROS1 bags (`sensor_msgs/Image` and
  PNG or JPEG `sensor_msgs/CompressedImage`), ROS2 bags and EuRoC / ASL folders.
  Every reader decodes frames through one rule (`mvis.io.image_decode`): mono16
  is shifted or min-max stretched, colour becomes grey with OpenCV luma, image
  folders keep the sensor's stored orientation, and an unknown encoding or a frame
  of the wrong size stops with an error.
- Boards: AprilGrid (`aprilgrid`), chessboard, ArUco.
- Kalibr interop (`mvis.io.kalibr`): read and write `camchain` and
  `camchain-imucam`, load AprilGrid targets from Kalibr YAML.
- Output: YAML calibration files, JSON results and self-contained HTML reports for
  both modes (`doc/cam_imu_report.md`), optional Rerun 3D view
  (`scripts/visualize_result.py`).
- `mvis datasets`: catalog, download and verification of the Calibench datasets
  on Hugging Face (VI-Rig first, then TUM-VI and the converted third-party sets).

### Tools

- `mvis apply-calib`: apply a cam-IMU calibration back onto a raw ROS1 bag
  (IMU intrinsics and bias removed, streams re-stamped by `td` on the header
  clock, accel shifted by `t_ga`, optional undistortion), streaming so memory does
  not grow with the bag; `--no-imu-intrinsics`, `--no-td`, `--no-t-ga`,
  `--keep-bias`, `--undistort` and `--strict` switch each step. The same
  implementation (`mvis.recalib.apply.apply_calibration`) drives
  `scripts/recalib_batch.py` and the stand-alone `tools/ros1_recalib`.
- `mvis roundtrip`: calibrate, apply, recalibrate and grade the collapse of the
  IMU intrinsics and biases with a PASS/FAIL report.
- `mvis check` (environment, smoke solve, config lint), `mvis inspect` (dataset
  summary) and `mvis verdict` (grade a finished result), all with `--json`.
- Simulator (`mvis.simulation`) with digital twins of real recordings and the
  simulator examples in `data/sim_examples/` (`mvis.simulation.examples`,
  `load_example` / `simulate`); the wheel ships `twin_gs`.

### Licence

GPL-3.0-only, with a commercial licence for closed-source products
(`COMMERCIAL-LICENSE.md`).
