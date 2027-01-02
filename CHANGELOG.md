# Changelog

All notable changes to MVIS are recorded here. Versions follow
[Semantic Versioning](https://semver.org/); 0.x releases may change the config schema.

## [Unreleased]

## [0.6.0] — 2027-01-02

### Added

- `board.detection.edge_views.fit_filter` (`true` | `auto` | `false`, default `true`): the board-fit filter, which drops a tag or point that does not fit its board neighbours, is now its own switch and on by default for every camera with a solved lens model (cam-IMU with `camera_input.path`, the camera-only edge pass), with or without edge views. `auto` is the earlier behaviour (only cameras with edge views), `false` never drops, so edge views only add tags. Detection logs how many tags or points the filter removed per camera. **Behaviour change:** cam-IMU runs without edge views now filter too (after detection, on the plain detections: caches and the stream store are unchanged and still reused).

- **`mvis board`**: make, check and import calibration boards ([doc/board_generator.md](doc/board_generator.md)).
  - `mvis board make` draws a circle grid, chessboard, AprilGrid, ChArUco, ArUco grid or coded dot board for a
    screen (PNG on whole pixels) or for print (true-scale PDF or SVG with 100 mm scale bars), and writes its MVIS
    board file and, for a chessboard or an AprilGrid, Kalibr's target file.
  - `mvis board check` checks a board file, says which distances to measure with a ruler, rescales the file from
    the measurement (`--measured`; refuses a stretched screen or print) and tries MVIS's detector on an image
    (`--image`).
  - `mvis board import-calibu` reads a Calibu board PDF, EPS or SVG; `mvis board list` and `mvis board code`.
- **Text line on screen boards:** `mvis board make --screen` writes a small grey line into the image's white margin:
  OpenMVIS, the guide's address, the board in pixels, the name of its board file and the command for another
  screen. It never touches the pattern (under it, or turned into the left margin when the bottom margin is thin;
  left out when no margin has room). `--no-caption` leaves it out. The shipped boards are found with the same
  point IDs with and without it (600 rendered views per board; largest shift of a point 0.05 px).
- **Boards** (`examples/boards/`): eleven boards, each as a 2560 x 1440 PNG and a print PDF with its board files:
  circle grid, a circle grid with dots twice as big (for working farther from the screen), chessboard 10 x 7,
  AprilGrid 6 x 6, ChArUco 14 x 9, three coded dot boards (20 x 11, 15 x 8, 12 x 7 dots) and the same three
  sizes as hollow coded dot boards (hole half the dot, crosses in the corner rings). A test
  regenerates them.
- **Coded dot boards** (`board_type: coded_dotboard`, [doc/board_coded_dotboard.md](doc/board_coded_dotboard.md)):
  a grid of large and small dots whose pattern says which dots a view shows, so a view of part of the board counts.
  Calibu's seed boards and presets, or your own code; `mvis board make coded_dotboard` draws one.
  A worked example for a stereo + colour + IMU device is in `examples/configs/looper_coded_dotboard/`.
- **Hollow coded dot boards** (`board.code_kind: hollow`, `board.hole_diameter`): every dot one size, a ring for
  code bit 1 and a solid dot for bit 0, so the two kinds of dot share one centre bias. `mvis board make
  coded_dotboard --code-kind hollow` draws one for a screen or for print; the detector reads the bit at the
  dot's centre. Ruler marks are cross arms in the holes of the three corner rings, clear of the
  centre (`--no-marks` leaves them out). A worked example is in `examples/configs/looper_hollow_dotboard/`. Tested on
  rendered images and on first takes with a real camera; see [doc/board_coded_dotboard.md](doc/board_coded_dotboard.md)
  for what it gains and costs against the size board.
- **Which coded dot board** ([doc/board_coded_dotboard.md](doc/board_coded_dotboard.md), "Which board";
  `examples/boards/README.md`): start with the hollow 12 x 7 board on a screen; hollow 15 x 8 and 20 x 11 work
  too; the size-coded 12 x 7, 15 x 8 and 20 x 11 boards stay supported. Recorded with a stereo camera and a two-lens 360°
  camera, one take per size per camera, no ground truth; not shown to be more accurate than the other boards.
  A second copy of the board in view (a phone showing the camera's live preview) breaks a solve. The doc's
  example block is now the 12 x 7 size-code board.
- `mvis board list` marks a code that has no board in `examples/boards` as "code only, no shipped board"
  (`own:10x6`; `mvis board make --code own:10x6` still works).

- **Fisheye edge views on every board** ([doc/fisheye_edge_views.md](doc/fisheye_edge_views.md)): chessboard,
  ArUco grid, ChArUco, circle grid and coded dot board take `board.detection.edge_views` as AprilGrid does. In
  camera-only runs `enabled: auto` now turns them on for any of these boards on a camera that solves to over 140°;
  cam-IMU runs still need `enabled: true`. AprilGrid detections are unchanged, bit for bit.

- **Detect once for EuRoC folders too**: the shared detection store (`input.cache_dir`, the same folder in the
  camera-only and the cam-IMU config) now serves EuRoC image folders, not only ROS1 bags, so a cam-IMU run reuses
  the camera-only run's detections. With edge views on, the cam-IMU run takes the camera-only run's edge-view
  detections of the same frames (their rim views come from the camera-only run's lens model).

### Changed

- Fisheye edge views (AprilGrid): the plain detector now runs first on the native frame (`edge_views` `native.plain`, default true) and the LIT passes only add tags, so a run with edge views never finds less on the native frame than a run without. Before, the native passes ran at one image size and their own large-image threshold and lost tags the plain detector finds (Insight 9 AprilGrid 4-5 %, Insta360 X6 6-10 %). AprilGrid results of edge-view runs change; `native.plain: false` restores the old passes. The other boards already used their plain detector.

- The board checks of `mvis check` moved into `mvis.boards.check`; their findings are unchanged.
- **Detection runs on all cores by default**, for every board with a fixed geometry: unset
  `board.detection.workers` now means `auto` (physical cores, capped by RAM) instead of one core. Detections are
  unchanged. The `MVIS_DETECT_WORKERS` environment variable sets the default for runs started from a script that
  runs several at once; `mvis regression --parallel N` sets it to each run's share of the cores; `workers: 0` in a
  config keeps one core.
- Camera-only runs on a fisheye camera that solves to over 140° now detect a chessboard, ArUco grid, ChArUco,
  circle grid or coded dot board twice (plain pass, then edge pass), as AprilGrid runs already did; set
  `edge_views: {enabled: false}` for one pass.

## [0.5.2] — 2026-12-26

Files only: a worked circle grid example and the board to show on screen. No code change; results are the same as
0.5.1.

### Added

- **Circle grid example** (`examples/configs/looper_dotboard/`): camera only per camera, merge, then camera + IMU for
  our own Looper Insight 9 (stereo + rolling-shutter colour camera + IMU, firmware 2.1.6) on take 01 of three circle
  grid takes, CC BY 4.0 on the Hugging Face Hub (`calibench-vi/community`, `looper-insight9/`), with the commands to
  download and run it.
- **Screen board** (`examples/boards/`): the 5 x 7 circle grid as a 2560 x 1440 PNG with its MVIS board file, ruler
  marks in three dots to check the size, and how to rescale it for another monitor. A test finds every dot on the PNG
  where the board file puts it (within 0.1 px).

### Fixed

- `doc/board_dotboard.md`, which the 0.5.0 notes point to, was left out of the public repo; it is in now.

## [0.5.1] — 2026-12-26

One fix for camera-only runs with fisheye edge views, on by default since 0.5.0 for lenses over 140 deg. **Results can
differ from 0.5.0** for those runs, mostly on lenses over 200 deg with the `eucm` model.

### Fixed

- **Camera-only edge views no longer replace a good result with a stuck one.** The edge pass was solved from a rough
  first lens, not from the one the plain pass had just found, and on very wide lenses the optimizer could give up
  without a single step. The poor result was kept, with exit code 0 (Insta360 X6, eucm: 0.39 px plain, 7.33 px returned).
  The edge pass now starts from the plain pass's lens (kb4, equidistant, ucm and eucm; double_sphere and omni_radtan
  keep their start from a kb4 fit). The plain result is kept when the edge-pass solve is stuck, breaks the joint solve,
  loses a camera or fits clearly worse; the log warns, and the full YAML has the reason as `edge_pass_dropped`.

## [0.5.0] — 2026-12-25

Changes since 0.4.4 (0.4.5 was prepared but not released; its changes are here). Fisheye edge views now come on by
themselves in camera-only AprilGrid runs with a lens over 140 deg, and read more tags off the rim. double_sphere and
omni_radtan start from a kb4 solution, so they work on much wider lenses. Asymmetric circle grids (dot boards) are a new
board type. A multi-camera solve that breaks is reported as a failure. **Results can differ from 0.4.4** for fisheye
cameras, for double_sphere and omni_radtan, for synchronized rigs that rarely share a view of the board, and for camera +
IMU runs (the state each frame is anchored on). `edge_views: {enabled: false}` and `solve.vision_imu_anchor: lower` bring
back two of the earlier behaviours; plain detection is unchanged.

### Added

- **Dot boards** (`board_type: dotboard`, 2026-12-13): OpenCV's asymmetric circles grid (whole board in view).
  Dots are found on the image divided by its local white, as solid elliptical blobs at three levels relative to
  that white, centred on their darkness; `cv2.findCirclesGrid` only orders them and may not add or swap a point;
  a dot off a cubic fit of its neighbours (a homography on boards under 11 dots) is dropped. Robust to a grey, unevenly lit screen and to clutter
  (2026-12-20, Looper Insight 9 takes: board found in 99 / 96 / 93 % of left / right / RGB frames, was
  96 / 89 / 73 %). `rows` counts rows of dots and must be odd, so ids can't flip under a 180 degree turn; `cols` counts dots per row; `square_size` is OpenCV's spacing (dots in a row 2x
  apart); `dot_diameter` goes to the results. All points are used (`corner_subsample` has nothing to thin).
  The focal-length initialisation fits lines through straight dot columns (`grid_rc`). `mvis doctor` checks
  the board block. Dot centres are measured as image centroids, with no tilt-bias correction. See
  `doc/board_dotboard.md`.
- **`board.detection.tag_decode.threshold: mid`** (opt-in; `auto` default since 2026-12-08, see Changed): AprilGrid bits read against a per-tag
  threshold (midpoint of the border ring's median and the inner bits' 90th percentile) instead of aprilgrid's
  mean + 20, which reads dark and low-contrast tags as all black. Off by default (bit-identical); a set option
  changes the detection cache key. TUM-Fisheye, edge views on: BF2M +31 % corners past 90 deg at the same error,
  GoPro about 3,100 more tags, no wrong ids (doc/fisheye_edge_views.md, "Tag decode threshold").
- **`board.detection.tag_decode.segments: true`** (opt-in; `auto` default since 2026-12-08): a second AprilGrid quad source from gradient line
  segments (OpenCV LSD), run once per frame after the other passes for tag ids none of them found, searching the
  box a board homography predicts for the missing tags. Off by default (bit-identical); on, it changes the
  detection cache key. Recovers 96-98 % of TUM-Fisheye's and 89-94 % of TUM-VI's rim corners that only Basalt
  found, held-out calibration equal or slightly better; about 10-40 ms per frame
  (doc/fisheye_edge_views.md, "Segment quads (opt-in)").
- **Edge views: a steadier auto layout** (default since 2026-12-08, see Changed) (`board.detection.edge_views` `views.reach_margin_deg`,
  `views.ring_order`). `reach_margin_deg: <deg>` caps the camera-only edge pass's outer limit at the plain
  pass's farthest corner plus that margin, instead of where the solved kb4 stops rising (set by k3/k4 with no
  data; TUM-Fisheye BF5M: 112-132 deg on three bags, boards seen to about 89 deg). `ring_order: inside_out`
  lays the rings from `ring_start_deg` outwards, so a change of the outer limit only adds or drops the outermost
  ring. The defaults (`null`, `outside_in`) keep today's layout. Tested setting: `reach_margin_deg: 24`,
  `ring_order: inside_out`, `ring_step_frac: 0.243`. TUM-Fisheye, 15 bags: fixed ring positions that no
  longer follow the decoder (the free layout lost 590 tags on one bag), more corners in every angle band but
  one (GoPro 60-80 deg, -1), same corner accuracy, held-out BF2M rim error 0.294 -> 0.275 px
  (doc/fisheye_edge_views.md).
- **`mvis datasets convert --mcap --in BAG`** writes one `.mcap` file for a ROS1 bag (the form the Hub will host
  beside each lite bag) instead of a rosbag2 folder, stops if the file exists, checks it message by message
  against the bag (topics, types, counts, record times, every field; read without `metadata.yaml`) and writes a
  `.mcap.json` with both SHA-256 sums. Bags whose `realsense2_camera/IMUInfo` topics carry an empty message
  definition (VI-Rig T265 `imu_info`) convert with the known definition. VI-Rig 4-camera take 01: 1.32 GB, 12
  topics, 32 s; plays in ROS 2 Humble with the MCAP plugin (the two `imu_info` topics need `realsense2_camera`).
  The catalog `convert --mcap` keeps writing folders.
- **Edge views: camera-only two-pass** (`board.detection.edge_views.two_pass`, `auto` by default; on by itself, see
  Changed): a camera-only run detects plainly, solves, and detects again with edge views built from the solved model for
  each fisheye camera whose solved field of view is over 140 deg (`true`: every fisheye camera; `false`: one pass
  from the initial model, as before). No initial model is needed. The plain pass is cached in
  `detections_plain.mvisdb`; it is the final result when no camera takes the edge pass or the edge solve fails.
  Hilti 2026 cam0, camera-only from no initial model: rim tags more than 5 px off 205 -> 0, solve 0.63 -> 0.54 px
  RMS, 11.0 -> 3.6 px max.
- **Edge views: `choose.board_fit`** picks between plain and view corners by how well each fits the tag's board
  neighbours, and drops a tag that fits in none. `auto` (default) turns it on where the views come from a solved
  model (cam-IMU `camera_input.path`, the camera-only edge pass); `true` / `false` force it.
- **`mvis datasets shrink` writes colour bags:** a recording with `bgr8` or `rgb8` images can now be written with
  `--codec png` or `--codec jpeg`. The images stay colour. Before, only mono images could be re-encoded.
- `mvis datasets shrink` also works on bags whose image topics are `sensor_msgs/CompressedImage`: the window and the
  rate caps apply to them, `--codec jpeg` re-encodes 8-bit grey PNG frames, and `--codec raw` (or `png` on PNG frames)
  keeps their bytes. Frames that are already JPEG are never encoded again. `--window auto` now stops when a camera has
  no images over all of the window (it is picked from the IMU data alone), and the sidecar records per topic what the
  source holds (`stored`) and what was written (`written`).

- **Hold a camera's distortion in camera-only runs:** `estimate.camera.distortion: false` keeps every coefficient at
  `initial_distortion` (or zero), and a list of names fits only those: a pinhole, k1-only or equidistant lens without a
  new model. Cam-IMU runs do not hold distortion separately (`doc/estimate_config.md`).

### Changed

- **Fisheye edge views come on by themselves in camera-only runs** (`mvis cam`, `mvis run`).
  `board.detection.edge_views.enabled` is now `auto` | true | false, and `auto` is the default: an AprilGrid run with
  a fisheye model detects and solves once, and each fisheye camera that solves to a field of view over 140 deg is
  detected again with edge views and solved again. Results of wide lenses change (more and better corners at the rim)
  and such a run takes about 2-3x as long. A fisheye run that stays plain now keeps its corners in
  `detections_plain.mvisdb`. radtan / fov cameras, other boards and cam-IMU runs are unchanged. An
  `equidistant` camera's edge pass leaves out the corners past 88 deg, which that model cannot use and which could
  stall its solve; kb4 uses them. Set `edge_views: {enabled: false}` for the earlier behaviour.
- **Synchronized rigs whose cameras rarely see the board together** (camera-only). A camera that shared under half
  its frames with the reference was taken for unsynchronized even when the stamps matched, its board poses were
  interpolated between distant reference poses, and the joint solve could end 100 px or more off. When the stamps
  match, every instant now gets its own board pose, and a camera that shares almost no view with the reference is
  started from the camera it does share views with. Rigs with enough shared views are unchanged.
- **A broken joint solve is a failure** (`mvis cam`, `mvis run`). When a camera's median error in the joint solve is
  over 3 px and over 5x its own when solved alone, or a camera is not tied to the rig, the run exits with code 1, the
  result carries `joint_solve: {failed, cameras, reasons}` and `mvis verdict` is RED. The files are still written, for
  diagnosis. Cameras that never see the board at the same time as the rest are named in the error, without a result.
- **Board views past 80 deg off-axis get a pose** (every model but radtan; camera-only and cam-IMU). The first
  board pose drops corners more than 80 deg off the lens axis, so a board near the edge of a lens over 160 deg
  could keep too few corners and lose the view. Such a view is now solved again turned so the board's mean ray is
  the axis, then turned back. Views that got a pose before are unchanged. Wide lenses with boards only at the
  edge keep every view instead of a few, and their results change.
- **omni_radtan: the kb4 fit it starts from gets its own board poses.** They were made with omni's rough first lens,
  tens of degrees off for boards at the edge of a very wide lens, and could send the kb4 fit, and omni after it, to a
  wrong lens with a normal reprojection error.
- **double_sphere and omni_radtan: the single-camera solve starts from a kb4 fit** (`mvis cam`, `mvis run`,
  `mvis calibrate`; camera-only). kb4 is solved first, frames with a missing or flipped board pose get a new pose
  under it, frames no pose fits are left out, its curve is converted to the target model (double_sphere: compared
  where the corners are; omni_radtan: evenly over the angles they cover), and one solve with every parameter free
  follows. Before, double_sphere could only reach solutions with xi < 0, which miss f-theta lenses past about
  180 deg, and omni_radtan kept the xi of a lens without k1, k2. Results of both models change; other models are
  unchanged. A start given in the config (`initial_intrinsics`) now seeds the board poses and the kb4 fit instead
  of choosing the older two-phase solve; fewer than 8 frames or a failed step still run it. When the result ends
  over 3x kb4's RMS and 0.5 px above it, or with fx and fy more than 5 % apart (the kb4 step went wrong; a bad
  kb4 fit can end as bad as kb4 itself), the two-phase solve runs too and the lower RMS is kept. The log names the route per camera, and warns when double_sphere misses the kb4 curve by more than
  0.5 px RMS over the corners: that lens does not suit the model.
- **Camera-only solves from one or two board views warn** (every model): the result is kept, but the log says
  it is not reliable. Before, a lens solved from a single image could be reported as a plain success.
- **omni_radtan second-pass and regression check:** k1 and k2 are judged by the lens curve, which must rise over
  the angles the corners cover, instead of by |k| <= 2. Good fits from boards near the axis can have |k2| above 2,
  because the data does not pin k2 there.
- **Fisheye edge views: tag-detection defaults on, scoped to the edge pass** (2026-12-08). With
  `board.detection.edge_views` on, the edge pass of a camera whose model projects past 90 deg (kb4, ucm, eucm,
  double_sphere) now reads tags with `tag_decode.threshold: mid` and adds `tag_decode.segments` quads: both
  default to the new value `auto`. The view layout defaults to `reach_margin_deg: 24`, `ring_order: inside_out`,
  `ring_step_frac: 0.243`. Plain detection (no edge views, or an equidistant / radtan / pinhole camera) is
  unchanged, bit for bit, and keeps its cache keys; edge-pass caches move with fisheye_edge CODE_VERSION 5.
  Old behaviour: `tag_decode: {threshold: mean20, segments: false}` and
  `views: {reach_margin_deg: null, ring_order: outside_in, ring_step_frac: 0.29}`. `mid` everywhere was
  measured and not made a default: on the full regression (180 rows) it added 10-38 % harder corners off the
  fisheye rim with no better repeatability, and moved TUM-VI raw equidistant fx by +2 px.

- **Edge views: the `l2pro` preset turns board fit on** and uses the toolbox's angle rules (85 deg, no drop)
  instead of the reference detector's 55 / 75. On XGRIDS L2 Pro takes 1 and 2, rim tags more than 5 px off fell
  from 149 / 450 to 42 / 130 and the solve from 1.65 / 2.02 to 1.39 / 1.56 px RMS. Set `choose: {edge_deg: 55,
  drop_native_deg: 75, board_fit: false}` to get the earlier choice; existing `l2pro` caches are rebuilt once.
- **cam-IMU: each vision-IMU frame is anchored on the nearer state** (`solve.vision_imu_anchor: nearest`, was
  `lower`). Base-camera frames sit on states; with `lower` a seed time offset at or below zero anchored each of them
  on the previous state, so its pose rode on the rough init velocity over a whole state interval. XGRIDS L2 Pro
  take 2 with edge views (seed td -0.63 ms, true about +1.35 ms): init 19.9 -> 2.1 px median, solve stuck at
  57 px -> 2.02 px RMS. Set `lower` to get the earlier anchoring.
- **Edge views keep the plain detector's corners up to 85 deg:** `choose.edge_deg` is now 85 (was 55) and
  `choose.drop_native_deg` is off (was 75). On the recording above a view was never closer to the board than the
  plain corners where both existed, and the plain tags the drop rule removed were all good. The `l2pro` preset
  follows (see its entry above). Edge-view detections differ from 0.4.4; set the two keys to get the earlier rule. Existing
  edge-view detection caches are rebuilt once.

### Removed

- **cam-IMU: `solve.knot_hz` (dense pose knots)** and the per-row rolling-shutter sub-frame brackets it enabled
  (opt-in since 2b08c840). `vision_pose: imu`, the default, has no chord error. Measured: no change on XGRIDS L2
  Pro take 1 (td within 0.001 ms); a biased ELP td (-128..-130 ms vs -116 ms); and a GS-200G set 2 solve (fast yaw
  spins, 1.25 Hz) that failed with knots (21.6 px RMS, 829 px max) and passed without them (1.46 / 16 px, 591
  states instead of 3585). A config that still sets the key logs `removed key ... ignored`, runs without knots,
  and gets a warning from `mvis check`. `Twin.from_mvisdb` refuses stored runs solved with `knot_hz > 0`.
  Configs without the key give the same results as before. Interp mode is unchanged; raise `state_hz` to
  tighten its chord. The E7 experiment configs (`examples/experiments/elp_h1/`) are removed with it.

### Fixed

- **Camera-only: `estimate.camera.intrinsics: false` is obeyed.** It was read and then ignored; fx, fy, cx and cy now stay
  at `initial_intrinsics`.
- **A radtan file with a non-zero k3:** k1 and k2 are refit to match the lens out to 45 deg, with a warning that shows the
  old and new values, instead of dropping k3.
- **Edge views no longer put a tag corner on the separator square:** where a tag corner and the black separator
  square beside it stay joined after thresholding, the tag detector either dropped the tag or, rarely, returned
  it with one corner on the far corner of the square (12-24 px off; 35 tags in 2,192 frames of a four-fisheye
  recording). Edge-view cameras now split such an outline at the junction and keep the tag
  (`board.detection.edge_views.defaults.split_merged`, on by default; limits follow the board's spacing ratio).
  Detection with edge views off is unchanged.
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
