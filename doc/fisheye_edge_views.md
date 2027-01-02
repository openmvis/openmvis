# Fisheye edge views

Board detection at the rim of fisheye cameras, plus process-pool detection. Every board with a
fixed geometry takes edge views: AprilGrid, chessboard, ArUco grid, ChArUco, circle grid
(`dotboard`) and coded dot board (see Other boards).
Code: `src/mvis/detection/fisheye_edge/`, `src/mvis/detection/edge_views_mixin.py`,
`src/mvis/detection/aprilgrid_fast.py`, `src/mvis/io/detect_pool.py`. In camera-only runs they
come on by themselves for every fisheye camera that solves to a field of view over 140°,
whatever the board (see Camera-only two-pass); `edge_views: {enabled: false}` turns that off.
cam-IMU runs use them only with `enabled: true`.

## What and why

On a ~200° fisheye the AprilGrid detector works near the centre of the image. At 75-100°
off-axis tags are squeezed radially and stretched tangentially. There the quad finder
misses most of them, and the ones it finds have corners off by a pixel or more. A cam-IMU
solve on such a rig then has no constraint on the outer half of the distortion curve.

Edge views render virtual pinhole cameras that look at the rim, detect the board there,
and map the corners back to the fisheye image through the same camera model. The round trip
is exact. Per frame and per camera:

1. **Native passes.** One single-scale pass per large-image threshold (LIT). The first pass that finds a tag wins.
2. **Prior.** The native tag centres are unprojected. Only the views whose widened FOV
   holds one are gated. A frame with no native tags gates every view.
3. **Gate.** A direct linear render at gate size, then a single-scale detect ("is there a tag here?").
4. **Full detect.** Only where the gate fired: a cubic full-size render, then the
   board's adaptive detect at LIT >= view size.
5. **Choose** (`choose.py`, thresholds in angle units). A view candidate counts as
   confirmed when a second view agrees within `confirm_mrad`, or when it lies within
   `centre_deg` of its view axis. Past `edge_deg` a confirmed candidate replaces the
   native corners. Native-only tags past `drop_native_deg` are dropped.
   The defaults are native first: `edge_deg: 85` and no drop rule (`drop_native_deg: null`).
   On CyperStereo (tags out to 84°) a view was never closer to the board than the native
   corners where both existed, and the 137 native tags the earlier drop rule (75°) removed
   were all good. Past 85° there is no such measurement yet. The `l2pro` preset uses the
   same rules (the reference detector's 55° / 75° until 2026-12-05) and turns board fit on.
   `choose.board_fit` lets the board decide instead of the angle (`auto`, the default,
   turns it on only where the view model is a solved one: cam-IMU `camera_input.path`, or
   the edge pass of a camera-only two-pass run; `true` / `false` force it):
   where a tag's native corners and its views disagree, or only one off-centre view saw
   the tag, each candidate is compared with where the tag's neighbours on the board put
   it (a local homography from the settled tags within `fit_reach` tag pitches), and the
   one that fits within `fit_mrad` is kept; native corners win ties. A tag that fits in
   no candidate is dropped (`fit_drop`), also a native tag no view saw. The angle rules
   decide only where fewer than three neighbours can say. Measured on two recordings
   (Hilti 2026 cam0, CyperStereo): fewer wrong corners than either angle setting, and
   more tags kept. Not yet run on other rigs.

This works for any image size, any number of cameras and every fisheye model MVIS supports:
kb4, equidistant, ucm, eucm, double_sphere, omni_radtan, fov and radtan. kb4 and
equidistant are evaluated through their theta polynomial, so rays past 90° stay valid.

Where the speed comes from:

- **Exact aprilgrid fast paths** (`aprilgrid_fast.py`, bit-identical, tested). The threshold
  runs in OpenCV. The contour-area filter is one integer shoelace in numpy. Tags are decoded
  with packed codes and a popcount table. One Gaussian blur is shared by all native LIT passes
  of a frame. Together they save about 0.5 s per 4000x3000 frame. They are on for every
  AprilTagBoard (`fast_paths: true`), since the output is identical.
- **Cheap gating.** The gate never renders the full view, and the prior skips views far from the board.
- **Shared maps.** Remap tables are fixed point (6 B/px), cached as `.npy` in
  `runtime.map_cache_dir`, and mmap'd by every worker through the page cache. About
  215 MB per 4000x3000 camera with 16 views.
- **Process pool.** A spawn process pool runs one worker per physical core. Each worker
  calls `cv2.setNumThreads(1)`. The serial loader keeps only about 2 cores busy.


## Other boards

Everything above is the AprilGrid path (tags of 4 corners, LIT passes, merged tags, segment
quads). Every other board runs the same pipeline on single points
(`detection/edge_views_mixin.py`): its own detector on the native frame and on each rendered
view, one group per point id. Three differences:

- **One native pass.** The LIT list, `native_max_scale`, `full_max_scale`, `split_merged` and
  `tag_decode` are AprilGrid's and do nothing on another board.
- **Numbering.** A chessboard or circle grid has no marker, so its ids follow the image layout,
  and a rendered view is turned against the fisheye image. Each view's points are renumbered by
  the board symmetry (a half turn for a 9 x 6 chessboard; none for a circle grid with an odd
  row count) that puts them nearest the frame's native points, or the views already taken. A
  frame keeps one numbering. ChArUco, ArUco and coded dot boards carry their ids in markers or
  code and are not renumbered.
- **Whole-board views.** A chessboard or circle grid is found whole or not at all, often in one
  view only. A view in which the detector found every point of the board confirms the points the
  native pass missed (the detector has checked the whole grid), as a second view would. Replacing
  a native point still takes a second view or the view centre.

### The board-fit filter (`fit_filter`)

Board fit does two things. It settles a disagreement between the native frame and a rim view,
and it drops a tag (or point) that sits more than `choose.fit_mrad` from where its board
neighbours put it, also one only the native frame saw. The second part is a filter of its own,
with its own switch at the top of the block:

```yaml
board:
  detection:
    edge_views:
      fit_filter: true     # true | auto | false
```

- `true` (default): on for every camera with a solved lens model, with or without edge views,
  also when the config has no `edge_views` block. A camera with edge views is filtered in its
  detector. Any other camera is filtered in the cam-IMU loaders (`camera_input.path`), on the
  plain detections: the cache and the stream store keep those unfiltered, so a cam-IMU run
  still reuses a camera-only run's detections, and a changed filter setting needs no new
  detection. A camera-only run filters only the cameras of its edge pass.
- `auto`: only on cameras with edge views (the behaviour before 2026-12-29).
- `false`: nothing is dropped. Board fit still settles disagreements, so edge views only add
  tags to what plain detection finds.

Detection logs what the filter removed, per camera
(`board-fit filter cam 2: dropped 1325 of 8458 tags or points (15.7 %)`). Insight 9 RGB camera
(rolling shutter, AprilGrid on a monitor, 2026-12-28): the filter drops 4 % of the tags below
30 deg/s and 41 % above 100 deg/s, where part of the frame shows doubled edges; RMS 0.70 ->
0.48 px, focal lengths within 0.1 px either way.

`choose.board_fit` works on single points too: neighbours within `fit_reach` nearest-point
spacings (at least six), the distance turned into pixels with the neighbours' spread.

Synthetic check (`tests/detection/fisheye_edge/test_all_boards.py`, 200° equidistant
1280 x 1024, boards 78-98° off-axis): where the native pass finds the board, edge views keep the
same points at the same accuracy (median 0.04-0.10 px); where it misses the board (chessboard at
85°, circle grid at 78° and 92°), a whole-board view adds all of it (median 0.07-0.09 px).
ChArUco and coded dot boards are found natively out to 98° in these scenes.

## Configuration

Everything sits under the board's detection block. Every key is optional.

```yaml
board:
  board_type: apriltag
  ...
  detection:
    large_image_threshold: null   # aprilgrid LIT; null = aprilgrid's 1000. A value changes the cache key.
    fast_paths: true              # bit-identical fast paths; not in the cache key
    tag_decode:                   # AprilGrid decode options
      threshold: auto             # auto: mid in the edge pass of a kb4 / ucm / eucm / double_sphere
                                  # camera, mean20 (aprilgrid) elsewhere | mean20 | mid (everywhere)
      segments: auto              # auto: line-segment quads in that same edge pass only | true | false
                                  # Plain detection with the defaults is aprilgrid's, bit for bit. A set
                                  # option changes the cache key. See "Tag decode threshold" and
                                  # "Segment quads".
    workers: null                 # null = $MVIS_DETECT_WORKERS, else auto (every board);
                                  # auto = physical cores, RAM-capped; 0 = serial; N
    edge_views:
      enabled: auto               # auto = camera-only: fisheye cameras over 140 deg, cam-IMU: off;
                                  # true = on, false = off
      preset: null                # l2pro, or a YAML file (its edge_views: key or the whole file)
      two_pass: auto              # camera-only: auto | true | false (see Camera-only two-pass)
      defaults:                   # per-camera settings (all cameras)
        enabled: true             # false = plain detection for that camera
        model: {source: init}     # init | {type, params}
        native: {lit_rel: [0.5, 0.25], lit_floor: 1000, lit: null, max_scale: 1.0,
                 plain: true}      # the plain detector first; the LIT passes only add tags
        split_merged: true        # split a tag from a separator square merged with its corner
        views:
          rings_deg: auto         # or a list, e.g. [65, 85]
          theta_max_deg: null     # optional cap on the outer limit (half the lens FOV)
          ring_start_deg: 55.0
          ring_step_frac: 0.243   # x fov_deg (0.29 before 2026-12-08)
          edge_margin_frac: 0.17  # last ring <= theta_max - frac x fov_deg
          ring_order: inside_out  # or outside_in (before 2026-12-08): rings step in from theta_max
          reach_margin_deg: 24    # camera-only edge pass: theta_max <= farthest plain corner + this;
                                  # null = the frame-corner rule (before 2026-12-08)
          n_az: auto              # ceil(360 sin(theta) / (0.65 fov)); int or per-ring list
          az_offset_deg: auto     # half-step stagger on odd rings
          fov_deg: 70.0
          focal: auto             # sqrt(radial x tangential px/rad at the ring) | fov | px
          size: auto              # 2 f tan(fov/2), even | px
          gate_frac: 0.5
          gate_min_px: 600
          gate_size: null         # px override
          prior_margin: 0.5
          full_max_scale: null
        choose: {edge_deg: 85.0, drop_native_deg: null, confirm_mrad: 1.56, confirm_px: null,
                 centre_deg: 16.7, centre_px: null,
                 board_fit: auto, fit_mrad: 4.3, fit_px: null, fit_reach: 2.5, fit_drop: true}
      cameras: {}                 # per-camera overrides of `defaults` (keys below)
      runtime:
        map_cache_dir: ~/.cache/mvis/fisheye_edge
        start_method: spawn
        jobs_chunk: 16            # contiguous frames of one camera per pool job
        log_every: 200            # pool progress line every N frames
```

`fisheye_edge/config.py` `DEFAULTS` is the reference, with a note on each value. Merge
order, later wins: DEFAULTS, then the preset, then your block. For one camera: `defaults`,
then each `cameras` entry that names it.

- **Camera keys.** A `cameras:` entry can be keyed by camera index (`3`), topic (`/cam3`)
  or directory (`cam3`). `/cam3` and `cam3` both match the EuRoC folder `cam3` and the bag
  topic `/cam3/image_raw`. A full topic key (`/cam3/image_raw`) matches only that topic. A
  key that matches no camera is logged as a WARNING (and reported by `mvis check`) and is
  ignored.
- **Model blocks are replaced whole.** A per-camera `model:` replaces the preset's model
  instead of merging into it. `cameras: {1: {model: {source: init}}}` over a preset really
  uses camera 1's own initial model.
- **Merged tags** (`split_merged`, on by default, edge-view cameras only). In blurred rim
  views the black separator square at a tag corner can stay joined to the tag after
  thresholding. The plain quad finder then drops the tag or, more rarely, returns a quad
  with one corner on the far corner of the square (12-24 px off). With `split_merged` every
  pass of an edge-view camera (native, gate, full) puts that corner at the junction instead
  (`aprilgrid_fast.split_merged_quad`). Plain detection (edge views off, or a camera with
  `enabled: false`) does not use it and is unchanged. Its limits follow the board's spacing ratio
  (`aprilgrid_fast.merged_limits`). `split_merged: false` turns it off.
- **Initial models** (`source: init`). For cam-IMU they come from `camera_input.path`,
  in camera order. For camera-only runs the edge pass takes the plain pass's solved model
  (see Camera-only two-pass); with `two_pass: false` they come from
  `cameras[i].distortion_model` + `initial_intrinsics` / `initial_distortion`. Otherwise
  give `model: {type, params}`. Edge views always need a model: the view round trip runs
  through it.
- **Outer limit, no image circle.** The views reach out to `theta_max`, the angle of the
  farthest frame corner from the principal point. When that corner lies past the model's
  valid range (eucm/ucm/double-sphere limits, or a KB fold), the model's limit applies. This
  keeps the full rim reach on lenses whose image fills most of the frame (Insta360 X6:
  stopping at the frame edges instead lost 7-12 % of the corners past 100°).
  `views.theta_max_deg` caps it. **Set it on lenses whose image ends well inside the frame
  corners**: the model extrapolates past the real image there, and the outer ring finds
  nothing (Hilti 2026 cam0: a 103° ring cost +32 % detection time for no corners;
  `theta_max_deg: 98` gave the same corners at +6 %). Look at the `edge_views cam N` log
  line and a frame: if the outer ring angle is past where the image ends, cap it. The cap
  only removes outer rings.
- **Cap by the boards' reach (camera-only, default 24° since 2026-12-08).** With `views.reach_margin_deg` set,
  the camera-only edge pass also caps `theta_max` at the angle of the farthest corner the
  plain pass found (under the plain-pass model), plus that margin. Past the last board
  corner the kb4 polynomial has no data, so its limit moves from run to run (TUM-Fisheye
  BF5M: 112-132°, boards seen only to about 89°). The cap ties the outer limit to the data.
  Runs with no plain pass (cam-IMU, `two_pass: false`, an explicit model) keep the rule
  above. The log prints `two-pass cam N: boards seen to X deg`. There is no lens image circle: hand radii and
  auto-fits were both error-prone (occlusion, soft rims, housing glow, clipped circles), and
  on L2 Pro, Hilti 2026 and Insta360 X6 the circle changed corners by 1 % or less. View
  pixels outside the lens are simply black, and view tags must map back inside the model's
  range and the frame.
- **Derived values and their overrides.** Every derived value has an absolute override, and
  the override wins:
  - Native LITs: `max(rel x max(W,H), min(1000, max(W,H)))` for each rel, giving [2000, 1000] at 4000 px and [1000] at 1280 px. Override: `native.lit`.
  - Rings (default `views.ring_order: inside_out`): they start at 55° and step up by
    `ring_step_frac x fov` (0.243 x 70° = 17°) while at or below `theta_max - 0.17 x fov`.
    A small change of `theta_max` then only adds or drops the outermost ring. With no rings,
    only the native passes run. Override: `views.rings_deg`. The old rule
    (`ring_order: outside_in`, `ring_step_frac: 0.29`, `reach_margin_deg: null`, the default
    before 2026-12-08) starts at the rim, at `theta_max - 0.17 x fov`, and steps down while at
    or above 55°, so every ring moves with `theta_max`.
    Defaults since 2026-12-08, tested on TUM-Fisheye (15 bags, camera-only kb4): `reach_margin_deg: 24`,
    `ring_order: inside_out`, `ring_step_frac: 0.243`. Rings then sit at 55, 72, 89, 106°,
    up to 12° past the boards' reach: BF2M 4 rings (31 views; today 24), BF5M 3 (23 views;
    today 23-31), GoPro 2, BM2820 1-2.
    - Ring positions are fixed (55 + 17k°). The boards' reach moved by at most 1.6° between
      `tag_decode.threshold: mid` and mean20 (measured with a 10° margin). The free layout
      dropped a ring on BF5M bag 1 and lost 590 tags.
    - Net corners against today, per band: BF2M +713 / +358 / +207 / +38, BF5M +1,224 / +324 /
      +204, GoPro +725 / -1, BM2820 +547 / +41.
    - Corners are as accurate: past 90° on BF2M 0.262 -> 0.254 px on TUM's calibration.
    - Held-out calibration as good or better: BF2M past 90° 0.294 -> 0.275 px.
    - Still a boundary: where the frame corner, not the reach, sets the outer limit (BM2820,
      theta_max 83-85°), a ring can still come and go between bags (1 ring on bag 1, 2 on bags 2-3).
    The margin and step interact: the margin decides how far past the reach the last ring may
    lie. A view finds rim tags best when its centre lies 10-20° beyond them, so a margin that
    only covers the reach (10°) loses rim tags.
  - View focal: the local fisheye resolution, so tags keep their native pixel count. Override: `views.focal`.
  - View size: from the focal and `fov_deg`. Override: `views.size`.
  - Gate: `max(0.5 x size, 600 px)`, capped at the view size. Small views from
    low-resolution cameras are therefore gated at full size. Override: `views.gate_size`.
  - Choose thresholds: `confirm_mrad` and `centre_deg`. Overrides: `choose.confirm_px`, `choose.centre_px`.
- **LIT with edge views on.** The native passes use `native.lit` / `lit_rel`.
  `large_image_threshold` applies only to cameras whose edge views are off.

### Camera-only two-pass

By default (`enabled: auto`, `two_pass: auto`), a camera-only run (`mvis cam`, `cam_run`) of an
AprilGrid with at least one fisheye model detects twice when a lens is wide enough
(`fisheye_edge/two_pass.py`). A run with only radtan / fov cameras, or another board, is one
plain pass:

1. **Plain pass**: plain detection (no edge views, no initial model needed) and the full
   camera-only solve, cached in `detections_plain.json` / `detections_plain.mvisdb`.
2. **Decide, per camera, on the solved model**: a fisheye model (not radtan or fov) whose
   frame-corner FOV (twice the `theta_max` rule above, without `views.theta_max_deg`) is
   over 140° takes the edge pass. `two_pass: true` takes every fisheye camera, whatever the
   FOV. A camera with an explicit `model: {type, params}` always takes the edge pass with
   that model, `board_fit: auto` off, as in a single pass. When no camera takes it, the
   plain result is final and the run attaches to `detections_plain.mvisdb`; report tools
   (`regenerate_html`, `visualize_result`, the regression db stats) read whichever capture
   was written last.
3. **Edge pass**: edge views from the solved models (`board_fit: auto` on), the other
   cameras detected plainly again, cached in `detections.json` / `detections.mvisdb` (the
   key carries the solved model). The solve of a camera with edge views starts from the
   lens the plain pass found (double_sphere and omni_radtan make their own start, from a kb4
   fit). The log prints each camera's decision and its plain vs edge corner counts.
4. **Check**: the plain result is kept, and attached to `detections_plain.mvisdb`, when the
   edge-pass solve fails, is still stuck, breaks the joint solve or loses a camera, or when a
   camera's median error is more than 2x and more than 0.5 px above its plain one. The log
   warns with the reason, and the full YAML has it as `edge_pass_dropped`.

Cost: when the edge pass runs, about 1.8-3x one plain run. A rerun re-solves the plain
pass before it knows the edge-pass key; both detection caches then hit. Thumbnails show
the last pass. With `rerun_visualization` the viewer opens after each solve.
`two_pass: false` is the old single pass from the initial models (`initial_intrinsics`, or
an explicit model). cam-IMU runs ignore `two_pass`: their
`camera_input.path` models are already solved, so `board_fit: auto` is on there.

The **`l2pro` preset** is for the L2 Pro, 4000x3000 with two ~200° fisheyes. One averaged KB4
model serves both cameras. Native LITs are 2000 and 1000. There are 16 views (8 at 65°,
8 at 85°), 1400 px with a 700 px gate. Its views are those of the reference `edge_detect.py`
detector, bit for bit. It sets `choose.board_fit: true`: `auto` would leave board fit off for
a model written in a preset, but the averaged model is close enough at the rim. On XGRIDS
L2 Pro takes 1 and 2, rim tags more than 5 px off fell from 149 / 450 (split only) to
42 / 130, against 61 / 196 with board fit and the reference detector's 55° / 75°. To get
the reference detector's choice back, set `choose: {edge_deg: 55, drop_native_deg: 75,
board_fit: false}`.

```yaml
board:
  detection:
    edge_views: {enabled: true, preset: l2pro}
```

`mvis check -c run.yaml` checks the block:
- unknown keys;
- an unknown preset;
- model types and parameter counts;
- `source: init` without an initial model (cam-IMU, or camera-only with `two_pass: false`);
- `two_pass` and `choose.board_fit` other than auto, true or false;
- camera keys that match no camera;
- a non-apriltag board;
- bad `workers` or `large_image_threshold` values.

`core.config_validator.validate_config` runs the same checks.

## Tag decode threshold

aprilgrid reads a tag's 36 bits against one threshold: the tag's mean grey level + 20. When black and
white lie closer than about 20 grey levels (a dark or shaded tag, a blurred rim tag, a dim frame), every
bit reads black and the tag is lost. `tag_decode.threshold: mid` takes, per tag, the midpoint of the black
border ring's median and the inner bits' 90th percentile instead. It applies to every pass that decodes
tags (plain, multi-scale, native, edge views); quad finding and corner refinement are unchanged.
The default, `threshold: auto` (since 2026-12-08), uses `mid` only inside the edge pass of a camera whose
model projects past 90° (kb4, ucm, eucm, double_sphere) and aprilgrid's mean + 20 everywhere else. On the
full regression (180 rows, no edge views) `mid` everywhere added 10-38 % harder corners with no better
repeatability across repeat recordings, and moved TUM-VI raw equidistant fx by +2 px.

TUM-Fisheye, all 15 bags, edge views on (today's view layout), against `mean20`:

- BF2M2020S23: 464 more corners past 90 deg off the axis (+31 %) at the same corner error (0.262 vs 0.266 px
  on TUM's calibration); 22 % of the rim corners only TUM's Basalt detection had come back.
- GOPRO: about 3,100 more tags, dark low-contrast ones (real tags in crops).
- No wrong tag ids. Corners lost or moved over 0.5 px: under 0.5 % except five rim bag-bands (1.1-1.5 %).
- Held-out kb4 error with `mid`'s own solves: equal (within 0.003 px) or better (BF2M rim -0.007 px).

It is opt-in until a regression run backs a default change.

## Segment quads

aprilgrid finds quads by thresholding the image and fitting contours. On a fisheye rim the blur joins a small
tag to its separator squares, and the contour never becomes a 4-corner quad. `tag_decode.segments` adds a
second quad source that never thresholds the image. The default, `auto` (since 2026-12-08), runs it only in the
edge pass of a kb4 / ucm / eucm / double_sphere camera; `true` runs it in every detection, `false` never:

1. Gradient line segments from OpenCV's Line Segment Detector, each turned so its dark side is on the left.
2. Segments linked end to start, turning towards the dark side; loops of four segments become quads, with
   corners at the line intersections.
3. Each quad is decoded as found (no refinement first), with `mid` and at most 1 wrong bit.
4. Each corner of a decoded tag is refit from lines on the stretch of its two sides next to it, then polished by
   a cornerSubPix window scaled to the tag. The window is kept per corner only where both agree within 0.75 px.

It runs once per frame, after every other pass (plain, multi-scale, native, edge views), and adds only ids no
pass found. It searches only the box that a RANSAC board homography of the found tags predicts for the missing
ones, and the whole frame when there is no such box. Written from the idea in the AprilTag paper (Olson, ICRA
2011), not copied from another detector.

Results, with `threshold: mid`:

- TUM-Fisheye, 15 bags, edge views on (view layout pinned): recovers 96 % (BF2M) / 98 % (BF5M) of the rim corners
  (>= 80 deg) that only TUM's Basalt corners had. New tags: 3,824 confirmed by Basalt, 5,650 by the board pose,
  2 off Basalt's position. Held-out calibration equal (BF2M rim 0.294 -> 0.292 px).
- TUM-VI raw (cam0 of the 8 calibration bags): recovers 89-94 % of about 25,000 corners only Basalt found, in
  every angle band. Held-out calibration at 80-90 deg 0.252 -> 0.248 px on Basalt's corners (past 90 deg about
  equal, 0.535 -> 0.545).
- Cost: about 10-40 ms per frame on top (1 core). A frame where it searches the whole image costs more (LSD at full
  resolution: about 150-190 ms).

It is opt-in until a regression run backs a default change.


**Board check (edge pass).** Where the camera model is known (the edge pass), each segment tag
must also sit where its board neighbours put it (the board-fit residual of `choose.board_fit`: within
2 px using neighbours up to 2.5 tag pitches away, else 3 px using up to 4; with fewer than three
neighbours the tag is dropped). This catches a misread id or badly placed corners. On TUM-VI raw it
drops 81 of 6,282 new tags (coverage 93 -> 92.6 %), and rim corners improve slightly (80-90° 0.233 ->
0.227 px). In plain detection (no model yet) the tags stay unchecked: on a fisheye a flat fit over a few
tags bends too much to judge them.

**Use it with a camera model that projects past 90°** (kb4, eucm, ds, ucm). It finds rim corners
other passes miss, up to and past 90° off the axis. MVIS's `equidistant` and `radtan` are pinhole
models and cannot project those corners ("switch to kb4"). A two-pass run therefore solves an
`equidistant` camera without the corners past 88° (since 2026-12-25): with them the solve could stall when
corners crossed 90° (TUM-VI raw sets 3, 5, 6: fx 392-400 instead of 381-382 px, median 0.36-0.67 px; without
them 0.11-0.15 px). The saved detections keep every corner. The numbers below are from before this cut.

Regression (fast tier, `mid` + `segments` forced on, 2026-12-06):
- TUM-VI raw cam1 with `equidistant`: fx 382.3 -> 391.5, median 0.10 -> 0.35 px (B2 adds corners up to
  93°; all 74 sampled B2 tags fit the board pose). The same bags with `kb4` pass. Monado MGC stereo
  (`equidistant`): p95 0.31 -> 0.44 px.
- Camera-IMU: 10 of 14 rows pass. Looper Insight 9 cam2 mean reprojection 1.44 -> 1.73 px with every
  calibration value inside its tolerance (more, harder rim corners); ELP + T265 cam1 dist[2] moves 0.025
  (tolerance 0.02). The other camera-only rows pass; ELP stereo p95 +0.104 (tolerance 0.1).
## Detection cache

The cache key is the board's scalar parameters (`io.capture_key.board_fingerprint`). A
None value is left out, and knobs that never change detections (`fast_paths`, `workers`)
are excluded. Therefore:

- With the defaults, keys and cache file names are exactly as before, so existing caches stay valid (tested).
- `large_image_threshold` adds `_large_image_threshold` to the key.
- With edge views on, the board carries `_edge_sig`. Before the cameras are resolved it is
  a hash of the unresolved config. Once the loader has resolved them (image size, initial
  model) it is a hash of the resolved per-camera config. Any setting that
  changes detections therefore changes the file name. When every camera ends up with edge
  views off, nothing is added and the plain cache is used.

## Detect once (shared store)

Give the camera-only and the cam-IMU config the same `input.cache_dir`. The camera-only run
stores every camera's detections per stream (`io/stream_store.py`; ROS1 bag topics and EuRoC
camera folders), and the cam-IMU run reads them instead of detecting again. With edge views on,
the two runs render their rim views from different lens models (the plain-pass model, then the
camera-only result), so their detection keys differ; the cam-IMU run still takes the camera-only
run's edge-view detections of the same stream, since the corners are fisheye pixels either way.
It never takes plain detections for an edge-view run, or the reverse. On a 3840 x 3840 two-lens
recording this saves the second edge pass, about 12 s of work per frame per core.

## Where it runs

- **cam-IMU** (`io.cam_imu_loader.load_euroc` / `load_ros1`): the loader resolves the
  cameras, computes the key and, on a cache miss, detects on the pool. EuRoC: the workers
  read the PNGs. Bags: the parent reads and decodes, and the workers detect, 8 frames per job
  with a bounded queue. Thumbnails, the shared stream store and the cache are filled as by
  the serial loop.
- **Camera-only** (`io.detection_pipeline.DetectionPipeline.run_streaming`): the same, from
  `loader.stream()`, once per pass of a two-pass run.
- With `workers: 0` the edge views run serially, in-process, through
  the board's `detect_camera` (`io.frame_detector.detect_frame` passes the camera id).

The pool's output equals serial detection: the same frames, observations and order
(tests/io/test_detect_pool.py).

The pool uses spawn workers. A script of your own that calls the loaders with a pool must
therefore keep its top-level code under `if __name__ == "__main__":`. The `mvis` CLI already
does.

## Speed (Intel Mac, 8 physical / 16 logical cores, L2 Pro 4000x3000, preset l2pro)

| run | wall | frames/s |
|---|---|---|
| 238-frame mixed list, 8 workers, this code | 54.5 s | 4.37 |
| same list, same moment, our earlier reference detector (a patched MVIS) | 60.1 s | 3.96 |
| take 2 detection only (2839 frames), 8 workers | 838 s | 3.40 |
| take 2, `mvis run -c` end to end (detection 930 s while tests shared the CPU) | 24.4 min | - |

Earlier numbers from that reference detector on the same machine:
- 1 worker: 1.19 frames/s (0.84 s of detection per frame).
- 8 workers: 7.0 frames/s on a uniform 160-frame sample.
- 12 / 16 workers: 5.1 / 5.0 frames/s against 5.4 for 8 on a rim-heavy list. Hyperthreads do not help, so `auto` uses the physical core count.

Each worker peaks at about 1.1 GB RSS on 12 MP frames. Throughput depends on the scene, since
views are only rendered in full where the gate fires, and on the machine's thermal state. Time
the first few hundred frames in the progress log, which prints an ETA.

## Running it on any machine (e.g. Ubuntu, 6 cameras)

Dependencies: the usual MVIS env (`pip install 'pymvis[apriltag]'`, plus `[ros1]` for bags).
psutil is optional (physical-core count). Pillow is optional: it decodes 8-bit grey PNGs
about 20 % faster, with the same pixels.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# 1. a camera-only or factory calibration as the initial models (camera_input.path)
# 2. the cam-IMU config: examples/configs/example_multicam_fisheye_edge.yaml, edited
mvis check -c x6.yaml          # config lint, edge_views block included
mvis run   -c x6.yaml          # logs each camera's resolved layout, then pool progress + ETA
```

Check the `edge_views cam N` lines before the detection starts: theta_max, LITs and rings.
`0 views` there, or rings past the lens, means the lens settings need a look, for example
`views.theta_max_deg` or `views.rings_deg`. Pool memory is about 1 GB per
worker plus the shared maps. `workers: auto` caps the worker count to fit 80 % of RAM. Set
`workers: N` to go lower. The map cache is built once per camera layout, which takes a few
seconds per camera, and is reused across runs.

**Bags.** The ros1 / ros2 pool path (`_detect_ros1_pool`) mirrors the serial bag loop
(header-clock window, thumbnails, the shared stream store), but it has not been run on a
real bag yet. Before a long run, check it on a short window: set `input.window` to about
10 s, and compare against `workers: 0` with a fresh `cache_dir`. The two runs must give
identical detections.

## Multi-lens rigs (Insta360 X6, two lenses back to back)

Results on the X6 (raw takes 026 and 027, cam-IMU with edge views off and on):

- **Rim corners.** Per lens, corners at 90-100° grow from about 1-3 k to 17-22 k, and at
  100-120° from under 100 to about 3 k. The solve uses 28-34 % more corners. The median
  reprojection error rises by 0.02-0.04 px, from the harder rim corners.
- **Repeatability.** Between takes, the radius at 110° repeats about twice as well (1.8 → 1.0 px and
  2.8 → 1.4 px) and the focal length better (0.9 → 0.6 px, 0.5 → 0.2 px). Lever arms repeat
  about the same (0.6-0.9 mm).
- **The second lens is the weakest number.** In a joint solve, a camera other than the base
  keeps only the frames where the base camera has a board pose. When that lens sees the board
  only near its rim, its lever arm is 1.5-2.0 mm from a single-lens solve of it, against
  0.4-0.7 mm when it faces the board. Record each lens facing the board in some take.
- **Open question: lens-to-lens distance.** Edge views move it by about +1.0 mm in both takes
  (31.6 → 32.6 mm), toward the factory value (32.74 mm) and away from a single-lens solve
  (30.53 mm). The two takes alone cannot say which is right.
