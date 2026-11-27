# Grid Controller — Gaze Lab

A local Python desktop prototype for exploring where two manually estimated gaze rays intersect in a photograph. All coordinates remain in original-image pixels through zoom and pan. Optional local AI detects faces and eye landmarks, then estimates gaze angles to suggest editable lines. An intersection is not proof of a missing ball's location.

## Run on Windows

Install Python 3.10+ with Tcl/Tk support (included in the standard python.org installer), then:

```powershell
git clone https://github.com/thulanesigasa/Grid-Controller.git
cd Grid-Controller
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python app.py
```

On Linux/macOS use `python3 -m venv .venv` and `.venv/bin/python` instead. Linux may require the distribution's `python3-tk` package.

## Experiment

1. Open the original photograph. Its actual dimensions appear at the top. The image is not automatically rotated using EXIF, so coordinates follow the decoded pixel array.
2. Select Player 1, click the eye midpoint, then a point along the estimated gaze direction. Repeat for Player 2.
3. Drag either handle to refine it. Clicking elsewhere after completing a pair starts a new pair for that player.
4. Scroll to zoom around the pointer, right-drag or choose Pan to move, and Fit to reset the view.
5. Read the white intersection marker. Magenta dots sample independent angle changes of −θ, 0, and +θ for each ray. The reported range is a sensitivity experiment, not a statistical confidence interval. Invalid backward/parallel intersections are omitted; very shallow crossings can be unstable.
6. Use Inspect to select a recognizable point. Enter the game coordinates of the same point and Compare. Repeat near all corners and the centre, and after resizing. This checks agreement; it does not automatically calibrate offsets or certify the game's mapping.
7. Export JSON saves image dimensions, manual rays, estimated intersection and sensitivity setting. It does not upload your photo or submit entries.

The photograph investigated during development was 4416 × 3336 pixels. The app detects dimensions per file rather than assuming that all photographs share this size. Download the original from:
https://api-dream-drive.injozitech.com/api/images/1791152129901DD_Comp_Image_26.jpg

## Validation

```sh
python -m unittest discover -s tests -v
```

Tests cover known intersections, invalid rays and coordinate transforms under zoom and pan. Real-world gaze accuracy and exact agreement with the external game still require comparison testing. Test estimation on photographs with known ball positions before interpreting results as useful predictions.

## Design

Tkinter supplies the desktop UI; Pillow renders the visible image region. Geometry uses Python math. The optional AI path uses UniFace, OpenCV, NumPy and ONNX Runtime on CPU.


## Automatic eyes and gaze suggestions

From your existing checkout, close the app, then run in PowerShell:

```powershell
git pull --ff-only origin main
.venv\Scripts\python -m pip install -r requirements-ai.txt
.venv\Scripts\python app.py
```

Open the original photo and click **Analyse image (AI)**. The first run downloads RetinaFace and MobileGaze ResNet34 model weights into UniFace's local cache (roughly 100 MB total); later runs reuse them. Internet is needed for those downloads, but photographs are processed locally and are not uploaded. Python 3.11 or 3.12 is recommended for the optional AI dependencies.

The model runs in a background thread. The app detects face boxes and two eye landmarks, uses their midpoint as the ray origin, and estimates pitch/yaw from each full-resolution face crop. It selects the two largest usable faces and labels them left-to-right. With more people, verify that these are your intended subjects. One detected face only produces one suggestion. Near-camera-facing predictions have no stable projected direction and leave that ray empty. No detections or a model/download error preserves existing lines. Changing the image or lines during analysis discards stale results.

Review the boxes and directions, then drag handles to correct them. The tool computes a forward intersection only when the suggested rays permit one; it does not force agreement or invent a target when they diverge. Automatic analysis sets angle sensitivity to ±10° as an illustrative perturbation, **not a calibrated uncertainty interval**. Manual edits are identified in the display and export; exported raw model suggestions remain available for comparison.

### What automatic analysis does not establish

Eye landmarks are estimated eye positions, not precise pupil tracking. A predicted gaze angle is projected into 2D using the upstream visualization convention. There is no calibrated camera geometry, eye-depth measurement, ball detector or learned missing-ball reconstruction. Two projected rays can miss the true target even when facial predictions look plausible. A single image cannot establish a guaranteed ball coordinate. The original image contains no ground-truth ball for evaluating accuracy.

### Model sources

- [UniFace](https://github.com/yakhyo/uniface) — optional pinned dependency, RetinaFace landmarks and MobileGaze inference; MIT code license.
- [MobileGaze](https://github.com/yakhyo/gaze-estimation) — gaze models trained on Gaze360. Follow upstream model and dataset terms for your intended use; weights are downloaded by the dependency, not bundled here.
- [Upstream gaze module documentation](https://yakhyo.github.io/uniface/modules/gaze/).

Unit tests exercise the projection sign convention, unstable camera-facing inputs, non-finite values and the manual geometry. They do not measure gaze accuracy.

### Development smoke test

The full CPU pipeline was run on the original 4416 × 3336 photograph on 25 October 2026. It detected both players, produced eye landmarks and gaze rays, and returned a forward intersection around `(2068, 1152)`. This is an unvalidated model output, not a known ball position. There is no ground-truth ball location in the supplied photograph. Desktop interaction still needs a Windows check; model inference and geometry were tested separately in a headless environment.

## Refined eye placement

AI analysis now follows the coarse face detector with the UniFace **FaceMesh V2 478-point iris model**, using each face's original-resolution pixels. It estimates iris centres (indices 468 and 473) and updates the ray's origin to their midpoint. This additional model is about 4.6 MB and downloads once. The gaze-angle model is unchanged: more appropriate ray origins do not by themselves prove better gaze angles or a more accurate ball position.

White eye rings indicate accepted refinement (or manual correction); yellow rings indicate a coarse fallback. Refinement checks face presence, finite positions, bounds, movement from the coarse landmarks and eye separation. These are sanity checks, not calibrated eye-accuracy scores. Download or inference failure retains coarse eye estimates and marks them as fallback. Restart the app to retry a failed model download.

To correct an individual eye, select **Edit eyes**, zoom in, and drag its small ring onto the visible iris centre. The labels `eye 1` and `eye 2` follow image-left/image-right order, avoiding anatomical left/right ambiguity. The gaze origin and endpoint move together, preserving the current line angle. Raw coarse landmarks, refined/corrected coordinates and per-eye status are included in JSON export.

On the supplied photo, the iris refinement was compared visually against the previous coarse markers on full-resolution face crops and the complete pipeline accepted all four iris estimates. This is a qualitative check on one image, not a measured accuracy benchmark. Blur, occlusion and extreme gaze can still cause errors; increasing zoom does not recover missing image detail.

## Separate gaze direction for each eye (experimental)

Close the app and install the optional backend in PowerShell (Python 3.11/3.12):

```powershell
git pull --ff-only origin main
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements-per-eye.txt
.venv\Scripts\python app.py
```

This installs a pinned version of [ptgaze](https://github.com/hysts/pytorch_mpiigaze_demo), with its MPIIGaze ResNet preact model. Git must be installed. PyTorch and the additional dependencies are a substantial download; model weights download on first use. The default face-level mode continues to work without this extra installation.

1. Open a photograph, check **Per-eye AI (experimental)**, then click **Analyse image (AI)**. The checkbox selects the next analysis mode; changing it alone does not replace existing results.
2. Each usable eye receives its own solid **1-screen-pixel** ray, estimated from its separately normalized grayscale eye crop and head pose. Cyan is Player 1, orange is Player 2. These are not copies of the face-level direction.
3. Toggle **Boundary lines** for two thin dashed lines at ± the angle setting around each eye's central ray. Boundaries start at the iris, not the eyelid corners: eye width does not define gaze uncertainty. The angle is an adjustable image-plane tolerance, not a measured confidence interval.
4. A green region shows where all four forward cones overlap within the image. Missing directions, disagreement or zero tolerance produce no shared area; the tool does not force an intersection. One player alone cannot produce a four-eye region.
5. Select **Eye directions** to drag individual endpoint circles. **Edit eyes** moves iris origins while preserving their directions. To return to face-level analysis, uncheck Per-eye AI and analyse again.
6. Export JSON schema 2 includes per-eye directions, model/camera assumptions and the shared-region polygon in original-image coordinates. The face-level estimated intersection is null in per-eye mode to avoid presenting it as the four-eye result.

The photograph's camera calibration is unknown. This backend assumes focal length equal to image width, an image-centred principal point and zero lens distortion; it uses a generic face model. Eye predictions share head pose and a trained model, so their errors are correlated. Four lines do not mean four independent measurements or proven higher accuracy. Sports photographs may differ substantially from training images. No ball detector or ground-truth validation has been added.

Model code and model details: [ptgaze](https://github.com/hysts/pytorch_mpiigaze_demo), [MPIIGaze weights](https://huggingface.co/hysts/ptgaze-mpiigaze-resnet-preact). Review upstream model/data terms for your use. Missing mesh, unstable projection and inference errors leave directions unavailable and are reported in the status/export instead of being replaced with duplicate face rays.

### Per-eye validation status

Geometry/projection and per-eye editing tests pass, including a known shared target, diverging cones, missing rays, image bounds and preserving direction when moving an iris. End-to-end per-eye inference and Windows desktop interaction have **not yet been validated**. The development environment lacked MediaPipe's native `libGLESv2.so.2`; Linux may need its distribution's GLES package (for example `libgles2` on Debian/Ubuntu). Automatic approval review also stopped an unexpected telemetry request during the full-photo test. ONNX Runtime telemetry is now explicitly disabled before creating inference sessions; the photo test was not retried. These implementation checks do not measure gaze or ball-location accuracy.

## Scene gaze: full photograph and head boxes

**Analyse scene (AI)** uses pretrained [Gaze-LLE](https://github.com/fkryan/gazelle)
with a DINOv2 backbone to estimate where each selected person may be looking.
It considers the full photograph with a head-box input. It does not explicitly
predict actions, detect a missing ball, train on your corrections, or guarantee
that two players are watching the same target. Existing face/per-eye modes remain
available through **Analyse image**.

In PowerShell, from the project folder:

```powershell
# Skip this first command if CPU torch and torchvision are already installed.
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements-scene.txt
.venv\Scripts\python app.py
```

The small Gaze-LLE inference modules are bundled with their upstream MIT license
and revision in `gazelle/`; this avoids upstream packaging omissions.
The first scene analysis downloads the pinned DINOv2 code/backbone and Gaze-LLE
weights, then caches them. Allow several minutes and several hundred MB of disk
space. Inference runs on CPU locally; later runs reuse the loaded model.

1. Open your original photograph.
2. Select **Head 1**, then click two opposite corners around the first player's
   entire head, including hair. Repeat with **Head 2** for the other player.
   One head is also supported. Boxes use original-image coordinates at any zoom.
3. Click **Analyse scene (AI)**. Alternatively, **Auto head boxes** clears manual
   boxes; the next analysis proposes the two largest detected faces, expanded
   to approximate heads and ordered left to right. Inspect these proposals:
   they can miss hair or select the wrong person. Manual boxes are preferable
   when proposals are inaccurate.
4. Use **Heatmap: P1 / P2 / Both / Hidden** to compare the suggestions. Cyan is
   P1, orange P2, and green marks shared high relative activation. No overlap
   means no shared region is reported; the app never forces an intersection.
5. Correct a head box and analyse again to recompute. Box changes do not alter
   the current heatmap until analysis succeeds. **Reset lines** clears analysis.

Heatmaps are 64 by 64 cells resized onto the image, not pixel-accurate directions.
Colours show each map's relative intensity, not probability of finding a ball.
Green requires both normalized maps to be at least 0.6 of their own range.
An in-frame score below 0.5 or a flat map suppresses that person's displayed
location. These are display rules, not calibrated confidence or accuracy claims.
The model retains separate maps for each player; it does not force a combined ball coordinate.

Scene inference sees the whole image, including any visible ball. Success on a
visible-ball photograph does not establish missing-ball accuracy. Controlled
evaluation needs separate known labels and held-out photographs.

Scene tests cover coordinate mapping, invalid outputs, absent/disagreeing maps,
layer separation, frozen validation and stale-result rejection. These checks do
not measure prediction accuracy. Windows desktop interaction still needs testing
on your computer.


Development verification: all 31 automated tests passed. The pinned backbone and
checkpoint loaded successfully on Linux CPU (Python 3.12, torch 2.14.1+cpu,
torchvision 0.29.1+cpu), and scene-only inference returned two 64x64 maps on the
2048x1547 example photograph with manually supplied head boxes. Both in-frame
scores fell below the 0.5 display gate, so no region was displayed. This is an
integration check, not evidence of improved accuracy. Automatic head proposals
were not rerun on that photograph; Windows UI interaction remains unverified.
Missing xFormers warnings are expected for the CPU path; it is not required.


## Simplified workspace

Choose one tab: **Scene AI** for looking-region heatmaps, **Eye lines** for face
or per-eye direction estimates, or **Manual** to draw your own two lines.
Only that method's controls appear. Each tab retains its current result while
you compare methods; opening a different photograph clears all three results.
Switching methods waits until any running analysis finishes.

The workspace contains only analysis and image navigation controls. Validation,
Freeze prediction, known-ball labelling, match/group entry, JSON export, and game
coordinate comparison have been removed from the app. **Select a point** shows
its original-image coordinates. **Move photo** pans. Scrolling zooms and
right-dragging pans in every mode. **Clear current result** clears the active
method. No prediction models changed with this cleanup.


## Linked scene and eye analysis

Run **Analyse scene**, then select **Eye lines**. The first visit automatically
runs eye analysis using the heads from the completed scene scan. Detected faces
are matched one-to-one to those heads in the same player order; an unmatched head
produces an error instead of silently substituting another person. Eye detection
still runs to obtain eye landmarks: a head rectangle is not an eye measurement.
Usable scene heatmaps remain behind the eye lines. Re-running scene analysis
invalidates the previous eye result so the next visit recomputes it.

The models share selected people and the display, not learned predictions.
A scene map below the display threshold stays hidden even if eye lines exist.
Disagreement is not resolved by forcing lines to meet. **Adjust directions** now
supports both the default face ray and separate-eye rays: drag the endpoint
circle. Use **Fit** if the endpoint is outside the zoomed viewport.

Linked-head matching and direction editing are covered by automated tests.
Full face-model inference on the photo was not repeated for this change.

## Conflicting eye directions

Separate-eye mode now checks the angle between each player's two projected
image-plane directions. A pair more than 60 degrees apart, or with a missing,
non-finite or zero-length direction, is excluded from shared-region estimation.
A shared region still requires both complete pairs; the app does not silently
calculate it from only the remaining player. The angle sensitivity setting does
not change this check.

Conflicting predictions appear as short grey dashed segments labelled
**unreliable**, without boundary cones or extended coloured rays. Their endpoint
handles remain editable. Edits are re-evaluated immediately and remain labelled
as manual changes; original `raw_eye_rays` are retained in memory. Neither eye
is flipped, averaged or selected as the correct one.

The 60-degree rule is a conservative, provisional image-plane heuristic, not an
anatomical limit or calibrated confidence. Perspective can amplify apparent
angular disagreement, so it may exclude valid predictions. Passing the check
does not establish correct gaze or a shared target. The actual prediction error
still needs investigation with known targets and the original image/camera data.

Audit of pinned ptgaze commit `7993db777ac0fae4f976213bfc4b1b8741ba164d`:
`GazeEstimator._run_mpiigaze_model` mirrors the right-eye input and restores yaw;
`_store_gaze` denormalizes each eye using its own normalization rotation. Grid
Controller delegates these operations to ptgaze and does not mirror again.
Our `center + length * gaze_vector` projection matches upstream
`Demo._draw_gaze_vector`. This source review did not establish a sign-flip bug;
it does not validate the inferred head pose or crops for the example photograph.
No full-photo model inference was repeated for this change.

Verification: 41 tests passed; one optional Torch inference-contract test was
skipped because Torch was absent in the test environment. Added checks cover
opposed directions, angle wraparound, invalid rays, exclusion from overlap,
preservation of raw predictions, re-evaluation after edits and grey rendering.

## Troubleshooting a wrong whole-face direction

The separate-eye consistency check does not change the default MobileGaze
whole-face ray. If that ray still looks wrong, collect its actual inputs/outputs:

```powershell
.venv\Scripts\python diagnose_gaze.py
```

Choose the original photograph in the picker. The command writes a new
`gaze-diagnostics-<timestamp>.zip` in the project folder, with lossless face crops,
original dimensions, eye positions and raw pitch/yaw values in radians and
degrees. Crops are saved before the model's internal resizing and normalization.
These include player faces; inspect them before sharing the ZIP for debugging.
No UI controls are added. This command uses automatic face selection; it does not
reuse manually drawn head boxes from an open app. `--per-eye` optionally adds
separate-eye outputs, requiring its extra dependencies.

Source inspection of UniFace 4.1.0 confirms that MobileGaze expects BGR crops,
converts them to RGB internally and returns radians. The application follows
that interface. No colour-channel or degree/radian correction was substantiated
by this review. Diagnostic collection does not itself improve model accuracy.

## Completed input stability audit

The two supplied face crops were tested with the verified ResNet34 model using
local OpenCV DNN. Player 2's direction changed by at most 5.38 degrees across the
tested variants; player 1 changed by up to 18.40 degrees. Baseline outputs matched
the user's diagnostic angles. These results do not identify a correct gaze
or demonstrate improved accuracy, so no crop correction was added to the app.
See [the audit findings and reproduction command](docs/input-audit.md).


## Manual: one independent line per eye

Manual mode now has **P1 eye 1**, **P1 eye 2**, **P2 eye 1**, **P2 eye 2**.
Use P1 for the player on the left and P2 for the player on the right; eye 1 is
the eye on the left of the screen, eye 2 on the right. These are screen labels,
not anatomical left/right labels.

For each selector, press on the visible eye centre, drag in its estimated looking
direction, and release to place the ray. You can also click the eye centre and then
click a point along that direction. Drag either handle to correct that eye's line.
Pressing elsewhere with a completed eye selected
replaces only that eye's line; **Clear current result** clears all four manual
lines. Switching tabs preserves them; opening a new photograph clears them.
The manual lines do not require AI models or inherit AI predictions.

All centre lines and optional angular boundaries are 1 pixel wide. With all four
nonzero lines present, green shows the shared forward angular region inside the
image at the selected sensitivity. The labelled target marker is an equal-weight least-squares fit to all four
directions. Green means it satisfies every angular tolerance. Amber means
**approximate fit — lines disagree**, and displays the largest angular miss.
Both markers must lie inside the image and forward of every eye. Nearly parallel
sets are rejected. Missing, backward or unstable directions can leave no coordinate.
A shared region can exist without a stable fitted point.

The displayed RMS is perpendicular disagreement between the lines in original
image pixels. It does not measure ball-position error. This is geometric support
for your manual estimate, not automatic detection or a guaranteed perfect ball
position. Changing tolerance changes the allowed region, not measured confidence.

Verification includes a known four-ray target, contribution of the fourth line,
missing/parallel/backward/outside cases, tolerance rejection, independent eye
editing under zoom, and four thin-line rendering. Windows desktop interaction
still needs a local visual check.


The manual target marker is deliberately large, with a white crosshair and a
contrasting label showing original-image X/Y coordinates next to the point.
An amber approximate marker does not create a shared green region or count as
a supported estimate. RMS and angular disagreement describe line agreement only;
the ball position remains unverified. No extra controls are required.

## Save a prediction image

Click **Save prediction image** after a target coordinate appears. Choose PNG or
JPEG and a destination. The export uses the full original photo dimensions,
independent of viewport zoom and pan. It includes the current rays, optional
angular boundaries, shared region, target marker, and a white rectangle with
X/Y coordinates in the selected grid and **by thulanesigasa**.

Amber manual fits are explicitly labelled **Approximate fit - lines disagree**
in the exported image. A missing/unstable/outside target cannot be saved as a
coordinate prediction. Scene heatmaps and separate-eye mode currently have no
single exported target; use Manual for a four-eye coordinate estimate. The
original source photograph cannot be overwritten through this button.


## Competition coordinate grid

After opening a photo, click **Coordinate grid…** beside the navigation controls.
Enter the official source width and height, for example **4416 x 3336** for
Competition 26. The loaded photo can be a smaller, uncropped version. Width and
height must preserve the same aspect ratio (within 0.5% for resize rounding).
This check cannot establish that two photos have the same crop; verify that
both show the exact same image content.

The cursor, selected point, fitted target and exported caption then use the
competition grid, explicitly labelled with its dimensions. Lines, marker location,
image processing and RMS disagreement remain in photo pixels. The app scales
X by grid_width/photo_width and Y by grid_height/photo_height, matching the
website convention. It does not resize the photo or improve the gaze estimate.

Enter **image** in the same dialog to return to image pixels. Opening another
photo resets the grid, because official dimensions can change between games.
PNG exports record original photo dimensions, selected grid, both target-coordinate
pairs and approximate-fit status in a `GridController` text metadata field. JPEG
exports retain the visible coordinate-grid label but not this PNG metadata.

Green target labels now say **Lines agree — estimate only**. Agreement between
lines is not measured accuracy against a judged target. Amber still means the
lines disagree at the selected angular tolerance. Mapping changes the units;
it does not remove the prediction error observed in the completed competition.

### Compare a published judges’ point

In **Manual**, choose **Compare judges…** and enter the published X, Y using the grid shown in the dialog. Set **Coordinate grid…** first if the competition uses a different resolution. A red square marks the judges’ point; a red connector and panel show signed differences (judges minus estimate) and Euclidean distance in the selected grid. Positive X is right; positive Y is down. For Comp 26 use grid `4416 x 3336` and judges `2177, 1208`.

**Save prediction image** includes the comparison and its PNG metadata. Eye lines and the calculated estimate are never adjusted by this reference. Changing the grid remaps the reference labels; opening another photo clears it. Enter `clear` in the comparison dialog to remove it. This is retrospective comparison, not training or evidence of future accuracy.

If you reopened the original photo, its four manual lines are not retained. **Compare judges…** now prompts for your previous estimate when no stable four-line estimate is loaded. Enter its X, Y in the selected grid (Comp 26: `2045, 1045.9`). The entered estimate is labelled separately and can be exported without inventing eye lines. Cancel that second prompt to show only the judges' marker. A live four-line estimate takes precedence when available.

**Compare judges…** is available beside **Coordinate grid…** in all tabs. In **Eye lines**, a stable face-ray intersection can be compared and exported. Separate-eye rays and scene heatmaps do not automatically define a single target; the previous-estimate prompt accepts a separately recorded coordinate for comparison.
