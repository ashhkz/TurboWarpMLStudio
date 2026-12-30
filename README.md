# TurboWarp ML Studio v1.1

An update to the existing independent ML Studio extension. All eight existing model types, project manager, training workflow and block IDs are retained.

## Install
1. Back up existing ML Studio datasets using **Export project** (not only model export).
2. Extract this ZIP. Open TurboWarp, remove the previous extension from the editor or start a fresh editor session.
3. Add a Custom Extension, choose the file `TurboWarp-ML-Studio.js`, and enable **Run extension without sandbox**.
4. Open ML Studio. The version uses the original local database and extension ID, so existing data should be available in the same TurboWarp browser profile/origin. If needed, import your backed-up datasets. Do not load both versions at once.

## Object detection — important
Existing object detectors **must be retrained** in v1.1; their underlying saved samples can still be used. Existing model-only exports made with the previous version do not contain the new rejection data.

1. Create or open an Object detector project.
2. Keep the reserved **Background** class. Select it, start the camera, and capture an empty scene with the target absent. Capture several different backgrounds, other nearby objects, and lighting conditions. Each new background scene automatically generates 40 negative regions.
3. Select the target object class. Capture the frame, draw a tight box around the actual object and add the selected region. Collect about 15–30 varied examples, including different distances, angles and positions. Do not label the entire room as an object.
4. Train, evaluate and test. A background or unmatched region should give **No object detected**, not a forced classification.
5. Start with the default 85% confidence setting. The detector also applies learned positive/negative similarity gates, so changing the confidence threshold alone does not override rejection. If too many objects are rejected, add varied good positive examples rather than simply dropping the threshold.
6. The default maximum is one instance per class. Change **Maximum instances per class** in the test/live controls or use the corresponding block when you actually expect multiple instances. Live recognition confirms a detection across two consecutive analyses and clears results when the target disappears; single-frame testing can recognize immediately.

The detection engine remains a lightweight local region classifier with exemplar similarity rejection, scale-aware searching and duplicate box suppression. It is not a general-purpose neural object detector and cannot promise zero false positives or perfect detection in all scenes. The evaluation panel reports region-level validation, not full object-detection mAP. Test against backgrounds and distractors representative of your actual project.

## Pose and hand sample collection
- **Show landmarks** is checked by default for Body pose and Hand pose.
- Start the camera in Add examples. Live joint points and connected skeleton lines show the points that the landmark model finds, including a visible-landmark count.
- Uncheck it to hide the visual overlay. Training and recognition still extract landmarks; hiding the overlay does not disable the model.
- Capture uses the same frozen frame for its thumbnail and extracted features. Preview model calls are serialized to prevent it competing with capture.
- The checkbox is also available in the test and live recognition interfaces. Pose and hand inference continues to use the same MoveNet and MediaPipe dependencies as before; initial model download requires internet access.

## Verification
Run `node tests/test-ml-studio.cjs` from the extracted directory to check syntax-independent runtime behavior in a mocked browser environment. The camera pixels in the detector regression tests are synthetic; the test exercises the actual feature extractor, training and region search. The live camera, downloaded landmark neural models and TurboWarp UI require testing on a real browser/device.

In the included synthetic regression, the detector rejected the three empty/clutter/unrelated scenes, located the trained target and respected the instance cap. In a two-target scene it detected one target rather than both; multi-instance recall still needs improvement and is sensitive to training variety. The conservative defaults prioritize avoiding false positives.
