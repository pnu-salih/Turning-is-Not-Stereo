# Phone-capture case study: filming guide (iPhone 15 Pro, LiDAR)

Goal: rerun the stereo-gain measurement (S3-S5) and the "does DUSt3R know?" signals (S8) on real hand-held phone
video, outside 7-Scenes. The iPhone's LiDAR gives true depth per frame and ARKit gives camera positions in real
metres, so neither COLMAP nor a known-size object is needed.

## App
Suggested: **Stray Scanner** (free). It records colour video plus LiDAR depth, depth confidence, camera positions
(ARKit) and camera intrinsics. Record3D is an alternative. Before filming the real set, record one 5-second test
and send it over, so we can check the export format first.

## What to film: 3 places x 3 motions = 9 recordings, about 20 s each
Places: for example your room, a desk area, and a hallway or kitchen. Pick places with furniture and objects at
0.5-4 m. Avoid big windows, mirrors, glass and shiny black surfaces (LiDAR fails on them).

| Recording | How to move |
| --- | --- |
| turn | Stand still and slowly turn the phone left and right, about 60 degrees each way. Keep the phone close to your eye and turn your head and shoulders rather than swinging your arm. |
| side | Small slow side steps, about 1 m in total. Keep the phone pointing straight ahead the whole time (always facing the same direction, at right angles to your path, like a car's side window). Do not turn it to keep an object centred: that adds rotation. |
| walk | Walk slowly forward about 1-2 m toward the scene, then back. |

Name them like `room_turn`, `room_side`, `room_walk`, and so on.

## Settings and habits
- **Hold the phone sideways (landscape)**, USB-C port on your right (the other way round, frames come out upside down). The test recording was filmed
  upright, so every frame came out rotated 90 degrees (sideways monitor text); DUSt3R expects upright scenes.
- Stand back: keep most of the view 0.5-4 m away (room scale). The test was a close-up at ~0.34 m.
- Stray Scanner frame rate: **30 fps** (same as 7-Scenes; at slow walking speed that is about 1 cm between frames,
  so the < 1 cm and 1-3 cm bins get enough pairs).
- Landscape orientation, the main 1x camera, no zoom.
- Move slowly: about 3 seconds per 30 degrees of turning, to avoid motion blur.
- Good light, but not into the sun.
- Start each recording by holding still for 1 second.

## Afterwards
Copy the exported folders to `data/phone/<name>/` on this PC (USB, Files app, or cloud drive). Expect a few
hundred MB per recording.

## Test recording check (2026-12-08): format OK
`python src/phone_check.py --rec test` -> `outputs/phone_check/test/`. Loader `src/phone_data.py`.
LiDAR depth lines up with RGB (edge distance 1.8-4.1 px, as good as the 7-Scenes rendered depth); poses agree with
DUSt3R to 0.2-1.1 deg rotation and 0.1-3 deg translation direction for moves >= 4 cm (after fixing the axis
convention: Stray Scanner poses are already in OpenCV axes). Only 53-63% of depth pixels are high-confidence.

## Processing plan (Claude)
1. Loader for the export, then a check that LiDAR depth lines up with RGB (as in S1).
2. Pairs from the ARKit positions: baseline in cm and rotation in degrees, using the same bins as S2.
3. Run `depth_eval.py`: gain, confidence, estimated motion, pair-order agreement.
4. A short subsection in the paper, "In the wild: phone capture".
Caveats to report: LiDAR depth is low resolution (256x192) and noisy at edges; hand-held "turning" still moves the
lens a few cm; ARKit positions drift slightly.
