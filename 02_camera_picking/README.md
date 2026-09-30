# #02 Camera-based picking

**English** | [日本語](README.ja.md)

In #01 the cube position was **given as coordinates**. In #02 a **top-down RGB-D camera
(one that captures colour and distance at the same time) finds the red cube**, estimates its
position, and the robot then goes to grasp it.

The machinery that moves the robot (Jacobian IK, state machine, back-and-forth loop) is the
same as in #01. The main change is *where the cube position comes from*. In addition, a
**retreat phase** that moves straight up after releasing has been added, making 8 phases
(so the fingers do not knock the cube right after letting go).

## How to run

See [`../assets/README.md`](../assets/README.md) to prepare the USD. Run from the repository root:

```powershell
# Windows (PowerShell)
C:\isaacsim\python.bat ".\02_camera_picking\camera_picking.py"
```
```bash
# Linux
~/isaacsim/python.sh "./02_camera_picking/camera_picking.py"
```

## How detection works (colour → 3D position)

It uses only numpy — no machine learning, no OpenCV.

1. **Capture** — a camera above the workspace captures an RGB image and a depth image (distance to each pixel)
2. **Extract red** — collect pixels where `R is high and G, B are low`, and take their centre (u, v) as the median
3. **Read depth** — take the median depth d around the centre (robust to noise)
4. **Back-project** — convert the image point `(u, v, d)` to world coordinates with a pinhole camera model

> Step 4 is computed by hand rather than with an external helper (`CubeDetector.detect`).
> Build the ray direction as seen from the camera, multiply by depth d, then rotate by the
> camera's world pose:
>
> ```
> x_c = (u - cx)/fx * d      # right (+X)
> y_c = -(v - cy)/fx * d     # up (+Y); image v points down, so the sign is flipped
> z_c = -d                   # forward is -Z (USD camera convention)
> world = cam_pos + R @ [x_c, y_c, z_c]
> ```
>
> `fx = focal_length × image width / horizontal_aperture` (focal length in pixels).
> The important detail is setting the vertical aperture from the resolution ratio so that
> pixels are square (otherwise only the Y scale is off, and the grasp position shifts vertically).

## Changes from #01

| Item | #01 | #02 |
|---|---|---|
| Cube position | Read the ground truth from the simulator | **Detected by the camera** |
| New parts | — | `CameraConfig` / `CubeDetector` / observe stage |
| Phases | 7 phases | **8 phases (retreat added at the end)** |
| IK | \<same\> | \<same\> |

Each cycle starts with an **observe stage**: the arm returns to its home pose to clear the
camera's view, and then detection runs. If detection fails (for example when the arm hides the
cube), it **falls back to the known coordinates** and keeps running instead of stopping.

## Tuning

| Setting (`CameraConfig`) | Meaning |
|---|---|
| `position` | Where the top-down camera is mounted (directly above the workspace) |
| `resolution` | Image resolution. Higher makes small cubes easier to detect |
| `red_min` / `red_dominance` | What counts as red: `R > red_min` and `R` exceeds both `G` and `B` by at least `red_dominance` (a relative test that is less sensitive to lighting) |
| `min_pixels` | Fewer red pixels than this is treated as "not detected" |
| `debug` | `True` logs intermediate results (pixel count, centre, world position) |

### Troubleshooting

- **Nothing is detected** → with `debug: True`, check `reddest px RGB=(...)` in the log (the RGB of the reddest pixel in the image). If R is not clearly larger than G and B, lower `red_dominance`. If the whole image is dark, lower `red_min`. Also adjust `min_pixels` or `resolution`.
- **The position is off (it grasps the wrong spot)** → check whether `world=(...)` in the `debug` log matches the actual cube position. If not, check the camera orientation (default: straight down = identity quaternion) and `focal_length` / `horizontal_aperture`. If only the vertical direction is off, the vertical-aperture (square pixel) setting may not be taking effect.
- **Detection often fails from the second cycle on** → the arm may be hiding the cube. Increase the observe-stage length `ControlConfig.observe_frames`, or reconsider the camera position.

> ⚠️ **About the camera API**: this sample uses `isaacsim.sensors.camera.Camera`. If the API names or methods differ in your Isaac Sim version, adjust the three places `CubeDetector.setup / initialize / detect` (all detection code is kept there).

[Previous: #01](../01_simple_picking/README.md) | [Next: #03 Multi-object picking](../03_multi_picking/README.md) | [Back to the series](../README.md)
