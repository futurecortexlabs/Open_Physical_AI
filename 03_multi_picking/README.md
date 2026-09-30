# #03 Sequential multi-object picking

**English** | [日本語](README.ja.md)

#02 found **one** red cube with the camera and moved it. #03 **finds several objects at once**
and picks and places them **one at a time** (sequentially), rearranging scattered objects into
a single row.

The machinery that moves the robot (Jacobian IK and the 8-phase state machine including
retreat) is **the same as #02**. Three things are new:

| New part | What it does |
|---|---|
| **Blob splitting** | Splits the red region into connected clumps (blobs) and finds the centre of each object |
| **Task queue** | Puts every detected object in processing order and moves on to the next one when one is done |
| **Standard-asset objects** | Replaces the hand-made cube with a standard Isaac Sim asset |

## How to run

See [`../assets/README.md`](../assets/README.md) to prepare the robot USD. The object USD is a
standard Isaac Sim asset, so there is nothing to prepare, but **a connection to the asset server
is required at run time**. Run from the repository root:

```powershell
# Windows (PowerShell)
C:\isaacsim\python.bat ".\03_multi_picking\multi_picking.py"
```
```bash
# Linux
~/isaacsim/python.sh "./03_multi_picking/multi_picking.py"
```

## Objects: a standard Isaac Sim asset

#01 and #02 built a red cube with `UsdGeom.Cube`. #03 loads the **red foam brick from the YCB
dataset** (`/Isaac/Props/YCB/Axis_Aligned/061_foam_brick.usd`).

| Item | Measured |
|---|---|
| Size | 77.9 × 51.2 × 52.6 mm (the 51.2 mm short side is grasped by the 2F-85, which opens up to 85 mm) |
| Origin | Centre (Z when resting on the floor is half the height, 0.0263 m) |
| Top-face colour | RGB about (130, 55, 52) / redness about 75 → **detected with #02's thresholds unchanged** |
| Physics | **None** (no RigidBody, no Collider) |

Watch out for the missing physics. Loaded as-is, the asset is just a visual decoration, so the
code adds physics itself (`MultiPickPlace._create_works`). Without it, the object slips through
the fingers even when grasped.

```python
for descendant in Usd.PrimRange(prim):        # every mesh in the asset
    if descendant.IsA(UsdGeom.Mesh):
        UsdPhysics.CollisionAPI.Apply(descendant)                 # collision shape
        UsdPhysics.MeshCollisionAPI.Apply(descendant) \
            .CreateApproximationAttr(UsdPhysics.Tokens.convexHull)  # convex-hull approximation
UsdPhysics.RigidBodyAPI.Apply(prim)           # rigid body (falls, can be grasped)
UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(scene.work_mass)     # mass
```

> ⚠️ **The asset is downloaded at run time.** If the server returned by `get_assets_root_path()` (cloud by default) is unreachable, the sample cannot start. To run offline, install Isaac's local asset pack or point `SceneConfig.work_asset` at a local USD. If the server cannot be reached, it stops with an error message that explains why.
>
> When switching to another asset, always check that **the face seen from above is red**. In testing, `Blocks/basic_block` (white, 47 mm), `Blocks/nvidia_cube` (green, 65 mm) and `Rubiks_Cube/rubiks_cube` (a different colour per face) were all unsuitable for red detection. To use another colour, rewrite the `CameraConfig` thresholds (`red_min` / `red_dominance`) for that colour.

## Overall flow

```
Cycle start   : return home to clear the view → detect all objects → sort into the queue
  Object 1    : above→descend→grasp→lift→carry→place→release→retreat (8 phases)
  Object 2    : same 8 phases (★ no re-detection; just take the next item in the queue)
  Object 3    : same 8 phases
All done      : swap the object side and slot side, start the next cycle (when loop=True)
```

Detection runs **only once, at the start of each cycle**. Capturing again after the arm has
moved would make already-placed objects look like unprocessed ones, so **counting everything up
front and fixing it in the queue** is simpler and more stable.

## How blob splitting works (red region → one object each)

Selecting red pixels is the same as in #02 (`R is high and stands out from G and B`). The
difference is **cutting the selected region into one piece per object**. It uses only numpy —
no OpenCV, no scipy (`label_blobs`).

1. Give every red pixel its own unique number
2. Repeatedly **take the maximum number among the up/down/left/right neighbours** until nothing changes
3. Connected pixels end up with the largest number in their clump → **one clump = one label**

```python
padded[1:-1, 1:-1] = labels                  # surround with -1 (removes edge special cases)
neighbor_max = np.maximum.reduce([
    padded[:-2, 1:-1], padded[2:, 1:-1],     # up, down
    padded[1:-1, :-2], padded[1:-1, 2:],     # left, right
])
updated = np.where(mask, np.maximum(labels, neighbor_max), -1)
```

A number spreads only one pixel per iteration, so **the iteration count is roughly the blob
diameter**. Running over the whole image would be wasteful, so only the rectangle enclosing the
red pixels is cropped and processed (everything outside it is background, so cropping does not
change connectivity).

Once labelled, each blob's centre `(u, v)` and depth `d` are taken as medians and converted to
world coordinates with the same pinhole model as #02. Clumps that are too small (below
`min_pixels`) are discarded as noise, and the rest are used **largest first**, up to `max_blobs`.

## Choosing the order

Which object to handle first is set by `ControlConfig.pick_order`.

| Value | Order |
|---|---|
| `"near"` (default) | Closest to the robot first. Clearing from the front keeps arm motion small |
| `"far"` | Farthest first |
| `"y"` | Ascending Y. Easy to follow visually |
| anything else | Detection order (largest blob first) |

The i-th object picked goes to the i-th slot (place position). All objects have the same shape,
so which one goes where does not matter.

## Changes from #02

| Item | #02 | #03 |
|---|---|---|
| Objects | One hand-made red cube | **Several standard Isaac assets (YCB foam brick), 3 by default** |
| Detection | One centre of the red region | **A list of centres, one per blob** |
| Progress | 8 phases → (back and forth) | **8 phases × queue → (back and forth)** |
| Place positions | One point | **A row of slots (`slot_origin` + `slot_pitch` × i)** |
| IK and phase definitions | \<same\> | \<same\> |

If detection fails (for example when the arm hides objects), it **falls back to the known
layout** as in #02 and keeps running. If more objects are detected than there are slots, the
count is capped at the number of slots.

## Tuning

| Setting | Meaning |
|---|---|
| `SceneConfig.work_positions` | Initial object positions. **Adding entries adds objects automatically** (and the same number of slots). Z is half the asset height (resting on the floor) |
| `SceneConfig.slot_origin` / `slot_pitch` | Start point and spacing of the row to rearrange into |
| `SceneConfig.work_asset` | Path of the standard asset used for the objects. When changing it, also check `work_height`, each position's Z and the top-face colour |
| `SceneConfig.work_mass` | Object mass (the asset has none, so the code sets it) |
| `ControlConfig.pick_order` | Processing order (`near` / `far` / `y` / other) |
| `ControlConfig.loop` | `False` stops once every object has been placed |
| `CameraConfig.position` | Top-down camera position. Place it so **both objects and slots are in view** |
| `CameraConfig.min_pixels` | Blobs smaller than this are discarded as noise |
| `CameraConfig.max_blobs` | Maximum number of blobs used (largest first) |

### Troubleshooting

- **Only two objects are detected** → with `debug: True`, count the `blob: px=...` lines in the log. Check whether an object is outside the camera's view (raise the camera / move `position` to the centre of the layout), whether objects are touching and seen as one clump (spread `work_positions`; the default spacing is at least 0.14 m), and whether `min_pixels` is too large.
- **Two objects are detected as one** → the regions of neighbouring objects are connected. Spread them out, or raise `resolution` so the gap is visible. This method **cannot separate objects that are touching** (that needs something like a distance transform + watershed).
- **It picks up already-placed objects again** → by design, detection runs only once at the start of each cycle. If you add re-detection mid-cycle, you also need to exclude the area around filled slots.
- **Objects slip through / do not fall** → check that RigidBody and Collider were added to the asset (many standard assets have no physics). Also check the convex-hull approximation in `_create_works`.
- **It does not start because the asset cannot be loaded** → `get_assets_root_path()` cannot reach the server. Check the network, install the local asset pack, or point `work_asset` at a local USD.
- **After adding objects, the arm cannot reach / thrashes** → move `work_positions` / `slot_*` closer to the robot, lower `above_height`, or reduce `IKConfig.max_joint_delta`.
- **Detection is slow** → the number of `label_blobs` iterations is proportional to blob diameter (about 0.2 s per run with the default layout). It runs only once per cycle, so this is normally fine; if it bothers you, lower `resolution`.
- **No log output at all** → Isaac Sim (Kit) attaches a handler to the root logger first, so `logging.basicConfig` does nothing. Kit also hides INFO level, so `log.info` disappears. #03 attaches a handler directly to its own logger and sets `log.propagate = False` so messages do not flow into Kit (top of the file).

> ⚠️ **About the camera API**: this sample uses `isaacsim.sensors.camera.Camera`. If the API names or methods differ in your Isaac Sim version, adjust the three places `WorkDetector.setup / initialize / detect` (all detection code is kept there).

[Previous: #02](../02_camera_picking/README.md) | [Next: #04 PPO robot control](../04_rl_control/README.md) | [Back to the series](../README.md)
