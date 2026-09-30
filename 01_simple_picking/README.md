# #01 Simple picking

**English** | [日本語](README.ja.md)

A demo in which the robot grasps a red cube at a known position, places it somewhere else,
and **keeps going back and forth**. It uses no camera and no machine learning — **only
inverse kinematics (IK) and a state machine**.

- **Robot**: FANUC CRX-20iA/L (collaborative robot arm)
- **Gripper**: Robotiq 2F-85 (two-finger)
- **Assumption**: the cube position is known (given as coordinates)

## How to run

Prepare the [shared USD](../assets/README.md) first, then run from the repository root:

```powershell
# Windows (PowerShell)
C:\isaacsim\python.bat ".\01_simple_picking\simple_picking.py"
```
```bash
# Linux
~/isaacsim/python.sh "./01_simple_picking/simple_picking.py"
```

Replace `C:\isaacsim` / `~/isaacsim` with your Isaac Sim install location.

## Seven phases

| # | Phase | What happens | Gripper |
|---|---|---|---|
| 0 | Move above | Go directly above the cube | Open |
| 1 | Descend | Lower to grasp height | Open |
| 2 | Grasp | Close the fingers in place | Closing |
| 3 | Lift | Lift straight up | Closed |
| 4 | Carry | Move above the place position | Closed |
| 5 | Place down | Lower while still holding | Closed |
| 6 | Release | Open the fingers in place | Open |

After the last phase, the pick and place positions are swapped and it returns to phase 0,
shuttling between point A and point B.

## How it works

**State machine** — `SimplePickPlace` tracks which phase is active and moves to the next one
when the target is reached or a time limit passes. The key detail is that "place down" and
"release" are separate phases: **lowering fully before letting go** keeps the cube from
being dropped.

**Inverse kinematics (IK)** — computing joint angles from a desired end-effector pose.
`JacobianIK` solves it one step at a time with the **Jacobian and damped least squares (DLS)**:

1. Compute the error e between the current and target end-effector pose (3 position + 3 orientation)
2. Get the Jacobian J (how each joint's motion moves the end effector)
3. Compute the joint change that reduces the error: `dq = Jᵀ (J Jᵀ + λ²I)⁻¹ e`
4. Clip it to a limit so it does not move too far, and send it as the joint target

The damping term `λ²I` keeps the computation from blowing up near singularities (poses such
as a fully stretched arm, where the solution becomes unstable), so the motion stays stable.

## Things to try

Parameters are grouped into `dataclass`es by category (top of `simple_picking.py`). These are
a good place to start:

```python
@dataclass(frozen=True)
class SceneConfig:
    cube_size: float = 0.06
    cube_position   = np.array([0.72, 0.0, 0.03])   # where to pick
    place_position  = np.array([0.50, 0.32, 0.03])  # where to place
    above_height: float = 0.30                      # height used when moving above
```

| Setting | Meaning |
|---|---|
| `SceneConfig.cube_position` / `place_position` | Pick and place positions |
| `ControlConfig.loop` | `False` stops after one pick-and-place (one cycle) |
| `ControlConfig.setpoint_speed` | How fast the end-effector target advances (smaller is smoother) |
| `IKConfig.max_joint_delta` | Max joint change per step (smaller is gentler) |

## Troubleshooting

- The arm cannot reach the target → lower `above_height` / move `cube_position` closer to the robot
- The cube is dropped before placing → check that phase 5 (place down) and 6 (release) are separate
- Motion is jerky → reduce `setpoint_speed`
- The arm suddenly thrashes → reduce `max_joint_delta`

[Next: #02 Camera picking](../02_camera_picking/README.md) | [Back to the series](../README.md)
