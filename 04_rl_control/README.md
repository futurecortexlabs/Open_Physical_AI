# #04 PPO robot control with instructed goals

**English** | [日本語](README.ja.md)

A reinforcement-learning experiment in Isaac Sim that carries a red cube to wherever it is told,
for example "right 20 cm". **A single PPO policy** (a neural network that decides the next action
from observations) handles every stage from approach to retreat, adapting to the given goal.
No separate model per goal is needed (this kind of policy is called goal-conditioned).

A goal can be given in two ways:

- **A Japanese instruction** such as `右20cm` (right 20 cm), `左10cm` (left 10 cm), `奥15cm`
  (away 15 cm) or `右15cm 奥10cm` (right 15 cm, away 10 cm). The parser accepts Japanese only:
  `右` right, `左` left, `奥` away from the camera, `手前` towards the camera. Directions are as seen
  from the recording camera, and the distance is 5–30 cm from the cube's initial position.
- **XY coordinates in the robot frame** (metres): x = 0.35–1.10, y = -0.40–0.40

## Results

| Model | Evaluation condition | All stages + 2 s hold |
|---|---|---:|
| `models/ppo_multigoal_final.pt` (latest) | All directions 5–30 cm, 16 instructions, maximum start-pose randomisation | **224/1,024 (21.88%)** |
| `models/ppo_near_best.pt` (earlier) | Fixed near-range position only | **250/256 (97.66%)** |

The latest model has not reached the 90% target. The near-range 97.66% belongs to a different
model under a much narrower condition, so do not treat it as the latest model's success rate. See
the [final training report (Japanese)](docs/training_report.md) and the [results](results/README.md)
for details.

## What PPO learns

The PPO action has four dimensions: end-effector XYZ motion and a gripper open/close command.
Observations include joint states, end-effector position, cube position, the offset to the goal
and the previous action. There is no per-stage switching between scripts; the same policy handles
every stage.

The parts outside PPO (designed by hand) are:

- IK that converts end-effector XYZ motion into joint targets
- Keeping the end effector pointing down
- Joint limits and gravity compensation
- The design of rewards, success conditions and the curriculum (a schedule that starts easy and gradually gets harder)

No demonstration data, behaviour cloning (BC), DAgger or human intervention is used.

## Setup

1. Prepare a Python environment with Isaac Sim 6.0.1 and CUDA-enabled PyTorch.
2. Place `assets/crx20ia_l+Robotiq_2F_85_edit+rsd455.usd` by following the [shared USD guide](../assets/README.md).
3. Use the repository root as the working directory.

The published models run only if the SHA-256 hash of your USD matches the one used in training:
`b84294802d13626d46c43ab8519eb620c47241a4f5b5601a704e28d7fa0cf7b9`.
A different robot setup needs retraining in that environment.

Below, `$PpoPython` is a Python executable that can use Isaac Sim and PyTorch. Adjust the path
for your environment (the example is an Isaac Lab virtual environment).

```powershell
$PpoPython = 'C:\IsaacLab\env_isaaclab\Scripts\python.exe'
```

## Run with an instruction

```powershell
& $PpoPython .\04_rl_control\run_ppo_command.py `
  --checkpoint .\04_rl_control\models\ppo_multigoal_final.pt `
  --instruction '右20cm' `
  --record .\04_rl_control\results\my_right20cm.mp4
```

You can also combine two directions, or give XY coordinates:

```powershell
& $PpoPython .\04_rl_control\run_ppo_command.py --checkpoint .\04_rl_control\models\ppo_multigoal_final.pt --instruction '左15cm 手前10cm'
& $PpoPython .\04_rl_control\run_ppo_command.py --checkpoint .\04_rl_control\models\ppo_multigoal_final.pt --goal-xy 0.70 0.05
```

The exit code is `0` if every stage succeeded and was held for 2 seconds, `1` if the task failed,
and `2` on a runtime error. The instruction only changes the goal given to the policy; the model
weights and success conditions stay the same.

## Evaluate on 16 instructions

```powershell
& $PpoPython .\04_rl_control\validate_ppo.py `
  --checkpoint .\04_rl_control\models\ppo_multigoal_final.pt `
  --eval-task full --min-success-rate 0.9 `
  --seeds 8001 8002 8003 8004 --num-envs 256 `
  --verify-steps 60 --output-dir .\04_rl_control\runs\public_validation
```

Each of the 16 instructions is tried 64 times, 1,024 trials in total. To pass, the overall
success rate, each seed's rate and each instruction's rate must all be at least 90%. A seed is the
starting value for the random number generator; using values never seen in training measures
performance on unseen conditions.

## Continue training

```powershell
& $PpoPython .\04_rl_control\train_ppo_until_target.py `
  --checkpoint .\04_rl_control\models\ppo_multigoal_final.pt `
  --output-dir .\04_rl_control\runs\continuation `
  --rounds 12 --train-seconds 1800 --num-envs 256 `
  --target-rate 0.9 --first-eval-seed 8101 --confirm-candidate
```

One round is 30 minutes of training plus an evaluation; it repeats for up to 12 rounds and stops
once the target success rate is reached (with `--confirm-candidate`, a pass is re-checked on fresh seeds). To stop early, create a file named `STOP` in the output folder; it exits at the next safe point. The most recent run on an RTX 5070 Ti took about
7 h 29 min (6 h of training plus the per-round evaluations). Finishing all rounds does not mean
90% was reached. The output folder `runs/` is generated and not tracked by Git.

Because PPO learns high-reward behaviour from accumulated experience, more training under suitable
conditions can be expected to raise the success rate. There is no guarantee that it rises
monotonically, though, and long training alone will not necessarily reach 90%. Watch the
independent evaluation after each round, and if progress stalls or drops, revisit the curriculum
or hyperparameters.

## Main files

| File | Role |
|---|---|
| `ppo_pick_place.py` | Entry point for training and evaluation |
| `run_ppo_command.py` | Run once with a Japanese instruction or XY coordinates |
| `train_ppo_until_target.py` | Time-limited continued training with independent evaluation |
| `validate_ppo.py` | Pass/fail check across several seeds |
| `summarize_ppo_stages.py` | Per-stage and per-instruction summaries |
| `compare_ppo_evaluations.py` | Compare evaluations run under the same conditions |
| `ppo/` | PPO, environment, IK, goals, recording |
| `tests/` | Unit tests that need no simulator |

Technical details are in `docs/` (Japanese): [design](docs/ppo_multigoal.md), [final training report](docs/training_report.md), [validation log](docs/validation.md).

## Tests

```powershell
python -m unittest discover -s .\04_rl_control\tests -v
```

## Limitations

- The success rate over all directions at 5–30 cm is 21.88%; this is not ready for practical use.
- 30 cm instructions almost never succeeded in the final evaluation.
- Part of the "is it grasped?" check is inferred from position and finger joint angle rather than contact force.
- Success in simulation does not guarantee safety or reproducibility on a real robot.
- Only load PyTorch checkpoints from sources you trust.

[Previous: #03](../03_multi_picking/README.md) | [Back to the series](../README.md)
