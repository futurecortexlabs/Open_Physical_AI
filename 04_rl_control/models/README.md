# Published models

**English** | [日本語](README.ja.md)

| File | SHA-256 | Purpose |
|---|---|---|
| `ppo_multigoal_final.pt` | `9d5646780f2865b0e535c9b410d07b477cb4c09b856271e74a8cb6e21e171049` | Instructed goals, all directions 5–30 cm. Final evaluation 21.88% |
| `ppo_near_best.pt` | `c04a7b1d79f364c679af773c104562b4c9206d71e8c46aa2db4e1a5dd6d5de43` | Earlier model, fixed near-range position only. Limited evaluation 97.66% |

`ppo_multigoal_final.pt` can be driven by `run_ppo_command.py` with a Japanese instruction or an XY
goal. `ppo_near_best.pt` does not take a goal as input, so it cannot be used to carry the cube to an
instructed position.

Both models record the SHA-256 of the USD used in training,
`b84294802d13626d46c43ab8519eb620c47241a4f5b5601a704e28d7fa0cf7b9`. If the model and robot setup do
not match, execution is refused.

Loading a PyTorch file can execute arbitrary code. Only obtain models from a trusted source such as
this repository, and load them with `weights_only=True`.
