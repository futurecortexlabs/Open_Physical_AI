# Published results

**English** | [日本語](README.ja.md)

Only the final results and the representative data needed for comparison are kept in the public version.

Cover image for the note article: [note_cover_1280x670.jpg](note_cover_1280x670.jpg) (frame taken at 4.7 s of the success video)

## Instructed-goal model (latest)

- [Per-stage and per-instruction evaluation (Japanese)](multigoal_final_stages.md)
- [Machine-readable JSON](multigoal_final_stages.json)
- Model: `../models/ppo_multigoal_final.pt`
- SHA-256: `9d5646780f2865b0e535c9b410d07b477cb4c09b856271e74a8cb6e21e171049`
- Evaluation: seeds 7245–7248, 16 instructions, 1,024 trials in total
- All stages + 2 s hold after completion: **224/1,024 (21.88%)**

No success video has been saved for this model yet.

## Video of the best-scoring PPO

[Near-range pick-and-place video](near_best.mp4)

- Model: `../models/ppo_near_best.pt`
- Fixed near-range position only: **250/256 (97.66%)**
- [Near-range per-stage evaluation](near_best_stages.md) / [JSON](near_best_stages.json)
- [Comparison with maximum start-pose randomisation](near_best_full_stages.md) / [JSON](near_best_full_stages.json)
- The recorded trial (seed 909, environment 0) was fixed before looking at results (not cherry-picked)
- After placing, the same PPO keeps running for 60 steps and succeeds through the 2 s hold

97.66% applies only to the fixed near-range condition. The same model scores 0/256 with maximum
start-pose randomisation and does not support the 5–30 cm all-direction instructions.

## Success conditions

A full-task success requires the following to hold for 10 consecutive steps: the cube has been
lifted, the goal error is under 3.5 cm, motion is slow, the gripper is open, and the gripper has
retreated at least 9 cm. The final success additionally requires the same PPO policy to keep these
conditions for at least 60 more steps.
