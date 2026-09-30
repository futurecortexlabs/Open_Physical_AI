# Preparing the shared USD asset

**English** | [日本語](README.ja.md) | [Back to the series](../README.md)

Every sample loads a custom USD scene that combines a FANUC CRX-20iA/L (robot), a Robotiq 2F-85
(gripper) and a RealSense D455 (camera). The USD itself is not included in the repository and is
excluded by `.gitignore`.

Obtain models you are entitled to use from each provider, and make sure every reference inside the
USD can be resolved. This repository makes no guarantee about where the original models can be
obtained or whether they may be redistributed.

## File to place

```text
assets/crx20ia_l+Robotiq_2F_85_edit+rsd455.usd
```

This is the default file name shared by #01–#04. Matching the name alone is not enough, though:
the prim (USD element) hierarchy, joints and drive settings must match each script's settings.

A USD may reference other USD files as references or payloads. Copying only the root file will not
reproduce the scene if the referenced models, materials or textures are missing. Cloud references
need a network connection; local references need the whole set of files.

## Scene layout used by #04

| Item | What the code assumes |
|---|---|
| Robot prim | `/World/crx20ia_l` |
| End-effector frame | `grip_frame_path` below |
| Gripper joint | `finger_joint` |
| Arm DOF | 6. The first six entries of the DOF array are treated as the arm |
| Joint control | Drives that track position targets |
| Units and axes | Metres, Z up |
| Initial pose | The pose stored in the USD is used as the reset reference |

```python
grip_frame_path = (
    "/World/crx20ia_l/J6_link/flange/ee_link/Robotiq_2F_85_edit"
    "/Robotiq_2F_85/base_link/grip_frame"
)
```

The training IK looks up the gripper base (the parent of this frame) by absolute path in the link
list of the Articulation (the jointed robot). The Jacobian row layout assumes a fixed-base robot.
A different robot or joint order requires code changes and re-validation.

Camera prims and settings differ between parts. For #02 and #03, also check their READMEs and
config classes. #04 does not use camera images as policy input.

## Checklist

- The robot is recognised as an Articulation, and the expected joints and links can be retrieved
- The end-effector position and orientation are read correctly
- Sending position targets to the arm joints moves them in the expected direction
- The gripper fingers open and close and make contact with the object
- Check for warnings about link rigid bodies, collision shapes, mass and joint drives
- If you proceed with warnings present, record the log and the actual behaviour

To use a different file name, change the USD path in each script's config-building function. For a
different prim hierarchy, also change paths such as those in `RobotConfig`. If you change the
control scale in the code, the #04 trained models may no longer work as-is.

## Warning seen with the local USD

During #04 validation on 2026-09-02, an error appeared while looking up the rigid body of
`/World/crx20ia_l/J6_link/rsd455/RSD455`. In the same environment, reaching behaviour with GPU
physics was poor, so #04 defaults to the validated CPU physics.

It has not been confirmed that this warning causes the GPU physics problem. Do not add or remove
`RigidBodyAPI` just to silence the warning; check the link hierarchy and its physical meaning
first, and run a separate comparison. The [validation log (Japanese)](../04_rl_control/docs/validation.md)
separates observed facts from open questions.

## Objects

Objects other than the robot are prepared by each part's script.

- #01, #02, #04: a red cube created with `UsdGeom.Cube`
- #03: a standard Isaac Sim asset loaded at run time; needs access to the asset server or a configured local mirror

## Distribution notes

The USD and the assets it references are not published here. Check the terms of use for the
original models, materials, textures, logos and so on. The same applies before publishing videos or
images. See also the [pre-publication checklist (Japanese)](../docs/publishing.md).
