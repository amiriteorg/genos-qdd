# Genos-Q simulation model

The MuJoCo model is generated from the SolidCraft CAD export, so the masses, inertias, joint frames, limits and meshes match `cad/genos_q.sc`. Simulation-only parameters are kept in one dict, `SIM_PARAMS`, in `build_mjcf.py`.

```
cad/genos_q.sc  --(SolidCraft file.export_urdf)-->  sim/urdf/genos_q.urdf + meshes/*.stl
                --(python sim/build_mjcf.py)----->  sim/genos_q.xml   (MuJoCo, free-floating)
                --(python sim/validate.py)------->  17 gates, exit 1 on any failure
```

## Run

```sh
uv venv --python 3.12 .venv && source .venv/bin/activate   # mujoco wheels need Python >= 3.10
uv pip install mujoco numpy
python sim/build_mjcf.py && python sim/validate.py
python -m mujoco.viewer --mjcf=sim/genos_q.xml             # interactive; keyframes: home / stand / crouch
```

## Model contents

| Item | Value | Source |
|---|---|---|
| Links | torso + per leg: hip (roll), thigh, shank, foot | CAD |
| Mass / inertia | full inertia tensors per link, 3.199 kg total | CAD (`material` densities lump bought parts to catalogue mass) |
| Joints | `hip_roll_{L,R}`, `hip_pitch_{L,R}`, `knee_{L,R}`, `ankle_{L,R}` | CAD |
| Limits (deg) | roll L [-10, 25] / R [-25, 10]; hip pitch [-110, 45]; knee [0, 130]; ankle [-60, 50] | CAD (`joint.limits`, checked clear with `joint.sweep`) |
| Actuators | 8 `motor` (torque) actuators, ctrlrange = ±peak torque | RS00: 14 N·m; roll servo: 4.9 N·m |
| Armature | RS00 1e-3 kg·m² (RobStride reflected inertia), roll servo 1.5e-3 | datasheet / estimate |
| Visual | the CAD STL meshes (group 2, no contact) | CAD |
| Collision | primitives: torso box, actuator cylinders, plate boxes, sole + TPU pads | `collision_geoms()` in the builder |
| Sensors | `imu` framequat / gyro / accelerometer, 4 pad touch sensors, jointpos ×8, jointvel ×8 | — |
| Keyframes | `home` (straight), `stand` (-20/40/-20), `crouch` (-50/100/-50); base height set so the soles sit on z=0 | — |
| Timestep | 2 ms, `implicitfast` | — |

### Sign conventions

- `hip_pitch < 0` swings the leg forward. `knee > 0` flexes the knee. `ankle < 0` lifts the toe.
- `hip_roll_L > 0` abducts the left leg. The right side is mirrored, so `hip_roll_R < 0` abducts.
- World frame: X forward, Y left, Z up. The `imu` site is in the torso at (0.03, 0, 0.40) m.

### Torque–speed limit

The model's motors are ideal torque sources. Speed limits are applied by the controller, as in `validate.py`:
`tau = clip(tau_cmd, ±peak · clip(1 − |ω| / vmax, 0, 1))`, where `vmax = 33 rad/s · Vbus / 48 V`.

On the 8S bus this gives 20.4 rad/s at 29.6 V nominal and 16.5 rad/s at 24.0 V (empty pack), well below the 33 rad/s datasheet figure, which is quoted at 48 V. A policy trained without this limit will overestimate what the hardware can do.

## Validation gates (`validate.py`)

Last run: **17/17 pass**.

| Gate | Limit | Result |
|---|---|---|
| MJCF mass == URDF mass | equal | 3.19882 kg both |
| actuated joints / motors | 8 / 8 | 8 / 8 |
| joint limits == CAD | equal | all 8 match |
| mass target | 3.0 ± 0.3 kg | 3.299 kg (CAD + 0.100 kg unmodelled) |
| mass hard cap | ≤ 3.4 kg | 3.299 kg (0.101 kg margin) |
| height | ≤ 450 mm | 446.0 mm |
| below-hips fraction | ≤ 65 % | 49.9 % (69.7 % if the hip-roll links are counted) |
| below-knee (ADR definition: ankle RS00 + foot) | ≤ 450 g/leg | 399 g |
| sign conventions | as above | pass |
| stand keyframe on floor | soles at z = 0 | −0.000 mm |
| stand 5 s | upright, no non-foot contact | dz −0.6 mm, tilt 0.35° |
| stand holding torque | ≤ 5 N·m rated | knee 0.34 N·m |
| crouch hold | upright | tilt 0.94° |
| crouch knee torque | ≤ 5 N·m rated | 0.77 N·m static |
| 5 cm drop | lands upright | tilt 0.35° |
| jump at 29.6 V | foot clearance ≥ 10 mm | 88 mm, airborne 322 ms, peak 14 N·m / 20.0 rad/s |
| jump at 24.0 V | foot clearance ≥ 10 mm | 56 mm, airborne 228 ms |

Info only: below-knee measured strictly (whole shank link + foot) is **462 g, 12 g over 450 g**. The ADR's definition (ankle RS00 + foot) passes.

## Assumptions and TBDs

| Item | Value used | Status |
|---|---|---|
| RS00 | 310 g (290 g stator + 20 g output), 14/5 N·m, 10:1 | RobStride data. A newer revision is 330 g and 6/17 N·m; re-export if you buy that one. |
| Hip-roll servos (3S rail) | STS3250-class: 65 g, 4.9 N·m, 6 rad/s | **Estimate.** The BOM doesn't name a servo; this is my choice for the 3S rail. Replace with the datasheet values. |
| 4S 1300 packs ×2 / 3S 1800 | 150 g each / 143 g | Typical catalogue mass. Weigh the real packs. |
| Electronics lump | 150 g (controller, D36V50F5, CAN transceivers, IMU and bay wiring as one block) | **Estimate.** |
| Unmodelled mass | +0.100 kg (harness, XT30 daisy-chain, fasteners) | Added in `validate.py` only. It is *not* in the MJCF, so the sim robot is 0.1 kg lighter. |
| Foot friction | μ = 1.0 | Change in `SIM_PARAMS` for domain randomisation. |
| Joint damping / friction | RS00 0.02 / 0.05; servo 0.05 / 0.05 | Placeholders. Identify on hardware. |

## Regenerating after a CAD change

1. In SolidCraft, open `cad/genos_q.sc` and run `file.export_urdf` to `sim/urdf/genos_q.urdf` with `place_meshes: true`, `chord: 0.25`.
2. Run `python sim/build_mjcf.py && python sim/validate.py`.
3. If the leg geometry changed, update `collision_geoms()` and `THIGH`/`SHANK` (both 0.125 m) in `build_mjcf.py`.
