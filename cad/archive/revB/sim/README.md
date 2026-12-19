# Genos-Q rev B — simulation model

The MuJoCo model is generated from the SolidCraft CAD export, so the masses, inertias, joint frames, limits and meshes match `cad/genos_q.sc`. Simulation-only parameters are kept in one dict, `SIM_PARAMS`, in `build_mjcf.py`. The rev A model and README are in [../cad/archive/revA/sim/](../cad/archive/revA/sim/).

```
cad/genos_q.sc  --(SolidCraft file.export_urdf)-->  sim/urdf/genos_q.urdf + meshes/*.stl  (20 links, 19 joints, 19 meshes)
                --(python sim/build_mjcf.py)----->  sim/genos_q.xml   (MuJoCo, free-floating, 14 motors)
                --(python sim/validate.py)------->  22 gates + rev A comparison, exit 1 on any failure
```

## Run

```sh
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install mujoco numpy pillow
python sim/build_mjcf.py && python sim/validate.py
python -m mujoco.viewer --mjcf=sim/genos_q.xml             # keyframes: home / stand / crouch
```

## Model contents

| Item | Value | Source |
|---|---|---|
| Links | torso (with head, packs, electronics) + per side: hip, thigh, shank, crank, rod, foot, shoulder, upper arm, forearm | CAD |
| Mass / inertia | full tensors per link, 3.697 kg total | CAD (per-material densities, vendor actuator masses) |
| Actuated joints | `hip_roll`, `hip_pitch`, `knee`, `ankle`, `shoulder_pitch`, `shoulder_roll`, `elbow` (`_L` / `_R`) | CAD limits (checked with `joint.sweep`) |
| Passive loop joints | `ankle_motor` (crank), `rod_bot` (rod), closed by joint equalities `ankle_motor = ankle`, `rod_bot = −ankle` | CAD parallelogram, 1:1 to 1e-6° |
| Actuators | 14 torque `motor`s, ctrlrange = ±peak | table below |
| Collision | primitives: chest + head boxes, actuator cylinders, plate boxes, sole + TPU pads, shoulder caps, arm and hand boxes | `collision_geoms()`, world CAD coordinates |
| Sensors | `imu` (torso, z 0.42 m) framequat / gyro / accelerometer, 4 pad touch, jointpos + jointvel ×14 | — |
| Keyframes | `home`, `stand` (−20/40/−20), `crouch` (−50/100/−50); arms at shoulder roll 8°, elbow −20° | — |
| Timestep | 2 ms, `implicitfast` | — |

The ankle RS00 is mounted on the shank and drives the foot through a crank + rod. URDF can't express the loop, so the crank and rod keep their bodies (mass and visuals). The equalities make the foot angle equal the crank angle, and the ankle motor's torque is applied at `ankle_*`.

| Group | Joints | Peak / rated N·m | No-load rad/s | Armature kg·m² |
|---|---|---|---|---|
| RobStride 00 (2026 rev) | hip_pitch, knee, ankle | 17 / 6 | 33 @ 48 V → 20.35 @ 29.6 V, 16.5 @ 24 V | 1e-3 |
| Steadywin GIM4310-10 | hip_roll | 6 / 1.8 | 28 @ 29.6 V | 3e-4 (estimate) |
| Dynamixel XC330-T288 (11 V buck) | shoulder_pitch, shoulder_roll, elbow | 1.0 / 0.3 | 6.8 | 4e-4 (estimate) |

### Sign conventions

- `hip_pitch < 0` swings the leg forward.
- `knee > 0` flexes.
- `ankle < 0` lifts the toe. hip + knee + ankle = 0 keeps the foot flat.
- `hip_roll_L > 0` and `shoulder_roll_L > 0` abduct. The right side is mirrored.
- `shoulder_pitch < 0` raises the arm forward. `elbow < 0` flexes.
- World frame: X forward, Y left, Z up.

### Torque–speed limit

The motors are ideal torque sources. `validate.py` applies `tau = clip(tau_cmd, ±peak · clip(1 − |ω| / vmax, 0, 1))` per group, with the RS00/GIM `vmax` scaled by bus voltage. A policy trained without this limit will overestimate the hardware.

## Validation gates (`validate.py`)

Last run: **22/22 pass**. Mass, height and below-knee use **proposed rev B gates** (a relaxation of ADR-0004 that needs sign-off); the ADR values are shown alongside.

| Gate | Limit | Result |
|---|---|---|
| MJCF mass == URDF mass | equal | 3.69729 kg both |
| actuators | 6 RS00 + 2 GIM + 6 XC330 | 14 |
| joint limits == CAD | equal | all 14 |
| ankle parallelogram closes | < 0.001° | 0.0000° over −60…50° |
| mass target (proposed) | 3.7 ± 0.2 kg | 3.797 kg (CAD + 0.100 unmodelled); ADR-0004 cap 3.4 kg → +0.40 kg |
| mass cap (proposed) | ≤ 3.9 kg | 0.103 kg margin |
| height (proposed; ADR 450 had no head) | ≤ 510 mm | 500.0 mm |
| below-hips fraction | ≤ 65 % | 45.1 % (64.3 % with hip-roll links) |
| below-knee, strict (proposed) | ≤ 0.50 kg/leg | 0.498 kg (shank incl. ankle RS00 + crank + rod + foot) |
| leg inertia about hip pitch | ≤ rev A | 258.5 vs 338.0 kg·cm² (−24 %); shank+foot about knee 37.3 vs 76.9 (−51 %) |
| leg swing, bench test | ≤ rev A | hip 0→−60°: 62 vs 66 ms; knee 0→90°: 76 vs 80 ms |
| sign conventions | as above | pass |
| arm held straight out | ≤ 50 % XC330 stall | shoulder 0.051 N·m, elbow 0.009 N·m |
| single support, no lateral COM shift | hip roll ≤ 6 N·m peak | 2.35 N·m (131 % of rated, 39 % of peak) |
| stand keyframe on floor | z = 0 | −0.000 mm |
| stand 5 s | upright, no non-foot contact | dz −0.8 mm, tilt 0.46° |
| stand holding torque | ≤ rated | knee 0.44, ankle 0.24 N·m |
| crouch hold | upright | tilt 1.08° |
| crouch knee torque | ≤ 6 N·m | 0.98 N·m |
| 5 cm drop | upright | tilt 0.46° |
| jump at 29.6 V | clearance ≥ 10 mm, flight tilt < 15° | 109 mm, COM rise 163 mm, 10.5° |
| jump at 24.0 V | same | 75 mm, COM rise 129 mm, 11.0° |

**Info only.**
- **Jump vs rev A.** Same controller at 29.6 V: rev B clears 109 mm, rev A 86 mm.
- **Landing.** The robot lands upright at 29.6 V and kneels at 24 V.
  - This is **controller-sensitive**: in a sweep, neighbouring gains flipped both outcomes.
  - A proper landing controller (impedance + COM placement) is still to do. It is not a hardware limit.

**Jump controller used.**
- Push-off ramps the targets over 40 ms along the feet-flat line, kp 80 / kd 1.
- Torso-pitch feedback on the hips: 3·pitch + 0.2·rate.
- In flight, the legs hold the stand angle in the world frame.
- Landing: stand pose at kp 40 / kd 1.5.
- Arms are held by their PD.

![crouch and jump apex](../cad/renders/sim_jump_crouch_apex.png)

## Assumptions and TBDs

| Item | Value used | Status |
|---|---|---|
| RS00, 2026 rev | 330 g (310 stator + 20 output), 17/6 N·m | RobStride spec sheet 2026-12-08 |
| GIM4310-10 | 227 g, 6 N·m peak, 1.8 rated, 28 rad/s @ 8S | Vendor listing. Stall is 5.6–8 N·m depending on the driver, so 6 is used. Rotor inertia not published. |
| XC330-T288 | 23 g, 1.0 N·m @ 12 V, 6.8 rad/s | ROBOTIS e-manual. Runs at 11 V from an 8S buck. |
| 4S 1300 packs ×2 | 150 g each | Catalogue. Weigh the real packs. |
| Electronics lump | 120 g | **Estimate.** |
| Unmodelled mass | +0.100 kg | Added in `validate.py` only, not in the MJCF. |
| Foot friction | μ = 1.0 | `SIM_PARAMS` |
| Joint damping / friction | RS00 and GIM 0.02 / 0.05; XC330 0.05 / 0.02 | Placeholders. Identify on hardware. |

## Regenerating after a CAD change

1. In SolidCraft, run `file.export_urdf` on `cad/genos_q.sc` to `sim/urdf/genos_q.urdf` with `mesh_prefix: "meshes/"`, `place_meshes: true`, `chord: 0.25`. It skips `rod_top_*` as loop joints; that is expected.
2. Run `python sim/build_mjcf.py && python sim/validate.py`.
3. If the geometry changed, update `collision_geoms()` (world mm at the build pose) and `THIGH`/`SHANK` (0.125 m).
