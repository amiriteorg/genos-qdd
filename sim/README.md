# Genos-Q rev C: simulation model

The MuJoCo model is generated from the SolidCraft CAD export. Masses, inertias, joint frames, limits and meshes therefore match `cad/genos_q.sc`.

All simulation-only parameters live in one dict, `SIM_PARAMS`, in `build_mjcf.py`. Rev A and rev B models are in [../cad/archive/](../cad/archive/).

```
cad/genos_q.sc  --(SolidCraft file.export_urdf)-->  sim/urdf/genos_q.urdf + meshes/  (38 links, 37 joints, 29 STLs; ankle loop joints skipped)
                --(python sim/build_mjcf.py)----->  sim/genos_q.xml      MuJoCo, free-floating, 20 motors, 4 loop equalities
                                                    sim/genos_q_mjx.xml  MJX training variant (capsules, floor + leg-pair contacts)
                --(python sim/validate.py)------->  26 gates, exit 1 on any failure  (last run: sim/validation_revC.txt)
                --(python sim/render.py)--------->  cad/renders/genos_q_revC_sim_*.png
                --(python sim/train/genos_env.py)-> MJX env CPU smoke test
```

## Run

```sh
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install mujoco numpy pillow            # + "jax mujoco-mjx" for sim/train
python sim/build_mjcf.py && python sim/validate.py
python -m mujoco.viewer --mjcf=sim/genos_q.xml   # keyframes: home / stand / crouch
```

Tested with mujoco 4.2.0, numpy 2.5, jax 0.12.1 (CPU).

## Model contents

| Item | Value |
|---|---|
| Bodies | Torso (with neck/head), per side: Yaw, Hip, Thigh, Shank, CrankA/B, RodA/B, Cross, Foot, Shoulder, UpperArm, Forearm. Mass 5.427 kg, full CAD inertia tensors. |
| Actuated joints (20) | `hip_yaw`, `hip_roll`, `hip_pitch`, `knee`, `ankle_a`, `ankle_b` (cranks), `shoulder_pitch`, `shoulder_roll`, `elbow` per side, plus `neck_yaw`, `head_pitch` |
| Passive joints | `ankle_pitch`, `ankle_roll` (the foot on its cross), with a ball joint at each rod top |
| Ankle loop | `<connect>` equalities `rod_{a,b}_bot_{L,R}` (rod end → foot lever), solref 0.004 / solimp 0.99 0.999 |
| Actuators | 20 torque `motor`s, ctrlrange ±peak |
| Collision | primitives in `collision_geoms()`: chest/head boxes, actuator cylinders, plate boxes, sole + TPU pads, shoulder/elbow/forearm/hand boxes |
| Sensors | `imu` (torso, z 0.445 m) framequat / gyro / accelerometer; 4 pad touch; jointpos + jointvel |
| Keyframes | `home`, `stand`, `crouch`, all with feet flat by ankle IK and loop residual < 1e-7 m |
| Timestep | 2 ms, `implicitfast` |

**Ankle.** URDF can't express the loop. The export keeps each rod's top ball joint, and the build script closes the bottom with a `connect` equality.

`build_mjcf.Ankle` contains:
- `ik(side, pitch, roll)`: foot pitch/roll → crank angles, by Newton on rod length.
- `residual()`: the rod-length error.

The validator and the env both command the ankle in foot pitch/roll through this IK. A policy can also output crank angles directly.

| Group | Joints | Peak / rated N·m | No-load rad/s | Copper loss | Armature kg·m² |
|---|---|---|---|---|---|
| RobStride RS00 | hip_pitch, knee | 14 / 5 | 33 @ 48 V → 30.5 @ 44.4 V (scales with bus) | 1.03·τ² W (Kt 1.48) | 1e-3 |
| RobStride EL05 | hip_roll, ankle_a, ankle_b | 6 / 1.8 | 45 @ 48 V → 41.6 @ 44.4 V (scales with bus) | 3.4·τ² W (estimate) | 6e-4 (**TBD**, not published) |
| Feetech STS3250 | hip_yaw | 4.9 / 1.5 | 4.7 (12 V rail) | — | 1e-3 (**TBD**) |
| Feetech STS3215-C018 | arms, neck, head | 2.94 / 0.9 | 4.7 (12 V rail) | — | 1e-3 (**TBD**) |

**Torque–speed limit.** The motors are ideal torque sources. `validate.py` and the MJX env both apply:

`tau = clip(tau_cmd, ±peak · clip(1 − |ω|/vmax, 0, 1))`

The QDD `vmax` scales with pack voltage, from 36 V (12S empty) to 50.4 V (full). A policy trained without this limit will overestimate the hardware.

**Sign conventions** (checked by a gate):
- `hip_pitch < 0` swings the leg forward.
- `knee > 0` flexes.
- `hip_roll_L > 0` abducts.
- `hip_yaw > 0` turns the foot CCW seen from above. On a planted foot this yaws the torso CW.
- `ankle_pitch < 0` lifts the toe.
- `shoulder_pitch < 0` raises the arm forward.
- The right side is mirrored.
- Note: the URDF foot frame is not world-aligned. Its x axis points up, so compare foot rotations relative to `home`.

## Validation (`validate.py`)

Last run: **26/26 pass** ([validation_revC.txt](validation_revC.txt)). Mass, height and below-knee use the **rev C budgets, accepted 2026-12-19**.

| Gate | Limit | Result |
|---|---|---|
| MJCF mass == URDF | equal | 5.42738 kg |
| actuators | 4 RS00, 6 EL05, 2 STS3250, 8 STS3215 | 20 |
| joint limits == CAD | equal | 24 ranges |
| closed-chain ankle == CAD | < 0.05° | 0.0000° vs SolidCraft's loop solve |
| ankle bench: pitch ±45, roll ±25 via cranks | < 1° | 0.00°, loop 0.000 mm |
| mass (rev C budget) | ≤ 5.6 kg | 5.427 kg |
| height (rev C budget) | ≤ 600 mm | 570 mm |
| below-knee (rev C budget) | ≤ 0.75 kg/leg | 0.706 kg |
| sign conventions | as above | pass |
| leg swing at 12S vs rev B at 8S | ≤ rev B | hip 0→−60°: C **60** / B 64 / A 66 ms; knee 0→90°: C **62** / B 76 / A 80 ms. Rev C at 8S would be 72 ms. |
| arm straight out | ≤ 40 % stall | 0.08 N·m (3 %) |
| stand 5 s / holding torque | upright, ≤ rated | tilt 0.66°, knee 0.74, cranks 0.20 / 0.23 N·m |
| crouch / knee torque | upright, ≤ 5 N·m | tilt 0.81°, 1.58 N·m |
| 5 cm drop | upright | tilt 0.66°, loop stretch 0.28 mm |
| **single-foot stance, 5 s** | tilt < 5°, swing foot ≥ 15 mm, no other contact | tilt 1.35°, clearance 47 mm, COM within 2 mm of the foot centre, no slip |
| single-foot EL05 torques | ≤ 1.8 N·m rated | hip roll 0.93, cranks 0.33 / 0.51 N·m |
| **turn on one foot** | ≥ 20°, tilt < 8° | **−31.0°** for a +30° hip-yaw command, tilt 4.2°, hip-yaw peak 0.48 N·m |
| **12S voltage gain** | ballistic height ≥ +20 % vs 8S | take-off v_z 1.72 vs 1.52 m/s → **151 vs 117 mm (+29 %)** |
| every jump lands (8S … 12S full) | upright, feet only | tilt ≤ 2.1° after 2.5 s |
| jump on an empty 12S pack (36 V) | lift-off ≥ 10 mm, flight tilt < 15° | 134 mm, 10.0° |
| 12S pack current in the jump | ≤ 35 A, 20 ms mean | empty 25.0 / nominal 21.7 / full 19.8 A |
| ankle loop in the jump | < 1 mm | 0.95 mm (12S full) |
| runtime estimate | walking ≥ 60 min | standing 183 min, walking **91 min** (estimate) |

**How to read the jump numbers.**
- *Ballistic height* is v_z(take-off)²/2g, and it is the gated quantity. The total COM rise from the crouch is 205 vs 179 mm (+14 %), but it includes a ~62 mm push stroke fixed by leg geometry that voltage cannot change.
- **Clearance** (lowest pad above the floor) is 118 / 133 / 134 / 145 / 154 mm for 8S / 10S / 12S empty / nominal / full.
- At 8S both RS00s hit their no-load speed (20.4 rad/s) during the push. At 12S they peak at 24.6 of 30.5 rad/s, so the push is torque-limited rather than speed-limited. That is the headroom the voltage buys.

**Jump controller** (hand-written; constants in `JP`, grid-searched so every pack lands):
- **Push.** Targets ramp over 40 ms to near-straight legs (RS00 kp 80, cranks kp 40). Ankle pitch feedback on forward velocity (1.0 rad per m/s) keeps take-off angular momentum near zero.
- **Flight.** The legs hold the stand angles and the feet are levelled in the world frame.
- **Landing.** The legs absorb towards a 40 % crouch. The hips feed back torso pitch. The ankles servo COM-x over the feet (3 rad/m, 0.5 rad per m/s).
- **Sensitivity.** A trained policy will do better. The fixed controller is sensitive, so treat its landings as feasibility, not robustness.

**Single-foot controller.**
- **Lean.** A kinematic bisection finds the hip/ankle roll lean (17.8°) that puts the COM over the left foot.
- **Feedback.** The ankle strategy (COM error and velocity → stance ankle pitch/roll) and a hip strategy (torso tilt → stance hip pitch/roll, `K_ATT` 1.0) both work in the stance foot's heading frame. That is what keeps the one-foot turn upright.

**Pack current model.**
- Net QDD power is Σ(τ·ω + k·τ²). Braking regen is shared on the bus.
- The 20 ms mean is what the cells see behind the drivers' bulk capacitors.
- Instantaneous landing-impact spikes last 1–2 steps (60 A at 36 V). They are reported, not gated. Size the bus capacitance for them.

**Runtime.**
- Measured in sim: QDD copper loss while standing (1.7 W).
- Assumed: 15 W compute, 2 W board, 1 W idle per QDD driver, 0.3 W per servo, and an electrical cost of transport of 2.0 at 0.3 m/s.
- The walking figure is therefore an estimate until there is a walking policy.

Stills from `render.py` (stand, single foot, turn, 12S jump apex):

| | |
|---|---|
| ![single foot](../cad/renders/genos_q_revC_sim_single_foot.png) | ![jump apex](../cad/renders/genos_q_revC_sim_jump_apex_12S.png) |

## Training env (`train/genos_env.py`)

A pure-JAX MJX environment with a reset/step API that wraps into Brax PPO or MuJoCo Playground.

**Model: `genos_q_mjx.xml`.**
- MJX has no cylinder–box collision, so the actuator cylinders become capsules.
- Robot geoms touch the floor plus 8 explicit left/right leg pairs. MJX tests every candidate pair, so this cut contact candidates from 1107 to 123.
- Joints, masses and loop equalities are identical to `genos_q.xml`.

**Env design.**
- **Actions.** 20 joint-target offsets (×0.3 rad) around `stand`, run through the same PD and torque–speed clip as the validator.
- **Timing.** 50 Hz policy, 10 physics steps per policy step.
- **Randomisation.** The pack voltage is drawn from 36–50.4 V each episode.
- **Observations (77).**
  - Gravity in the torso frame, gyro.
  - Body velocity: privileged, critic-only on hardware.
  - Joint pos/vel, last action, 4 foot contacts, bus voltage.
  - The (vx, vy, ωz) command.
- **Reward.**
  - Velocity and yaw-rate tracking, upright, alive.
  - Penalties: QDD electrical power, which ties training to runtime; action rate; falls.
- **Termination.** COM below 60 % of stand height, or tilt > 60°.

**CPU smoke test** (`python sim/train/genos_env.py`): **PASS**.
- Jit takes 7 s.
- 8 envs hold the stand pose for 1 s at zero action: no terminations, COM at 99.7 % of stand height, 3 W QDD power.
- Random actions: obs and rewards stay finite and falls are detected.
- Speed is 225 physics steps/s on CPU, so real training needs a GPU. **GPU training has not been started.**

**Still to add:**
- auto-reset;
- domain randomisation (friction, masses, armature, latency, pushes);
- terrain;
- a gait-phase reference or clock input;
- the PPO trainer.

## Assumptions and TBDs

| Item | Value used | Status |
|---|---|---|
| RS00 | 310 g, 14 / 5 N·m, 33 rad/s @ 48 V, Kt 1.48 | RobStride listing (corrects rev B's 17 / 6) |
| EL05 | 242 g, 6 / 1.8 N·m, 45 rad/s @ 48 V | RobStride listing. Copper-loss constant and rotor inertia are **estimates**. |
| STS3250 / STS3215 | 74.5 g 4.9 N·m / 55 g 2.94 N·m, 4.7 rad/s | Feetech. Armature **TBD**. |
| 12S1P P28A | 121 Wh, 35 A continuous, 600 g with BMS + wrap | Molicel datasheet. Weigh the real pack. |
| Harness / fasteners | 150 g, lumped in the control board | **Estimate** |
| Foot friction | μ 1.0 | `SIM_PARAMS` |
| Joint damping / friction | QDD 0.02 / 0.04–0.05; servos 0.05 / 0.02–0.05 | Placeholders. Identify on hardware. |
| Ankle loop | soft equality, ≤ 0.95 mm stretch in the hardest landing | Fine for control. Don't read rod forces from it. |

## Regenerating after a CAD change

1. In SolidCraft, `file.export_urdf` `cad/genos_q.sc` → `sim/urdf/genos_q.urdf` with `mesh_prefix: "meshes/"`.
   - Create the mesh folder first.
   - The export skips the `rod_*_bot_*` loop joints and turns each rod-top ball into `dof1`/`dof2` + dummy links. `build_mjcf.py` collapses them back into one ball joint.
2. If the geometry changed, update these to match the CAD:
   - `collision_geoms()` (world mm at the build pose);
   - `ROD`, `ANKLE_Z`, `CRANK_X`;
   - `CAD_ANKLE` in `validate.py`.
3. Run `python sim/build_mjcf.py && python sim/validate.py && python sim/render.py`.
