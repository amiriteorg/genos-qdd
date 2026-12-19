# Genos-Q rev D: simulation model

The MuJoCo model is generated from the SolidCraft CAD export. Masses, inertias, joint frames, limits and meshes therefore match `cad/genos_q.sc`.

All simulation-only parameters live in one dict, `SIM_PARAMS`, in `build_mjcf.py`. Rev A, B and C models are in [../cad/archive/](../cad/archive/).

```
cad/genos_q.sc  --(SolidCraft file.export_urdf)-->  sim/urdf/genos_q.urdf + meshes/  (39 links, 38 joints, 30 STLs; ankle loop joints skipped)
                --(python sim/build_mjcf.py)----->  sim/genos_q.xml      MuJoCo, free-floating, 21 motors, 4 loop equalities
                                                    sim/genos_q_mjx.xml  MJX training variant (capsules, floor + leg-pair contacts)
                --(python sim/validate.py)------->  28 gates, exit 1 on any failure  (last run: sim/validation_revD.txt)
                --(python sim/render.py)--------->  cad/renders/genos_q_revD_sim_*.png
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
| Bodies | Torso, Neck, HeadYoke, Head; per side: Yaw, Hip, Thigh, Shank, CrankA/B, RodA/B, Cross, Foot, Shoulder, UpperArm, Forearm. Mass 6.138 kg, full CAD inertia tensors. |
| Actuated joints (21) | `hip_yaw`, `hip_roll`, `hip_pitch`, `knee`, `ankle_a`, `ankle_b` (cranks), `shoulder_pitch`, `shoulder_roll`, `elbow` per side, plus `neck_yaw`, `head_pitch`, `head_roll` |
| Passive joints | `ankle_pitch`, `ankle_roll` (the foot on its cross), with a ball joint at each rod top |
| Ankle loop | `<connect>` equalities `rod_{a,b}_bot_{L,R}` (rod end → foot lever), solref 0.004 / solimp 0.99 0.999 |
| Actuators | 21 torque `motor`s, ctrlrange ±peak |
| Collision | primitives in `collision_geoms()`: chest box (incl. chest armour), XGT pack, dock, roll-cage rails, e-stop, helmet + chin boxes, pauldrons, thigh armour, knee caps, shin guards, actuator cylinders, plate boxes, sole + TPU pads, shoulder/elbow/forearm/hand boxes |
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
| RobStride RS00 | hip_pitch, knee | 14 / 5 | 33 @ 48 V → 24.8 @ 36 V (scales with bus) | 1.03·τ² W (Kt 1.48) | 1e-3 |
| RobStride EL05 | hip_roll, ankle_a, ankle_b | 6 / 1.8 | 45 @ 48 V → 33.8 @ 36 V (scales with bus) | 3.4·τ² W (estimate) | 6e-4 (**TBD**, not published) |
| Feetech STS3250 | hip_yaw | 4.9 / 1.5 | 4.7 (12 V rail) | — | 1e-3 (**TBD**) |
| Feetech STS3215-C018 | arms, neck, head | 2.94 / 0.9 | 4.7 (12 V rail) | — | 1e-3 (**TBD**) |

**Torque–speed limit.** The motors are ideal torque sources. `validate.py` and the MJX env both apply:

`tau = clip(tau_cmd, ±peak · clip(1 − |ω|/vmax, 0, 1))`

The QDD `vmax` scales with pack voltage, from 30 V (XGT empty) to 40 V (full); `VBUS_NOM` = 36 V. A policy trained without this limit will overestimate the hardware.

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

Last run: **26/28 pass** ([validation_revD.txt](validation_revD.txt)). Mass and height use the **rev D budgets, accepted 2026-12-19**; below-knee keeps the rev C budget.

The two failures are the cost of choosing a 36 V drill pack over rev C's 44.4 V 12S. They are left failing on purpose until you decide on them (accept the trade-off, or fit a BL4040):
- **Leg swing.** The hip is 6 % slower than rev B at 8S. The knee is faster than rev B.
- **Runtime.** A BL4025 gives 59 min, against a 60 min target. A BL4040 gives ~92 min.

| Gate | Limit | Result |
|---|---|---|
| MJCF mass == URDF | equal | 6.13773 kg |
| actuators | 4 RS00, 6 EL05, 2 STS3250, 9 STS3215 | 21 |
| joint limits == CAD | equal | 25 ranges |
| closed-chain ankle == CAD | < 0.05° | 0.0000° |
| ankle bench: pitch ±45, roll ±25 via cranks | < 1° | 0.00°, loop 0.000 mm |
| mass (rev D budget) | ≤ 6.3 kg | 6.138 kg |
| height (rev D budget) | ≤ 620 mm | 615 mm (helmet top) |
| below-knee (rev C budget, kept) | ≤ 0.75 kg/leg | 0.723 kg |
| sign conventions (now incl. head) | as above | pass. `head_pitch > 0` looks down; `neck_yaw > 0` looks left; `head_roll > 0` tilts the head top to the robot's right. |
| **head: 8 yaw/pitch/roll limit corners** | no contact with the body, pauldrons, pack or cage | none |
| head: static servo load | ≤ 30 % STS3215 stall | 0.08 N·m (3 %); head 199 g, yoke 35 g |
| leg swing at XGT 36 V vs rev B at 8S | ≤ rev B | **FAIL.** Hip 0→−60°: D **68** / C@12S 60 / B 64 / A 66 ms. Knee 0→90°: D **70** / C 62 / B 76 / A 80 ms. |
| arm straight out | ≤ 40 % stall | 0.08 N·m (3 %) |
| stand 5 s / holding torque | tilt < 3°, ≤ rated | tilt 2.50°, knee 1.30 N·m |
| crouch / knee torque | upright, ≤ 5 N·m | tilt 2.17°, 2.27 N·m |
| 5 cm drop | upright | tilt 2.50°, loop stretch 0.30 mm |
| **single-foot stance, 5 s** | tilt < 5°, swing foot ≥ 15 mm | tilt 1.34°, clearance 44 mm, no slip |
| single-foot EL05 torques | ≤ 1.8 N·m rated | hip roll 0.48, cranks 0.20 / 0.16 N·m |
| **turn on one foot** | ≥ 20°, tilt < 8° | −31.1° for a 30° command, tilt 4.0°, hip-yaw peak 0.50 N·m |
| XGT vs 12S jump | 36 V keeps ≥ 80 % of the 44.4 V ballistic height | **108 vs 117 mm (93 %)**. 8S 96, XGT empty 97, XGT full 111 mm. |
| every jump lands (8S … 12S) | upright, feet only | tilt ≤ 0.5° after 2.5 s |
| jump on an empty XGT pack (30 V) | lift-off ≥ 10 mm, flight tilt < 15° | 82 mm, 5.8° |
| XGT pack current in the jump | ≤ 30 A, 20 ms mean (**assumed rating**) | empty 27.2 / nominal 24.2 / full 22.5 A |
| ankle loop in the jump | < 1 mm | 0.57 mm |
| runtime estimate, BL4025 | walking ≥ 60 min | **FAIL.** Standing 116 min, walking 59 min (estimate). A BL4040 would give ~92 min. |

**What changed in the test setup for rev D** (all are controller choices, not hardware):
- **Stand gain.** The RS00 stand PD kp rose from 30 to 40. Rev D carries a 0.7 kg heavier torso with its COM 10 mm behind the ankles, and at kp 30 the stand sagged to 3.8° tilt. RS00 MIT mode allows kp up to 500.
- **Jump controller re-searched (`JP`).**
  - Launch hip −24°, ankle −2°.
  - Push-off hip gain on torso pitch 0.5.
  - Landing ankle COM gain 6 rad/m.
  - Without the retune the robot took off rotating backwards and sat down on its backpack.
- **Robustness.** ±2° launch-pose errors land 8 of 12 times. The scripted jump shows the hardware can jump; robust jumping is the RL policy's job.
- **Landing spikes.** These reach 97 A instantaneous at 30 V for 1–2 steps. Size the bus capacitance on the power board for them.

**Pack model.**
- XGT 10S: empty 30 V, nominal 36 V, full 40 V. The 8S and rev C 12S points are shown for comparison on the same robot.
- Makita publishes no continuous-current figure for the BL4025. The 30 A limit is an assumption for a 1P high-drain pack, so bench-test it.
- The XGT pack's own protection expects a tool. The power board needs its own ~30 V undervoltage cutoff.

**Runtime.**
- Measured in sim: QDD copper loss while standing (3.8 W).
- Assumed:
  - 15 W Jetson, 2.5 W OAK-D Lite (4.5 W max), 0.5 W fan, 2 W board;
  - 1 W idle per QDD driver, 0.3 W per servo (11 servos);
  - an electrical cost of transport of 2.0 at 0.3 m/s.
- 90 Wh × 80 % usable.

Stills from `render.py` (stand, single foot, turn, XGT jump apex):

| | |
|---|---|
| ![turn](../cad/renders/genos_q_revD_sim_turn_one_foot.png) | ![jump apex](../cad/renders/genos_q_revD_sim_jump_apex_XGT.png) |

## Training env (`train/genos_env.py`)

A pure-JAX MJX environment with a reset/step API that wraps into Brax PPO or MuJoCo Playground.

**Model: `genos_q_mjx.xml`.**
- MJX has no cylinder–box collision, so the actuator cylinders become capsules.
- Robot geoms touch the floor plus 8 explicit left/right leg pairs. MJX tests every candidate pair, so this cut contact candidates from 1107 to 123.
- Joints, masses and loop equalities are identical to `genos_q.xml`.

**Env design.**
- **Actions.** 21 joint-target offsets (×0.3 rad) around `stand`, run through the same PD and torque–speed clip as the validator.
- **Timing.** 50 Hz policy, 10 physics steps per policy step.
- **Randomisation.** The pack voltage is drawn from 30–40 V (XGT) each episode.
- **Observations (80).**
  - Gravity in the torso frame, gyro.
  - Body velocity: privileged, critic-only on hardware.
  - Joint pos/vel, last action, 4 foot contacts, bus voltage.
  - The (vx, vy, ωz) command.
- **Reward.**
  - Velocity and yaw-rate tracking, upright, alive.
  - Penalties: QDD electrical power, which ties training to runtime; action rate; falls.
- **Termination.** COM below 60 % of stand height, or tilt > 60°.

**CPU smoke test** (`python sim/train/genos_env.py`): **PASS**.
- Jit takes 8 s.
- 8 envs hold the stand pose for 1 s at zero action: no terminations, COM at 99.4–99.6 % of stand height, 5.8 W QDD power.
- Random actions: obs and rewards stay finite and falls are detected.
- Speed is 148 physics steps/s on CPU, so real training needs a GPU. **GPU training has not been started.**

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
| Makita BL4025 (XGT) | 90 Wh, 10S, 0.71 kg (catalogue), 30 A continuous **assumed** | Retailer listings. Makita publishes no current rating; bench-test it. |
| OAK-D Lite | 61 g, 2.5 W typical / 4.5 W max | Luxonis datasheet |
| Harness / fasteners | 150 g, lumped in the control board | **Estimate** |
| Foot friction | μ 1.0 | `SIM_PARAMS` |
| Joint damping / friction | QDD 0.02 / 0.04–0.05; servos 0.05 / 0.02–0.05 | Placeholders. Identify on hardware. |
| Ankle loop | soft equality, ≤ 0.57 mm stretch in the hardest landing | Fine for control. Don't read rod forces from it. |

## Regenerating after a CAD change

1. In SolidCraft, `file.export_urdf` `cad/genos_q.sc` → `sim/urdf/genos_q.urdf` with `mesh_prefix: "meshes/"`.
   - Create the mesh folder first, or pass `place_meshes: true`.
   - The export skips the `rod_*_bot_*` loop joints and turns each rod-top ball into `dof1`/`dof2` + dummy links. `build_mjcf.py` collapses them back into one ball joint.
2. If the geometry changed, update these to match the CAD:
   - `collision_geoms()` (world mm at the build pose);
   - `ROD`, `ANKLE_Z`, `CRANK_X`;
   - `CAD_ANKLE` in `validate.py`.
3. Run `python sim/build_mjcf.py && python sim/validate.py && python sim/render.py`.
