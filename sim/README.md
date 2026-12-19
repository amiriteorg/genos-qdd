# Genos-Q rev E: simulation model

The MuJoCo model is generated from the SolidCraft CAD export. Masses, inertias, joint frames, limits and meshes therefore match `cad/genos_q.sc`.

All simulation-only parameters live in one dict, `SIM_PARAMS`, in `build_mjcf.py`. Rev A to D models are in [../cad/archive/](../cad/archive/).

```
cad/genos_q.sc  --(SolidCraft file.export_urdf)-->  sim/urdf/genos_q.urdf + meshes/  (39 links, 38 joints, 30 STLs, 9.4 MB at 0.15 mm chord)
                --(python sim/build_mjcf.py)----->  sim/genos_q.xml      MuJoCo, free-floating, 21 motors, 4 loop equalities, 2 head cameras
                                                    sim/genos_q_mjx.xml  MJX training variant (capsules, floor + leg-pair contacts)
                --(python sim/validate.py)------->  29 gates, exit 1 on any failure  (last run: sim/validation_revE.txt)
                --(python sim/render.py)--------->  cad/renders/genos_q_revE_sim_*.png  (incl. the head camera's view)
                --(python -m pytest sim/tests)--->  30 tests: model structure, sensors, cameras, ankle IK, gates, env, PPO smoke
                --(python sim/train/train_ppo.py)-> Brax PPO on the MJX env (--smoke for a CPU pipeline check)
```

## Run

```sh
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install mujoco numpy pillow pytest     # + "jax mujoco-mjx brax" for sim/train
python sim/build_mjcf.py && python sim/validate.py
python -m pytest sim/tests -m "not slow"      # 27 quick tests, < 1 s; drop -m for all 30 (~4 min on CPU)
python -m mujoco.viewer --mjcf=sim/genos_q.xml   # keyframes: home / stand / crouch
```

Tested with mujoco 4.2.0, numpy 2.5, jax 0.12.1, brax 0.14.2, pytest 9.2 (CPU).

## Model contents

| Item | Value |
|---|---|
| Bodies | Torso, Neck, HeadYoke, Head; per side: Yaw, Hip, Thigh, Shank, CrankA/B, RodA/B, Cross, Foot, Shoulder, UpperArm, Forearm. Mass 5.959 kg, full CAD inertia tensors. |
| Actuated joints (21) | `hip_yaw`, `hip_roll`, `hip_pitch`, `knee`, `ankle_a`, `ankle_b` (cranks), `shoulder_pitch`, `shoulder_roll`, `elbow` per side, plus `neck_yaw`, `head_pitch`, `head_roll` |
| Passive joints | `ankle_pitch`, `ankle_roll` (the foot on its cross), with a ball joint at each rod top |
| Ankle loop | `<connect>` equalities `rod_{a,b}_bot_{L,R}` (rod end → foot lever), solref 0.004 / solimp 0.99 0.999 |
| Actuators | 21 torque `motor`s, ctrlrange ±peak |
| Collision | primitives in `collision_geoms()`: chest box (incl. chest armour), XGT pack, dock, roll-cage rails, e-stop, helmet + chin boxes, pauldrons, thigh armour, knee caps, shin guards, actuator cylinders, plate boxes, sole + TPU pads, shoulder/elbow/forearm/hand boxes |
| Sensors | `imu` site (torso, z 0.445 m): `imu_quat`, `imu_gyro`, `imu_acc`, `torso_vel` (velocimeter, for the critic / state estimator); 4 pad touch; jointpos + jointvel |
| Cameras | `head_depth` (OAK-D Lite stereo, fovy 58°) and `head_rgb` (fovy 54°), 640×480, on the Head body behind the visor; they move with neck yaw / head pitch / head roll |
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

Last run: **29/29 pass** ([validation_revE.txt](validation_revE.txt)). Mass and height use the **rev D budgets, accepted 2026-12-19**; below-knee keeps the rev C budget.

Two decisions from 2026-12-19 shaped rev E:
- **Hip swing: trade-off accepted.** On the 36 V XGT bus the RS00 hip runs into its no-load speed, so the hip swings 4 % slower than rev B at 8S. Only a leg redesign would close that. The gate now checks that rev E is no slower than rev D, and the comparison with rev B is reported as info.
- **Runtime: cut mass and power.** Rev E is 179 g lighter than rev D, which brings walking from 59.0 to 60.0 min. It passes with almost no margin.

| Gate | Limit | Result |
|---|---|---|
| MJCF mass == URDF | equal | 5.95924 kg |
| actuators | 4 RS00, 6 EL05, 2 STS3250, 9 STS3215 | 21 |
| joint limits == CAD | equal | 25 ranges |
| closed-chain ankle == CAD | < 0.05° | 0.0000° |
| ankle bench: pitch ±45, roll ±25 via cranks | < 1° | 0.00°, loop 0.000 mm |
| mass (rev D budget) | ≤ 6.3 kg | 5.959 kg (rev D 6.138) |
| height (rev D budget) | ≤ 620 mm | 615 mm (helmet top) |
| below-knee (rev C budget, kept) | ≤ 0.75 kg/leg | 0.708 kg |
| sign conventions (incl. head) | as above | pass. `head_pitch > 0` looks down; `neck_yaw > 0` looks left; `head_roll > 0` tilts the head top to the robot's right. |
| head: 8 yaw/pitch/roll limit corners | no contact with the body, pauldrons, pack or cage | none |
| head: static servo load | ≤ 30 % STS3215 stall | 0.08 N·m (3 %) |
| **head camera** (new) | no self-occlusion looking ahead; floor in view looking down | 0 % of rays hit the robot at pitch 0, +30° and +45°. At +30° the optical axis meets the floor 1.06 m ahead; at +45° the nearest floor seen is 0.54 m. |
| leg swing at XGT 36 V | ≤ rev D | Hip 0→−60°: E **65.8** / D 66.4 / C@12S 59.8 / B@8S 63.4 / A 65.4 ms. Knee 0→90°: E 69.4 / D 69.8 / C 60.5 / B 75.8 / A 79.3 ms. The trade-off against rev B was accepted. |
| arm straight out | ≤ 40 % stall | 0.07 N·m (2 %) |
| stand 5 s / holding torque | tilt < 3°, ≤ rated | tilt 2.41°, knee 1.26 N·m |
| crouch / knee torque | upright, ≤ 5 N·m | tilt 2.07°, 2.19 N·m |
| 5 cm drop | upright | tilt 2.42°, loop stretch 0.30 mm |
| single-foot stance, 5 s | tilt < 5°, swing foot ≥ 15 mm | tilt 1.32°, clearance 45 mm, no slip |
| single-foot EL05 torques | ≤ 1.8 N·m rated | hip roll 0.52, cranks 0.20 / 0.16 N·m |
| turn on one foot | ≥ 20°, tilt < 8° | −31.1° for a 30° command, tilt 3.8°, hip-yaw peak 0.47 N·m |
| XGT vs 12S jump | 36 V keeps ≥ 80 % of the 44.4 V ballistic height | 112 vs 123 mm (91 %). Clearance: 8S 85, XGT empty 87, nominal 96, full 97, 12S 105 mm. |
| every jump lands (8S … 12S) | upright, feet only | tilt ≤ 0.6° after 2.5 s |
| jump on an empty XGT pack (30 V) | lift-off ≥ 10 mm, flight tilt < 15° | 87 mm, 5.9° |
| XGT pack current in the jump | ≤ 30 A, 20 ms mean (**assumed rating**) | empty 27.3 / nominal 24.2 / full 22.5 A |
| ankle loop in the jump | < 1 mm | 0.50 mm |
| runtime estimate, BL4025 | walking ≥ 60 min | **60.0 min** (60.02, rev D 59.0). Standing 117 min. A BL4040 would give ~94 min. |

**Test setup changes for rev E** (controller choices, not hardware):
- **Jump controller re-searched (`JP`).** The lighter rev E jumped higher, and on 12S it over-rotated and fell. A sweep of 96 gain sets found 17 that land on every pack. The chosen set (launch hip −22°, ankle 0°, landing absorb 0.4) lands 11 of 12 launch-pose perturbations (±2°), up from 9 of 12.
- **Swing timing.** `swing_time` now interpolates inside the 2 ms step, so close revs can be compared to 0.1 ms.
- **Landing spikes.** These reach 98 A instantaneous at 30 V for 1–2 steps. Size the bus capacitance on the power board for them.

**Pack model.**
- XGT 10S: empty 30 V, nominal 36 V, full 40 V. The 8S and rev C 12S points are shown for comparison on the same robot.
- Makita publishes no continuous-current figure for the BL4025. The 30 A limit is an assumption for a 1P high-drain pack, so bench-test it.
- The XGT pack's own protection expects a tool. The power board needs its own ~30 V undervoltage cutoff.

**Runtime.**
- Measured in sim: QDD copper loss while standing (3.6 W).
- Assumed:
  - 15 W Jetson, 2.5 W OAK-D Lite (4.5 W max), 0.5 W fan, 2 W board;
  - 1 W idle per QDD driver, 0.3 W per servo (11 servos);
  - an electrical cost of transport of 2.0 at 0.3 m/s.
- 90 Wh × 80 % usable.
- The 60.0 min has almost no margin, and the idle powers are assumptions. Measure them on the bench. Thinning the helmet to 1.6 mm would add ~0.1 min.

Stills from `render.py` (stand, single foot, turn, XGT jump apex, head camera view):

| | |
|---|---|
| ![turn](../cad/renders/genos_q_revE_sim_turn_one_foot.png) | ![jump apex](../cad/renders/genos_q_revE_sim_jump_apex_XGT.png) |
| ![head camera, pitched 30° down](../cad/renders/genos_q_revE_sim_head_camera_view.png) | ![stand](../cad/renders/genos_q_revE_sim_stand.png) |

The head camera view is `head_rgb` with the head pitched 30° down. The black band at the top is past the edge of the 3 m floor plane, not the horizon.

## Training env (`train/genos_env.py`)

A pure-JAX MJX environment with a reset/step API that wraps into Brax PPO or MuJoCo Playground.

**Model: `genos_q_mjx.xml`.**
- MJX has no cylinder–box collision, so the actuator cylinders become capsules.
- Robot geoms touch the floor plus 8 explicit left/right leg pairs. MJX tests every candidate pair, so this cut contact candidates from 1107 to 123.
- Joints, masses and loop equalities are identical to `genos_q.xml`.

**Env design.**
- **Actions.** 21 joint-target offsets (×0.3 rad) around `stand`, run through the same PD and torque–speed clip as the validator.
- **Timing.** 50 Hz policy, 10 physics steps per policy step; episodes truncate after 20 s (1000 steps).
- **Commands.** vx −0.3…0.5 m/s, vy ±0.2 m/s, ωz ±1 rad/s; 15 % of episodes ask the robot to stand still.
- **Gait clock.** A 1.6 Hz phase (sin, cos) in the observation, with a reward for the matching foot-contact pattern (left stance on one half-cycle, right on the other; both feet down when the command is zero).
- **Domain randomisation**, drawn per env at every reset:

  | Parameter | Range |
  |---|---|
  | Pack voltage (sets the QDD torque–speed line) | 30–40 V |
  | Foot friction | 0.5–1.25 |
  | Torso payload | −0.2…+0.4 kg |
  | QDD peak-torque scale | 0.85–1.05 |
  | PD gain scale | 0.85–1.15 |
  | One-step actuation latency | in 50 % of episodes |
  | Pushes | every 2–5 s, up to 0.35 m/s horizontal |
  | Observation noise (1σ) | gravity 0.03, gyro 0.1 rad/s, joint pos 0.01 rad, joint vel 0.3 rad/s |

- **Observations** (a dict, asymmetric actor–critic):
  - `state` (actor, 74): gravity in the torso frame, gyro, joint pos/vel, last action, gait clock, command. Everything here exists on the hardware, with noise added.
  - `privileged_state` (critic, 87): the same without noise, plus body linear velocity, 4 foot contacts, and the drawn DR parameters (pack voltage, friction, payload, strength, gain scale, latency).
- **Reward.**
  - Velocity and yaw-rate tracking, upright, alive, gait contact pattern.
  - Penalties: QDD electrical power (net + copper loss, which ties training to the runtime budget), action rate, falls.
- **Termination and reset.** COM below 60 % of the stand height, or tilt > 60°. The env auto-resets each finished env to a fresh `stand` with new DR and a new command, inside `step`, so it runs under plain `vmap` with no wrapper.

**CPU smoke test** (`python sim/train/genos_env.py`): **PASS**.
- Jit takes ~10 s.
- Zero action with no pushes (friction and voltage still randomised): 8 envs hold the stand for 1 s with no falls, COM at 99.4–99.6 % of stand height, 5.6 W QDD power.
- Full DR, random actions and pushes: obs and rewards stay finite, falls are detected, and auto-reset brings every env back up.
- ~110 physics steps/s on CPU, so real training needs a GPU.

## PPO trainer (`train/train_ppo.py`)

Brax PPO on the env above, through a thin `BraxGenos` adapter that keeps the env's own auto-reset and DR (wrapped in `VmapWrapper` only).
- **Networks.** Policy MLP 256-128-128 on `state`; value MLP 512-256-128 on `privileged_state`.
- **Defaults.** 4096 envs, 2e8 steps. Output goes to `sim/train/runs/ppo_<time>/` (git-ignored): `params` (brax `save_params`) and `log.json` with the eval reward, episode length, QDD power and forward speed.
- **Compatibility.** brax 0.14.2 calls `jax.device_put_replicated`, which jax 0.12 removed. The script adds an equivalent shim.

```sh
python sim/train/train_ppo.py --smoke                     # CPU, 8 envs, 480 steps, ~3 min: checks the pipeline end to end
python sim/train/train_ppo.py --num-envs 4096 --timesteps 2e8   # GPU run
```

**Smoke run: PASS.** Training completes, eval episodes are logged (episode length ~43 steps for the untrained policy), and the saved policy reloads and acts.

**GPU training has not been started.** It needs your go-ahead.

**Still to add:** terrain, armature/damping randomisation, a sim-to-sim check of the trained policy in the full `genos_q.xml` model, and the policy export to the Jetson.

## Tests (`tests/`)

`python -m pytest sim/tests` runs 30 tests:
- **27 quick** (< 1 s): mass and joint limits match the URDF; the MJX variant matches the main model; URDF meshes exist; keyframes are valid with closed ankle loops; sensors and both head cameras are present and look forward; the camera sees the floor when the head pitches down; the ankle IK/FK round trip (both sides, 6 poses) and the match with the CAD loop solve; a 2 s PD stand.
- **3 slow** (`-m slow`, ~3.5 min on CPU): all 29 validation gates, the env smoke test, and the PPO smoke run.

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
