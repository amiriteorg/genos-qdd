# Genos-Q rev C: CAD

Genos-Q is a 570 mm, 5.43 kg QDD humanoid in the spirit of Dr. Guero's PRIMER robots. It has a boxy torso and head, 3-DOF arms and a pan/tilt head.

Rev C changes from rev B:
- **12S bus:** 44.4 V nominal, up from 8S. The QDDs reach a 50 % higher no-load speed.
- **QDD ankles with pitch and roll:** two EL05s on the shank drive the foot through two cranks and rods (a closed-chain parallel ankle).
- **Active hip yaw:** an STS3250 servo.
- **Head:** a stereo camera head on a 2-DOF neck.
- **Onboard compute:** a Jetson Orin Nano Super.

Rev A and rev B are archived in [archive/](archive/).

![iso](renders/genos_q_revC_iso.png)

| Front | Side |
|---|---|
| ![front](renders/genos_q_revC_front.png) | ![side](renders/genos_q_revC_side.png) |

| File | What |
|---|---|
| [genos_q.sc](genos_q.sc) | SolidCraft model, rev C metadata. Contains 113 bodies, 29 components, 36 joints (incl. 8 ankle loop closers) and 4 motion studies (Squat, Walk, Turn, ArmsUp). |
| [genos_q.step](genos_q.step) | STEP assembly |
| [bom.csv](bom.csv) | Costed bill of materials (see the summary below) |
| [print/genos_q_printed_parts.3mf](print/genos_q_printed_parts.3mf) | 22 printed bodies (SLS PA12-CF, MJF PA12, TPU), each laid on its print face |
| [print/dxf/](print/dxf/) | 11 carbon-fibre plate profiles, 3 mm (`_cf3`): thigh and shank inner/outer, forearms, chest floor |
| [renders/](renders/) | CAD renders (`genos_q_revC_*`) and MuJoCo stills (`genos_q_revC_sim_*`) |
| [../sim/](../sim/) | URDF, MuJoCo model, MJX training model, validation gates |

## Architecture

Frame: X forward, Y left, Z up, soles at z = 0.

| Joint | Actuator | Axis / position (mm) | Range (deg) |
|---|---|---|---|
| hip_yaw ×2 | Feetech STS3250 (4.9 N·m, 74.5 g), in the torso | Z at y ±62 | ±60 |
| hip_roll ×2 | RobStride EL05 (6 / 1.8 N·m, 242 g) | X, z 359 | L −16…60, R mirrored |
| hip_pitch ×2 | RobStride RS00 (14 / 5 N·m, 310 g) | Y, z 303 | −95…85 |
| knee ×2 | RobStride RS00 | Y, z 183 | −5…130 |
| ankle_a, ankle_b ×2 | 2× EL05 on the shank at z 129.5 / 81.5, with 7075 cranks and rods to the foot levers (inboard / outboard) | foot pitch Y and roll X through a cross at z 38 | foot pitch ±60, roll ±28; cranks ±90 |
| shoulder_pitch ×2 | STS3215 (2.94 N·m, 55 g) | Y, z 478 | −190…85 |
| shoulder_roll ×2 | STS3215 | X at y ±112 | L 0…120 (see limitations) |
| elbow ×2 | STS3215 | Y, z 398 | ±140 |
| neck_yaw / head_pitch | STS3215 ×2 | Z / Y at z 536 | ±110 / −28…19 |

- **Leg geometry.** Thigh 120 mm, shank 145 mm. Overall height 570 mm.
- **Ankle mechanism.**
  - Both cranks turning together pitch the foot; turning them in opposite directions rolls it.
  - The rod ends are spherical. A perpendicular-axis relation stops rod idle spin in the CAD solve.
  - The SolidCraft loop solve and the MuJoCo IK agree to 0.0000°.
  - Sweep-verified travel is foot pitch +70/−90° clear and roll +28.5/−30° to the hard stops.
- **Power.**
  - A 12S1P Molicel P28A pack (121 Wh, 35 A continuous, 546 g of cells) feeds the 10 QDDs directly over 2 CAN buses (one per leg).
  - A 12 V buck feeds the STS servo bus. A 30 W buck feeds the Jetson.
  - The e-stop cuts the QDD bus only.
- **Compute.**
  - A Jetson Orin Nano Super runs the policy and the stereo vision (2× IMX219 behind the smoked PC visor).
  - An STM32G474 runs the 1 kHz joint loop.
  - A BNO085 IMU sits in the torso.

## Mass (CAD, per-material densities + vendor catalogue masses)

| Group (both sides) | kg |
|---|---|
| Torso: MJF shell, CF floor, 12S pack (600 g with BMS and wrap), Jetson, control board + 150 g harness allowance, 2× STS3250, pan servo, e-stop, hip cups | 1.523 |
| Neck + head (tilt servo, shell, visor, cameras) | 0.138 |
| Hip yaw links + EL05 hip roll | 0.566 |
| Hip yokes + RS00 hip pitch | 0.697 |
| Thighs + RS00 knee | 0.745 |
| Shanks + 2× EL05 ankle each | 1.071 |
| Cranks, rods, crosses, feet | 0.339 |
| Arms: shoulder brackets, upper arms, forearms/hands, 3 servos each | 0.348 |
| **Total** | **5.427** |

Below the knee: 706 g per leg. Rev B was 3.70 kg. The +1.7 kg pays for:
- the 12S pack: +0.30 kg over rev B's 8S;
- two-motor QDD ankles;
- a QDD hip roll;
- active hip yaw;
- the Jetson;
- the head servos and cameras.

Leg inertia about hip pitch is 368 kg·cm², up 43 % on rev B. 12S more than pays for it: hip and knee swing at 12S are faster than rev B at 8S (see [../sim/README.md](../sim/README.md)).

## Manufacturing

| Process | Parts | Notes |
|---|---|---|
| CNC-cut CF, 3 mm | thigh and shank plates (8), forearms (2), chest floor | DXFs in `print/dxf/`; about two 300×400 sheets (estimate) |
| SLS PA12-CF | hip yaw links, hip yokes, hip cups, feet, neck, shoulder brackets, upper arms | ≥ 2.5 mm walls (yaw link fixed from 1.6). Heat-set inserts. |
| MJF PA12 | chest shell (2 mm), head shell (1.6 mm), hands | Off-white. Vents and connector holes are modelled. |
| TPU 95A | heel/toe pads, chest pad | Orange #ff6a13 |
| CNC 7075-T6 | ankle cranks (Ø32 hub, 6-bolt to the EL05 output), rods, crosses | Orange anodized |
| Bought | 10 QDDs, 10 STS servos, bearings (MR128), M3 spherical rod ends, Ti/steel pins, fasteners | see `bom.csv` |

**CAD checks** (SolidCraft, rev C):

| Check | Result |
|---|---|
| Static interference | 0 pairs |
| Motion studies | Squat / Walk / Turn / ArmsUp: 406 pairs, all clear (Squat and Walk re-run after the crank hub change) |
| Joint ranges | Every range above swept to its hard stop |
| Minimum wall | 1.2 mm target. Shells are 2.0 / 1.6 mm. Flagged sub-1.2 mm spots are idler bosses, a ledge on the foot, and the hub/spigot step on the machined cranks; none is a printed wall. |

## Cost

From [bom.csv](bom.csv), in EUR incl. VAT, before shipping and duties:

| Category | € |
|---|---|
| Actuators (4 RS00, 6 EL05, 2 STS3250, 8 STS3215) | 1,539 |
| Compute (Orin Nano Super, NVMe, stereo cameras) | 493 |
| Control (STM32G474, CAN, BNO085, servo adapter) | 66 |
| Power (12S P28A pack, BMS, 12S charger, bucks, e-stop, wiring) | 244 |
| Structure (CF, SLS, MJF, TPU, 7075 CNC, bearings, rod ends, fasteners) | 715 |
| **Total** | **3,057** |

- **Verified prices** cover 68 % of the total. These are the actuators, Jetson, cells, MCU, IMU, buck and XT90, checked in December 2026.
- **Estimates** cover the rest. The structure lines (€715) are pre-quote estimates for one robot. Get real quotes (JLC3DP/PCBWay for SLS/MJF/CNC, a CF cutter) before ordering.
- **Shipping and a 10 % contingency** add about €300, for roughly **€3.35k landed**.
- **Easiest saving:** fit STS3215s at the hip yaw instead of STS3250s, which saves €161. The sim's peak hip-yaw torque in the one-foot turn is 0.48 N·m, 16 % of STS3215 stall. Walking turns at speed are not tested yet, so keep the STS3250 until a trained policy confirms the loads.

## Known limitations

- **Shoulder roll inward travel is 0°.** The elbow servo is 1 mm from the hip cup, so arms can't cross in front of the hips.
- **Rod idle spin is free on the real part.** Spherical rod ends let the rods spin about their own axis. This is harmless, but the CAD pins it with a relation.
- **The 12S charger must be 12S-capable.** Most hobby chargers stop at 6S. An alternative is to charge through the BMS from a 50.4 V CC/CV supply.
- **Rotor inertia (armature) is TBD.** RobStride does not publish it for the EL05. The sim uses 6e-4 kg·m² as a placeholder.
