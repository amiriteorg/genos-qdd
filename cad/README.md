# Genos-Q rev D: CAD

Genos-Q is a 615 mm, 6.14 kg QDD humanoid in the spirit of Dr. Guero's PRIMER robots. Rev D gives it an armoured, industrial-exo look:
- gunmetal MJF armour over an off-white chest shell;
- orange accents and status lights;
- a drill-battery backpack in a roll cage.

Rev D changes from rev C:
- **Makita 40Vmax XGT backpack.** A hot-swappable BL4025 (10S, 36 V nominal / 40 V full, ~90 Wh, ~0.71 kg) sits in an SLS dock on the torso back.
  - An aluminium-tube roll cage with a carry handle protects it.
  - The e-stop sits on top of the cage.
  - It replaces rev C's built-in 12S1P pack, BMS and 12S charger.
- **Articulating 3-DOF head.** Neck yaw (±110°), head pitch (−35…45°) and head roll (±25°), on three STS3215s through a 7075 yoke.
- **Depth camera in the head.** A Luxonis OAK-D Lite sits behind a smoked PC visor, with an orange eye LED bar under it.
- **Sensor and compute bay in the torso.**
  - Jetson Orin Nano Super, BNO085 IMU on the centreline, a power-distribution board on the floor.
  - A 30 mm fan pulls air through vent slots in the chest armour.
- **Armour.**
  - Helmet, chest armour, pauldrons, thigh armour, shin guards and forearm guards, all chamfered.
  - TPU knee caps, an off-white faceplate with a grille, and orange stripes.

Revs A to C are archived in [archive/](archive/).

![hero](renders/genos_q_revD_hero.png)

| Iso | Front | Side |
|---|---|---|
| ![iso](renders/genos_q_revD_iso.png) | ![front](renders/genos_q_revD_front.png) | ![side](renders/genos_q_revD_side.png) |

| File | What |
|---|---|
| [genos_q.sc](genos_q.sc) | SolidCraft model, rev D metadata. Contains 143 bodies, 30 components, 37 joints (incl. 8 ankle loop closers) and 4 motion studies (Squat, Walk, Turn, ArmsUp). |
| [genos_q.step](genos_q.step) | STEP assembly |
| [bom.csv](bom.csv) | Costed bill of materials (see the summary below) |
| [print/genos_q_printed_parts.3mf](print/genos_q_printed_parts.3mf) | 42 printed bodies (SLS PA12-CF, MJF PA12 off-white and gunmetal armour, TPU) |
| [print/dxf/](print/dxf/) | 11 carbon-fibre plate profiles, 3 mm (`_cf3`). Unchanged from rev C. |
| [renders/](renders/) | CAD renders (`genos_q_revD_*`) and MuJoCo stills (`genos_q_revD_sim_*`) |
| [../sim/](../sim/) | URDF, MuJoCo model, MJX training model, validation gates |

## Architecture

Frame: X forward, Y left, Z up, soles at z = 0.

| Joint | Actuator | Axis / position (mm) | Range (deg) |
|---|---|---|---|
| hip_yaw ×2 | Feetech STS3250 (4.9 N·m, 74.5 g), in the torso | Z at y ±62 | ±60 |
| hip_roll ×2 | RobStride EL05 (6 / 1.8 N·m, 242 g) | X, z 359 | L −16…60, R mirrored |
| hip_pitch ×2 | RobStride RS00 (14 / 5 N·m, 310 g) | Y, z 303 | −95…85 |
| knee ×2 | RobStride RS00 | Y, z 183 | −5…130 |
| ankle_a, ankle_b ×2 | 2× EL05 on the shank, with 7075 cranks and rods to the foot (unchanged) | foot pitch Y and roll X through a cross at z 38 | foot pitch ±60, roll ±28; cranks ±90 |
| shoulder_pitch ×2 | STS3215 (2.94 N·m, 55 g) | Y, z 478 | −190…85 |
| shoulder_roll ×2 | STS3215 | X at y ±112 | L 0…112 (pauldron stop at 115) |
| elbow ×2 | STS3215 | Y, z 398 | ±128 (forearm meets the upper arm at ±130) |
| neck_yaw | STS3215 in the torso | Z, x 0 | ±110 |
| head_pitch | STS3215 standing on the neck base, yoke horns either side | Y, z 539.2 | −35 (look up)…45 (look down) |
| head_roll | STS3215 inside the helmet, horn on the yoke back plate | X, z 572.2 | ±25 |

- **Head.**
  - The pitch and roll servos stand upright, 22 mm apart, so the 11 mm shaft offset of the STS3215 never clashes.
  - The helmet is a 2 mm MJF shell with brow, chin, nape and corner chamfers.
  - The OAK-D Lite (91×28×17.5 mm) fills the visor window. Its USB-C runs down the neck to the Jetson.
- **Power.**
  - The XGT pack feeds the 10 QDDs directly (36 V nominal, 30–40 V usable) through the dock contacts, an XT90-S and the power board.
  - The power board carries a fuse, precharge, bus voltage and current sensing, and a ~30 V undervoltage cutoff. The XGT pack's own protection expects a Makita tool, so this cutoff is ours to provide.
  - A 12 V buck feeds the 11 STS servos. A 30 W buck feeds the Jetson.
  - The e-stop cuts the QDD bus only.
- **Compute and sensing.**
  - Jetson Orin Nano Super: policy, OAK-D depth and perception.
  - STM32G474: 1 kHz joint loop on 2 CAN buses.
  - BNO085 IMU on the torso centreline.
  - 30 mm intake fan behind the chest vents.

## Mass (CAD, per-material densities + vendor catalogue masses)

| Group (both sides) | kg |
|---|---|
| Torso: MJF shell + gunmetal chest armour, CF floor, **XGT BL4025 (0.725)**, SLS dock, Al roll cage, e-stop, Jetson, power board, control board + 150 g harness allowance, IMU, fan, 2× STS3250, neck-yaw servo, hip cups | 1.964 |
| Neck + head: pitch and roll servos, 7075 yoke, helmet, OAK-D Lite, visor, LEDs, faceplate | 0.293 |
| Hip yaw links + EL05 hip roll | 0.566 |
| Hip yokes + RS00 hip pitch | 0.697 |
| Thighs + RS00 knee + thigh armour + knee caps | 0.787 |
| Shanks + 2× EL05 ankle each + shin guards | 1.105 |
| Cranks, rods, crosses, feet | 0.341 |
| Arms: shoulder brackets + pauldrons, upper arms, forearms + guards, hands, 3 servos each | 0.385 |
| **Total** | **6.138** |

That is +0.71 kg over rev C (5.43 kg), inside the rev D budgets accepted on 2026-12-19 (mass ≤ 6.3 kg, height ≤ 620 mm, below-knee ≤ 0.75 kg/leg). About 0.3 kg is the pack swap (XGT pack + dock + cage vs the 12S1P pack). The rest is the third head servo, the OAK-D and the armour.
- **Below the knee:** 723 g per leg (rev C 706 g).
- **COM:** 10.5 mm behind the ankle line at the build pose, pulled back by the backpack. The pack was dropped 26 mm during the build so the helmet clears it, which also lowers the COM.
- **Leg inertia about hip pitch:** 377 kg·cm², +2 % vs rev C.

## Manufacturing

| Process | Parts | Notes |
|---|---|---|
| CNC-cut CF, 3 mm | thigh and shank plates (8), forearms (2), chest floor | DXFs in `print/dxf/` (unchanged) |
| SLS PA12-CF | hip yaw links, hip yokes, hip cups, feet, neck base, head bracket, shoulder brackets, upper arms, XGT dock | ≥ 2.5 mm walls. Heat-set inserts. |
| MJF PA12, off-white | chest shell (2 mm), hands | Faceplate printed in PA12-CF, painted off-white |
| MJF PA12, gunmetal | helmet (2 mm), chest armour (6 mm, vented), pauldrons, thigh armour, shin guards, forearm guards, ears | Dyed black or gunmetal. Every edge chamfered 2–16 mm. |
| TPU 95A | heel/toe pads, knee caps, pauldron and helmet stripes, ear lights | Orange #ff6a13 |
| CNC 7075-T6 | ankle cranks, rods, crosses, head yoke + horns, e-stop plate | Orange anodized (yoke clear) |
| Al 6061 tube 10×1 | backpack roll cage + handle | Bent or printed tees |
| Bought | 10 QDDs, 11 STS servos, XGT pack + charger, OAK-D Lite, bearings, rod ends, pins, fasteners | see `bom.csv` |

**CAD checks** (SolidCraft, rev D):

| Check | Result |
|---|---|
| Static interference | 0 pairs, 143 bodies. Fixed on the way: the compute fan clashed with the control board, so it is now a 30 mm fan. |
| Motion studies | Squat / Walk / Turn / ArmsUp: 435 pairs, all clear (re-run after the backpack drop) |
| Head | All 8 yaw/pitch/roll limit corners interference-free (±110 / −35…45 / ±25). This needed the backpack lowered 26 mm and the dock top trimmed to z 500. |
| Joint sweeps | hip pitch, knee, ankle pitch/roll, shoulder pitch, elbow (±128) and neck/head swept to their limits, clear. Shoulder roll stops at 115° on the pauldron, so the limit is 112°. |
| Coupled poses | Hip-roll adduction with the other leg straight: the feet touch at −4° (foot geometry unchanged from rev C). With the arm hanging straight down, the hand meets the thigh armour at 16° hip roll (39° with 12° of shoulder roll). Arm and leg collide in the sim too, so a policy learns to avoid it. |

## Cost

From [bom.csv](bom.csv), in EUR incl. VAT, before shipping and duties:

| Category | € |
|---|---|
| Actuators (4 RS00, 6 EL05, 2 STS3250, 9 STS3215) | 1,568 |
| Compute (Orin Nano Super, NVMe, OAK-D Lite, fan) | 596 |
| Control (STM32G474, CAN, BNO085, servo adapter) | 66 |
| Power (BL4025, DC40RA charger, XGT adapter, power board, bucks, e-stop, wiring) | 331 |
| Structure (CF, SLS, MJF + armour, TPU, 7075 CNC, roll cage, LEDs, bearings, rod ends, fasteners) | 913 |
| **Total** | **3,474** |

- **Over budget.** The total is €474 over the €3,000 target (rev C was €3,057).
- **Verified prices** cover 59 % of the total. The XGT pack, charger, OAK-D Lite and armour are estimates; get quotes before ordering.
- **Savings:**
  - If you already own Makita XGT tools, skip the pack and charger (−€170).
  - Fit STS3215s at the hip yaw (−€161, see the rev C note in the archive).
  - Leave the armour unprinted until the robot walks (−€130).

## Known limitations

- **The XGT adapter is unofficial.** Makita publishes no continuous-current rating for the BL4025. The sim jump draws 24–27 A (20 ms mean); 30 A is an assumed limit.
  - Bench-test the pack, dock contacts and the 30 V cutoff before the first jump.
  - A BL4040 (4 Ah, 144 Wh, ~1.0 kg) fits the same dock for ~90 min of walking, but has not been simulated.
- **The 36 V bus is slower than rev C's 12S.**
  - Hip swing is 68 ms (rev C at 12S: 60, rev B at 8S: 64).
  - The ballistic jump is 108 mm vs 117 mm for the same robot at 44.4 V.
  - See [../sim/README.md](../sim/README.md).
- **Shoulder roll inward travel is 0°.** The elbow servo is 1 mm from the hip cup.
- **Rod idle spin is free on the real part.** This is harmless; the CAD pins it with a relation.
- **Rotor inertia (armature) is TBD.** The sim uses placeholders.
