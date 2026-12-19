# Genos-Q rev B — CAD

Small QDD humanoid in the spirit of Dr. Guero's PRIMER robots: a boxy torso and head, 3-DOF arms used for balance, and straight-knee legs. The legs use 17 N·m QDDs for agility.
Rev A (the 6-DOF legs-only biped built to ADR-0004) is archived in [archive/revA/](archive/revA/).

![front 3/4](renders/genos_q_revB_front34.png)

| File | What |
|---|---|
| [genos_q.sc](genos_q.sc) | SolidCraft model: 72 bodies, 26 components, 22 joints, 3 motion studies (Squat, Walk, ArmsUp), rev B metadata |
| [genos_q.step](genos_q.step) | STEP assembly |
| [print/genos_q_printed_parts.3mf](print/genos_q_printed_parts.3mf) | 21 printed bodies (SLS/MJF/TPU), each laid on its print face |
| [print/dxf/](print/dxf/) | 8 carbon-fibre plate profiles (`_cf3` = 3 mm, `_cf2` = 2 mm) |
| [renders/](renders/) | CAD beauty renders + MuJoCo jump frames |
| [../sim/](../sim/) | URDF + MuJoCo model + validation gates |

## Architecture (X fwd, Y left, Z up, soles at z = 0)

| Joint | Actuator | Axis / position | Range (deg) |
|---|---|---|---|
| hip_roll ×2 | Steadywin GIM4310-10 (227 g, 6 N·m peak / ~1.8 rated, CAN, 8S) | X at y ±62, z 345 | L −9…25, R mirrored |
| hip_pitch ×2 | RobStride 00, 2026 rev (330 g, 17 / 6 N·m) | Y, z 288 | −110…45 |
| knee ×2 | RobStride 00 | Y, z 163 | 0…125 |
| ankle ×2 | RobStride 00, **mounted on the shank at z 101** and driving the foot through a 1:1 parallelogram (25 mm crank, 63 mm rod, 25 mm foot lever) | Y, z 38 | −60…50 |
| shoulder_pitch ×2 | Dynamixel XC330-T288 (23 g, 1.0 N·m stall @12 V) | Y, z 433 | −180…60 |
| shoulder_roll ×2 | XC330-T288 | X at y ±114 | L −5…100 |
| elbow ×2 | XC330-T288 | Y, z 348 | −130…0 |

The head is fixed, with a polycarbonate visor and cyan "eyes". There is room under the visor for a camera.
Thigh = shank = 125 mm. Standing height is 500 mm, with the hip roll axis at 345 mm.

**Why the ankle motor moved up.** Rev A put the ankle RS00 at the ankle. Rev B mounts it 62 mm below the knee.
- Leg inertia about the hip pitch axis drops from 338 to 259 kg·cm² (−24%).
- Shank + foot inertia about the knee drops from 77 to 37 kg·cm² (−51%). This is measured on the exported models, not estimated.

The parallelogram keeps the ankle exactly 1:1. CAD sweeps match the ankle to the motor angle to 1e-6° over the full −60…50° range, so no ankle gearing is needed in the controller.

**Power.**
- 8S (2× 4S 1300 mAh in series, in the chest) feeds the 8 QDDs directly.
- An 8S→11 V buck (15 g) feeds the XC330 TTL bus. 11 V keeps the bus under the servos' 12.0 V max. This **replaces rev A's separate 3S servo pack**.
- The logic 5 V rail is unchanged and sits in the 120 g electronics lump.

## Mass (CAD, per-material densities + vendor actuator masses)

| Group | kg |
|---|---|
| Torso: shell, floor, bulkhead, 2 packs, electronics, buck, head, 2× GIM4310 stators, 2× shoulder-pitch servos | 1.068 |
| Hip link ×2: roll output, SLS yoke, hip RS00 | 0.729 |
| Thigh ×2: CF plate, knee RS00 | 0.718 |
| Shank ×2: CF plates, standoffs, ankle RS00 | 0.759 |
| Foot + crank + rod ×2 | 0.236 |
| Arms ×2: shoulder, upper arm, forearm/hand, 2 servos each | 0.186 |
| **CAD total** | **3.697** |
| + unmodelled (wiring, ~80 M3 screws, connectors) | 0.100 |
| **Estimate** | **3.80** |

Rev A was 3.30 kg. The extra 0.5 kg buys the arms and head, the QDD hip roll (rev A used a hobby servo there), and 17 N·m RS00s instead of the 14 N·m ones.

## Manufacturing

| Process | Parts | Rules applied (checked with `inspect.thickness`) |
|---|---|---|
| CF plate, 3K twill, waterjet/CNC (Carbonwebshop NL, SendCutSend, PCBWay quote) | thigh ×2 (3 mm), shank inner ×2 (3 mm), shank outer ×2 (2 mm), pelvis bulkhead (3 mm), chest floor (2 mm) | webs/edges ≥ 3 mm (smallest 3.3 mm), holes ≥ 1 mm, DXFs in `print/dxf/` |
| SLS PA12-CF (ρ 1.20) | hip yokes, feet, shoulders, upper arms, forearm/hands, neck | walls ≥ 1.5 mm (min 2 mm), no supports needed |
| MJF PA12 shell (ρ 1.01) | chest 1.6 mm, head 1.4 mm, shoulder caps 1.2 mm | shells ≥ 1.2 mm |
| TPU 95A | heel/toe pads, chest + visor trims | ≥ 1.2 mm |
| CNC 7075-T6, orange anodised | ankle cranks, hip/knee spacers | crank min section 1.8 mm |
| Ti-6Al-4V / steel | Ø5 ankle axles, Ø6 rods with M4 rod ends, Ø6 standoffs | — |
| Bearings | MR85 (5×8×2.5) ×4 at the ankle, MR128 (8×12×3.5) ×2 at the front of each hip yoke | — |

The 3MF is ready to upload. Every printed body has its print face set.

## Verified in CAD

- **Static interference:** 0 across 72 bodies.
- **Joints:** all 22 joints have the right DOF, with no conflicts and no floating chains.
- **Motion studies:** Squat, Walk and ArmsUp run collision-free and untruncated.
- **Sweep limits (first contact):**
  - hip pitch −140…+142;
  - knee 139;
  - ankle +77 (rod vs shank) and −89;
  - elbow −145;
  - shoulder pitch ±175 clear;
  - shoulder roll adduction −5.2 (forearm vs thigh);
  - hip roll adduction −9.6 (feet). Abduction is +10.4 with arms hanging and +34.6 with the shoulder rolled out 15°.
- **Minimum thickness per process:** all pass (table above).

## Open items / caveats

1. **Rod-end load.** At 17 N·m on a 25 mm crank the rod sees ~680 N, above an igus KBRM-03's ~400 N rating. Use steel M4 rod ends (≥1 kN), or lengthen the crank and lever to 35 mm. The second option costs ankle range against the shank.
2. **Crank spigot relief.** The Ø34 spigot nearly grazes the RS00 stator boss ring. Add a 0.3 mm relief on its underside before machining.
3. **GIM4310-10 output.** The interface is assumed to be 6×M3 on Ø22, and the stator is modelled as Ø53 × 36. Check against the vendor STEP before cutting the yokes.
4. **Hip roll.** Abduction is only ~10° with the arms hanging, because the hand meets the thigh. Gaits that need more must roll the shoulders out.
   - Single support with no lateral COM shift needs 2.35 N·m: 131% of the GIM's rated torque, but 39% of peak. Normal gaits shift the COM over the stance foot, which brings this near 0.
5. **Mass.** The robot is 3.80 kg, 0.40 kg over ADR-0004's 3.4 kg cap. Strict below-knee mass is 498 g per leg (the whole shank, including the ankle RS00).
   - These are the **proposed** rev B gates: 3.7 ± 0.2 kg, cap 3.9 kg, height ≤ 510 mm, below-knee ≤ 0.50 kg. They need sign-off as an ADR-0004 amendment.
6. **Alternatives not used.**
   - RobStride EduLite 05 (242 g, 6 N·m, €70) would save ~90 g per joint at hip roll. It is not used because its dimensions are unpublished.
   - Old RS00 (310 g, 14 N·m) is 20 g lighter per joint but has less torque.
7. Electronics (120 g lump), the actuator rotor inertias for the GIM and XC330, and the 100 g unmodelled allowance are estimates.

## Sources

- **RobStride 00:**
  - RobStride/Product_Information on GitHub: the RS-series spec sheet (2026-12-08), RS00 user manual 260713, RS00 STEP 20261117;
  - openelab.io RS00 listing.
- **Steadywin GIM4310-10:** openelab.io/products/steadywin-gim4310-10-joint-motor.
- **RobStride EduLite 05:** openelab.io/products/robstride-edulite-05-youth-edition.
- **Dynamixel XC330-T288:** emanual.robotis.com/docs/en/dxl/x/.
- **Motors not chosen:**
  - DM-J4310 (24 V): wiki.aifitlab.com damiao-docs;
  - STS3250 (74.5 g): evelta.com.
- **CF plate:** carbonwebshop.com, sendcutsend.com/materials/carbon-fiber, pcbway.com carbon-fiber-plate.
- **SLS/MJF design rules and PA12-CF density:** protolabs.com design-for-3D-printing toolkit and PA12-CF datasheet.
- **Dr. Guero / PRIMER:** technologyx2.com/blog_dr_guero, pr.ai PRIMER-V6 thread, ai2001.ifdef.jp.
- **Small QDD bipeds for reference:** UCLA BRUCE (seas.ucla.edu, "Miniature Bipedal Robot with Proprioceptive Actuation"), CMU small biped (engineering.cmu.edu 2025).
