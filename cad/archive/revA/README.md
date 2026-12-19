# Genos-Q (QDD) — CAD

![Genos-Q stance](renders/genos_q_stance.png)

| File | What |
|---|---|
| `genos_q.sc` | SolidCraft master: 5 components per side, 42 bodies, 8 revolute joints with limits and dynamics, motion studies `Squat` and `Swing`. `genos_q.sc.bak` is SolidCraft's previous save. |
| `genos_q.step` | Whole assembly, for other CAD tools. |
| `print/genos_q_printed_parts.3mf` | The 17 printed bodies, each laid on its print face. |
| `renders/` | CAD renders and a MuJoCo crouch/jump-apex render. |
| `../sim/` | URDF + STL export and the generated MuJoCo model (see `sim/README.md`). |

## Architecture

- **Legs: 4 DOF each.** Hip roll (servo), then hip pitch, knee and ankle (RobStride 00). The pitch axes are 125 mm apart, at z = 295, 170 and 45 mm. Leg plane at y = ±62 mm.
- **6× RS00** as in ADR-0004. Each motor bolts to the plate by its back face (4× M3 on Ø38). The next link bolts to its rotating Ø32 output disc (6× M3 on Ø27). Plates alternate sides, so each link is a single 5–6 mm PA12-CF plate.
- **Hip roll: STS3250-class servos on the 3S rail.** This is my reading of the BOM's servo rail. The ADR doesn't say what the rail drives. The servo sits in the torso floor and drives the hip yoke through an aluminium horn. A steel Ø5 pin in an MR85 bearing in the rear bracket carries the other end.
- **Torso:** a 1.6 mm PA12-CF cover over a 3 mm floor. Inside: the two 4S 1300 packs (8S in series), the 3S 1800 pack and the electronics bay. Tinted visor with an orange TPU trim.
- **Feet:** 140 × 70 mm PA12-CF sole with a lightening window, TPU heel and toe pads, and an ankle bracket with ribs.

## Bought parts and mass model

All bought parts are modelled as envelope bodies. Each one is assigned a lumped density so it weighs what the catalogue says.

| Part | Qty | Mass each |
|---|---|---|
| RS00 (stator 290 g + output disc 20 g) | 6 | 310 g |
| STS3250-class servo | 2 | 65 g (estimate) |
| LiPo 4S 1300 | 2 | 150 g |
| LiPo 3S 1800 | 1 | 143 g |
| Electronics bay | 1 | 150 g (estimate) |

CAD total: **3.199 kg**. With a 0.1 kg allowance for wiring and fasteners: **3.30 kg**. Target 3.0 ± 0.3 kg, cap 3.4 kg.

## Fasteners (not modelled as bodies)

- RS00 back face: M3 × 8 SHCS. The counterbore leaves 4 mm of plate under the head, so the screw engages the full 4 mm thread. Holes are Ø3.4 with Ø6.5 × 2 counterbores.
- RS00 output: M3 × 10–12 through the plate plus its Ø32 × 1.5 pad. The disc thread is 5 mm deep.
- Hip yoke to servo horn: 4× M3 on Ø38.
- Roll pin: Ø5 steel in an MR85 (5 × 8 × 2.5) bearing.

## Verification (SolidCraft analysis commands)

| Check | Expected | Measured |
|---|---|---|
| Static interference, all 42 bodies | 0 | 0 (complete) |
| DOF per leg chain | 1 / 2 / 3 / 4 | 1 / 2 / 3 / 4; nothing floating, nothing moved on joining |
| Joint sweeps, collision-free to the set limits | clear | clear on both sides. Free range: ankle ±92°, hip pitch −129/+133°, knee to 151°, roll abduction to 96° |
| Motion studies `Squat` and `Swing` | no collisions | `clear: true`, not truncated |
| Height | ≤ 450 mm | 446 mm |
| Print faces set on every printed body | all | 17/17 |
| Overhangs > 45° on printed parts | none needing support | only bridges remain (counterbores, Ø12–16 holes, Ø5 pin bore) plus the cover rim, noted below |
| Thinnest wall | ≥ 0.8 mm | 0.81 mm (Ø32 pad rim beside the output M3 holes) |

## Known issues and follow-ups

1. **Cover rim:** the cover prints upside-down. Its R12 top fillet is then an overhang near 90°. Use light supports, or change the fillet to a 45° chamfer.
2. **Hip-roll adduction is limited to about −10°.** Past that, the foot hits the other leg's shank (59 mm gap between the feet). Abduction is limited to +25°.
3. **Strict below-knee mass is 462 g, 12 g over 450 g.** That counts the whole shank link plus the foot. The ADR's definition (ankle RS00 + foot) gives 399 g and passes. Decide which definition the ADR means.
4. **RS00 speed on 8S:** no-load speed is about 20 rad/s at 29.6 V, compared with 33 rad/s at 48 V. The ADR doesn't mention this. The jump still clears 56 mm on an empty pack.
5. **To confirm on hardware:** the servo model, battery masses and the electronics mass. A newer RS00 revision (330 g, 6/17 N·m) would add 120 g, putting the estimate at about 3.42 kg, 20 g over the 3.4 kg cap. That would need mass taken out elsewhere.
6. Cable routing: there are Ø16 pass-throughs in the yoke, thigh and foot bracket. The XT30 daisy-chain itself is not modelled.
