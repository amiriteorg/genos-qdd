<img src="assets/icon.svg" width="64" height="64" alt="">

# Genos

**Genos-Q rev E**: a 615 mm, 5.96 kg humanoid with quasi-direct-drive (QDD) legs, built to be assembled from bought actuators, CNC carbon plates and printed parts.
- **Actuators:** 21 (10 RobStride QDDs in the legs, 11 Feetech servos in the hip yaw, arms and head).
- **Power:** a Makita 40Vmax XGT drill-battery backpack.
- **Sensing and compute:** a 3-DOF head with an OAK-D Lite depth camera, and a Jetson Orin Nano Super.

![Genos-Q rev E](cad/renders/genos_q_revE_hero.png)

| Folder | What |
|---|---|
| [cad/](cad/README.md) | SolidCraft model, STEP, printed-part 3MF, CF plate DXFs, costed BOM, renders, archived revs A–D |
| [sim/](sim/README.md) | URDF export, MuJoCo and MJX models, 29 validation gates, pytest suite, JAX training env and Brax PPO trainer |

```sh
python sim/build_mjcf.py && python sim/validate.py   # rebuild the MuJoCo model from the CAD export, run the gates
python -m pytest sim/tests -m "not slow"             # quick tests
python sim/train/train_ppo.py --smoke                # CPU check of the training pipeline
```

Created in [T3 Code](https://t3.codes).
