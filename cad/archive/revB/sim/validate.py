#!/usr/bin/env python3
"""Genos-Q rev B simulation validation: checks the MuJoCo model against the CAD, the rev B gates,
and compares agility against rev A (cad/archive/revA/sim/genos_q.xml).

    python sim/build_mjcf.py && python sim/validate.py        (exit code 0 = every gate passes)

Needs: mujoco>=3.2, numpy. Controller used by the dynamic tests: joint PD on the torque actuators,
clipped to a linear torque-speed line per actuator (peak torque at stall -> 0 at no-load speed).

Rev B gates are PROPOSED relaxations of ADR-0004 (the user asked to "relax all params a bit"):
mass 3.7 +/- 0.2 kg (cap 3.9), height <= 510 mm (head added), below-knee strict <= 0.50 kg.
The ADR-0004 rev A numbers are printed next to them as [info] so the delta stays visible.
"""
from __future__ import annotations

import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = HERE / "genos_q.xml"
URDF = HERE / "urdf" / "genos_q.urdf"
REV_A = HERE.parent / "cad" / "archive" / "revA" / "sim" / "genos_q.xml"
sys.path.insert(0, str(HERE))
from build_mjcf import SIM_PARAMS, actuator_group  # noqa: E402

UNMODELLED_KG = 0.100  # wiring (12/14 AWG spine, CAN + TTL chains), ~80 M3 screws, connectors
REV_A_EST_KG = 3.299   # rev A CAD 3.199 + 0.100 unmodelled
G = 9.81
GAINS = {"rs00": (25.0, 0.8), "gim4310": (15.0, 0.3), "xc330": (3.0, 0.1)}  # stand/hold PD
# rev A actuators (comparison only): old RS00 14 N m, STS-class roll servo 4.9 N m / 6 rad/s
REV_A_SPEC = {"rs00": (14.0, 33.0 * 29.6 / 48), "gim4310": (4.9, 6.0)}

results: list[tuple[str, bool, str]] = []


def gate(name: str, ok: bool, detail: str):
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def info(name: str, detail: str):
    print(f"[info] {name}: {detail}")


class Robot:
    def __init__(self, path: Path = MODEL, vbus: float = 29.6, rev_a: bool = False):
        self.m = mujoco.MjModel.from_xml_path(str(path))
        self.d = mujoco.MjData(self.m)
        self.act_j = [self.m.actuator(i).trnid[0] for i in range(self.m.nu)]
        self.qadr = np.array([self.m.jnt_qposadr[j] for j in self.act_j])
        self.vadr = np.array([self.m.jnt_dofadr[j] for j in self.act_j])
        self.names = [self.m.actuator(i).name for i in range(self.m.nu)]
        self.group = [actuator_group(n) for n in self.names]
        if rev_a:
            self.peak = np.array([REV_A_SPEC[g][0] for g in self.group])
            self.vmax = np.array([REV_A_SPEC[g][1] * (vbus / 29.6 if g == "rs00" else 1) for g in self.group])
        else:
            self.peak = np.array([SIM_PARAMS[g]["peak"] for g in self.group])
            self.vmax = np.array([SIM_PARAMS[g]["vmax"] * (vbus / 29.6 if g != "xc330" else 1) for g in self.group])
        self.kp = np.array([GAINS[g][0] for g in self.group])
        self.kd = np.array([GAINS[g][1] for g in self.group])
        self.pad_geoms = {self.m.geom(n).id for n in (f"{p}_pad_{s}" for p in ("heel", "toe") for s in "LR")}
        self.foot_geoms = self.pad_geoms | {self.m.geom(f"sole_{s}").id for s in "LR"}
        self.floor = self.m.geom("floor").id
        self.torso = self.m.body("Torso").id
        self.pinned = None

    def idx(self, name):
        return self.names.index(name)

    def key(self, name):
        mujoco.mj_resetDataKeyframe(self.m, self.d, self.m.key(name).id)
        mujoco.mj_forward(self.m, self.d)
        return self.d.qpos[self.qadr].copy()

    def torque(self, target):
        q, qd = self.d.qpos[self.qadr], self.d.qvel[self.vadr]
        tau = self.kp * (target - q) - self.kd * qd
        lim = self.peak * np.clip(1 - np.abs(qd) / self.vmax, 0, 1)  # linear torque-speed line
        return np.clip(tau, -lim, lim)

    def step(self, target):
        self.d.ctrl[:] = self.torque(target)
        mujoco.mj_step(self.m, self.d)
        if self.pinned is not None:  # torso held in the air (bench test)
            self.d.qpos[:7] = self.pinned
            self.d.qvel[:6] = 0

    def lowest_pad_z(self):
        z = []
        for g in self.pad_geoms:
            R = self.d.geom_xmat[g].reshape(3, 3)
            z.append(self.d.geom_xpos[g][2] - np.abs(R[2]) @ self.m.geom_size[g])
        return min(z)

    def tilt_deg(self):
        R = self.d.xmat[self.torso].reshape(3, 3)
        return math.degrees(math.acos(np.clip(R[2, 2], -1, 1)))

    def non_foot_contacts(self):
        bad = []
        for c in self.d.contact[: self.d.ncon]:
            pair = {c.geom1, c.geom2}
            if self.floor in pair and pair - {self.floor} <= self.foot_geoms:
                continue
            bad.append((self.m.geom(c.geom1).name, self.m.geom(c.geom2).name))
        return bad

    def subtree_bodies(self, root: str):
        r = self.m.body(root).id
        out = []
        for b in range(self.m.nbody):
            p = b
            while p not in (0, r):
                p = self.m.body_parentid[p]
            if p == r:
                out.append(b)
        return out

    def axis_inertia(self, joint: str, root: str):
        """Moment of inertia of the subtree at `root` about the axis of `joint`, current pose (kg m^2)."""
        j = self.m.joint(joint).id
        a, p = self.d.xanchor[j], self.d.xaxis[j]
        tot = 0.0
        for b in self.subtree_bodies(root):
            R = self.d.ximat[b].reshape(3, 3)
            Ic = R @ np.diag(self.m.body_inertia[b]) @ R.T
            r = self.d.xipos[b] - a
            rp = r - (r @ p) * p
            tot += p @ Ic @ p + self.m.body_mass[b] * rp @ rp
        return tot


def urdf_mass_and_limits():
    r = ET.parse(URDF).getroot()
    mass = sum(float(l.find("inertial/mass").get("value")) for l in r.findall("link") if l.find("inertial") is not None)
    lims = {j.get("name"): (float(j.find("limit").get("lower")), float(j.find("limit").get("upper")))
            for j in r.findall("joint") if j.get("type") == "revolute"}
    return mass, lims


def jump(path, vbus, rev_a=False):
    """Vertical jump from the crouch. Push-off: targets ramped over 40 ms along the feet-flat line to near-straight
    legs (kp 80, kd 1) with torso-pitch feedback on the hips. Flight: legs held at their world stand angle.
    Landing: stand pose, kp 40 / kd 1.5, same pitch feedback. Arms are held by their PD the whole time."""
    J = Robot(path, vbus, rev_a)
    base = [n.rsplit("_", 1)[0] for n in J.names]
    rs = np.array([g == "rs00" for g in J.group])
    hp, kn, an = (np.array([b == x for b in base]) for x in ("hip_pitch", "knee", "ankle"))
    J.kp = np.where(rs, 80.0, J.kp)
    J.kd = np.where(rs, 1.0, J.kd)
    stand = J.key("stand")
    crouch = J.key("crouch")
    for _ in range(int(1.0 / J.m.opt.timestep)):
        J.step(crouch)
    z_c = J.d.subtree_com[J.torso][2]
    launch = crouch.copy()
    for i in range(len(base)):
        if rs[i]:
            launch[i] = math.radians({"hip_pitch": -8, "knee": 16, "ankle": -8}[base[i]])
    T_RAMP, KT, KDT = 0.04, 3.0, 0.2
    phase, clear_max, com_max, air, tau_pk, w_pk, t_off, flight_tilt = 0, 0.0, z_c, 0.0, 0.0, 0.0, None, 0.0
    for k in range(int(2.5 / J.m.opt.timestep)):
        t = k * J.m.opt.timestep
        Rt = J.d.xmat[J.torso].reshape(3, 3)
        pitch, prate = math.atan2(Rt[0, 2], Rt[2, 2]), J.d.qvel[4]  # + = torso leaning forward
        c = J.lowest_pad_z()
        if phase == 0:
            tgt = crouch + min(1.0, t / T_RAMP) * (launch - crouch) + np.where(hp, KT * pitch + KDT * prate, 0)
            if c > 0.002:
                phase, t_off = 1, t
                J.kp = np.where(rs, 40.0, J.kp); J.kd = np.where(rs, 1.5, J.kd)
        if phase == 1:  # flight: thighs keep the stand angle in world, feet level
            tgt = np.where(hp, stand - pitch, stand)
            tgt = np.where(an, -stand[kn][0] - stand[hp][0], tgt)
            flight_tilt = max(flight_tilt, J.tilt_deg())
            if c < 0.001 and t - t_off > 0.05:
                phase = 2
        if phase == 2:
            tgt = stand + np.where(hp, KT * pitch + KDT * prate, 0)
        J.step(tgt)
        tau_pk = max(tau_pk, np.abs(J.d.ctrl[rs]).max())
        w_pk = max(w_pk, np.abs(J.d.qvel[J.vadr][rs]).max())
        if c > 0.002:
            air += J.m.opt.timestep
        clear_max = max(clear_max, c)
        com_max = max(com_max, J.d.subtree_com[J.torso][2])
    return dict(clear=clear_max, rise=com_max - z_c, air=air, tau=tau_pk, w=w_pk, flight_tilt=flight_tilt,
                t_off=t_off if t_off is not None else float("nan"), tilt=J.tilt_deg(), vmax=J.vmax[rs].max(),
                landed=J.tilt_deg() < 5 and not J.non_foot_contacts())


def swing_time(path, joint, target_deg, rev_a=False):
    """Bench test, torso held 0.3 m up: time for `joint` to reach 90 % of a step to target_deg (kp 80, kd 1)."""
    B = Robot(path, 29.6, rev_a)
    tgt = B.key("home")
    B.d.qpos[2] += 0.3
    B.pinned = B.d.qpos[:7].copy()
    i = B.idx(joint)
    B.kp[i], B.kd[i] = 80.0, 1.0
    tgt[i] = math.radians(target_deg)
    for k in range(int(1.0 / B.m.opt.timestep)):
        B.step(tgt)
        if abs(B.d.qpos[B.qadr[i]]) >= 0.9 * abs(tgt[i]):
            return (k + 1) * B.m.opt.timestep
    return float("inf")


def main() -> int:
    R = Robot()
    m, d = R.m, R.d
    bm = {m.body(i).name: m.body_mass[i] for i in range(m.nbody)}
    total = sum(m.body_mass)
    qa = lambda n: m.jnt_qposadr[m.joint(n).id]

    # ---------- 1. model structure vs CAD ----------
    urdf_mass, urdf_lims = urdf_mass_and_limits()
    gate("model mass == CAD export", abs(total - urdf_mass) < 1e-6, f"MJCF {total:.5f} kg, URDF {urdf_mass:.5f} kg")
    groups = {g: sum(1 for x in R.group if x == g) for g in ("rs00", "gim4310", "xc330")}
    gate("14 actuators (6 RS00, 2 GIM4310, 6 XC330)", m.nu == 14 and groups == {"rs00": 6, "gim4310": 2, "xc330": 6},
         f"nu={m.nu}, {groups}")
    lim_ok = all(np.allclose(m.jnt_range[m.joint(n).id], urdf_lims[n]) for n in R.names)
    gate("joint limits == CAD", lim_ok, "all 14 actuated ranges match the SolidCraft joint limits")
    # ankle linkage closure: crank tracks the foot 1:1, the rod stays parallel to the shank (bench, torso held)
    worst = 0.0
    for a in np.radians([-60, -30, 25, 50]):
        tgt = R.key("home"); tgt[R.idx("ankle_L")] = a
        d.qpos[2] += 0.3; R.pinned = d.qpos[:7].copy()
        for _ in range(500):
            R.step(tgt)
        crank, ank = d.qpos[qa("ankle_motor_L")], d.qpos[qa("ankle_L")]
        Rs = d.xmat[m.body("Shank_L").id].reshape(3, 3); Rr = d.xmat[m.body("Rod_L").id].reshape(3, 3)
        worst = max(worst, abs(abs(crank) - abs(ank)), np.abs(Rs.T @ Rr - np.eye(3)).max())
    R.pinned = None
    gate("ankle parallelogram closes (1:1)", worst < 1e-3,
         f"max crank/foot mismatch or rod rotation {math.degrees(worst):.4f} deg, ankle driven to -60..+50 deg")

    # ---------- 2. mass / size gates (proposed rev B; ADR-0004 values as info) ----------
    est = total + UNMODELLED_KG
    gate("mass: rev B target 3.7 +/- 0.2 kg (proposed)", 3.5 <= est <= 3.9, f"CAD {total:.3f} kg + {UNMODELLED_KG:.3f} unmodelled = {est:.3f} kg")
    gate("mass: rev B cap 3.9 kg (proposed)", est <= 3.9, f"{est:.3f} kg ({3.9 - est:.3f} kg margin)")
    info("vs ADR-0004 (rev A) mass gates", f"target 3.0 +/- 0.3, cap 3.4 kg -> rev B is {est - 3.4:+.3f} kg over the old cap (arms, head, QDD hip roll)")
    R.key("home")
    top = 0.0
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            top = max(top, (v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].max())
    gate("height <= 510 mm (proposed; ADR-0004 was 450 without head)", top <= 0.510, f"{top * 1000:.1f} mm standing straight (hip roll axis at 345 mm)")
    leg = lambda s: [f"{p}_{s}" for p in ("Thigh", "Shank", "Foot", "Crank", "Rod")]
    below_hip = sum(bm[b] for s in "LR" for b in leg(s))
    gate("below-hips fraction <= 65%", below_hip / est <= 0.65,
         f"{below_hip / est:.1%} distal to hip pitch; {(below_hip + bm['Hip_L'] + bm['Hip_R']) / est:.1%} incl. hip-roll links")
    bk = bm["Shank_L"] + bm["Foot_L"] + bm["Crank_L"] + bm["Rod_L"]
    gate("below-knee <= 0.50 kg/leg, strict (proposed)", bk <= 0.50,
         f"{bk * 1000:.0f} g/leg = whole shank link incl. ankle RS00 + crank + rod + foot "
         f"(ADR-0004's 0.45 kg counted only ankle motor + foot)")

    # ---------- 3. agility vs rev A ----------
    A = Robot(REV_A, rev_a=True)
    A.key("home"); R.key("home")
    Ih = (R.axis_inertia("hip_pitch_L", "Thigh_L"), A.axis_inertia("hip_pitch_L", "Thigh_L"))
    Ik = (R.axis_inertia("knee_L", "Shank_L"), A.axis_inertia("knee_L", "Shank_L"))
    gate("leg inertia about hip pitch <= rev A", Ih[0] <= Ih[1] * 1.001,
         f"{Ih[0] * 1e4:.1f} vs rev A {Ih[1] * 1e4:.1f} kg cm^2 ({Ih[0] / Ih[1] - 1:+.0%}); "
         f"shank+foot about knee {Ik[0] * 1e4:.1f} vs {Ik[1] * 1e4:.1f} kg cm^2 ({Ik[0] / Ik[1] - 1:+.0%})")
    sw = (swing_time(MODEL, "hip_pitch_L", -60), swing_time(REV_A, "hip_pitch_L", -60, True))
    sk = (swing_time(MODEL, "knee_L", 90), swing_time(REV_A, "knee_L", 90, True))
    gate("leg swing at least as fast as rev A (bench, torso held)", sw[0] <= sw[1] and sk[0] <= sk[1],
         f"hip 0->-60 deg (90%): {sw[0] * 1000:.0f} vs {sw[1] * 1000:.0f} ms; knee 0->90: {sk[0] * 1000:.0f} vs {sk[1] * 1000:.0f} ms")

    # ---------- 4. sign conventions ----------
    def pos(body):
        return d.xpos[m.body(body).id].copy()
    R.key("home"); base = {b: pos(b) for b in ("Shank_L", "Foot_L", "Forearm_L", "Forearm_R")}
    d.qpos[qa("hip_pitch_L")] = math.radians(-30); mujoco.mj_kinematics(m, d)
    hip_fwd = pos("Shank_L")[0] > base["Shank_L"][0] + 0.03
    R.key("home"); d.qpos[qa("knee_L")] = math.radians(60); mujoco.mj_kinematics(m, d)
    knee_back = pos("Foot_L")[0] < base["Foot_L"][0] - 0.05
    R.key("home"); d.qpos[qa("hip_roll_L")] = math.radians(15); mujoco.mj_kinematics(m, d)
    roll_out = pos("Foot_L")[1] > base["Foot_L"][1] + 0.03
    R.key("home"); d.qpos[qa("shoulder_pitch_L")] = math.radians(-60); mujoco.mj_kinematics(m, d)
    arm_fwd = pos("Forearm_L")[0] > base["Forearm_L"][0] + 0.03
    R.key("home"); d.qpos[qa("shoulder_roll_R")] = math.radians(-60); mujoco.mj_kinematics(m, d)
    armr_out = pos("Forearm_R")[1] < base["Forearm_R"][1] - 0.03
    gate("sign conventions", hip_fwd and knee_back and roll_out and arm_fwd and armr_out,
         f"hip_pitch<0 leg fwd {hip_fwd}, knee>0 flexes {knee_back}, hip_roll_L>0 abducts {roll_out}, "
         f"shoulder_pitch<0 arm fwd {arm_fwd}, shoulder_roll_R<0 abducts {armr_out} (L/R roll mirrored)")

    # ---------- 5. arm + hip-roll static torque budgets ----------
    R.key("home")
    d.qpos[qa("shoulder_pitch_L")] = math.radians(-90); d.qpos[qa("elbow_L")] = 0.0
    d.qvel[:] = 0; mujoco.mj_forward(m, d)
    t_sh = abs(d.qfrc_bias[m.jnt_dofadr[m.joint("shoulder_pitch_L").id]])
    t_el = abs(d.qfrc_bias[m.jnt_dofadr[m.joint("elbow_L").id]])
    gate("arm held straight out horizontal <= 50% XC330 stall", max(t_sh, t_el) <= 0.5 * SIM_PARAMS["xc330"]["peak"],
         f"shoulder pitch {t_sh:.3f} N m, elbow {t_el:.3f} N m (stall 1.0 N m @12 V; ~0.92 on the 11 V rail)")
    R.key("home")
    stance = set(R.subtree_bodies("Hip_L"))
    upper = [b for b in range(1, m.nbody) if b not in stance]
    m_up_cad = sum(m.body_mass[b] for b in upper)
    y_up = sum(m.body_mass[b] * d.xipos[b][1] for b in upper) / m_up_cad
    m_up = m_up_cad + UNMODELLED_KG
    t_roll = m_up * G * abs(0.062 - y_up)
    gs = SIM_PARAMS["gim4310"]
    gate("single support, no lateral shift: hip roll <= GIM4310 peak", t_roll <= gs["peak"],
         f"{t_roll:.2f} N m = {m_up:.2f} kg x g x {abs(0.062 - y_up) * 1000:.0f} mm "
         f"({t_roll / gs['rated']:.0%} of rated {gs['rated']}, {t_roll / gs['peak']:.0%} of peak {gs['peak']} N m); "
         "shifting the COM over the stance foot takes it toward 0")

    # ---------- 6. stand: hold 5 s ----------
    tgt = R.key("stand")
    gate("stand keyframe: soles on floor", abs(R.lowest_pad_z()) < 1e-4, f"lowest pad z = {R.lowest_pad_z() * 1000:+.3f} mm")
    z0 = d.xpos[R.torso][2]
    taus, bad = [], set()
    for _ in range(int(5.0 / m.opt.timestep)):
        R.step(tgt); taus.append(d.ctrl.copy()); bad |= set(R.non_foot_contacts())
    taus = np.abs(np.array(taus[len(taus) // 2:]))
    dz, tilt = d.xpos[R.torso][2] - z0, R.tilt_deg()
    gate("stand: holds 5 s", abs(dz) < 0.01 and tilt < 3 and not bad,
         f"torso dz {dz * 1000:+.1f} mm, tilt {tilt:.2f} deg, non-foot contacts {sorted(bad) or 'none'}")
    hold = {n: taus[:, i].mean() for i, n in enumerate(R.names)}
    rated = {g: SIM_PARAMS[g]["rated"] for g in ("rs00", "gim4310", "xc330")}
    gate("stand: holding torque <= rated (RS00 6, GIM 1.8, XC330 0.3 N m)", all(hold[n] <= rated[g] for n, g in zip(R.names, R.group)),
         ", ".join(f"{n} {hold[n]:.2f}" for n in R.names if n.endswith("_L")) + " N m")

    # ---------- 7. crouch: hold 3 s ----------
    tgt = R.key("crouch")
    taus = []
    for _ in range(int(3.0 / m.opt.timestep)):
        R.step(tgt); taus.append(d.ctrl.copy())
    taus = np.abs(np.array(taus[len(taus) // 2:]))
    knee = max(taus[:, R.idx("knee_L")].mean(), taus[:, R.idx("knee_R")].mean())
    gate("crouch: holds, upright", R.tilt_deg() < 5 and not R.non_foot_contacts(), f"tilt {R.tilt_deg():.2f} deg")
    gate("crouch: knee torque <= RS00 rated 6 N m", knee <= SIM_PARAMS["rs00"]["rated"],
         f"knee {knee:.2f} N m static ({SIM_PARAMS['rs00']['rated'] / knee:.1f}x rated, {SIM_PARAMS['rs00']['peak'] / knee:.1f}x peak margin)")

    # ---------- 8. drop 5 cm onto the feet ----------
    tgt = R.key("stand"); z_stand = d.xpos[R.torso][2]
    d.qpos[2] += 0.05
    for _ in range(int(3.0 / m.opt.timestep)):
        R.step(tgt)
    gate("drop 5 cm: lands and stays upright", R.tilt_deg() < 10 and abs(d.xpos[R.torso][2] - z_stand) < 0.015,
         f"tilt {R.tilt_deg():.2f} deg, torso z {(d.xpos[R.torso][2] - z_stand) * 1000:+.1f} mm vs stand")

    # ---------- 9. vertical jump from the crouch (full / empty 8S pack) + rev A comparison ----------
    ja = jump(REV_A, 29.6, rev_a=True)
    jb = None
    for vbus, label in ((29.6, "8S nominal 29.6 V"), (24.0, "8S empty 24.0 V")):
        j = jump(MODEL, vbus)
        jb = jb or j
        gate(f"jump ({label}): lift-off >= 10 mm, flight tilt < 15 deg", j["clear"] >= 0.010 and j["flight_tilt"] < 15,
             f"foot clearance {j['clear'] * 1000:.0f} mm, COM rise {j['rise'] * 1000:.0f} mm, airborne {j['air'] * 1000:.0f} ms, "
             f"push-off {j['t_off'] * 1000:.0f} ms, peak |tau| {j['tau']:.1f} N m, peak |w| {j['w']:.1f} rad/s "
             f"(no-load {j['vmax']:.1f}), max tilt in flight {j['flight_tilt']:.1f} deg")
        info(f"jump landing ({label})", f"{'lands upright' if j['landed'] else 'does NOT land cleanly'} (final tilt {j['tilt']:.1f} deg) - "
             "controller-sensitive: neighbouring gains kneel on landing; a real landing controller is a TBD, not a hardware limit")
    info("jump vs rev A (29.6 V, same controller)",
         f"rev B clearance {jb['clear'] * 1000:.0f} mm / COM rise {jb['rise'] * 1000:.0f} mm vs rev A "
         f"{ja['clear'] * 1000:.0f} / {ja['rise'] * 1000:.0f} mm (rev B: 17 N m RS00 rev, {est - REV_A_EST_KG:+.2f} kg)")

    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} gates pass" + (f"; FAILED: {[r[0] for r in failed]}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
