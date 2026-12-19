#!/usr/bin/env python3
"""Genos-Q rev E simulation validation: checks the MuJoCo model against the CAD, runs the rev E gates
(Makita 40Vmax XGT backpack = 10S 36 V bus, closed-chain QDD ankles, 3-DOF head, single-foot balance, turn,
jump vs pack voltage, head camera view, runtime) and compares against revs A-D (cad/archive/rev*/sim/genos_q.xml).

Rev E is rev D lightened by 179 g (ribbed armour, pocketed XGT dock, chest windows behind the armour and dock, shelled
hands, pocketed TPU pads, 10 x 0.8 cage tube), with the ankle-crank hub cuts moved ahead of the component split in CAD
(rev D's cuts stayed behind when a crank was driven; its export at the build pose was correct).
The hip-swing comparison with rev B is an accepted 36 V trade-off (user decision 2026-12-19) and is reported as info.

    python sim/build_mjcf.py && python sim/validate.py        (exit code 0 = every gate passes)

Needs: mujoco>=3.2, numpy. Controller used by the dynamic tests: joint PD on the torque actuators,
clipped to a linear torque-speed line per actuator (peak torque at stall -> 0 at the no-load speed,
which scales with bus voltage for the QDD motors). Ankle targets are given as foot pitch/roll and
mapped to the two crank angles through the closed-chain IK (build_mjcf.Ankle).

Rev D budgets, accepted 2026-12-19 (rev C's 5.6 kg / 600 mm cannot hold a 0.71 kg drill
pack + cage, a 3-DOF armoured head and limb armour): mass <= 6.3 kg, height <= 620 mm, below-knee <= 0.75 kg/leg
(unchanged). Each is printed with its measured value.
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
REV_B = HERE.parent / "cad" / "archive" / "revB" / "sim" / "genos_q.xml"
REV_C = HERE.parent / "cad" / "archive" / "revC" / "sim" / "genos_q.xml"
REV_D = HERE.parent / "cad" / "archive" / "revD" / "sim" / "genos_q.xml"
sys.path.insert(0, str(HERE))
from build_mjcf import SIM_PARAMS, VBUS_NOM, Ankle, actuator_group  # noqa: E402

G = 9.81
GAINS = {"rs00": (40.0, 0.8), "el05": (20.0, 0.4), "sts3250": (8.0, 0.2), "sts3215": (5.0, 0.1)}  # stand/hold PD
PACKS = {"8S nominal (rev A/B)": 29.6, "XGT empty (3.0 V/cell)": 30.0, "XGT nominal": 36.0, "XGT full": 40.0,
         "12S nominal (rev C)": 44.4}
XGT = ("XGT empty (3.0 V/cell)", "XGT nominal", "XGT full")
CAD_ANKLE = [  # SolidCraft joint.drive on the CAD assembly (deg): cranks a, b -> foot pitch, roll
    ((13.2600733258, 15.0), (14.2678705683, 0.664487826494)),
    ((15.9200025404, -15.0), (-1.98287028766, -11.7501952571)),
]
# Power model (runtime estimate). Measured in sim: QDD copper loss k*tau^2. Assumed (datasheet / typical):
P_COMPUTE = 15.0     # W, Jetson Orin Nano Super running policy + perception (25 W MAXN cap)
P_CAMERA = 2.5       # W, OAK-D Lite typical (4.5 W max, Luxonis DM9095 datasheet)
P_FAN = 0.5          # W, 30 mm 5 V bay fan
P_BOARD = 2.0        # W, STM32G474 + BNO085 + CAN transceivers + buck losses
P_QDD_IDLE = 1.0     # W per QDD driver, FOC enabled at standstill (10 drivers)
P_SERVO_IDLE = 0.3   # W per STS servo holding light load (11 servos)
COT_WALK = 2.0       # electrical cost of transport assumed for walking (small humanoids measure ~1.5-3)
V_WALK = 0.3         # m/s
PACK_WH = 36.0 * 2.5      # Makita BL4025 (40Vmax XGT 2.5 Ah, 10S1P), nominal Wh; BL4040 = 144 Wh option
PACK_WH_4AH = 36.0 * 4.0
PACK_USABLE = 0.80
I_PACK_MAX = 30.0    # A, ASSUMED: Makita publishes no continuous rating; 30 A = a conservative 1P high-drain 18650 figure (TBD bench)
# Jump controller tuning, grid-searched (rev D/E, heavier and rear-loaded) so every pack from 8S to 12S (29.6..44.4 V) lands
# upright: launch hip/ankle pose (deg), push-off ankle gain on forward velocity (rad per m/s), push-off hip gain on torso
# pitch, landing half-crouch fraction, landing ankle gains on COM-x error (rad/m) and COM-x velocity (rad per m/s),
# landing hip gains on torso pitch / pitch rate, landing COM-x target ahead of the foot centre (m; the backpack side is
# the side it falls to). Stand PD: RS00 kp 40 (rev C 30) holds the 0.7 kg-heavier, rear-loaded torso within 3 deg.
# Rev E (179 g lighter, jumps ~5 mm higher) re-searched hip/ank/ktp over 96 sets: 17 land on every pack; this one is the
# most robust to +/-2 deg launch-pose errors (11/12, rev D set 9/12).
JP = dict(hip=-22.0, ank=0.0, kad=1.0, ktp=0.8, absorb=0.4, kl=6.0, kld=0.5, kt=3.0, kdt=0.2, xoff=0.0)
K_ATT = 1.0           # single-foot: stance-hip gain on torso tilt (rad/rad), on top of the ankle COM feedback
FLIGHT_LEVEL = True   # level the feet in world during flight
FLIGHT_WORLD = 0.0    # 0 = hold the stand hip angle in flight (swinging the legs only spins the torso)

results: list[tuple[str, bool, str]] = []


def gate(name: str, ok: bool, detail: str):
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def info(name: str, detail: str):
    print(f"[info] {name}: {detail}")


def base_of(n: str) -> str:
    return n.rsplit("_", 1)[0] if n.endswith(("_L", "_R")) else n


class Robot:
    def __init__(self, path: Path = MODEL, vbus: float = VBUS_NOM):
        self.m = mujoco.MjModel.from_xml_path(str(path))
        self.d = mujoco.MjData(self.m)
        self.act_j = [self.m.actuator(i).trnid[0] for i in range(self.m.nu)]
        self.qadr = np.array([self.m.jnt_qposadr[j] for j in self.act_j])
        self.vadr = np.array([self.m.jnt_dofadr[j] for j in self.act_j])
        self.names = [self.m.actuator(i).name for i in range(self.m.nu)]
        self.group = [actuator_group(n) for n in self.names]
        sp = SIM_PARAMS
        self.vbus = vbus
        self.peak = np.array([sp[g]["peak"] for g in self.group])
        self.vmax = np.array([sp[g]["vmax"] * (vbus / VBUS_NOM if sp[g]["vbus_scaled"] else 1) for g in self.group])
        self.loss_k = np.array([sp[g]["loss_k"] for g in self.group])
        self.qdd = np.array([sp[g]["vbus_scaled"] for g in self.group])
        self.kp = np.array([GAINS[g][0] for g in self.group])
        self.kd = np.array([GAINS[g][1] for g in self.group])
        self.pad_geoms = {self.m.geom(f"{p}_pad_{s}").id for p in ("heel", "toe") for s in "LR"}
        self.foot_geoms = self.pad_geoms | {self.m.geom(f"sole_{s}").id for s in "LR"}
        self.side_feet = {s: {self.m.geom(f"{p}_{s}").id for p in ("heel_pad", "toe_pad", "sole")} for s in "LR"}
        self.floor = self.m.geom("floor").id
        self.torso = self.m.body("Torso").id
        self.ankle = Ankle(self.m)
        self.pinned = None

    def idx(self, name):
        return self.names.index(name)

    def jq(self, name):
        return self.m.jnt_qposadr[self.m.joint(name).id]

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

    def bus_power(self):
        """Net electrical power the QDD motors draw from the shared bus now (W): mechanical tau*w (negative = braking,
        regenerated onto the bus and used by the other drivers) + copper loss k*tau^2. Negative totals charge the pack."""
        tau, w = self.d.ctrl, self.d.qvel[self.vadr]
        return float(np.sum(self.qdd * (tau * w + self.loss_k * tau ** 2)))

    def targets(self, q_named: dict, base=None):
        """Actuator targets from a dict of joint values (rad). Ankles as ankle_pitch_s / ankle_roll_s -> crank IK."""
        tgt = (self.d.qpos[self.qadr].copy() if base is None else base.copy())
        for n, v in q_named.items():
            if n in self.names:
                tgt[self.idx(n)] = v
        for s in "LR":
            if f"ankle_pitch_{s}" in q_named or f"ankle_roll_{s}" in q_named:
                p = q_named.get(f"ankle_pitch_{s}", self.d.qpos[self.jq(f"ankle_pitch_{s}")])
                r = q_named.get(f"ankle_roll_{s}", self.d.qpos[self.jq(f"ankle_roll_{s}")])
                sol = self.ankle.ik(s, p, r)
                for c in "ab":
                    tgt[self.idx(f"ankle_{c}_{s}")] = sol[f"ankle_{c}_{s}"]
        return tgt

    def current(self, names):
        return {n: float(self.d.qpos[self.jq(n)]) for n in names}

    def lowest_pad_z(self, side=None):
        z = []
        for g in (self.pad_geoms if side is None else {x for x in self.pad_geoms if x in self.side_feet[side]}):
            R = self.d.geom_xmat[g].reshape(3, 3)
            z.append(self.d.geom_xpos[g][2] - np.abs(R[2]) @ self.m.geom_size[g])
        return min(z)

    def tilt_deg(self):
        R = self.d.xmat[self.torso].reshape(3, 3)
        return math.degrees(math.acos(np.clip(R[2, 2], -1, 1)))

    def yaw_deg(self):
        R = self.d.xmat[self.torso].reshape(3, 3)
        return math.degrees(math.atan2(R[1, 0], R[0, 0]))

    def non_foot_contacts(self, allowed=None):
        allowed = self.foot_geoms if allowed is None else allowed
        bad = []
        for c in self.d.contact[: self.d.ncon]:
            pair = {c.geom1, c.geom2}
            if self.floor in pair and pair - {self.floor} <= allowed:
                continue
            bad.append((self.m.geom(c.geom1).name, self.m.geom(c.geom2).name))
        return bad

    def com(self):
        return self.d.subtree_com[self.torso].copy()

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
    mass = sum(float(l.find("inertial/mass").get("value")) for l in r.findall("link")
               if l.find("inertial") is not None and not l.get("name").endswith(("_link1", "_link2")))
    lims = {j.get("name"): (float(j.find("limit").get("lower")), float(j.find("limit").get("upper")))
            for j in r.findall("joint") if j.get("type") == "revolute"}
    return mass, lims


# ------------------------------------------------------------------ archived revisions (comparison only)
def old_spec(rev: str, joint: str):
    """(peak N m, no-load rad/s) for rev A/B actuators, with the CORRECTED RS00 data (14 N m, 33 rad/s @48 V) at 8S."""
    b = base_of(joint)
    if b in ("hip_pitch", "knee", "ankle"):
        return 14.0, 33.0 * 29.6 / 48
    if b == "hip_roll":
        return (6.0, 28.0) if rev == "B" else (4.9, 6.0)
    return 1.0, 6.8


def swing_time(path, joint, target_deg, rev="C", vbus=VBUS_NOM):
    """Bench test, torso held 0.3 m up: time for `joint` to reach 90 % of a step to target_deg (kp 80, kd 1)."""
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    names = [m.actuator(i).name for i in range(m.nu)]
    aj = [m.actuator(i).trnid[0] for i in range(m.nu)]
    qa = np.array([m.jnt_qposadr[j] for j in aj])
    va = np.array([m.jnt_dofadr[j] for j in aj])
    if rev == "C":
        R = Robot(path, vbus)
        peak, vmax = R.peak, R.vmax
    else:
        peak, vmax = (np.array(x) for x in zip(*[old_spec(rev, n) for n in names]))
    kp, kd = np.full(m.nu, 20.0), np.full(m.nu, 0.5)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    d.qpos[2] += 0.3
    pin = d.qpos[:7].copy()
    tgt = d.qpos[qa].copy()
    i = names.index(joint)
    kp[i], kd[i] = 80.0, 1.0
    tgt[i] = math.radians(target_deg)
    for k in range(int(1.0 / m.opt.timestep)):
        tau = kp * (tgt - d.qpos[qa]) - kd * d.qvel[va]
        lim = peak * np.clip(1 - np.abs(d.qvel[va]) / vmax, 0, 1)
        d.ctrl[:] = np.clip(tau, -lim, lim)
        mujoco.mj_step(m, d)
        d.qpos[:7] = pin
        d.qvel[:6] = 0
        if abs(d.qpos[qa[i]]) >= 0.9 * abs(tgt[i]):  # linear interpolation inside the last 2 ms step
            q1, q0 = abs(d.qpos[qa[i]]), abs(d.qpos[qa[i]] - d.qvel[va[i]] * m.opt.timestep)
            frac = (0.9 * abs(tgt[i]) - q0) / max(q1 - q0, 1e-12)
            return (k + float(np.clip(frac, 0, 1))) * m.opt.timestep
    return float("inf")


def old_inertia(path, joint, root):
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    mujoco.mj_forward(m, d)
    j = m.joint(joint).id
    a, p = d.xanchor[j], d.xaxis[j]
    r_id = m.body(root).id
    tot = 0.0
    for b in range(m.nbody):
        q = b
        while q not in (0, r_id):
            q = m.body_parentid[q]
        if q != r_id:
            continue
        R = d.ximat[b].reshape(3, 3)
        r = d.xipos[b] - a
        rp = r - (r @ p) * p
        tot += p @ (R @ np.diag(m.body_inertia[b]) @ R.T) @ p + m.body_mass[b] * rp @ rp
    return tot


# ------------------------------------------------------------------ dynamic tests
def jump(vbus, on_step=None):
    """Vertical jump from the crouch (hand-written controller, constants in JP).
    Push-off: hip/knee/ankle targets ramped over 40 ms to near-straight legs (kp 80, kd 1 on the RS00s; cranks kp 40)
    plus forward-velocity feedback on the ankle pitch, which keeps the take-off angular momentum small.
    Flight: legs held at the stand joint angles, feet levelled in world. Landing: absorb towards a 40 % crouch with
    softer gains, torso-pitch feedback on the hips and COM-over-feet feedback on the ankles. Arms held by their PD.
    `ball` = v_z(COM at take-off)^2 / 2g is the ballistic part of the rise; the push stroke (crouch -> take-off) is
    fixed by the leg geometry, so the ballistic height is what the bus voltage buys. Clearance and airtime are taken
    from the first flight only."""
    J = Robot(MODEL, vbus)
    rs = np.array([g == "rs00" for g in J.group])
    cr = np.array([base_of(n) in ("ankle_a", "ankle_b") for n in J.names])
    hp = np.array([base_of(n) == "hip_pitch" for n in J.names])
    J.kp = np.where(rs, 80.0, np.where(cr, 40.0, J.kp)); J.kd = np.where(rs, 1.0, np.where(cr, 0.6, J.kd))
    stand = J.key("stand")
    ap_stand = J.current([f"ankle_pitch_{s}" for s in "LR"])
    crouch = J.key("crouch")
    for _ in range(int(1.0 / J.m.opt.timestep)):
        J.step(crouch)
    z_c = J.com()[2]
    cq = J.current([f"ankle_pitch_{s}" for s in "LR"])
    base_ap = {s: ap_stand[f"ankle_pitch_{s}"] + JP["absorb"] * (cq[f"ankle_pitch_{s}"] - ap_stand[f"ankle_pitch_{s}"]) for s in "LR"}
    lq = {}
    for s in "LR":
        lq.update({f"hip_pitch_{s}": math.radians(JP["hip"]), f"knee_{s}": math.radians(16), f"ankle_pitch_{s}": math.radians(JP["ank"]),
                   f"ankle_roll_{s}": 0.0})
    launch = J.targets(lq, crouch)
    T_RAMP, KT, KDT, KAD, KTP = 0.04, JP["kt"], JP["kdt"], JP["kad"], JP["ktp"]
    phase, clear_max, com_max, air, tau_pk, w_pk, t_off, flight_tilt, loop = 0, 0.0, z_c, 0.0, 0.0, 0.0, None, 0.0, 0.0
    v_to, L_to = float("nan"), float("nan")
    pw, ph = [], []
    for k in range(int(2.5 / J.m.opt.timestep)):
        t = k * J.m.opt.timestep
        Rt = J.d.xmat[J.torso].reshape(3, 3)
        pitch, prate = math.atan2(Rt[0, 2], Rt[2, 2]), J.d.qvel[4]  # + = torso leaning forward
        c = J.lowest_pad_z()
        if phase == 0:
            a = min(1.0, t / T_RAMP)
            fq = {}
            for s in "LR":
                fq.update({n: (1 - a) * crouch[J.idx(n)] + a * launch[J.idx(n)] for n in (f"hip_pitch_{s}", f"knee_{s}")})
                fq[f"hip_pitch_{s}"] += KTP * pitch
                fq[f"ankle_pitch_{s}"] = (1 - a) * cq[f"ankle_pitch_{s}"] + a * lq[f"ankle_pitch_{s}"] + KAD * J.d.qvel[0]
                fq[f"ankle_roll_{s}"] = 0.0
            tgt = J.targets(fq, crouch)
            if c > 0.002:
                phase, t_off = 1, t
                mujoco.mj_subtreeVel(J.m, J.d)
                v_to, L_to = J.d.subtree_linvel[J.torso][2], J.d.subtree_angmom[J.torso][1]
                J.kp = np.where(rs, 40.0, np.where(cr, 20.0, J.kp)); J.kd = np.where(rs, 1.5, np.where(cr, 0.5, J.kd))
        if phase == 1:  # flight: hold the stand joint angles, feet levelled in world for the landing
            fq = {}
            for s in "LR":
                h, kn = stand[J.idx(f"hip_pitch_{s}")] - FLIGHT_WORLD * pitch, stand[J.idx(f"knee_{s}")]
                fq.update({f"hip_pitch_{s}": h, f"knee_{s}": kn, f"ankle_pitch_{s}": -(h + pitch) - kn if FLIGHT_LEVEL else ap_stand[f"ankle_pitch_{s}"], f"ankle_roll_{s}": 0.0})
            tgt = J.targets(fq, stand)
            flight_tilt = max(flight_tilt, J.tilt_deg())
            if c < 0.001 and t - t_off > 0.05:
                phase = 2
        if phase == 2:  # landing: absorb towards a half crouch, hips hold the torso, ankles servo the COM over the feet
            mujoco.mj_subtreeVel(J.m, J.d)
            fx = 0.5 * (J.d.site("foot_centre_L").xpos[0] + J.d.site("foot_centre_R").xpos[0])
            ex, vx = J.com()[0] - fx - JP["xoff"], J.d.subtree_linvel[J.torso][0]
            base = stand + JP["absorb"] * (crouch - stand)
            fq = {f"ankle_pitch_{s}": base_ap[s] + JP["kl"] * ex + JP["kld"] * vx for s in "LR"}
            fq.update({f"ankle_roll_{s}": 0.0 for s in "LR"})
            tgt = J.targets(fq, base) + np.where(hp, KT * pitch + KDT * prate, 0)
        J.step(tgt)
        if on_step:
            on_step(J, phase, t)
        tau_pk = max(tau_pk, np.abs(J.d.ctrl[rs]).max())
        w_pk = max(w_pk, np.abs(J.d.qvel[J.vadr][rs]).max())
        pw.append(J.bus_power()); ph.append(phase)
        loop = max(loop, J.ankle.residual(J.d))
        if phase == 1:
            air += J.m.opt.timestep
            clear_max = max(clear_max, c)
        com_max = max(com_max, J.com()[2])
    pw = np.array(pw)
    n_avg = max(1, int(round(0.020 / J.m.opt.timestep)))  # 20 ms window: what the pack sees behind the bus capacitors
    p_avg = np.convolve(pw, np.ones(n_avg) / n_avg, mode="valid")
    p_pk, p20 = float(pw.max()), float(p_avg.max())
    p_phase = ("push", "flight", "landing")[ph[int(pw.argmax())]]
    return dict(p20=p20, i20=p20 / vbus, p_phase=p_phase, clear=clear_max, rise=com_max - z_c, ball=v_to ** 2 / (2 * G), v_to=v_to, L_to=L_to, air=air, tau=tau_pk, w=w_pk, flight_tilt=flight_tilt,
                t_off=t_off if t_off is not None else float("nan"), tilt=J.tilt_deg(), vmax=J.vmax[rs].max(),
                i_pk=p_pk / vbus, p_pk=p_pk, loop=loop, landed=J.tilt_deg() < 5 and not J.non_foot_contacts())


def lean_pose(R, stand_named, shift_to="L"):
    """Double-support lean that puts the COM over the `shift_to` foot centre, feet flat (kinematic search, torso fixed)."""
    m, d = R.m, R.d
    sgn = {}
    mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id); mujoco.mj_kinematics(m, d)
    for s in "LR":
        sgn[s] = (np.sign(d.xaxis[m.joint(f"hip_roll_{s}").id][0]), np.sign(d.xaxis[m.joint(f"ankle_roll_{s}").id][0]))

    def pose(phi):
        q = dict(stand_named)
        for s in "LR":
            q[f"hip_roll_{s}"] = -phi / sgn[s][0]
            q[f"ankle_roll_{s}"] = phi / sgn[s][1]
        return q

    def offset(phi):
        q = pose(phi)
        mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
        for n, v in q.items():
            if not n.startswith("ankle_"):
                d.qpos[R.jq(n)] = v
        for s in "LR":
            R.ankle.ik(s, q[f"ankle_pitch_{s}"], q[f"ankle_roll_{s}"], d.qpos.copy())
            d.qpos[:] = R.ankle.d.qpos
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        foot = d.site(f"foot_centre_{shift_to}").xpos
        return d.subtree_com[R.torso][1] - foot[1]

    lo, hi = 0.0, math.radians(20)
    sign = 1 if shift_to == "L" else -1
    for _ in range(40):
        mid = (lo + hi) / 2
        if sign * offset(sign * mid) < 0:
            lo = mid
        else:
            hi = mid
    phi = sign * (lo + hi) / 2
    return pose(phi), phi


def single_leg(turn_deg=0.0, on_step=None):
    """Stand -> lean COM over the left foot (1.5 s) -> lift the right foot (0.6 s) -> hold 5 s on one foot.
    With turn_deg != 0 the stance hip yaw then turns the robot on the left foot (1 s) and holds 2 s.
    Balance feedback, in the stance foot's heading frame: stance ankle pitch/roll targets += K * (COM - foot centre)
    + D * COM velocity (ankle strategy), stance hip pitch/roll += K_ATT * torso tilt (keeps the torso upright)."""
    R = Robot()
    R.kp = np.where([base_of(n) in ("ankle_a", "ankle_b") for n in R.names], 40.0, R.kp)
    stand = R.key("stand")
    names = [f"{j}_{s}" for s in "LR" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")]
    s0 = R.current(names)
    lean, phi = lean_pose(R, s0, "L")
    R.key("stand")
    lift = dict(lean)
    D = math.radians(22)
    lift["hip_pitch_R"] = lean["hip_pitch_R"] - D
    lift["knee_R"] = lean["knee_R"] + 2 * D
    lift["ankle_pitch_R"] = lean["ankle_pitch_R"] - D
    dt = R.m.opt.timestep
    KP_B, KD_B = 1.5, 0.15  # rad per m of COM error, rad per m/s
    foot = R.m.site("foot_centre_L").id
    foot_b = R.m.body("Foot_L").id
    Rf0 = R.d.xmat[foot_b].reshape(3, 3).copy()
    t_lean, t_lift, t_hold = 1.5, 0.6, 5.0
    t_turn, t_after = (1.0, 2.0) if turn_deg else (0.0, 0.0)
    T = t_lean + 0.5 + t_lift + t_hold + t_turn + t_after
    yaw0 = None
    log = dict(swing_clear=1.0, bad=set(), tau=[], slip=0.0, com_err=[])
    stance_ids = R.side_feet["L"]
    foot0 = None
    com_prev = R.com()
    z_com0 = com_prev[2]
    for k in range(int(T / dt)):
        t = k * dt
        if t < t_lean:
            a = 0.5 - 0.5 * math.cos(math.pi * t / t_lean)
            q = {n: s0[n] + a * (lean[n] - s0[n]) for n in names}
        elif t < t_lean + 0.5:
            q = dict(lean)
        elif t < t_lean + 0.5 + t_lift:
            a = 0.5 - 0.5 * math.cos(math.pi * (t - t_lean - 0.5) / t_lift)
            q = {n: lean[n] + a * (lift[n] - lean[n]) for n in names}
        else:
            q = dict(lift)
            th = t - (t_lean + 0.5 + t_lift + t_hold)
            if turn_deg and th > 0:
                a = min(1.0, th / t_turn)
                a = 0.5 - 0.5 * math.cos(math.pi * a)
                q["hip_yaw_L"] = lift["hip_yaw_L"] + a * math.radians(turn_deg)
                if yaw0 is None:
                    yaw0 = R.yaw_deg()
        com = R.com()
        vcom = (com - com_prev) / dt
        com_prev = com
        if t >= t_lean:  # COM balance on the stance ankle (ankle strategy)
            Rf = R.d.xmat[foot_b].reshape(3, 3) @ Rf0.T  # error in the stance-foot heading (the foot yaws in the turn)
            cy, sy = math.cos(math.atan2(Rf[1, 0], Rf[0, 0])), math.sin(math.atan2(Rf[1, 0], Rf[0, 0]))
            Ryaw = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            e, ve = Ryaw.T @ (com - R.d.site_xpos[foot]), Ryaw.T @ vcom
            q["ankle_roll_L"] = q["ankle_roll_L"] - KP_B * e[1] - KD_B * ve[1]
            q["ankle_pitch_L"] = q["ankle_pitch_L"] + KP_B * e[0] + KD_B * ve[0]
            zt = Ryaw.T @ R.d.xmat[R.torso].reshape(3, 3)[:, 2]  # torso up-axis in the foot heading frame
            q["hip_pitch_L"] = q["hip_pitch_L"] + K_ATT * math.atan2(zt[0], zt[2])  # hip strategy: keep the torso upright
            q["hip_roll_L"] = q["hip_roll_L"] - K_ATT * math.atan2(zt[1], zt[2])
        R.step(R.targets(q, stand))
        if on_step:
            on_step(R, t)
        if t > t_lean + 0.5 + t_lift:
            log["swing_clear"] = min(log["swing_clear"], R.lowest_pad_z("R"))
            log["bad"] |= set(R.non_foot_contacts(stance_ids))
            log["tau"].append(np.abs(R.d.ctrl.copy()))
            fp = R.d.site_xpos[foot].copy()
            foot0 = fp if foot0 is None else foot0
            if not turn_deg:
                log["slip"] = max(log["slip"], float(np.linalg.norm(fp[:2] - foot0[:2])))
            log["com_err"].append(np.linalg.norm((R.com() - R.d.site_xpos[foot])[:2]))
    taus = np.array(log["tau"])
    return dict(phi=math.degrees(phi), tilt=R.tilt_deg(), swing_clear=log["swing_clear"], bad=sorted(log["bad"]),
                hold={n: taus[:, i].mean() for i, n in enumerate(R.names)}, peak={n: taus[:, i].max() for i, n in enumerate(R.names)},
                slip=log["slip"], com_err=max(log["com_err"]), yaw=(R.yaw_deg() - yaw0) if yaw0 is not None else 0.0,
                up=R.com()[2] > 0.9 * z_com0, com_z=R.com()[2] / z_com0, loop=R.ankle.residual(R.d))


def ankle_fk(R, s, a, b):
    """Foot (pitch, roll) for crank angles (a, b): 2-D Newton on the IK (rad)."""
    def f(v):
        sol = R.ankle.ik(s, v[0], v[1])
        return np.array([sol[f"ankle_a_{s}"] - a, sol[f"ankle_b_{s}"] - b])
    x = np.array([(a + b) / 2, (a - b) / 2 * 0.6])
    for _ in range(40):
        f0 = f(x)
        if np.abs(f0).max() < 1e-10:
            break
        Jm = np.column_stack([(f(x + e) - f0) / 1e-7 for e in np.eye(2) * 1e-7])
        x = x - np.linalg.solve(Jm, f0)
    return x


def camera_view(R, cam: str, nx: int = 32, ny: int = 24, **head_deg) -> dict:
    """Cast a grid of rays through camera `cam` (its fovy, 4:3) at the stand pose with the given head joint angles (deg).
    Robot collision geoms (group 3) and the floor count; the head's own geoms are skipped (the camera sits behind the visor).
    Returns the self-occluded fraction, what occludes, the floor distance along the optical axis and the nearest floor hit."""
    m, d = R.m, R.d
    R.key("stand")
    for n, v in head_deg.items():
        d.qpos[R.jq(n)] = math.radians(v)
    mujoco.mj_forward(m, d)
    c = m.camera(cam).id
    Rc, p = d.cam_xmat[c].reshape(3, 3), d.cam_xpos[c].copy()
    ty = math.tan(math.radians(m.cam_fovy[c]) / 2)
    tx = ty * 4 / 3
    head = m.body("Head").id
    groups = np.array([1, 0, 0, 1, 0, 0], dtype=np.uint8)  # group 0 = floor, group 3 = robot collision primitives
    gid = np.zeros(1, dtype=np.int32)
    hits_self, what, floor = 0, set(), []
    centre = float("inf")
    for i in range(nx):
        for j in range(ny):
            u, v = (2 * (i + 0.5) / nx - 1) * tx, (2 * (j + 0.5) / ny - 1) * ty
            ray = Rc @ np.array([u, v, -1.0]); ray /= np.linalg.norm(ray)
            dist = mujoco.mj_ray(m, d, p, ray, groups, 1, head, gid)
            if dist < 0:
                continue
            if m.geom_bodyid[gid[0]] == 0:
                floor.append(dist)
            else:
                hits_self += 1; what.add(m.geom(gid[0]).name)
    ray = -Rc[:, 2]
    dist = mujoco.mj_ray(m, d, p, ray, groups, 1, head, gid)
    if dist >= 0 and m.geom_bodyid[gid[0]] == 0:
        centre = dist
    return {"self": hits_self / (nx * ny), "what": ", ".join(sorted(what)), "centre": centre,
            "floor_min": min(floor) if floor else float("inf")}


def main() -> int:
    R = Robot()
    m, d = R.m, R.d
    bm = {m.body(i).name: m.body_mass[i] for i in range(m.nbody)}
    total = float(sum(m.body_mass))

    # ---------- 1. model structure vs CAD ----------
    urdf_mass, urdf_lims = urdf_mass_and_limits()
    gate("model mass == CAD export", abs(total - urdf_mass) < 1e-6, f"MJCF {total:.5f} kg, URDF {urdf_mass:.5f} kg")
    groups = {g: sum(1 for x in R.group if x == g) for g in ("rs00", "el05", "sts3250", "sts3215")}
    gate("21 actuators (4 RS00, 6 EL05, 2 STS3250, 9 STS3215)", m.nu == 21 and groups == {"rs00": 4, "el05": 6, "sts3250": 2, "sts3215": 9},
         f"nu={m.nu}, {groups}")
    lim_names = R.names + [f"{p}_{s}" for s in "LR" for p in ("ankle_pitch", "ankle_roll")]
    lim_ok = all(np.allclose(m.jnt_range[m.joint(n).id], urdf_lims[n]) for n in lim_names)
    gate("joint limits == CAD", lim_ok, f"all {len(lim_names)} ranges (21 actuated + 4 passive ankle) match the SolidCraft limits")
    worst = 0.0
    for (a, b), (p_cad, r_cad) in CAD_ANKLE:
        p, r = np.degrees(ankle_fk(R, "L", math.radians(a), math.radians(b)))
        worst = max(worst, abs(p - p_cad), abs(r - r_cad))
    gate("closed-chain ankle == CAD kinematics", worst < 0.05,
         f"cranks (13.26, 15.00) and (15.92, -15.00) deg -> foot pitch/roll match SolidCraft's loop solve to {worst:.4f} deg")
    # bench: command foot pitch/roll through the crank IK, check the foot follows and the loop stays closed under the PD
    R.key("home"); d.qpos[2] += 0.3; R.pinned = d.qpos[:7].copy()
    R.kp[R.idx("ankle_a_L")] = R.kp[R.idx("ankle_b_L")] = 60.0
    err = []
    for pr in ((-45, 0), (45, 0), (0, 25), (0, -25), (-30, 15)):
        p, r = math.radians(pr[0]), math.radians(pr[1])
        tgt = R.targets({"ankle_pitch_L": p, "ankle_roll_L": r})
        for _ in range(600):
            R.step(tgt)
        err.append(max(abs(d.qpos[R.jq("ankle_pitch_L")] - p), abs(d.qpos[R.jq("ankle_roll_L")] - r)))
    R.pinned = None
    R.kp = np.array([GAINS[g][0] for g in R.group])
    loop_bench = R.ankle.residual(d)
    gate("ankle: two cranks give pitch +/-45 and roll +/-25 deg (bench)", max(err) < math.radians(1.0) and loop_bench < 2e-4,
         f"foot tracks commanded pitch/roll to {math.degrees(max(err)):.2f} deg; loop residual {loop_bench * 1000:.3f} mm")

    # ---------- 2. mass / size (rev D budgets, accepted 2026-12-19) ----------
    gate("mass <= 6.3 kg (rev D budget)", total <= 6.3,
         f"CAD {total:.3f} kg incl. 150 g harness allowance and the 0.71 kg XGT pack - rev C was 5.43 kg on 12S1P P28A")
    m_d = float(sum(mujoco.MjModel.from_xml_path(str(REV_D)).body_mass))
    info("rev E vs rev D mass", f"{total:.3f} vs {m_d:.3f} kg ({(total - m_d) * 1000:+.0f} g: torso armour/dock/windows/cage, leg armour, "
         f"foot pad pockets, shelled hands)")
    R.key("home")
    top = 0.0
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            top = max(top, (v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].max())
    gate("height <= 620 mm (rev D budget)", top <= 0.620, f"{top * 1000:.1f} mm standing straight (top of the helmet)")
    bk = sum(bm[f"{b}_L"] for b in ("Shank", "CrankA", "CrankB", "RodA", "RodB", "Cross", "Foot"))
    gate("below-knee <= 0.75 kg/leg (rev C budget, kept)", bk <= 0.75,
         f"{bk * 1000:.0f} g/leg = shank incl. 2x EL05 + shin guard + cranks + rods + cross + foot (rev B 0.47 kg with one RS00)")
    com0 = R.com()
    info("COM at the build pose", f"x {com0[0] * 1000:+.1f} mm (backpack pulls it behind the ankle line), y {com0[1] * 1000:+.1f} mm, z {com0[2] * 1000:.0f} mm")
    legs = sum(bm[f"{b}_{s}"] for s in "LR" for b in ("Yaw", "Hip", "Thigh", "Shank", "CrankA", "CrankB", "RodA", "RodB", "Cross", "Foot"))
    info("mass split", f"legs {legs:.2f} kg ({legs / total:.0%}), torso+head+arms {total - legs:.2f} kg")

    # ---------- 3. sign conventions ----------
    def pos(body):
        return d.xpos[m.body(body).id].copy()
    R.key("home"); base = {b: pos(b) for b in ("Shank_L", "Foot_L", "Forearm_L", "Forearm_R")}
    toe0 = d.site("foot_centre_L").xpos.copy()
    d.qpos[R.jq("hip_pitch_L")] = math.radians(-30); mujoco.mj_kinematics(m, d)
    hip_fwd = pos("Shank_L")[0] > base["Shank_L"][0] + 0.03
    R.key("home"); d.qpos[R.jq("knee_L")] = math.radians(60); mujoco.mj_kinematics(m, d)
    knee_back = pos("Foot_L")[0] < base["Foot_L"][0] - 0.05
    R.key("home"); d.qpos[R.jq("hip_roll_L")] = math.radians(15); mujoco.mj_kinematics(m, d)
    roll_out = pos("Foot_L")[1] > base["Foot_L"][1] + 0.03
    R.key("home"); Rf0 = d.xmat[m.body("Foot_L").id].reshape(3, 3).copy()
    d.qpos[R.jq("hip_yaw_L")] = math.radians(30); mujoco.mj_kinematics(m, d)
    Rf = d.xmat[m.body("Foot_L").id].reshape(3, 3) @ Rf0.T  # foot rotation relative to home (the URDF foot frame is not world-aligned)
    yaw_ccw = math.atan2(Rf[1, 0], Rf[0, 0]) > math.radians(20)
    R.key("home"); d.qpos[R.jq("shoulder_pitch_L")] = math.radians(-60); mujoco.mj_kinematics(m, d)
    arm_fwd = pos("Forearm_L")[0] > base["Forearm_L"][0] + 0.03
    R.key("home"); d.qpos[R.jq("shoulder_roll_R")] = math.radians(-60); mujoco.mj_kinematics(m, d)
    armr_out = pos("Forearm_R")[1] < base["Forearm_R"][1] - 0.03
    R.key("home"); hb = m.body("Head").id
    look0 = d.xmat[hb].reshape(3, 3).T @ np.array([1.0, 0, 0])  # world +x (the camera's view axis) in the head frame
    def head_view(**q):
        R.key("home")
        for n, v in q.items():
            d.qpos[R.jq(n)] = math.radians(v)
        mujoco.mj_kinematics(m, d)
        return d.xmat[hb].reshape(3, 3) @ look0
    v_dn, v_yaw = head_view(head_pitch=30), head_view(neck_yaw=30)
    R.key("home"); up0 = d.xmat[hb].reshape(3, 3).T @ np.array([0, 0, 1.0])
    d.qpos[R.jq("head_roll")] = math.radians(20); mujoco.mj_kinematics(m, d)
    up_r = d.xmat[hb].reshape(3, 3) @ up0
    head_down, head_ccw, roll_L = v_dn[2] < -0.4, v_yaw[1] > 0.4, up_r[1] > 0.25
    R.key("home"); R.ankle.ik("L", math.radians(-20), 0.0, d.qpos.copy())
    toe_up = R.ankle.d.site("foot_centre_L").xpos[2] > toe0[2] + 0.003  # foot centre (ahead of the ankle) rises
    gate("sign conventions", hip_fwd and knee_back and roll_out and yaw_ccw and arm_fwd and armr_out and toe_up and head_down and head_ccw,
         f"hip_pitch<0 leg fwd {hip_fwd}, knee>0 flexes {knee_back}, hip_roll_L>0 abducts {roll_out}, hip_yaw>0 CCW {yaw_ccw}, "
         f"ankle_pitch<0 toe up {toe_up}, shoulder_pitch<0 arm fwd {arm_fwd}, shoulder_roll_R<0 abducts {armr_out}, "
         f"head_pitch>0 looks down {head_down}, neck_yaw>0 looks left {head_ccw}")
    info("head_roll sign", f"head_roll +20 deg tilts the top of the head to the robot's {'left' if roll_L else 'right'} (+y {up_r[1]:+.2f})")

    # ---------- 3b. 3-DOF head: reach, clearance, servo load ----------
    hj = ("neck_yaw", "head_pitch", "head_roll")
    hl = {n: m.jnt_range[m.joint(n).id] for n in hj}
    hit, worst_t = [], 0.0
    head_geoms = {m.geom("head_box").id, m.geom("head_chin").id}
    for y in hl["neck_yaw"]:
        for pch in hl["head_pitch"]:
            for rl in hl["head_roll"]:
                R.key("home")
                for n, v in zip(hj, (y, pch, rl)):
                    d.qpos[R.jq(n)] = v
                d.qvel[:] = 0; mujoco.mj_forward(m, d)
                hit += [(m.geom(c.geom1).name, m.geom(c.geom2).name) for c in d.contact[: d.ncon]
                        if {c.geom1, c.geom2} & head_geoms]
                worst_t = max(worst_t, *(abs(d.qfrc_bias[m.jnt_dofadr[m.joint(n).id]]) for n in hj))
    gate("head: all 8 yaw/pitch/roll limit corners clear of body, pauldrons, pack and cage", not hit,
         f"yaw {np.degrees(hl['neck_yaw'][1]):.0f}, pitch {np.degrees(hl['head_pitch'][0]):.0f}..{np.degrees(hl['head_pitch'][1]):.0f}, "
         f"roll +/-{np.degrees(hl['head_roll'][1]):.0f} deg; contacts {sorted(set(hit)) or 'none'}")
    gate("head: worst static servo load <= 30% STS3215 stall", worst_t <= 0.3 * SIM_PARAMS["sts3215"]["peak"],
         f"{worst_t:.3f} N m at the worst limit corner ({worst_t / SIM_PARAMS['sts3215']['peak']:.0%} of 2.94 N m); "
         f"head {bm['Head'] * 1000:.0f} g incl. OAK-D Lite 61 g + roll servo, yoke {bm['HeadYoke'] * 1000:.0f} g")

    # ---------- 3c. head camera (OAK-D Lite): what the depth camera sees from the stand pose ----------
    cam = camera_view(R, "head_depth", head_pitch=0.0)
    cam_dn = camera_view(R, "head_depth", head_pitch=30.0)
    cam_ft = camera_view(R, "head_depth", head_pitch=45.0)
    gate("head camera: looking ahead, no self-occlusion; looking down 30 deg it sees the floor ahead",
         cam["self"] == 0.0 and cam_dn["self"] < 0.05 and 0.3 < cam_dn["centre"] < 1.5,
         f"pitch 0: self-occluded rays {cam['self']:.0%}; pitch +30: optical axis meets the floor {cam_dn['centre']:.2f} m away, "
         f"self-occluded {cam_dn['self']:.0%}; pitch +45 (limit): self-occluded {cam_ft['self']:.0%} ({cam_ft['what'] or 'nothing'}), "
         f"nearest floor {cam_ft['floor_min']:.2f} m")

    # ---------- 4. agility vs rev A / rev B (corrected RS00 data on the old revs) ----------
    R.key("home")
    Ih = R.axis_inertia("hip_pitch_L", "Thigh_L")
    Ih_b, Ih_a = old_inertia(REV_B, "hip_pitch_L", "Thigh_L"), old_inertia(REV_A, "hip_pitch_L", "Thigh_L")
    Ih_c = old_inertia(REV_C, "hip_pitch_L", "Thigh_L")
    Ih_d = old_inertia(REV_D, "hip_pitch_L", "Thigh_L")
    info("leg inertia about hip pitch", f"rev E {Ih * 1e4:.1f} kg cm^2 vs rev D {Ih_d * 1e4:.1f} ({Ih / Ih_d - 1:+.0%}), rev C {Ih_c * 1e4:.1f}, "
         f"rev B {Ih_b * 1e4:.1f}, rev A {Ih_a * 1e4:.1f}")
    runs = (("E", MODEL, VBUS_NOM, "C"), ("D", REV_D, VBUS_NOM, "C"), ("C", REV_C, 44.4, "C"), ("B", REV_B, 29.6, "B"),
            ("A", REV_A, 29.6, "A"))
    sw = {r: swing_time(p, "hip_pitch_L", -60, k, v) for r, p, v, k in runs}
    sk = {r: swing_time(p, "knee_L", 90, k, v) for r, p, v, k in runs}
    swing_txt = (f"hip 0->-60 deg (90%): E {sw['E'] * 1000:.1f} / D {sw['D'] * 1000:.1f} / C@12S {sw['C'] * 1000:.1f} / B@8S {sw['B'] * 1000:.1f} / "
                 f"A {sw['A'] * 1000:.1f} ms; knee 0->90: E {sk['E'] * 1000:.1f} / D {sk['D'] * 1000:.1f} / C {sk['C'] * 1000:.1f} / "
                 f"B {sk['B'] * 1000:.1f} / A {sk['A'] * 1000:.1f} ms")
    gate("leg swing on XGT 36 V no slower than rev D (bench)", sw["E"] <= sw["D"] * 1.005 and sk["E"] <= sk["D"] * 1.005, swing_txt)
    info("leg swing vs rev B at 8S: ACCEPTED 36 V trade-off (user decision 2026-12-19)",
         f"hip {sw['E'] / sw['B'] - 1:+.0%} vs rev B; the RS00 runs into its 36 V no-load speed, so only a leg redesign "
         f"(knee motor at the hip) would close it")

    # ---------- 5. arm static torque budget ----------
    R.key("home")
    d.qpos[R.jq("shoulder_pitch_L")] = math.radians(-90); d.qpos[R.jq("elbow_L")] = 0.0
    d.qvel[:] = 0; mujoco.mj_forward(m, d)
    t_sh = abs(d.qfrc_bias[m.jnt_dofadr[m.joint("shoulder_pitch_L").id]])
    t_el = abs(d.qfrc_bias[m.jnt_dofadr[m.joint("elbow_L").id]])
    st = SIM_PARAMS["sts3215"]["peak"]
    gate("arm straight out horizontal <= 40% STS3215 stall", max(t_sh, t_el) <= 0.4 * st,
         f"shoulder pitch {t_sh:.3f} N m ({t_sh / st:.0%}), elbow {t_el:.3f} N m (stall {st} N m @12 V)")
    m_up = total - legs
    t_push = m_up / 4 * G * 0.183
    info("get-up push (estimate)", f"arm horizontal carrying a quarter of the upper body ({m_up / 4:.2f} kg) at 183 mm: {t_push:.2f} N m "
         f"= {t_push / st:.0%} of STS3215 stall - get-ups must lever on the legs, not press with the arms")

    # ---------- 6. stand: hold 5 s ----------
    tgt = R.key("stand")
    gate("stand keyframe: soles on floor", abs(R.lowest_pad_z()) < 1e-4, f"lowest pad z = {R.lowest_pad_z() * 1000:+.3f} mm")
    z0 = d.xpos[R.torso][2]
    taus, bad, pw = [], set(), []
    for _ in range(int(5.0 / m.opt.timestep)):
        R.step(tgt); taus.append(d.ctrl.copy()); bad |= set(R.non_foot_contacts()); pw.append(R.bus_power())
    taus = np.abs(np.array(taus[len(taus) // 2:]))
    dz, tilt = d.xpos[R.torso][2] - z0, R.tilt_deg()
    gate("stand: holds 5 s", abs(dz) < 0.01 and tilt < 3 and not bad,
         f"torso dz {dz * 1000:+.1f} mm, tilt {tilt:.2f} deg, non-foot contacts {sorted(bad) or 'none'}")
    hold = {n: taus[:, i].mean() for i, n in enumerate(R.names)}
    rated = {g: SIM_PARAMS[g]["rated"] for g in GAINS}
    gate("stand: holding torque <= rated (RS00 5, EL05 1.8, STS 30% stall)", all(hold[n] <= rated[g] for n, g in zip(R.names, R.group)),
         ", ".join(f"{n} {hold[n]:.2f}" for n in R.names if n.endswith("_L")) + " N m")
    p_stand_motor = float(np.mean(pw[len(pw) // 2:]))

    # ---------- 7. crouch: hold 3 s ----------
    tgt = R.key("crouch")
    taus = []
    for _ in range(int(3.0 / m.opt.timestep)):
        R.step(tgt); taus.append(d.ctrl.copy())
    taus = np.abs(np.array(taus[len(taus) // 2:]))
    knee = max(taus[:, R.idx("knee_L")].mean(), taus[:, R.idx("knee_R")].mean())
    gate("crouch: holds, upright", R.tilt_deg() < 5 and not R.non_foot_contacts(), f"tilt {R.tilt_deg():.2f} deg")
    gate("crouch: knee torque <= RS00 rated 5 N m", knee <= SIM_PARAMS["rs00"]["rated"],
         f"knee {knee:.2f} N m static ({SIM_PARAMS['rs00']['rated'] / knee:.1f}x rated, {SIM_PARAMS['rs00']['peak'] / knee:.1f}x peak margin)")

    # ---------- 8. drop 5 cm onto the feet ----------
    tgt = R.key("stand"); z_stand = d.xpos[R.torso][2]
    d.qpos[2] += 0.05
    loop = 0.0
    for _ in range(int(3.0 / m.opt.timestep)):
        R.step(tgt); loop = max(loop, R.ankle.residual(d))
    gate("drop 5 cm: lands and stays upright", R.tilt_deg() < 10 and abs(d.xpos[R.torso][2] - z_stand) < 0.015,
         f"tilt {R.tilt_deg():.2f} deg, torso z {(d.xpos[R.torso][2] - z_stand) * 1000:+.1f} mm vs stand, ankle loop stretch <= {loop * 1000:.2f} mm")

    # ---------- 9. single-foot balance and turn on one foot ----------
    sl = single_leg()
    el_r, el_p = SIM_PARAMS["el05"]["rated"], SIM_PARAMS["el05"]["peak"]
    stance_t = {n: sl["hold"][n] for n in ("hip_roll_L", "ankle_a_L", "ankle_b_L", "knee_L", "hip_pitch_L")}
    gate("single-foot stance: holds 5 s on the left foot", sl["up"] and sl["tilt"] < 5 and sl["swing_clear"] > 0.015 and not sl["bad"],
         f"lean {sl['phi']:.1f} deg, torso tilt {sl['tilt']:.2f} deg, swing foot clearance >= {sl['swing_clear'] * 1000:.0f} mm, "
         f"COM within {sl['com_err'] * 1000:.0f} mm of the foot centre, stance foot slip {sl['slip'] * 1000:.1f} mm, other contacts {sl['bad'] or 'none'}")
    gate("single-foot stance: EL05 hip roll + ankle cranks <= rated", all(stance_t[n] <= el_r for n in ("hip_roll_L", "ankle_a_L", "ankle_b_L")),
         ", ".join(f"{n} {v:.2f}" for n, v in stance_t.items()) + f" N m mean (EL05 rated {el_r}, peak {el_p}; RS00 rated 5)")
    tr = single_leg(turn_deg=30.0)
    gate("turn on one foot: stance hip yaw turns the robot >= 20 deg", tr["up"] and tr["tilt"] < 8 and abs(tr["yaw"]) >= 20 and not tr["bad"],
         f"torso yaw {tr['yaw']:+.1f} deg for a 30 deg hip-yaw command, tilt {tr['tilt']:.2f} deg, hip yaw torque peak "
         f"{tr['peak']['hip_yaw_L']:.2f} N m (STS3250 stall 4.9)")

    # ---------- 10. jump vs pack voltage ----------
    jumps = {}
    for label, v in PACKS.items():
        jumps[label] = j = jump(v)
        info(f"jump @ {label} {v:.1f} V", f"clearance {j['clear'] * 1000:.0f} mm, COM rise {j['rise'] * 1000:.0f} mm, airborne {j['air'] * 1000:.0f} ms, "
             f"push-off {j['t_off'] * 1000:.0f} ms, peak |tau| {j['tau']:.1f} N m, peak |w| {j['w']:.1f} rad/s (no-load {j['vmax']:.1f}), "
             f"bus {j['p20']:.0f} W = {j['i20']:.1f} A (20 ms mean), spike {j['i_pk']:.0f} A ({j['p_phase']}), flight tilt {j['flight_tilt']:.1f} deg, loop stretch {j['loop'] * 1000:.2f} mm, "
             f"{'lands upright' if j['landed'] else 'does NOT land cleanly'}")
    jx, j8, je, jf, jc = (jumps[k] for k in ("XGT nominal", "8S nominal (rev A/B)", "XGT empty (3.0 V/cell)", "XGT full", "12S nominal (rev C)"))
    keep = jx["ball"] / jc["ball"]
    gate("XGT 36 V keeps >= 80% of the 12S (44.4 V) ballistic jump height", keep >= 0.80,
         f"take-off COM v_z {jx['v_to']:.2f} vs {jc['v_to']:.2f} m/s -> v^2/2g {jx['ball'] * 1000:.0f} vs {jc['ball'] * 1000:.0f} mm ({keep:.0%}); "
         f"8S {j8['ball'] * 1000:.0f} mm, XGT empty {je['ball'] * 1000:.0f} mm, XGT full {jf['ball'] * 1000:.0f} mm "
         f"(same rev E robot on every pack)")
    gate("every jump (8S .. 12S) lands upright with no non-foot contact", all(j["landed"] for j in jumps.values()),
         ", ".join(f"{k.split(' (')[0]} tilt {j['tilt']:.1f}" for k, j in jumps.items()) + " deg after 2.5 s")
    gate("jump on an empty XGT pack (30 V): lift-off >= 10 mm, flight tilt < 15 deg", je["clear"] >= 0.010 and je["flight_tilt"] < 15,
         f"clearance {je['clear'] * 1000:.0f} mm at 30.0 V, flight tilt {je['flight_tilt']:.1f} deg")
    tw = [jumps[k] for k in XGT]
    gate("XGT pack current in the jump <= 30 A (ASSUMED rating), 20 ms average", all(j["i20"] <= I_PACK_MAX for j in tw),
         f"20 ms mean: empty {je['i20']:.1f} A, nominal {jx['i20']:.1f} A, full {jf['i20']:.1f} A. "
         f"Instantaneous peaks are landing-impact spikes ({je['i_pk']:.0f} A empty, {jx['i_pk']:.0f} A nominal, 1-2 steps) for the driver "
         f"bulk capacitors, not the cells. Net QDD power incl. braking regen + copper loss; servos on their own 12 V buck. "
         f"Makita publishes no BL4025 continuous current: bench-verify before trusting this gate")
    rob, n_rob = 0, 0
    for dh, da in ((-2, 0), (2, 0), (0, -2), (0, 2)):
        saved = dict(JP); JP["hip"] += dh; JP["ank"] += da
        for v in (PACKS["8S nominal (rev A/B)"], PACKS["XGT nominal"], PACKS["12S nominal (rev C)"]):
            try:
                rob += jump(v)["landed"]
            except ValueError:  # ankle IK out of reach = a fall
                pass
            n_rob += 1
        JP.clear(); JP.update(saved)
    info("jump robustness (hand-written controller)", f"launch pose hip/ankle +/-2 deg at 29.6/36/44.4 V: {rob}/{n_rob} land upright - "
         "the scripted jump is a capability check of the hardware, not a deployable controller (that is the RL policy's job)")
    gate("ankle loop stays closed in the jump (< 1 mm)", max(j["loop"] for j in jumps.values()) < 1e-3,
         f"max rod-length error {max(j['loop'] for j in jumps.values()) * 1000:.2f} mm over all jumps (soft equality constraint)")

    # ---------- 11. runtime estimate ----------
    p_base = P_COMPUTE + P_CAMERA + P_FAN + P_BOARD + 10 * P_QDD_IDLE + 11 * P_SERVO_IDLE
    p_stand = p_base + p_stand_motor
    p_walk = p_stand + COT_WALK * total * G * V_WALK
    wh = PACK_WH * PACK_USABLE
    gate("runtime estimate: walking >= 60 min on one BL4025 (rev C target kept)", wh / p_walk * 60 >= 60,
         f"pack {PACK_WH:.0f} Wh x {PACK_USABLE:.0%} usable; stand {p_stand:.0f} W -> {wh / p_stand * 60:.0f} min "
         f"(sim copper loss {p_stand_motor:.1f} W + {p_base:.0f} W compute/camera/idle); walking {p_walk:.1f} W -> {wh / p_walk * 60:.1f} min "
         f"(assumes electrical COT {COT_WALK} at {V_WALK} m/s - an estimate, not a sim result)")
    info("runtime on a BL4040 (4.0 Ah, 144 Wh, +0.3 kg - not simulated)",
         f"walking ~{PACK_WH_4AH * PACK_USABLE / (p_walk + COT_WALK * 0.3 * G * V_WALK) * 60:.0f} min; same dock")

    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} gates pass" + (f"; FAILED: {[r[0] for r in failed]}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
