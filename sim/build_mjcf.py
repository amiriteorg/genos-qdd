#!/usr/bin/env python3
"""Build the sim-ready MuJoCo model of Genos-Q rev E from the SolidCraft URDF export.

    python sim/build_mjcf.py        ->  sim/genos_q.xml  (robot + floor scene)

What comes from CAD (sim/urdf/genos_q.urdf, exported by SolidCraft from cad/genos_q.sc):
  link frames, joint axes/limits, effort/velocity/damping/friction, per-link mass,
  COM and full inertia tensor (from the real geometry and per-material densities, with the
  bought-in parts lumped at catalogue mass), visual meshes.
What this script adds (sim-only modelling choices, all in SIM_PARAMS below):
  floating base, floor, primitive collision geoms, torque actuators, reflected rotor inertia
  (armature), IMU + foot-touch + torso-velocity sensors, the OAK-D Lite head cameras, keyframes, and the
  closed-chain ankle.

Closed-chain ankle (rev C). Each ankle has two EduLite 05 motors on the shank driving 25 mm
cranks (`ankle_a_*` upper motor, `ankle_b_*` lower motor). A rod (ball joint at the crank,
ball joint at the foot lever) carries each crank to the foot, which hangs on a passive cross:
`ankle_pitch_*` (shank -> cross, about Y) then `ankle_roll_*` (cross -> foot, about X).
Both cranks together pitch the foot 1:1, opposed cranks roll it (25 mm crank / 38 mm roll arm).
URDF is a tree, so SolidCraft exported each rod's top ball as three chained hinges and skipped
the bottom balls; here the three hinges become one MuJoCo `ball` joint and each rod bottom is
closed with an `<equality connect>` to the foot at the CAD ball centre. The rod's spin about its
own axis is an idle DOF (as on the real part; CAD pins it with a U-joint relation) and gets a
little damping. Motor torque acts on the crank joints; pitch/roll are measured, not driven.

The collision primitives are given in WORLD coordinates of the CAD build pose (all joints at 0,
soles on z = 0) and converted to each body's frame here, so they can be checked against the
CAD numbers directly.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
URDF = HERE / "urdf" / "genos_q.urdf"
OUT = HERE / "genos_q.xml"
OUT_MJX = HERE / "genos_q_mjx.xml"

# ---- sim-only parameters (sources in sim/README.md; TBD = needs bench data) ----
VBUS_NOM = 36.0  # V, Makita 40Vmax XGT (10S) nominal (3.6 V/cell); 40 V full, ~30 V empty
SIM_PARAMS = {
    # RobStride 00: 14 N m peak / 5 rated (manual), 315 rpm no-load @48 V -> scales with bus voltage.
    # Copper loss ~ 1.03 tau^2 W (Kt 1.48 N m/Arms, ~1.5 ohm line-line, 3/2 * I^2 * R_phase).
    "rs00": {"joints": ("hip_pitch", "knee"), "armature": 1.0e-3, "peak": 14.0, "rated": 5.0,
             "vmax": 33.0 * VBUS_NOM / 48.0, "vbus_scaled": True, "loss_k": 1.03},
    # EduLite 05: 6 N m peak / 1.8 rated, 430 rpm no-load @48 V, Kt 0.94; loss coefficient estimated (TBD)
    "el05": {"joints": ("hip_roll", "ankle_a", "ankle_b"), "armature": 6.0e-4,  # TBD: rotor inertia not published
             "peak": 6.0, "rated": 1.8, "vmax": 45.0 * VBUS_NOM / 48.0, "vbus_scaled": True, "loss_k": 3.4},
    # Feetech STS3250 (12 V rail): 4.9 N m stall, ~45 rpm no-load
    "sts3250": {"joints": ("hip_yaw",), "armature": 1.0e-3,  # TBD (high-ratio gearbox)
                "peak": 4.9, "rated": 1.5, "vmax": 4.7, "vbus_scaled": False, "loss_k": 0.0},
    # Feetech STS3215-C018 (12 V rail): 2.94 N m stall, ~45 rpm no-load
    "sts3215": {"joints": ("shoulder_pitch", "shoulder_roll", "elbow", "neck_yaw", "head_pitch", "head_roll"), "armature": 1.0e-3,  # TBD
                "peak": 2.94, "rated": 0.9, "vmax": 4.7, "vbus_scaled": False, "loss_k": 0.0},
    "foot_friction": 1.0,          # TPU 95A pad on a hard floor
    "timestep": 0.002,
}
GROUPS = ("rs00", "el05", "sts3250", "sts3215")
PASSIVE = ("ankle_pitch", "ankle_roll")      # measured, driven through the rods
ROD = {"a": (24.0, 129.5), "b": (89.5, 81.5)}  # rod centre-plane |y| and crank-pin height, mm (CAD)
ANKLE_Z, CRANK_X = 38.0, -25.0                # ankle cross centre height and crank/lever pin x, mm
ARMS_HOME = {"shoulder_pitch": 0.0, "shoulder_roll": 8.0, "elbow": -20.0}  # deg; +roll = abduction on L, mirrored on R
# Keyframes, degrees (hip pitch, knee, ankle pitch) on both legs, feet flat; the base drops so soles sit on z = 0.
POSES = {"home": (0, 0, 0), "stand": (-20, 40, -20), "crouch": (-50, 100, -50)}


def actuator_group(joint: str) -> str | None:
    base = joint.rsplit("_", 1)[0] if joint.endswith(("_L", "_R")) else joint
    for g in GROUPS:
        if base in SIM_PARAMS[g]["joints"]:
            return g
    return None


# Collision primitives at the CAD build pose, mm, world frame. (body, name, type, centre, half-size | (r, half-len), axis)
def collision_geoms() -> list[tuple]:
    g = [("Torso", "chest_box", "box", (2.5, 0, 448), (54.7, 77, 52), None),          # chest shell + chest armour
         ("Torso", "xgt_pack", "box", (-91.5, 0, 434), (33.5, 38.5, 59), None),         # Makita BL4025
         ("Torso", "cage_L", "box", (-98, 49, 443), (40, 5, 69), None),                # roll-cage side rails
         ("Torso", "cage_R", "box", (-98, -49, 443), (40, 5, 69), None),
         ("Torso", "cage_rear", "box", (-133, 0, 443), (5, 54, 69), None),             # rear posts + handle
         ("Torso", "xgt_dock", "box", (-55, 0, 436), (3, 46, 64), None),               # dock plate (top trimmed to z 500)
         ("Torso", "estop", "box", (-116, 32, 527), (18, 18, 12), None),               # e-stop on the cage
         ("Head", "head_box", "box", (5, 0, 586.5), (47, 55, 28.5), None),             # helmet + ears
         ("Head", "head_chin", "box", (4, 0, 553), (38, 52, 5), None)]                 # chin/nape band, inside the chamfers
    for s, sd in ((1, "L"), (-1, "R")):
        g += [
            (f"Yaw_{sd}", f"roll_act_{sd}", "cylinder", (1.75, s * 62, 359), (23, 21.25), "x"),
            (f"Hip_{sd}", f"hip_act_{sd}", "cylinder", (0, s * 62, 303), (28.5, 25.5), "y"),
            (f"Thigh_{sd}", f"knee_act_{sd}", "cylinder", (0, s * 64.5, 183), (28.5, 25.5), "y"),
            (f"Thigh_{sd}", f"thigh_plate_{sd}", "box", (0, s * 91.5, 241), (23, 1.5, 83), None),
            (f"Shank_{sd}", f"ankle_a_act_{sd}", "cylinder", (0, s * 56.75, 129.5), (23, 21.25), "y"),
            (f"Shank_{sd}", f"ankle_b_act_{sd}", "cylinder", (0, s * 56.75, 81.5), (23, 21.25), "y"),
            (f"Shank_{sd}", f"shank_low_{sd}", "box", (0, s * 56.75, 42.5), (11, 24.25, 15.5), None),
            (f"Foot_{sd}", f"heel_pad_{sd}", "box", (-25, s * 65.25, 1.5), (20, 36.75, 1.5), None),
            (f"Foot_{sd}", f"toe_pad_{sd}", "box", (62.5, s * 65.25, 1.5), (22.5, 36.75, 1.5), None),
            (f"Foot_{sd}", f"sole_{sd}", "box", (20, s * 65.25, 5), (65, 36.75, 2), None),
            (f"Thigh_{sd}", f"thigh_armor_{sd}", "box", (2, s * 95, 251), (21, 2, 39), None),
            (f"Thigh_{sd}", f"knee_cap_{sd}", "box", (31, s * 64, 183), (2.5, 24, 17), None),
            (f"Shank_{sd}", f"shin_guard_{sd}", "box", (28, s * 55, 106), (2, 25, 44), None),
            (f"Shoulder_{sd}", f"shoulder_{sd}", "box", (-2.5, s * 100.9, 467.9), (17.5, 23.4, 24.1), None),
            (f"Shoulder_{sd}", f"pauldron_{sd}", "box", (-2, s * 109, 504.5), (26, 25, 2.5), None),
            (f"UpperArm_{sd}", f"elbow_act_{sd}", "box", (-1.5, s * 108.5, 416), (22.5, 19.5, 29), None),
            (f"Forearm_{sd}", f"forearm_{sd}", "box", (0, s * 130.75, 360), (12, 3.25, 50), None),   # plate + guard
            (f"Forearm_{sd}", f"hand_{sd}", "box", (0, s * 121, 322.5), (12, 6.5, 22.5), None),
        ]
    return g


def ankle_sites() -> list[tuple]:
    """(body, site, world mm): rod ball centres. Top = on the crank, bottom = on the foot lever."""
    out = []
    for s, sd in ((1, "L"), (-1, "R")):
        for r, (y, zt) in ROD.items():
            out.append((f"Crank{r.upper()}_{sd}", f"rod_{r}_top_{sd}", (CRANK_X, s * y, zt)))
            out.append((f"Foot_{sd}", f"rod_{r}_bot_{sd}", (CRANK_X, s * y, ANKLE_Z)))
        out.append((f"Foot_{sd}", f"foot_centre_{sd}", (20.0, s * 65.25, 0.0)))
    return out


# OAK-D Lite in the helmet (CAD body "OAK-D Lite", 91 x 28 x 17.5 mm, centre (38, 0, 576)): cameras on its front face,
# looking along +X with +Z up. FOV from the Luxonis OAK-D Lite datasheet: stereo pair (OV7251, 640 x 480) VFOV 58 deg,
# colour camera (IMX214) VFOV 54 deg. MuJoCo `fovy` is the vertical field of view.
CAMERAS = (("Head", "head_depth", (46.5, 0.0, 576.0), 58.0, (640, 480)),
           ("Head", "head_rgb", (46.5, 0.0, 576.0), 54.0, (640, 480)))


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def R_to_quat(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def quat_between(u, v):
    """Unit quaternion (w, x, y, z) rotating unit vector u onto unit vector v (shortest arc)."""
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    c = float(u @ v)
    if c < -1 + 1e-12:
        raise ValueError("antiparallel")
    q = np.array([1 + c, *np.cross(u, v)])
    return q / np.linalg.norm(q)


def fmt(v):
    return " ".join(f"{x:.9g}" for x in v)


def origin(el):
    o = el.find("origin") if el is not None else None
    if o is None:
        return np.zeros(3), np.eye(3)
    xyz = [float(x) for x in o.get("xyz", "0 0 0").split()]
    rpy = [float(x) for x in o.get("rpy", "0 0 0").split()]
    return np.array(xyz), rpy_to_R(*rpy)


def side_sign(name: str) -> int:
    return 1 if name.endswith("_L") else -1


def is_dummy(link: str) -> bool:
    return "_top_" in link and link.endswith(("_link1", "_link2"))


# ------------------------------------------------------------------ ankle kinematics (shared with validate)
class Ankle:
    """Closed-chain ankle maps on a compiled model. ik(): foot (pitch, roll) -> crank angles + rod ball quats."""

    def __init__(self, m):
        import mujoco
        self.mj = mujoco
        self.m = m
        self.d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, self.d)
        self.L = {}
        for sd in "LR":
            for r in "ab":
                top, bot = self.d.site(f"rod_{r}_top_{sd}").xpos, self.d.site(f"rod_{r}_bot_{sd}").xpos
                self.L[r + sd] = float(np.linalg.norm(top - bot))
        # rod axis in its own body frame (constant): from top ball to bottom ball at the CAD pose
        self.u_rod = {}
        for sd in "LR":
            for r in "ab":
                b = m.body(f"Rod{r.upper()}_{sd}").id
                w = self.d.site(f"rod_{r}_bot_{sd}").xpos - self.d.site(f"rod_{r}_top_{sd}").xpos
                self.u_rod[r + sd] = self.d.xmat[b].reshape(3, 3).T @ (w / np.linalg.norm(w))

    def qa(self, name):
        return self.m.jnt_qposadr[self.m.joint(name).id]

    def ik(self, sd, pitch, roll, qpos=None):
        """Set ankle_pitch/roll to (pitch, roll) [rad, joint coordinates] and solve both cranks and rod balls.
        Returns dict joint -> value (cranks: float, balls: quaternion). Uses qpos (or the model's qpos0) for the rest."""
        mj, m, d = self.mj, self.m, self.d
        d.qpos[:] = m.qpos0 if qpos is None else qpos
        d.qpos[self.qa(f"ankle_pitch_{sd}")] = pitch
        d.qpos[self.qa(f"ankle_roll_{sd}")] = roll
        out = {}
        for r in "ab":
            crank = self.qa(f"ankle_{r}_{sd}")
            x = pitch  # parallelogram guess
            for _ in range(30):
                vals = []
                for dx in (0.0, 1e-6):
                    d.qpos[crank] = x + dx
                    mj.mj_kinematics(m, d)
                    vals.append(np.linalg.norm(d.site(f"rod_{r}_top_{sd}").xpos - d.site(f"rod_{r}_bot_{sd}").xpos) - self.L[r + sd])
                if abs(vals[0]) < 1e-11:
                    break
                x -= vals[0] / ((vals[1] - vals[0]) / 1e-6)
            d.qpos[crank] = x
            mj.mj_kinematics(m, d)
            out[f"ankle_{r}_{sd}"] = float(x)
        for r in "ab":  # rod balls: point each rod from its crank pin at its foot ball (no spin)
            rb = m.body(f"Rod{r.upper()}_{sd}").id
            parent = m.body_parentid[rb]
            Rp = d.xmat[parent].reshape(3, 3) @ _quat_to_R(m.body_quat[rb])
            w = d.site(f"rod_{r}_bot_{sd}").xpos - d.site(f"rod_{r}_top_{sd}").xpos
            q = quat_between(self.u_rod[r + sd], Rp.T @ (w / np.linalg.norm(w)))
            jb = m.joint(f"rod_{r}_top_{sd}").id
            d.qpos[m.jnt_qposadr[jb]: m.jnt_qposadr[jb] + 4] = q
            out[f"rod_{r}_top_{sd}"] = q
        mj.mj_kinematics(m, d)
        return out

    def residual(self, d):
        """Largest rod-length / ball-closure error (m) in data d."""
        err = 0.0
        for sd in "LR":
            for r in "ab":
                err = max(err, abs(np.linalg.norm(d.site(f"rod_{r}_top_{sd}").xpos - d.site(f"rod_{r}_bot_{sd}").xpos) - self.L[r + sd]))
        return err


def _quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


# ------------------------------------------------------------------ MJCF
def build(keys: list[str] | None = None, mjx: bool = False) -> str:
    """MJCF text. mjx=True: the MJX/Playground training variant - MJX has no cylinder-box collision, so the actuator
    cylinders become capsules of the same radius and length (rounded ends; all other geoms, joints and the loop
    equalities are identical)."""
    robot = ET.parse(URDF).getroot()
    links = {l.get("name"): l for l in robot.findall("link")}
    joints = {j.get("name"): j for j in robot.findall("joint")}
    children: dict[str, list] = {}
    for j in joints.values():
        children.setdefault(j.find("parent").get("link"), []).append(j)

    # world pose of every link at q = 0 (base_link at the world origin)
    world = {"base_link": (np.zeros(3), np.eye(3))}
    order = ["base_link"]
    for name in order:
        for j in children.get(name, []):
            p, R = world[name]
            t, Rj = origin(j)
            c = j.find("child").get("link")
            world[c] = (p + R @ t, R @ Rj)
            order.append(c)

    coll: dict[str, list] = {}
    for body, gname, gtype, c, size, axis in collision_geoms():
        coll.setdefault(body, []).append((gname, gtype, np.array(c) / 1000, np.array(size) / 1000, axis))
    sites: dict[str, list] = {}
    for body, sname, c in ankle_sites():
        sites.setdefault(body, []).append((sname, np.array(c) / 1000))

    def local(body, pw):
        p_b, R_b = world[body]
        return R_b.T @ (pw - p_b)

    def geom_xml(body, indent):
        out = []
        p_b, R_b = world[body]
        for gname, gtype, c, size, axis in coll.get(body, []):
            pos = R_b.T @ (c - p_b)
            Rw = {None: np.eye(3), "y": rpy_to_R(-math.pi / 2, 0, 0), "x": rpy_to_R(0, math.pi / 2, 0)}[axis]
            quat = R_to_quat(R_b.T @ Rw)
            cls = "foot" if ("pad" in gname or "sole" in gname) else "collision"
            if mjx and gtype == "cylinder":
                gtype, size = "capsule", np.array([size[0], max(size[1] - size[0], 1e-3)])
            out.append(f'{indent}<geom name="{gname}" class="{cls}" type="{gtype}" size="{fmt(size)}" pos="{fmt(pos)}" quat="{fmt(quat)}"/>')
            if "pad" in gname:  # touch sensor zone: the pad grown 1 mm
                out.append(f'{indent}<site name="{gname}_touch" type="box" size="{fmt(size + 0.001)}" pos="{fmt(pos)}" quat="{fmt(quat)}" group="4"/>')
        for sname, c in sites.get(body, []):
            out.append(f'{indent}<site name="{sname}" pos="{fmt(local(body, c))}" size="0.003" group="4"/>')
        for cbody, cname, c, fovy, res in CAMERAS:
            if cbody == body:  # camera x = image right = world -Y, camera y = image up = world +Z (looks along +X)
                xa, ya = R_b.T @ np.array([0.0, -1.0, 0.0]), R_b.T @ np.array([0.0, 0.0, 1.0])
                out.append(f'{indent}<camera name="{cname}" pos="{fmt(local(body, np.array(c) / 1000))}" '
                           f'xyaxes="{fmt(xa)} {fmt(ya)}" fovy="{fovy}" resolution="{res[0]} {res[1]}"/>')
        return out

    def link_xml(lname, indent):
        l = links[lname]
        out = []
        inert = l.find("inertial")
        if inert is not None:
            ip, iR = origin(inert)
            m = float(inert.find("mass").get("value"))
            I = inert.find("inertia")
            full = [float(I.get(k)) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")]
            assert np.allclose(iR, np.eye(3)), f"{lname}: rotated inertial frame not supported"
            out.append(f'{indent}<inertial pos="{fmt(ip)}" mass="{m:.9g}" fullinertia="{fmt(full)}"/>')
        for v in l.findall("visual"):
            vp, vR = origin(v)
            mname = Path(v.find("geometry/mesh").get("filename")).stem
            col = v.find("material/color")
            rgba = col.get("rgba") if col is not None else "0.5 0.5 0.5 1"
            out.append(f'{indent}<geom class="visual" mesh="{mname}" pos="{fmt(vp)}" quat="{fmt(R_to_quat(vR))}" rgba="{rgba}"/>')
        out += geom_xml(lname, indent)
        return out

    meshes = sorted({Path(v.find("geometry/mesh").get("filename")).as_posix()
                     for l in links.values() for v in l.findall("visual")})

    def body_xml(j, indent):
        jn = j.get("name")
        if jn.endswith("_dof1"):  # rod top ball: dof1 -> link1 -> dof2 -> link2 -> rod_x_top -> Rod
            base = jn[: -len("_dof1")]
            j2 = joints[f"{base}_dof2"]
            j3 = joints[base]
            t1, R1 = origin(j)
            t2, R2 = origin(j2)
            t3, R3 = origin(j3)
            t, R = t1 + R1 @ (t2 + R2 @ t3), R1 @ R2 @ R3
            c = j3.find("child").get("link")
            lines = [f'{indent}<body name="{c}" pos="{fmt(t)}" quat="{fmt(R_to_quat(R))}">',
                     f'{indent}  <joint name="{base}" type="ball" damping="0.0005" armature="1e-6"/>']
        else:
            c = j.find("child").get("link")
            t, R = origin(j)
            lines = [f'{indent}<body name="{c}" pos="{fmt(t)}" quat="{fmt(R_to_quat(R))}">']
            ax = [float(x) for x in j.find("axis").get("xyz").split()]
            lim = j.find("limit")
            dyn = j.find("dynamics")
            if jn.startswith(PASSIVE):
                lines.append(f'{indent}  <joint name="{jn}" axis="{fmt(ax)}" range="{lim.get("lower")} {lim.get("upper")}" damping="0.01"/>')
            else:
                arm = SIM_PARAMS[actuator_group(jn)]["armature"]
                lines.append(f'{indent}  <joint name="{jn}" axis="{fmt(ax)}" range="{lim.get("lower")} {lim.get("upper")}" '
                             f'damping="{dyn.get("damping", "0")}" frictionloss="{dyn.get("friction", "0")}" armature="{arm}"/>')
        lines += link_xml(c, indent + "  ")
        for jj in children.get(c, []):
            lines += body_xml(jj, indent + "  ")
        lines.append(f"{indent}</body>")
        return lines

    (torso_joint,) = children["base_link"]
    assert torso_joint.get("type") == "fixed"
    torso = torso_joint.find("child").get("link")

    sp = SIM_PARAMS
    # MJX variant: robot geoms collide with the floor only (contype 2 / floor conaffinity 2) plus the explicit
    # leg-vs-leg pairs below - MJX tests every candidate pair each step, so all-pairs self-collision is too slow.
    ct, ca, ca_floor = (2, 1, 2) if mjx else (1, 1, 1)
    leg_pairs = [(f"{a}_L", f"{b}_R") for a, b in (("sole", "sole"), ("sole", "shank_low"), ("shank_low", "sole"),
                 ("shank_low", "shank_low"), ("ankle_b_act", "ankle_b_act"), ("ankle_a_act", "ankle_a_act"),
                 ("knee_act", "knee_act"), ("thigh_plate", "thigh_plate"))] if mjx else []
    xml = [
        '<?xml version="1.0"?>',
        "<!-- Genos-Q rev E - GENERATED by sim/build_mjcf.py from sim/urdf/genos_q.urdf (SolidCraft export of cad/genos_q.sc). Do not edit by hand. -->",
        '<mujoco model="genos_q">',
        '  <compiler angle="radian" meshdir="urdf" inertiafromgeom="false" autolimits="true"/>',
        f'  <option timestep="{sp["timestep"]}" integrator="implicitfast"/>',
        '  <visual><global offwidth="1600" offheight="1200"/><headlight ambient="0.35 0.35 0.35"/></visual>',
        "  <default>",
        '    <geom solref="0.004 1" solimp="0.9 0.95 0.001"/>',
        '    <equality solref="0.004 1" solimp="0.99 0.999 0.0005"/>',
        '    <default class="visual"><geom type="mesh" contype="0" conaffinity="0" group="2" density="0"/></default>',
        f'    <default class="collision"><geom contype="{ct}" conaffinity="{ca}" group="3" rgba="0.2 0.6 1 0.25"/></default>',
        f'    <default class="foot"><geom contype="{ct}" conaffinity="{ca}" group="3" friction="{sp["foot_friction"]} 0.01 0.001" condim="3" rgba="1 0.35 0.1 0.4"/></default>',
        "  </default>",
        "  <asset>",
        *[f'    <mesh name="{Path(m).stem}" file="{m}"/>' for m in meshes],
        '    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.84 0.88" rgb2="0.74 0.77 0.82" width="512" height="512"/>',
        '    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.05"/>',
        "  </asset>",
        "  <worldbody>",
        '    <light pos="0.5 -0.6 1.6" dir="-0.3 0.4 -1" diffuse="0.9 0.9 0.9"/>',
        f'    <geom name="floor" type="plane" size="3 3 0.05" material="grid" contype="1" conaffinity="{ca_floor}"/>',
        f'    <body name="{torso}" pos="0 0 0">',
        '      <freejoint name="root"/>',
        f'      <site name="imu" pos="{fmt(local(torso, np.array([0.0, 0.0, 0.445])))}" size="0.006"/>',
        *link_xml(torso, "      "),
    ]
    for j in children.get(torso, []):
        xml += body_xml(j, "      ")

    actuated = [n for n, j in joints.items() if j.get("type") == "revolute" and not n.startswith(PASSIVE)]
    acts = []
    for jn in actuated:
        g = sp[actuator_group(jn)]
        acts.append(f'    <motor name="{jn}" joint="{jn}" ctrlrange="{-g["peak"]} {g["peak"]}"/>')
    eqs = []
    for s, sd in ((1, "L"), (-1, "R")):
        for r, (y, _) in ROD.items():
            body = f"Rod{r.upper()}_{sd}"
            anchor = local(body, np.array([CRANK_X, s * y, ANKLE_Z]) / 1000)
            eqs.append(f'    <connect name="rod_{r}_bot_{sd}" body1="{body}" body2="Foot_{sd}" anchor="{fmt(anchor)}"/>')

    xml += ["    </body>", "  </worldbody>",
            "  <contact>",
            *[f'    <exclude body1="{a}_{s}" body2="{b}_{s}"/>' for s in "LR"
              for a, b in (("Shank", "Foot"), ("Shank", "Cross"), ("Thigh", "Foot"), ("Thigh", "Cross"), ("Hip", "Thigh"))],
            *[f'    <pair geom1="{a}" geom2="{b}"/>' for a, b in leg_pairs],
            "  </contact>",
            "  <equality>", *eqs, "  </equality>",
            *(["  <keyframe>", *keys, "  </keyframe>"] if keys else []),
            "  <actuator>", *acts, "  </actuator>", "  <sensor>",
            '    <framequat name="imu_quat" objtype="site" objname="imu"/>',
            '    <gyro name="imu_gyro" site="imu"/>',
            '    <accelerometer name="imu_acc" site="imu"/>',
            '    <velocimeter name="torso_vel" site="imu"/>',
            *[f'    <touch name="{g[1]}_touch" site="{g[1]}_touch"/>' for g in collision_geoms() if "pad" in g[1]],
            *[f'    <jointpos name="{jn}_pos" joint="{jn}"/>' for jn in actuated],
            *[f'    <jointvel name="{jn}_vel" joint="{jn}"/>' for jn in actuated],
            *[f'    <jointpos name="{p}_{s}_pos" joint="{p}_{s}"/>' for s in "LR" for p in PASSIVE]]
    xml += ["  </sensor>", "</mujoco>", ""]
    return "\n".join(xml)


def pitch_sign(m, d, joint):
    """+1 if the joint axis points along world +Y at the current pose, else -1."""
    return 1.0 if d.xaxis[m.joint(joint).id][1] > 0 else -1.0


def make_keys() -> list[str]:
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(OUT))
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    A = Ankle(m)
    pads = [m.geom(f"{p}_pad_{s}").id for p in ("heel", "toe") for s in "LR"]
    keys = []
    for kname, (h, k, a) in POSES.items():
        q = m.qpos0.copy()
        for s in "LR":
            sg = {j: pitch_sign(m, d, f"{j}_{s}") for j in ("hip_pitch", "knee", "ankle_pitch")}
            # feet flat: signed pitch angles about world +Y sum to zero
            ap = -(sg["hip_pitch"] * math.radians(h) + sg["knee"] * math.radians(k)) / sg["ankle_pitch"]
            q[m.jnt_qposadr[m.joint(f"hip_pitch_{s}").id]] = math.radians(h)
            q[m.jnt_qposadr[m.joint(f"knee_{s}").id]] = math.radians(k)
            for jn, v in ARMS_HOME.items():
                q[m.jnt_qposadr[m.joint(f"{jn}_{s}").id]] = math.radians(v) * (side_sign(f"x_{s}") if jn == "shoulder_roll" else 1)
            sol = A.ik(s, ap, 0.0, q)
            q = A.d.qpos.copy()
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        low = min(d.geom_xpos[g][2] - np.abs(d.geom_xmat[g].reshape(3, 3)[2]) @ m.geom_size[g] for g in pads)
        q[2] -= low
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        assert A.residual(d) < 1e-7, f"{kname}: ankle loop open by {A.residual(d)} m"
        keys.append(f'    <key name="{kname}" qpos="{fmt(q)}"/>')
    return keys


if __name__ == "__main__":
    OUT.write_text(build())
    keys = make_keys()
    OUT.write_text(build(keys))
    OUT_MJX.write_text(build(keys, mjx=True))
    print(f"wrote {OUT.relative_to(HERE.parent)} and {OUT_MJX.relative_to(HERE.parent)}")
