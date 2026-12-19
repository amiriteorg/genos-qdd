#!/usr/bin/env python3
"""Build the sim-ready MuJoCo model of Genos-Q rev B from the SolidCraft URDF export.

    python sim/build_mjcf.py        ->  sim/genos_q.xml  (robot + floor scene)

What comes from CAD (sim/urdf/genos_q.urdf, exported by SolidCraft from cad/genos_q.sc):
  link frames, joint axes/limits, effort/velocity/damping/friction, per-link mass,
  COM and full inertia tensor (from the real geometry and per-material densities),
  visual meshes.
What this script adds (sim-only modelling choices, all listed in SIM_PARAMS below):
  floating base, floor, primitive collision geoms, torque actuators, reflected rotor
  inertia (armature), IMU + foot-touch sensors, keyframes, and the ankle linkage closure.

Ankle linkage. The ankle RS00 sits on the shank 62 mm below the knee and drives the foot
through a crank + pushrod parallelogram (25 mm crank, 25 mm foot lever, 63 mm rod), so the
foot angle equals the motor angle exactly (checked in CAD to 1e-6 deg over -60..+50 deg).
URDF is a tree, so SolidCraft cuts the loop at the rod's top pin. Here the crank and rod keep
their own bodies (correct mass and visuals) and two joint equalities per leg close the loop
(crank = ankle, rod-in-foot = -ankle). The ankle motor torque is applied at `ankle_*` (1:1).

The collision primitives are given in WORLD coordinates of the CAD build pose
(all joints at 0, soles on z = 0) and converted to each body's frame here, so they
can be checked against the CAD numbers directly.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
URDF = HERE / "urdf" / "genos_q.urdf"
OUT = HERE / "genos_q.xml"

# ---- sim-only parameters (sources in sim/README.md; TBD = needs bench data) ----
VBUS_NOM = 29.6  # V, 8S nominal
SIM_PARAMS = {
    # RobStride 00 (2026 rev): 17/6 N m peak/rated, 315 rpm no-load @48 V, ~1e-3 kg m^2 reflected rotor inertia
    "rs00": {"joints": ("hip_pitch", "knee", "ankle"), "armature": 1.0e-3, "peak": 17.0, "rated": 6.0,
             "vmax": 33.0 * VBUS_NOM / 48.0},
    # Steadywin GIM4310-10 hip roll: 5.6-8 N m stall (driver dependent, 6 used), 1.6-2.1 rated, ~28 rad/s on 8S
    "gim4310": {"joints": ("hip_roll",), "armature": 3.0e-4,  # TBD: estimate, not published
                "peak": 6.0, "rated": 1.8, "vmax": 28.0},
    # Dynamixel XC330-T288 on the 11 V buck rail: 1.0 N m stall @12 V, 71 rpm no-load
    "xc330": {"joints": ("shoulder_pitch", "shoulder_roll", "elbow"), "armature": 4.0e-4,  # TBD: estimate (288:1)
              "peak": 1.0, "rated": 0.3, "vmax": 6.8},
    "foot_friction": 1.0,          # TPU 95A pad on a hard floor
    "timestep": 0.002,
}
PASSIVE = ("ankle_motor", "rod_bot")   # loop joints, set by the equality constraints
THIGH, SHANK = 0.125, 0.125  # m, hip-pitch->knee and knee->ankle axis distances (CAD)
ARMS_HOME = {"shoulder_pitch": 0.0, "shoulder_roll": 8.0, "elbow": -20.0}  # deg; +roll = abduction, mirrored on R
# Keyframes, degrees, both legs; feet flat (hip + knee + ankle = 0); the base drops so soles sit on z = 0.
POSES = {"home": (0, 0, 0), "stand": (-20, 40, -20), "crouch": (-50, 100, -50)}


def actuator_group(joint: str) -> str | None:
    base = joint.rsplit("_", 1)[0]
    for g in ("rs00", "gim4310", "xc330"):
        if base in SIM_PARAMS[g]["joints"]:
            return g
    return None


# Collision primitives at the CAD build pose, mm, world frame. (body, name, type, centre, half-size | (r, half-len), axis)
def collision_geoms() -> list[tuple]:
    g = [("Torso", "chest_box", "box", (2, 0, 413.5), (50, 70, 38.5), None),
         ("Torso", "head_box", "box", (4, 0, 478.5), (31, 34, 21.5), None)]
    for s, sd in ((1, "L"), (-1, "R")):
        g += [
            ("Torso", f"roll_act_{sd}", "cylinder", (1, s * 62, 345), (26.5, 18.0), "x"),
            (f"Hip_{sd}", f"hip_act_{sd}", "cylinder", (0, s * 62.5, 288), (28.5, 26.0), "y"),
            (f"Thigh_{sd}", f"knee_act_{sd}", "cylinder", (0, s * 64.0, 163), (28.5, 26.0), "y"),
            (f"Thigh_{sd}", f"thigh_plate_{sd}", "box", (0, s * 91.5, 223.5), (23, 1.5, 85.5), None),
            (f"Shank_{sd}", f"ankle_act_{sd}", "cylinder", (0, s * 61.0, 101), (28.5, 25.5), "y"),
            (f"Shank_{sd}", f"shank_plates_{sd}", "box", (0, s * 60.5, 62), (16, 28, 30), None),
            (f"Foot_{sd}", f"heel_pad_{sd}", "box", (-25, s * 63.5, 1.5), (20, 35, 1.5), None),
            (f"Foot_{sd}", f"toe_pad_{sd}", "box", (62.5, s * 63.5, 1.5), (22.5, 35, 1.5), None),
            (f"Foot_{sd}", f"sole_{sd}", "box", (20, s * 63.5, 5), (65, 35, 2), None),
            (f"Shoulder_{sd}", f"shoulder_cap_{sd}", "box", (0, s * 99.5, 451), (15, 27.5, 5), None),
            (f"UpperArm_{sd}", f"upper_arm_{sd}", "box", (0, s * 114, 392), (19, 11, 54), None),
            (f"Forearm_{sd}", f"hand_{sd}", "box", (0, s * 120.5, 280), (12, 12.5, 18), None),
        ]
    return g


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


def build() -> str:
    robot = ET.parse(URDF).getroot()
    links = {l.get("name"): l for l in robot.findall("link")}
    joints = robot.findall("joint")
    children: dict[str, list] = {}
    for j in joints:
        children.setdefault(j.find("parent").get("link"), []).append(j)

    # world pose of every link at q = 0 (base_link at the world origin) and joint axes in world
    world = {"base_link": (np.zeros(3), np.eye(3))}
    axis_w = {}
    order = ["base_link"]
    for name in order:
        for j in children.get(name, []):
            p, R = world[name]
            t, Rj = origin(j)
            c = j.find("child").get("link")
            world[c] = (p + R @ t, R @ Rj)
            if j.find("axis") is not None:
                axis_w[j.get("name")] = world[c][1] @ np.array([float(x) for x in j.find("axis").get("xyz").split()])
            order.append(c)

    # loop closure: crank turns with the foot (relative to the shank); the rod keeps its shank-relative
    # orientation, i.e. turns by -ankle relative to the foot. Signs from the world joint axes.
    ratio = {}
    for sd in ("L", "R"):
        a = axis_w[f"ankle_{sd}"]
        ratio[f"ankle_motor_{sd}"] = float(np.sign(a @ axis_w[f"ankle_motor_{sd}"]))
        ratio[f"rod_bot_{sd}"] = float(-np.sign(a @ axis_w[f"rod_bot_{sd}"]))

    coll: dict[str, list] = {}
    for body, gname, gtype, c, size, axis in collision_geoms():
        coll.setdefault(body, []).append((gname, gtype, np.array(c) / 1000, np.array(size) / 1000, axis))

    def geom_xml(body, indent):
        out = []
        p_b, R_b = world[body]
        for gname, gtype, c, size, axis in coll.get(body, []):
            pos = R_b.T @ (c - p_b)
            Rw = {None: np.eye(3), "y": rpy_to_R(-math.pi / 2, 0, 0), "x": rpy_to_R(0, math.pi / 2, 0)}[axis]
            quat = R_to_quat(R_b.T @ Rw)
            cls = "foot" if ("pad" in gname or "sole" in gname) else "collision"
            out.append(f'{indent}<geom name="{gname}" class="{cls}" type="{gtype}" size="{fmt(size)}" pos="{fmt(pos)}" quat="{fmt(quat)}"/>')
            if "pad" in gname:  # touch sensor zone: the pad grown 1 mm
                out.append(f'{indent}<site name="{gname}_touch" type="box" size="{fmt(size + 0.001)}" pos="{fmt(pos)}" quat="{fmt(quat)}" group="4"/>')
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

    qorder = []  # hinge joints in qpos order (depth-first, as MuJoCo numbers them)

    def body_xml(j, indent):
        c = j.find("child").get("link")
        t, R = origin(j)
        lines = [f'{indent}<body name="{c}" pos="{fmt(t)}" quat="{fmt(R_to_quat(R))}">']
        if j.get("type") == "revolute":
            jn = j.get("name")
            qorder.append(jn)
            ax = [float(x) for x in j.find("axis").get("xyz").split()]
            lim = j.find("limit")
            dyn = j.find("dynamics")
            if jn.startswith(PASSIVE):
                lines.append(f'{indent}  <joint name="{jn}" axis="{fmt(ax)}" limited="false" damping="0.002"/>')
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
    xml = [
        '<?xml version="1.0"?>',
        "<!-- Genos-Q rev B - GENERATED by sim/build_mjcf.py from sim/urdf/genos_q.urdf (SolidCraft export of cad/genos_q.sc). Do not edit by hand. -->",
        '<mujoco model="genos_q">',
        '  <compiler angle="radian" meshdir="urdf" inertiafromgeom="false" autolimits="true"/>',
        f'  <option timestep="{sp["timestep"]}" integrator="implicitfast"/>',
        '  <visual><global offwidth="1600" offheight="1200"/><headlight ambient="0.35 0.35 0.35"/></visual>',
        "  <default>",
        '    <geom solref="0.004 1" solimp="0.9 0.95 0.001"/>',
        '    <default class="visual"><geom type="mesh" contype="0" conaffinity="0" group="2" density="0"/></default>',
        '    <default class="collision"><geom contype="1" conaffinity="1" group="3" rgba="0.2 0.6 1 0.25"/></default>',
        f'    <default class="foot"><geom contype="1" conaffinity="1" group="3" friction="{sp["foot_friction"]} 0.01 0.001" condim="3" rgba="1 0.35 0.1 0.4"/></default>',
        "  </default>",
        "  <asset>",
        *[f'    <mesh name="{Path(m).stem}" file="{m}"/>' for m in meshes],
        '    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.84 0.88" rgb2="0.74 0.77 0.82" width="512" height="512"/>',
        '    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.05"/>',
        "  </asset>",
        "  <worldbody>",
        '    <light pos="0.5 -0.6 1.6" dir="-0.3 0.4 -1" diffuse="0.9 0.9 0.9"/>',
        '    <geom name="floor" type="plane" size="3 3 0.05" material="grid" contype="1" conaffinity="1"/>',
        f'    <body name="{torso}" pos="0 0 0">',
        '      <freejoint name="root"/>',
        '      <site name="imu" pos="0 0 0.42" size="0.006"/>',
        *link_xml(torso, "      "),
    ]
    for j in children.get(torso, []):
        xml += body_xml(j, "      ")

    actuated = [j.get("name") for j in joints if j.get("type") == "revolute" and not j.get("name").startswith(PASSIVE)]
    acts = []
    for jn in actuated:
        g = sp[actuator_group(jn)]
        acts.append(f'    <motor name="{jn}" joint="{jn}" ctrlrange="{-g["peak"]} {g["peak"]}"/>')
    eqs = [f'    <joint name="close_{jn}" joint1="{jn}" joint2="ankle_{jn[-1]}" polycoef="0 {ratio[jn]:g} 0 0 0"/>'
           for jn in sorted(ratio)]

    keys = []
    for kname, (h, k, a) in POSES.items():
        hr, kr = math.radians(h), math.radians(k)
        drop = THIGH * (1 - math.cos(hr)) + SHANK * (1 - math.cos(hr + kr))
        q = {"hip_pitch": h, "knee": k, "ankle": a, "hip_roll": 0, **ARMS_HOME}
        vals = []
        for jn in qorder:
            base = jn.rsplit("_", 1)[0]
            if jn.startswith(PASSIVE):
                v = ratio[jn] * a
            else:
                v = q[base] * (side_sign(jn) if base == "shoulder_roll" else 1)
            vals.append(math.radians(v))
        keys.append(f'    <key name="{kname}" qpos="0 0 {-drop:.6f} 1 0 0 0 {fmt(vals)}"/>')

    xml += ["    </body>", "  </worldbody>",
            "  <contact>",
            *[f'    <exclude body1="{a}_{s}" body2="{b}_{s}"/>' for s in "LR"
              for a, b in (("Shank", "Rod"), ("Crank", "Foot"), ("Crank", "Rod"), ("Thigh", "Crank"), ("Thigh", "Foot"))],
            "  </contact>",
            "  <equality>", *eqs, "  </equality>",
            "  <keyframe>", *keys, "  </keyframe>",
            "  <actuator>", *acts, "  </actuator>", "  <sensor>",
            '    <framequat name="imu_quat" objtype="site" objname="imu"/>',
            '    <gyro name="imu_gyro" site="imu"/>',
            '    <accelerometer name="imu_acc" site="imu"/>',
            *[f'    <touch name="{g[1]}_touch" site="{g[1]}_touch"/>' for g in collision_geoms() if "pad" in g[1]],
            *[f'    <jointpos name="{jn}_pos" joint="{jn}"/>' for jn in actuated],
            *[f'    <jointvel name="{jn}_vel" joint="{jn}"/>' for jn in actuated]]
    xml += ["  </sensor>", "</mujoco>", ""]
    return "\n".join(xml)


if __name__ == "__main__":
    OUT.write_text(build())
    print(f"wrote {OUT.relative_to(HERE.parent)}")
