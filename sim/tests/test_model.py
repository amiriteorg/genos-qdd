"""Fast structural checks on the exported rev E model (MJCF, MJX variant and URDF)."""
import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

import validate

SIM = validate.HERE
MJX = SIM / "genos_q_mjx.xml"


def test_mass_matches_cad_export(robot):
    urdf_mass, _ = validate.urdf_mass_and_limits()
    total = float(robot.m.body_mass.sum())
    assert total == pytest.approx(urdf_mass, abs=1e-6)
    assert 5.5 < total <= 6.3  # rev D budget (accepted)


def test_mjx_variant_matches_main_model(robot):
    mx = mujoco.MjModel.from_xml_path(str(MJX))
    assert float(mx.body_mass.sum()) == pytest.approx(float(robot.m.body_mass.sum()), abs=1e-6)
    assert mx.nu == robot.m.nu and mx.nq == robot.m.nq
    assert [mx.actuator(i).name for i in range(mx.nu)] == robot.names


def test_actuator_mix(robot):
    groups = {g: robot.group.count(g) for g in ("rs00", "el05", "sts3250", "sts3215")}
    assert robot.m.nu == 21
    assert groups == {"rs00": 4, "el05": 6, "sts3250": 2, "sts3215": 9}


def test_joint_limits_match_urdf(robot):
    _, lims = validate.urdf_mass_and_limits()
    names = robot.names + [f"{p}_{s}" for s in "LR" for p in ("ankle_pitch", "ankle_roll")]
    for n in names:
        assert np.allclose(robot.m.jnt_range[robot.m.joint(n).id], lims[n]), n


def test_urdf_meshes_exist():
    urdf = SIM / "urdf" / "genos_q.urdf"
    meshes = {m.get("filename") for m in ET.parse(urdf).getroot().iter("mesh")}
    assert meshes
    missing = [f for f in meshes if not (urdf.parent / f).is_file()]
    assert not missing, missing


@pytest.mark.parametrize("key", ["home", "stand", "crouch"])
def test_keyframes_valid(robot, key):
    m, d = robot.m, robot.d
    robot.key(key)
    assert np.all(np.isfinite(d.qpos))
    q = np.linalg.norm(d.qpos[3:7])
    assert q == pytest.approx(1.0, abs=1e-9)
    for j in range(m.njnt):
        if m.jnt_limited[j] and m.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            lo, hi = m.jnt_range[j]
            assert lo - 1e-6 <= d.qpos[m.jnt_qposadr[j]] <= hi + 1e-6, m.joint(j).name
    assert robot.ankle.residual(d) < 2e-4  # closed ankle loops start closed


def test_stand_keyframe_feet_on_floor(robot):
    robot.key("stand")
    mujoco.mj_forward(robot.m, robot.d)
    foot_z = [robot.d.geom_xpos[g][2] for g in robot.pad_geoms]
    assert min(foot_z) < 0.02 and robot.d.subtree_com[robot.torso][2] > 0.25


def test_sensors_present(robot):
    m = robot.m
    names = {m.sensor(i).name for i in range(m.nsensor)}
    for n in ("imu_quat", "imu_gyro", "imu_acc", "torso_vel",
              "heel_pad_L_touch", "toe_pad_L_touch", "heel_pad_R_touch", "toe_pad_R_touch"):
        assert n in names
    assert all(f"{a}_pos" in names for a in robot.names)


@pytest.mark.parametrize("cam,fovy", [("head_depth", 58.0), ("head_rgb", 54.0)])
def test_head_cameras(robot, cam, fovy):
    m = robot.m
    c = m.camera(cam).id
    assert m.cam_fovy[c] == pytest.approx(fovy)
    assert tuple(m.cam_resolution[c]) == (640, 480)
    assert m.body(m.cam_bodyid[c]).name == "Head"
    robot.key("stand")
    fwd = -robot.d.cam_xmat[c].reshape(3, 3)[:, 2]
    assert fwd[0] > 0.99  # looks along +X (forward) at the neutral head pose


def test_camera_sees_floor_when_looking_down(robot):
    v0 = validate.camera_view(robot, "head_depth", nx=12, ny=9)
    v30 = validate.camera_view(robot, "head_depth", nx=12, ny=9, head_pitch=30)
    assert v0["self"] == 0.0 and v30["self"] == 0.0
    assert 0.5 < v30["centre"] < 2.0


@pytest.mark.parametrize("pitch,roll", [(0, 0), (-45, 0), (45, 0), (0, 25), (0, -25), (-30, 15)])
@pytest.mark.parametrize("side", "LR")
def test_ankle_ik_fk_roundtrip(robot, side, pitch, roll):
    p, r = math.radians(pitch), math.radians(roll)
    sol = robot.ankle.ik(side, p, r)
    a, b = sol[f"ankle_a_{side}"], sol[f"ankle_b_{side}"]
    assert np.isfinite([a, b]).all()
    pf, rf = validate.ankle_fk(robot, side, a, b)
    assert math.degrees(abs(pf - p)) < 1e-3 and math.degrees(abs(rf - r)) < 1e-3


def test_ankle_matches_cad_loop_solve(robot):
    for (a, b), (p_cad, r_cad) in validate.CAD_ANKLE:
        p, r = np.degrees(validate.ankle_fk(robot, "L", math.radians(a), math.radians(b)))
        assert abs(p - p_cad) < 0.05 and abs(r - r_cad) < 0.05


def test_passive_stand_settles(robot):
    """PD hold of the stand pose for 2 s on the nominal pack: stays up, small tilt."""
    robot.key("stand")
    tgt = robot.d.qpos[robot.qadr].copy()
    for _ in range(int(2.0 / robot.m.opt.timestep)):
        robot.step(tgt)
    z_axis = robot.d.xmat[robot.torso].reshape(3, 3)[:, 2]
    assert math.degrees(math.acos(min(1.0, z_axis[2]))) < 5.0
    assert robot.d.subtree_com[robot.torso][2] > 0.25
