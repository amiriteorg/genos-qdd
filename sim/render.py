#!/usr/bin/env python3
"""Render Genos-Q rev E sim stills to cad/renders/: stand, single-foot stance, turn on one foot, jump apex (XGT 36 V),
and what the head RGB camera sees with the head pitched 30 deg down.

    python sim/render.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "cad" / "renders"
sys.path.insert(0, str(HERE))
import validate as V  # noqa: E402

W, H = 1280, 960


def shoot(m, d, name, azimuth=155.0, elevation=-8.0, distance=1.0, lookat=None, camera=None):
    r = mujoco.Renderer(m, H, W)
    cam = camera if camera is not None else mujoco.MjvCamera()
    if camera is None:
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
        cam.lookat[:] = d.subtree_com[m.body("Torso").id] if lookat is None else lookat
        cam.lookat[2] = max(cam.lookat[2], 0.28)
    r.update_scene(d, cam)
    img = r.render()
    r.close()
    path = OUT / f"genos_q_revE_sim_{name}.png"
    try:
        from PIL import Image
        Image.fromarray(img).save(path)
    except ImportError:  # minimal PNG writer, no Pillow needed
        import struct, zlib
        raw = b"".join(b"\x00" + img[y].tobytes() for y in range(img.shape[0]))
        def chunk(t, data):
            return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xFFFFFFFF)
        png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
        path.write_bytes(png)
    print("wrote", path.relative_to(HERE.parent))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R = V.Robot()
    tgt = R.key("stand")
    for _ in range(500):
        R.step(tgt)
    shoot(R.m, R.d, "stand")
    d_cam = mujoco.MjData(R.m)
    mujoco.mj_copyData(d_cam, R.m, R.d)
    d_cam.qpos[R.jq("head_pitch")] = np.radians(30.0)
    mujoco.mj_forward(R.m, d_cam)
    head_cam = mujoco.MjvCamera()
    head_cam.type, head_cam.fixedcamid = mujoco.mjtCamera.mjCAMERA_FIXED, R.m.camera("head_rgb").id
    shoot(R.m, d_cam, "head_camera_view", camera=head_cam)

    snaps = {}

    def grab(tag, when):
        def f(rob, t, *_):
            if tag not in snaps and t >= when:
                snaps[tag] = (rob.m, mujoco.MjData(rob.m))
                mujoco.mj_copyData(snaps[tag][1], rob.m, rob.d)
        return f
    V.single_leg(0.0, on_step=lambda rob, t: grab("single_foot", 6.0)(rob, t))
    V.single_leg(30.0, on_step=lambda rob, t: grab("turn_one_foot", 10.5)(rob, t))
    best = {"c": -1.0}

    def apex(rob, phase, t):
        c = rob.lowest_pad_z()
        if phase == 1 and c > best["c"]:
            best["c"] = c
            snaps["jump_apex_XGT"] = (rob.m, mujoco.MjData(rob.m))
            mujoco.mj_copyData(snaps["jump_apex_XGT"][1], rob.m, rob.d)
    V.jump(V.VBUS_NOM, on_step=apex)
    for tag, (m, d) in snaps.items():
        mujoco.mj_forward(m, d)
        shoot(m, d, tag, distance=1.15 if tag.startswith("jump") else 1.0)


if __name__ == "__main__":
    main()
