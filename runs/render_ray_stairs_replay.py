"""Render one or two captured ray stair rollouts at real speed."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

import run_ray_stairs as route
import train_own_stair as stair


def label(trace, index):
    phase = int(trace["phase"][index])
    level = int(trace["target"][index]) + 1
    hold = float(trace["hold_steps"][index]) * trace["dt"]
    if index == len(trace["qpos"]) - 1:
        if trace["passed"]:
            return "完成两级并继续走"
        if trace["fell"]:
            return "摔倒 · 回合结束"
        return f"回合结束 · 站稳 {trace['stood']} 级"
    if phase == 4:
        return "测脚尖余量 · 减速定位"
    if phase == 3:
        if "exit_policy" in trace and trace["exit_policy"] is None:
            return "射线确认平台 · 原平地步态"
        if "platform_walk" in trace and bool(trace["platform_walk"][index]):
            return "已过台阶边缘 · 原平地步态"
        return "到达平台 · 恢复走路"
    if hold > 0:
        return f"第 {level} 级 · 双脚承重 {hold:.2f} 秒"
    if phase in (1, 2):
        return f"尝试第 {level} 级"
    return "射线发现台阶" if math.isfinite(float(trace["toe_gap"][index])) else "平地走近 · 射线扫描"


def show_scan(scene, hits):
    for sample in hits.numpy().astype(np.float64):
        hit, distance = sample[:3], sample[3]
        if not math.isfinite(distance) or scene.ngeom >= scene.maxgeom:
            continue
        origin = hit + np.array([0., 0., distance])
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                            np.eye(3).flatten(), np.array([.06, .72, .67, .8], dtype=np.float32))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, .00065, origin, hit)
        scene.ngeom += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, nargs="+")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--title", help="Heading displayed above the replay.")
    args = parser.parse_args()
    if len(args.capture) > 2:
        parser.error("Pass one replay or two replays to compare.")
    traces = [torch.load(p, weights_only=True, map_location="cpu") for p in args.capture]
    first = traces[0]
    if any(tuple(t[k] for k in ("steps", "riser", "dt")) !=
           tuple(first[k] for k in ("steps", "riser", "dt")) for t in traces):
        parser.error("Compare replays with the same geometry and control rate.")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to encode the replay.")
    stair.configure_torch_backends()
    torch.set_num_threads(1)
    cfg = SimpleNamespace(seed=733, envs=1, riser=first["riser"], steps=first["steps"],
                          walking_rewards=True, lr=2e-5, save_every=5, iters=5, speed=.13,
                          brake_distance=.035, exit_accel=0., seconds=10., legacy_approach=False,
                          out=Path("logs/rsl_rl/own_stair/_render_ray_route"))
    env, _ = stair.build(cfg, configure_env=lambda c: route.configure(c, cfg))
    model = env.unwrapped.sim.mj_model
    trunk_id = model.body("robot/trunk_base").id
    data = mujoco.MjData(model)
    for level in range(1, first["steps"] + 1):
        geom = model.geom(f"terrain_{level}").id
        model.geom_matid[geom] = -1
        model.geom_rgba[geom] = (.93, .45, .12, 1) if level % 2 else (.17, .54, .73, 1)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.azimuth = 81
    cam.elevation = -16
    cam.distance = .82
    w, h = 640, 410
    width, height = w * len(traces), 532
    model.vis.global_.offwidth = w
    model.vis.global_.offheight = h
    model.vis.global_.fovy = 34
    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 19)
    bold = ImageFont.truetype(r"C:\Windows\Fonts\msyhbd.ttc", 23)
    args.video.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen([ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", str(1 / (2 * first["dt"])), "-i", "pipe:0", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.video)], stdin=subprocess.PIPE)
    try:
        with mujoco.Renderer(model, width=w, height=h) as renderer:
            limit = max(len(trace["qpos"]) for trace in traces)
            for frame in range(0, limit + round(.4 / first["dt"]), 2):
                image = Image.new("RGB", (width, height), "#edf3ef")
                draw = ImageDraw.Draw(image)
                for col, trace in enumerate(traces):
                    i = min(frame, len(trace["qpos"]) - 1)
                    data.qpos[:] = trace["qpos"][i].numpy()
                    mujoco.mj_forward(model, data)
                    cam.lookat[:] = trace["origin"].numpy() + np.array([.215, 0., .101])
                    trunk_x = data.xpos[trunk_id, 0]
                    cam.lookat[0] = max(cam.lookat[0], trunk_x - .15)
                    cam.lookat[2] += max(0., data.xpos[trunk_id, 2] - float(trace["qpos"][0, 2]))
                    renderer.update_scene(data, camera=cam)
                    phase = int(trace["phase"][i])
                    if "scan_hits" in trace and phase in (0, 2, 4):
                        show_scan(renderer.scene, trace["scan_hits"][i])
                    x = col * w
                    image.paste(Image.fromarray(renderer.render().copy()), (x, 42))
                    title = args.title or ("改后 · 按脚尖距离定位" if trace["position_before_step"] else "改前 · 按躯干距离切换")
                    draw.text((x + 15, 5), title, font=bold, fill="#173c36")
                    draw.text((x + 15, 457), label(trace, i), font=bold, fill="#173c36")
                    gap = float(trace["toe_gap"][i])
                    distance = f"{gap*1000:.0f} mm" if math.isfinite(gap) else "尚未读到"
                    speed = float(trace["speed"][i])
                    if phase == 3 and "top_distance" in trace:
                        top_mm = max(0, round(1000 * float(trace["top_distance"][i])))
                        footer = f"平台上前进 {top_mm} mm  ·  身体速度 {speed:.2f} m/s"
                    elif phase in (0, 4):
                        footer = f"脚尖到第一级 {distance}  ·  身体速度 {speed:.2f} m/s"
                    else:
                        footer = f"身体速度 {speed:.2f} m/s"
                    draw.text((x + 15, 496), footer, font=font, fill="#49665d")
                    draw.text((x + 545, 5), f"{first['riser']*1000:.0f} mm", font=font, fill="#49665d")
                if len(traces) == 2:
                    draw.line((w - 1, 0, w - 1, height), fill="#acbdb4", width=2)
                process.stdin.write(image.tobytes())
    finally:
        process.stdin.close()
        result = process.wait()
        env.close()
    if result:
        raise RuntimeError(f"ffmpeg exited with {result}")
    print(args.video.resolve(), flush=True)


if __name__ == "__main__":
    main()
