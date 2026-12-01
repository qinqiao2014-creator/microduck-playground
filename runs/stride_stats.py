"""Measure stride length and step height from a walking checkpoint."""
import argparse, json
from dataclasses import asdict
from pathlib import Path
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

TASK = "Mjlab-Running-Flat-MicroDuck"
LIFT_EPS = 0.004


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--vx", type=float, default=0.25)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    configure_torch_backends()
    cfg = load_env_cfg(TASK, play=True)
    agent_cfg = load_rl_cfg(TASK)
    cfg.scene.num_envs = 1
    cfg.seed = args.seed
    c = cfg.commands["twist"]
    c.ranges.lin_vel_x = (args.vx, args.vx)
    c.ranges.lin_vel_y = (0.0, 0.0)
    c.ranges.ang_vel_z = (0.0, 0.0)
    c.rel_standing_envs = 0.0
    c.rel_heading_envs = 0.0
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = load_runner_cls(TASK)(env, asdict(agent_cfg), device=args.device)
    runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=args.device)
    policy = runner.get_inference_policy(device=args.device)

    obs, _ = env.reset()
    robot = env.unwrapped.scene["robot"]
    sn = list(robot.site_names)
    li, ri = sn.index("left_foot"), sn.index("right_foot")
    fps = int(round(1.0 / env.unwrapped.step_dt))
    n = int(round(args.seconds * fps))

    hist = {"lz": [], "rz": [], "lxy": [], "rxy": [], "root": [], "yaw": []}
    for _ in range(n):
        with torch.no_grad():
            a = policy(obs)
        obs, *_ = env.step(a)
        sp = robot.data.site_pos_w[0]
        hist["lz"].append(float(sp[li, 2]))
        hist["rz"].append(float(sp[ri, 2]))
        hist["lxy"].append((float(sp[li, 0]), float(sp[li, 1])))
        hist["rxy"].append((float(sp[ri, 0]), float(sp[ri, 1])))
        hist["root"].append(tuple(float(v) for v in robot.data.root_link_pos_w[0]))
        hist["yaw"].append(float(robot.data.root_link_quat_w[0, 3]))

    skip = n // 5
    out = {}
    for tag, zk, xy, xyk in (("left", "lz", "lxy", "lxy"), ("right", "rz", "rxy", "rxy")):
        z = hist[zk][skip:]
        base = min(z)
        lifted = [v > base + LIFT_EPS for v in z]
        lands = []
        prev = False
        for i, up in enumerate(lifted):
            if prev and not up:
                lands.append((i + skip, hist[xy][i + skip]))
            prev = up
        strides = []
        for (i0, p0), (i1, p1) in zip(lands[:-1], lands[1:]):
            strides.append(((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2) ** 0.5)
        lifts = []
        cur = []
        for i, up in enumerate(lifted):
            if up:
                cur.append(z[i] - base)
            elif cur:
                lifts.append(max(cur)); cur = []
        out[tag] = {
            "landings": len(lands),
            "mean_stride_mm": round(1000 * (sum(strides) / len(strides)), 1) if strides else None,
            "mean_step_lift_mm": round(1000 * (sum(lifts) / len(lifts)), 1) if lifts else None,
            "max_lift_mm": round(1000 * max((v - base) for v in z), 1),
            "steps_per_sec": round(len(lands) / (len(z) / fps), 2),
        }
    # total travel
    r0, r1 = hist["root"][skip], hist["root"][-1]
    travel = ((r1[0] - r0[0]) ** 2 + (r1[1] - r0[1]) ** 2) ** 0.5
    out["travel_mm"] = round(1000 * travel, 1)
    out["mean_speed_mps"] = round(travel / (len(hist["root"][skip:]) / fps), 4)
    out["checkpoint"] = Path(args.checkpoint).name
    print(json.dumps(out, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
