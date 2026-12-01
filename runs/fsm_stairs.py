"""Hand-written state machine: walk -> stop -> ONE step -> stand -> ONE step.

This is the "como una persona" staircase gait the operator asked for:

    flat ground -----> walk up to the riser
                       STOP, stand still (look at the step)
                       take ONE step, plant both feet
                       STAND STILL on the tread
                       take ONE step
                       STAND STILL
                       ...

Nothing here is a new policy.  `walk` (v4), `climb` (v50) and `getup` (v9)
each keep their own job; the *timing* of the hand-over lives in this file,
where we can read privileged state (trunk x/z, ankle heights, tilt) that the
blind 61-dim policies never had to observe.

Why not one policy?  A single policy asked to do approach + climb + recover at
once spends its budget on whichever reward is easiest to farm, and the result
reads as a lunge, not as a staircase.  Splitting it also means a failed riser
costs one step, not the whole run.

  # statistics, no video
  python runs/fsm_stairs.py --walk <ckpt> --climb <ckpt> --standup <ckpt> \
      --envs 8 --episodes 6 --n-steps 4 --riser 0.006

  # one recorded run
  python runs/fsm_stairs.py ... --video fsm/fsm_a --seconds 20
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder

import duck_v8
import skill_climb_rise as sk

TASK = "Mjlab-Running-Flat-MicroDuck"

# --- terrain landmarks (env-local x, origin = centre of the flat approach) ---
EDGE = sk.EDGE            # 0.25  first riser
TREAD = sk.TREAD          # 0.07
ANKLE_REST = sk.ANKLE_REST_Z    # 0.0220  measured, not assumed
STAND_Z = sk.STAND_TRUNK_Z      # 0.112   standing trunk height on flat ground

# --- FSM thresholds -------------------------------------------------------
# The climb skill was trained spawning 40-70 mm in front of the riser
# (skill_climb_rise.SPAWN_X), so the hand-over has to land inside that window.
# Stopping further out makes it stall against the riser; the pause itself then
# drifts forward a few cm, which is why the stop happens at the far end of it.
STOP_BEFORE_STEP = 0.075
PAUSE_S = 0.60        # standstill in front of the riser: "look at the step"
HOLD_STEP_S = 0.70    # standstill on every tread: "plant both feet, stand firm"
CLIMB_TIMEOUT_S = 3.5
FALL_TILT_DEG = 50.0
UP_TILT_DEG = 25.0
SETTLE_S = 0.35
GETUP_TIMEOUT_S = 2.5

# how far above the k-th tread a body has to sit before "it is up"
FOOT_UP_TOL = 0.010       # ankle: k*riser + ANKLE_REST - tol
TRUNK_UP_TOL = 0.015      # trunk: k*riser + STAND_Z   - tol

WALK_VX = 0.10
PAUSE_VX = 0.020
CLIMB_VX = 0.10
HOLD_VX = 0.0
STAND_VX = 0.0


class Fsm:
  """One state machine per env, driven by measured state, not by the policies."""

  def __init__(self, n_steps: int, riser: float,
               pause_s: float = PAUSE_S,
               hold_s: float = HOLD_STEP_S,
               stop_before: float = STOP_BEFORE_STEP) -> None:
    self.state = "WALK"
    self.n_steps = n_steps
    self.riser = riser
    self.pause_s = pause_s
    self.hold_s = hold_s
    self.stop_before = stop_before
    self.t_in_state = 0.0
    self.t = 0.0
    self.level = 0            # how many risers finished
    self.hold = 0.0           # how long "both feet up on level+1" has held
    self.tries = 0
    self.log: list[tuple[float, str, str]] = []

  # ------------------------------------------------------------------ helpers
  def _up(self, m: dict, i: int, k: int) -> bool:
    """Has the duck actually STEPPED onto tread k (k = 1 is the first riser)?

    Height alone cannot answer this.  A standing duck reads 20-24 mm at the
    ankle and 112-124 mm at the trunk on FLAT ground, and one 6 mm riser only
    adds 6 mm -- the tolerance needed to absorb the noise is wider than the
    signal, so a pure height gate fires on the approach and the FSM declares a
    step that never happened (measured: level jumped to 1 with dx = 0.223,
    still in front of the riser).

    Body position is unambiguous: the riser face of tread k sits at
    EDGE + (k-1)*TREAD and the tread is TREAD deep, so the duck is on it once
    its centre is past the middle of that tread.  Height is kept only as a
    sanity check that it did not fold over the edge.
    """
    face_x = EDGE + (k - 1) * TREAD
    on_x = float(m["dx"][i]) > face_x + 0.5 * TREAD - 0.010
    not_folded = float(m["z"][i]) > STAND_Z + k * self.riser - 0.030
    return on_x and not_folded

  def step(self, dt: float, m: dict, i: int) -> tuple[str, float]:
    st = self.state
    self.t += dt
    self.t_in_state += dt

    def go(new: str, why: str) -> None:
      self.log.append((round(self.t, 2), st, f"{st}->{new} ({why})"))
      self.state = new
      self.t_in_state = 0.0
      self.hold = 0.0

    dx = float(m["dx"][i])
    tilt = float(m["tilt"][i])
    trunk_z = float(m["z"][i])
    # x of the riser the duck is currently facing
    riser_x = EDGE + self.level * TREAD

    fallen = tilt > FALL_TILT_DEG or trunk_z < -0.02
    if st not in ("FALLEN", "GETUP", "DONE") and fallen:
      go("FALLEN", f"fell tilt={tilt:.0f} z={trunk_z:+.3f}")

    if self.state == "WALK":
      if dx > riser_x - self.stop_before:
        go("PAUSE", f"reached the riser, stopping dx={dx:.3f} "
                    f"(gap={riser_x - dx:+.3f})")

    elif self.state == "PAUSE":
      # The walk policy stands still on vx = 0 (it was trained with a standing
      # bucket), so the "look at the step" beat is a real command, not a pause
      # in the code.
      if self.t_in_state >= self.pause_s:
        go("CLIMB", f"looked, taking ONE step to level {self.level + 1} "
                    f"dx={dx:.3f}")
      elif dx > riser_x - 0.03:
        go("CLIMB", f"drifted to the riser during the pause dx={dx:.3f}")

    elif self.state == "CLIMB":
      up = self._up(m, i, self.level + 1)
      self.hold = self.hold + dt if up else 0.0
      if self.hold >= 0.20:
        self.level += 1
        go("HOLD", f"both feet on tread {self.level} dx={dx:.3f}")
      elif self.t_in_state > CLIMB_TIMEOUT_S:
        self.tries += 1
        go("WALK", f"step {self.level + 1} timed out (#{self.tries}), "
                   f"backing off to try again")

    elif self.state == "HOLD":
      # Stand firm, then either take the next step or call it done.
      # The slip test is deliberately loose: the climb skill puts the FEET on
      # the tread while the body centre is still behind its edge, so a strict
      # dx test declared "slipped" on a perfectly good step and sent the duck
      # back down (measured: level 1 -> 0 with both ankles still up).
      if dx < riser_x - 0.10:
        # slid back off the tread we just took
        self.level = max(0, self.level - 1)
        go("WALK", f"slipped back off tread {self.level + 1}")
      elif self.level >= self.n_steps:
        go("DONE", f"all {self.level} treads climbed, standing on top")
      elif self.t_in_state >= self.hold_s:
        go("CLIMB", f"stood firm on tread {self.level}, "
                    f"going for tread {self.level + 1}")

    elif self.state == "FALLEN":
      if self.t_in_state > SETTLE_S:
        go("GETUP", "settled, hand over to the stand-up skill")

    elif self.state == "GETUP":
      if tilt < UP_TILT_DEG and trunk_z > (STAND_Z - 0.030):
        if self.level >= self.n_steps:
          go("DONE", "climbed, fell on top, stood back up")
        else:
          go("WALK", "recovered, retry")
      elif self.t_in_state > GETUP_TIMEOUT_S:
        go("DONE", "getup timeout")

    if self.state == "WALK":
      return "walk", WALK_VX
    if self.state == "PAUSE":
      # vx = 0 makes the walk skill drift BACKWARDS off the stop point
      # (measured: 0.206 -> 0.077 m during a 1.6 s pause, i.e. it walked away
      # from the riser it had just reached).  A trickle of forward command
      # holds the position and still reads as "standing still" on video.
      return "walk", PAUSE_VX
    if self.state in ("CLIMB", "HOLD"):
      # A true vx = 0 makes the climb skill let go and slide back off the
      # tread it just took; a small forward command keeps the weight over the
      # feet, which is what "stand still on the step" looks like anyway.
      return "climb", (CLIMB_VX if self.state == "CLIMB" else HOLD_VX)
    return "standup", STAND_VX


def build_env(n_envs: int, video: Path | None, args) -> tuple:
  cfg = load_env_cfg(TASK, play=True)
  agent_cfg = load_rl_cfg(TASK)
  cfg.scene.num_envs = n_envs
  cfg.seed = args.seed

  # Terrain.  `podium` (duck_v8) builds an explicit box podium whose edges sit
  # exactly at EDGE + k*TREAD, which is what the FSM thresholds are written
  # against.  The generated `stair` tile was tried first and put a hole at
  # dx = -0.04 while leaving the treads invisible past EDGE -- a blind policy
  # walks straight over it and the FSM's height criteria never fire.
  sk.apply_climb_rise(cfg, riser=args.riser, n_steps=args.n_steps,
                      terrain=args.terrain)

  # The FSM owns the episode now; training-only endings would cut it short.
  for name in ("sequence_complete", "walked_the_floor", "fallen_too_long"):
    cfg.terminations.pop(name, None)
  cfg.episode_length_s = args.episode_seconds

  cmd = cfg.commands["twist"]
  cmd.ranges.lin_vel_x = (WALK_VX, WALK_VX)
  cmd.ranges.lin_vel_y = (0.0, 0.0)
  cmd.ranges.ang_vel_z = (0.0, 0.0)
  cmd.rel_standing_envs = 0.0
  cmd.rel_heading_envs = 0.0
  cmd.resampling_time_range = (args.episode_seconds * 2, args.episode_seconds * 2)

  # start on the flat approach, a visible walk away from the first riser
  pr = cfg.events["reset_base"].params["pose_range"]
  pr["x"] = (args.spawn_lo, args.spawn_hi)
  pr["y"] = (-0.03, 0.03)
  pr["yaw"] = (0.0, 0.0)

  if video:
    cfg.viewer.distance = args.distance
    cfg.viewer.elevation = args.elevation
    cfg.viewer.azimuth = args.azimuth
    cfg.viewer.height = args.height
    cfg.viewer.width = args.width

  render = "rgb_array" if video else None
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode=render)

  if video:
    origin = env.scene.env_origins[args.focus].cpu().numpy()
    cfg.viewer.lookat = (float(origin[0]) + EDGE + args.look_dx,
                         float(origin[1]), args.look_z)
    fps = int(round(1.0 / env.step_dt))
    env = VideoRecorder(
      env, video_folder=video, step_trigger=lambda s: s == 0,
      video_length=int(args.seconds * fps), name_prefix="fsm",
      disable_logger=True,
    )
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  return env, agent_cfg


def load_policies(env, agent_cfg, args) -> dict:
  runner_cls = load_runner_cls(TASK)
  runner = runner_cls(env, asdict(agent_cfg), device=args.device)
  out = {}
  for name, path in (("walk", args.walk), ("climb", args.climb),
                     ("standup", args.standup)):
    runner.load(path, load_cfg={"actor": True}, strict=True,
                map_location=args.device)
    out[name] = copy.deepcopy(runner.get_inference_policy(device=args.device)).eval()
    print(f"[fsm] loaded {name:<8s} <- {path}", flush=True)
  return out


def measure(env, robot, ankle_ids: torch.Tensor) -> dict[str, torch.Tensor]:
  u = env.unwrapped
  origin = u.scene.env_origins
  feet_z = robot.data.body_link_pose_w[:, ankle_ids, 2] - origin[:, None, 2]
  trunk = robot.data.root_link_pos_w
  grav = robot.data.projected_gravity_b
  cos_tilt = (-grav[:, 2]).clamp(-1.0, 1.0)
  q = robot.data.root_link_quat_w
  w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
  yaw = torch.rad2deg(torch.atan2(2.0 * (w * z + x * y),
                                  1.0 - 2.0 * (y * y + z * z)))
  return {
    "dx": trunk[:, 0] - origin[:, 0],
    "y": trunk[:, 1] - origin[:, 1],
    "z": trunk[:, 2] - origin[:, 2],
    "zmin": feet_z.min(dim=1).values,
    "zmax": feet_z.max(dim=1).values,
    "tilt": torch.rad2deg(torch.acos(cos_tilt)),
    "yaw": yaw,
  }


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--walk", required=True)
  ap.add_argument("--climb", required=True)
  ap.add_argument("--standup", required=True)
  ap.add_argument("--n-steps", type=int, default=4)
  ap.add_argument("--riser", type=float, default=0.006)
  ap.add_argument("--terrain", default="podium", choices=("podium", "stair"))
  ap.add_argument("--envs", type=int, default=1)
  ap.add_argument("--episodes", type=int, default=1)
  ap.add_argument("--seconds", type=float, default=20.0)
  ap.add_argument("--episode-seconds", type=float, default=30.0)
  ap.add_argument("--spawn-lo", type=float, default=-0.45)
  ap.add_argument("--spawn-hi", type=float, default=-0.35)
  ap.add_argument("--pause-s", type=float, default=PAUSE_S)
  ap.add_argument("--cmd-accel", type=float, default=0.35,
                  help="max |d(vx)|/dt the FSM may ask of a policy, m/s^2")
  ap.add_argument("--hold-s", type=float, default=HOLD_STEP_S)
  ap.add_argument("--stop-before", type=float, default=STOP_BEFORE_STEP)
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--video", default="")
  ap.add_argument("--focus", type=int, default=0)
  ap.add_argument("--trace", action="store_true")
  ap.add_argument("--no-write-cmd", dest="write_cmd", action="store_false",
                  help="diagnostic: let the command manager keep its own vx")
  ap.add_argument("--heading-kp", type=float, default=0.3,
                  help="P gain on the yaw error fed to the walk policy")
  ap.add_argument("--heading-feed", type=float, default=0.10,
                  help="constant yaw-rate feed-forward; the walk skill has "
                       "a left bias on box terrain and 0.1 radial/s is the "
                       "value measured to keep it inside +-15 deg")
  ap.add_argument("--heading-max", type=float, default=0.5,
                  help="|yaw rate| clamp (rad/s)")
  ap.add_argument("--look-dx", type=float, default=0.10)
  ap.add_argument("--look-z", type=float, default=0.055)
  ap.add_argument("--distance", type=float, default=0.62)
  ap.add_argument("--elevation", type=float, default=-6.0)
  ap.add_argument("--azimuth", type=float, default=90.0)
  ap.add_argument("--height", type=int, default=720)
  ap.add_argument("--width", type=int, default=1280)
  args = ap.parse_args()

  configure_torch_backends()
  video = Path(args.video) if args.video else None
  if video:
    video.mkdir(parents=True, exist_ok=True)

  env, agent_cfg = build_env(args.envs, video, args)
  policies = load_policies(env, agent_cfg, args)

  u = env.unwrapped
  robot = u.scene["robot"]
  dt = u.step_dt
  cmd_buf = u.command_manager.get_command("twist")

  obs, _ = env.reset()
  mk = lambda: Fsm(args.n_steps, args.riser, pause_s=args.pause_s,
                   hold_s=args.hold_s, stop_before=args.stop_before)
  fsms = [mk() for _ in range(args.envs)]
  done_count = [0] * args.envs
  outcomes: list[dict] = []

  names_all = list(robot.body_names)
  ankle_ids = torch.tensor([names_all.index(n) for n in sk.FOOT_BODIES],
                           dtype=torch.long, device=u.device)
  print(f"[fsm] riser={args.riser*1000:.0f}mm x{args.n_steps} "
        f"EDGE={EDGE:.3f} spawn=({args.spawn_lo},{args.spawn_hi}) "
        f"stop_before={args.stop_before*1000:.0f}mm", flush=True)
  print(f"[fsm] twist cmd shape={tuple(cmd_buf.shape)} "
        f"value={cmd_buf[0].tolist()}", flush=True)
  print(f"[fsm] command terms={list(u.command_manager.active_terms)}", flush=True)

  n_iter = int(round(args.seconds / dt))
  timeline: list[dict] = []
  for step in range(n_iter):
    m = measure(env, robot, ankle_ids)
    names = []
    for i, f in enumerate(fsms):
      name, vx = f.step(dt, m, i)
      names.append(name)
      # v66: slew-limit the speed command.  The FSM used to jump 0.10 -> 0.02 ->
      # 0.10 inside three frames (stop, pause, step), and a velocity-tracking
      # policy asked for a 0.08 m/s step change lurches to obey it.  That lurch
      # is a large part of what reads as "stumbling" on video, and it has nothing
      # to do with the climb skill.  0.35 m/s^2 is the duck's comfortable
      # acceleration, so the whole approach/brake/step sequence is one smooth
      # ramp instead of three jumps.
      prev_vx = float(cmd_buf[i, 0])
      dv = args.cmd_accel * dt
      vx_s = max(prev_vx - dv, min(prev_vx + dv, vx))
      if args.write_cmd:
        cmd_buf[i, 0] = vx_s
      cmd_buf[i, 1] = 0.0
      # Heading hold.  The walk skill drifts 40-90 deg over four seconds on the
      # podium surface (measured: yaw 0 -> +45 on flat vx, and 0 -> -180 over a
      # 10 s run inside the FSM), which turns "walk to the stairs" into an arc.
      # It does respond to a yaw-rate command -- commanded 0.3 rad/s it held
      # yaw inside +-6 deg for 1.2 s -- so close the loop here instead of
      # retraining a policy that is otherwise fine.
      yaw_err = math.atan2(math.sin(-float(m["yaw"][i]) * math.pi / 180.0),
                           math.cos(-float(m["yaw"][i]) * math.pi / 180.0))
      if name == "walk":
        cmd_buf[i, 2] = args.heading_feed + max(
            -args.heading_max,
            min(args.heading_max, args.heading_kp * yaw_err))
      else:
        # v66: NO yaw command during the step.  The step skill is trained with a
        # constant zero yaw-rate command and holds its own heading; feeding it a
        # corrective rate is out-of-distribution and is what turned "step up"
        # into "skid up sideways" (measured: 20 deg of lean right after the beat,
        # then a fall off the tread).  Heading is a walking problem.
        cmd_buf[i, 2] = 0.0

    act = torch.zeros((args.envs, u.action_manager.total_action_dim),
                      device=u.device)
    for name in set(names):
      idx = [i for i, n in enumerate(names) if n == name]
      with torch.no_grad():
        act[idx] = policies[name](obs[idx])

    obs, _, dones, _ = env.step(act)

    if video:
      f0 = fsms[args.focus]
      if not timeline or timeline[-1]["state"] != f0.state:
        timeline.append({"t": round(step * dt, 2), "state": f0.state,
                         "level": f0.level, "x_mm": round(float(m["dx"][args.focus]) * 1000, 1)})

    if args.trace and step % max(1, int(0.25 / dt)) == 0:
      print(f"t={step*dt:5.2f} {names[0]:8s} lvl={fsms[0].level} "
            f"dx={float(m['dx'][0]):+.3f} y={float(m['y'][0]):+.3f} "
            f"z={float(m['z'][0]):+.3f} "
            f"zmin={float(m['zmin'][0]):+.3f} tilt={float(m['tilt'][0]):4.0f} "
            f"yaw={float(m['yaw'][0]):+5.0f} cmd={float(cmd_buf[0,0]):.2f}", flush=True)

    for i, f in enumerate(fsms):
      if bool(dones[i]) and done_count[i] < args.episodes:
        done_count[i] += 1
        outcomes.append({"env": i, "final": f.state, "level": f.level,
                         "seconds": round(f.t, 2), "tries": f.tries,
                         "log": f.log[-10:]})
        fsms[i] = mk()
    if video is None and all(c >= args.episodes for c in done_count):
      break

  summary = {
    "walk": args.walk, "climb": args.climb, "standup": args.standup,
    "terrain": {"n_steps": args.n_steps, "riser_mm": args.riser * 1000},
    "episodes": len(outcomes),
    "reached_top": sum(1 for o in outcomes if o["level"] >= args.n_steps),
    "levels": {},
  }
  for o in outcomes:
    summary["levels"][str(o["level"])] = summary["levels"].get(str(o["level"]), 0) + 1
  print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

  out = (video / "fsm_summary.json") if video else Path("runs/fsm_stairs_last.json")
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
  if video and timeline:
    (video / "state_timeline.json").write_text(
      json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, seg in enumerate(timeline):
      nxt = timeline[k + 1]["t"] if k + 1 < len(timeline) else args.seconds
      print(f"   {seg['t']:5.2f}-{nxt:5.2f}s  {seg['state']:<7s} "
            f"lvl={seg['level']} x={seg['x_mm']:+.0f}mm", flush=True)
  for o in outcomes[:6]:
    print(f"\n--- env {o['env']} ended in {o['final']} at level {o['level']} "
          f"after {o['seconds']}s (tries={o['tries']})", flush=True)
    for t, a, why in o["log"]:
      print(f"   t={t:5.2f}s {why}", flush=True)


if __name__ == "__main__":
  main()
