"""Hand-written state machine over three small skill policies.

    walk  ->  pause  ->  step up 1  ->  pause  ->  step up 2  ->  pause
          ->  walk off the ledge  ->  (fall)  ->  standup  ->  done

The pauses are not decoration.  The operator asked for the gait a person uses
on a staircase: walk up to the step, STOP, look at it, take one step, stand
still, take the next one.  A policy that goes from "approach" straight into
"climb" reads as a lunge even when it succeeds, so the hand-over points below
insert a real standstill (walk policy, commanded vx = 0) at the riser and on
each tread.

Each policy is a blind 61-dim reflex trained for exactly one job; the *timing*
of when to hand over lives here, where we can read privileged state (trunk x,
ankle heights, tilt) that the policies never had to observe.  That is the whole
point of splitting: the failed v8 single-policy run spent 1200 iterations
learning "stand very still near the stairs" because one reward had to cover
approach, climb, fall and recovery at once.

  # statistics over N envs, no video
  python runs/fsm_duck.py --walk <ckpt> --step-up <ckpt> --standup <ckpt> \
      --episodes 6 --envs 8

  # one recorded run
  python runs/fsm_duck.py ... --video runs/fsm/run1
"""

from __future__ import annotations

import argparse
import copy
import json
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
import skill_climb_step as climb_sk   # v11: go/hold, level-relative
import skill_step_up as sk

TASK = "Mjlab-Running-Flat-MicroDuck"

# --- terrain landmarks (metres, env-local x; origin = middle of the approach)
EDGE = duck_v8.FLAT_LENGTH / 2.0                 # 0.25  first riser
TREAD = duck_v8.TREAD                            # 0.07
RISER = duck_v8.RISER                            # 0.012
DROP = duck_v8.DROP                              # height of the floor past the ledge
LEDGE = EDGE + duck_v8.N_STEPS * TREAD           # 0.39  the drop
ANKLE_REST = climb_sk.ANKLE_REST_Z               # 0.0286 m, same constant the skill uses

# --- FSM thresholds
STOP_BEFORE_STEP = 0.14      # stop this far before the riser, then look at it
# The climb skill is trained spawning 9-17 cm ahead of the edge
# (skill_climb_one.SPAWN_X = EDGE-0.16 .. EDGE-0.08, EDGE = 0.25), so it needs
# that much runway.  Two things follow:
#   * handing over at 6 cm made the older skill stall against the riser on
#     ~20 % of runs;
#   * the pause itself drifts forward 3-5 cm, so the stop has to happen early
#     enough that the *end* of the pause still lands inside that window.
RAISE = climb_sk.RAISE_FRAC
# Per-riser thresholds are computed from `level` inside the FSM; the old
# STEP1_Z / STEP2_Z constants are gone on purpose.  Keeping them made the state
# machine hard-wired to a two-step podium.
FALL_TILT_DEG = 45.0
UP_TILT_DEG = 20.0
UP_Z = 0.100
CLIMB_TIMEOUT_S = 3.0
HOLD_S = 0.20            # a climb only counts once both feet STAY up this long
# Just "not collapsed": an absolute height gate cannot separate the two levels
# (stance is 120-127 mm, one riser adds 12 mm).  Both-ankles-raised is the real
# discriminator; this only rejects a duck that has folded on the tread.
TRUNK_UP_1 = 0.100
TRUNK_UP_2 = 0.100
GETUP_TIMEOUT_S = 4.0
SETTLE_S = 0.30
PAUSE_S = 0.60           # standstill in front of the riser ("look at the step")
HOLD_STEP_S = 0.80       # standstill on each tread: "plant both feet, stand firm"

WALK_VX = 0.10
WALK_OFF_VX = 0.13
CLIMB_VX = 0.10
STAND_VX = 0.0


class Fsm:
  """One state machine per env, driven by measured state (not by the policies)."""

  def __init__(self, pause_s: float = PAUSE_S,
               stop_before: float = STOP_BEFORE_STEP) -> None:
    self.state = "WALK"
    self.pause_s = pause_s
    self.stop_before = stop_before
    self.t_in_state = 0.0
    self.log: list[tuple[float, str, str]] = []
    self.t = 0.0
    self.climbed = False     # got both feet up onto the podium at least once
    self.tries = 0
    self.hold = 0.0          # how long the "feet up" condition has held
    # How many risers this duck has finished.  The climb skill is called once
    # per riser and the criteria below are written against `level`, so the same
    # three states serve a 2-step podium and a 12-step staircase.
    self.level = 0

  def step(self, dt: float, m: dict[str, torch.Tensor], i: int) -> tuple[str, float]:
    """Advance one env; returns (policy_name, vx)."""
    st = self.state
    self.t += dt
    self.t_in_state += dt

    def go(new: str, why: str) -> None:
      self.log.append((round(self.t, 2), st, f"{st}->{new} ({why})"))
      self.state = new
      self.t_in_state = 0.0
      self.hold = 0.0

    dx = float(m["dx"][i])
    z1 = float(m["zmin"][i])   # lower of the two ankles
    z2 = float(m["zmax"][i])   # higher of the two ankles
    tilt = float(m["tilt"][i])
    trunk_z = float(m["z"][i])
    trunk_zr = float(m["zrel"][i])   # trunk height above the *local* floor

    fallen = tilt > FALL_TILT_DEG or trunk_z < -0.01

    if st not in ("FALLEN", "GETUP", "DONE") and fallen:
      go("FALLEN", f"fell tilt={tilt:.0f} z={trunk_z:+.3f}")

    if self.state == "WALK":
      if dx > EDGE - 0.09:
        # already on top of the riser (e.g. backing off after a timeout):
        # there is no room for a pause here, hand straight to the climb
        go("CLIMB", f"already at the riser dx={dx:.3f}")
      elif dx > EDGE - self.stop_before:
        go("PAUSE", f"stopped in front of the riser dx={dx:.3f}")
    elif self.state == "PAUSE":
      # Stand still on the walk policy with vx = 0 (the walk skill was trained
      # with a 20 % standing bucket, so it knows how to halt) and give the
      # operator the beat that reads as "look at the step".
      if self.t_in_state >= self.pause_s:
        go("CLIMB", f"looked, taking the first step dx={dx:.3f}")
      elif dx > EDGE - 0.09:
        # drifting toward the riser during the pause: release before the duck
        # ends up on top of the step, where the climb skill has no runway left
        go("CLIMB", f"drifted to dx={dx:.3f}, releasing early")
    elif self.state == "CLIMB":
      # "Am I on the next tread?" is answered by WHERE THE BODY IS, not by how
      # high the ankles sit.  The ankle test was quietly wrong: this duck's ankle
      # body reads 35-39 mm both standing on the floor and standing on tread 1,
      # so a height gate cannot separate the two, and the climb skill learned to
      # satisfy it by shuffling backwards (measured x = -0.077, never climbing).
      # Body 20 mm past that riser's edge is unambiguous and level-relative, so
      # the same two lines serve riser 1, 2, 3, ... on a 12-step staircase.
      need_x = EDGE + self.level * TREAD + 0.02
      up = dx > need_x
      self.hold = self.hold + dt if up else 0.0
      if self.hold >= HOLD_S:
        self.level += 1
        go("HOLD", f"on step{self.level} for {HOLD_S}s dx={dx:.3f}")
      elif self.t_in_state > CLIMB_TIMEOUT_S:
        self.tries += 1
        if self.level > 0:
          # Already on the staircase: backing off to WALK here would walk the
          # duck around on a 70 mm tread.  Just ask again.
          self.t_in_state = 0.0
          self.log.append((round(self.t, 2), st,
                           f"step{self.level + 1} retry (still on step{self.level})"))
        else:
          go("WALK", f"climb timeout #{self.tries}, back off and retry")
    elif self.state == "HOLD":
      # Stand firm on the tread.  This is a real command now: the v11 skill was
      # trained with the velocity command alternating between 0.10 ("go up one")
      # and 0.0 ("stand here"), so feeding it vx = 0 is the trained behaviour,
      # not an interruption.  The v10 skill had no such input -- it was rewarded
      # 6.0/step for simply being on tread 1 -- which is why it parked there
      # forever no matter what the FSM asked for.
      floor_x = EDGE + max(0, self.level - 1) * TREAD - 0.01
      if dx < floor_x:
        self.level = max(0, self.level - 1)
        go("CLIMB", f"slipped back below step{self.level + 1}, retry")
      elif self.level >= duck_v8.N_STEPS:
        self.climbed = True
        go("WALK_OFF", f"all {self.level} steps climbed, walking off the ledge")
      elif self.t_in_state >= HOLD_STEP_S:
        go("CLIMB", f"stood on step{self.level}, "
                    f"going for step{self.level + 1}")
    elif self.state == "WALK_OFF":
      if dx > LEDGE + 0.03 and tilt > 30.0:
        go("FALLEN", f"tripped past the ledge tilt={tilt:.0f}")
      elif self.t_in_state > 8.0:
        # never made it over the ledge; harmless, just call it done
        go("DONE", "reached the top but did not step off")
    elif self.state == "FALLEN":
      if self.t_in_state > SETTLE_S:
        go("GETUP", "settled, hand over to standup")
    elif self.state == "GETUP":
      if tilt < UP_TILT_DEG and trunk_zr > UP_Z:
        if self.climbed:
          go("DONE", f"climbed, fell, stood up  tilt={tilt:.0f} z={trunk_z:+.3f}")
        else:
          # fell on the way to the stairs -- get up and go again
          go("WALK", "recovered before climbing, retry the approach")
      elif self.t_in_state > GETUP_TIMEOUT_S:
        go("DONE", "getup timeout")

    if self.state == "WALK":
      return "walk", WALK_VX
    if self.state == "WALK_OFF":
      # a touch faster than the approach: the last tread is only 70 mm and the
      # walk skill at 0.10 m/s sometimes parks on the lip instead of stepping
      # into thin air
      return "walk", WALK_OFF_VX
    if self.state == "PAUSE":
      # Standing still on the walk skill with vx = 0: it was trained with a
      # 20 % standing bucket, so "halt" is in its repertoire.  Feeding the
      # climb skill vx = 0 instead fights its own gait and left the duck in a
      # posture the climb then had to recover from (measured: 3 s stall on the
      # first riser).
      return "walk", 0.0
    if self.state in ("CLIMB", "HOLD"):
      # CLIMB: vx > 0 is the trained "advance one riser" command.
      # HOLD : vx = 0 is the trained "stand firm on this tread" command.
      return "climb", (CLIMB_VX if self.state == "CLIMB" else 0.0)
    if self.state == "GETUP":
      return "standup", STAND_VX
    return "standup", STAND_VX


def build_env(n_envs: int, video: Path | None, args) -> tuple:
  cfg = load_env_cfg(TASK, play=True)
  agent_cfg = load_rl_cfg(TASK)
  cfg.scene.num_envs = n_envs
  cfg.seed = args.seed
  duck_v8.apply_podium(cfg, n_steps=duck_v8.N_STEPS, riser=duck_v8.RISER,
                       drop=args.drop)

  # Training-only endings would cut the sequence short here: the FSM owns the
  # episode now, so keep just the void trap and the time limit.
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

  # start on the approach, a short walk from the first riser
  cfg.events["reset_base"].params["pose_range"]["x"] = (-0.16, -0.06)
  cfg.events["reset_base"].params["pose_range"]["y"] = (-0.05, 0.05)
  cfg.events["reset_base"].params["pose_range"]["yaw"] = (0.0, 0.0)

  # Static camera parameters must be set BEFORE the env is built: the
  # offscreen renderer copies height/width into vis.global_ at construct time
  # (only `lookat` is re-read every frame, which is why eval_stairs can set it
  # afterwards).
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
    cfg.viewer.lookat = (float(origin[0]) + EDGE + 0.10, float(origin[1]), 0.045)
    fps = int(round(1.0 / env.step_dt))
    env = VideoRecorder(
      env, video_folder=video, step_trigger=lambda s: s == 0,
      video_length=int(args.seconds * fps), name_prefix="fsm", disable_logger=True,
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
    # get_inference_policy returns the (moved) actor module itself; copy it so
    # the next load() cannot overwrite the weights we just took.
    out[name] = copy.deepcopy(runner.get_inference_policy(device=args.device)).eval()
    print(f"[fsm] loaded {name:<8s} <- {path}", flush=True)
  return out


def measure(env, robot, ankle_ids: torch.Tensor,
            drop: float = DROP) -> dict[str, torch.Tensor]:
  u = env.unwrapped
  origin = u.scene.env_origins
  feet_z = robot.data.body_link_pose_w[:, ankle_ids, 2] - origin[:, None, 2]
  trunk = robot.data.root_link_pos_w
  grav = robot.data.projected_gravity_b
  cos_tilt = (-grav[:, 2]).clamp(-1.0, 1.0)
  dx = trunk[:, 0] - origin[:, 0]
  z = trunk[:, 2] - origin[:, 2]
  # The floor past the ledge sits `drop` metres lower.  An absolute height gate
  # cannot work down there: a duck standing on the lower floor is at z ~ 0.12 -
  # drop, i.e. below UP_Z, so a perfectly good get-up would be scored a timeout.
  floor = torch.where(dx > LEDGE,
                      torch.full_like(z, -float(drop)), torch.zeros_like(z))
  return {
    "dx": dx,
    "z": z,
    "zrel": z - floor,
    "zmin": feet_z.min(dim=1).values,
    "zmax": feet_z.max(dim=1).values,
    "tilt": torch.rad2deg(torch.acos(cos_tilt)),
  }


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--walk", required=True)
  ap.add_argument("--climb", required=True)
  ap.add_argument("--pause-s", type=float, default=PAUSE_S,
                  help="standstill in front of the riser; 0 = hand "
                       "straight from WALK to CLIMB")
  ap.add_argument("--stop-before", type=float, default=STOP_BEFORE_STEP,
                  help="stop this far before the riser")
  ap.add_argument("--standup", required=True)
  ap.add_argument("--envs", type=int, default=1)
  ap.add_argument("--episodes", type=int, default=1)
  ap.add_argument("--seconds", type=float, default=20.0)
  ap.add_argument("--episode-seconds", type=float, default=40.0)
  ap.add_argument("--drop", type=float, default=duck_v8.DROP,
                  help="how far the floor past the ledge sits below the top tread; "
                       "must stay <= the terrain's recovery depth or the duck lands "
                       "in the void (0.10 put it at z=-0.20)")
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--video", default="")
  ap.add_argument("--focus", type=int, default=0,
                  help="which env the camera looks at (the FSM still runs them all)")
  ap.add_argument("--trace", action="store_true", help="print env 0 state every 0.25s")
  ap.add_argument("--diag", action="store_true",
                  help="after the fall, dump every body's height vs the lower floor "
                       "(negative numbers below the floor = clipping through it)")
  ap.add_argument("--distance", type=float, default=1.0)
  ap.add_argument("--elevation", type=float, default=-10.0)
  ap.add_argument("--azimuth", type=float, default=90.0)
  ap.add_argument("--height", type=int, default=620)
  ap.add_argument("--width", type=int, default=900)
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
  mk_fsm = lambda: Fsm(pause_s=args.pause_s, stop_before=args.stop_before)
  fsms = [mk_fsm() for _ in range(args.envs)]
  done_count = [0] * args.envs
  outcomes: list[dict] = []

  names_all = list(robot.body_names)
  ankle_ids = torch.tensor([names_all.index(n) for n in climb_sk.FOOT_BODIES],
                           dtype=torch.long, device=u.device)
  print(f"[fsm] ankle body ids = {ankle_ids.tolist()}", flush=True)

  n_steps = int(round(args.seconds / dt))
  timeline: list[dict] = []      # env 0 only: what the FSM was doing when
  diag_done = False
  for step in range(n_steps):
    m = measure(env, robot, ankle_ids, args.drop)
    names = []
    for i, f in enumerate(fsms):
      name, vx = f.step(dt, m, i)
      names.append(name)
      cmd_buf[i, 0] = vx
      cmd_buf[i, 1] = 0.0
      cmd_buf[i, 2] = 0.0

    # one batched forward per distinct skill in use
    act = torch.zeros((args.envs, u.action_manager.total_action_dim),
                      device=u.device)
    for name in set(names):
      idx = [i for i, n in enumerate(names) if n == name]
      with torch.no_grad():
        out = policies[name](obs[idx])
      act[idx] = out

    if args.diag and step % max(1, int(0.25 / dt)) == 0:
      f0 = fsms[0]
      if f0.state == "GETUP":
        # Is the standup policy actually doing anything, or is it frozen?
        # Compare its action against what the walk policy would emit on the
        # very same obs: equal norms would mean the switch never took effect.
        with torch.no_grad():
          cross = policies["walk"](obs[0:1])[0]
        a = act[0]
        jv = robot.data.joint_vel[0]
        jerr = robot.data.joint_pos[0] - robot.data.default_joint_pos[0]
        print(f"[getup] t={float(f0.t_in_state):5.2f} tilt={float(m['tilt'][0]):5.1f} "
              f"zr={float(m['zrel'][0]):+.3f} |a|={float(a.norm()):6.2f} "
              f"max|a|={float(a.abs().max()):5.2f} |walk_would|={float(cross.norm()):6.2f} "
              f"|jvel|={float(jv.norm()):5.2f} max|jerr|={float(jerr.abs().max()):5.2f}",
              flush=True)
        if not getattr(args, "j_dumped", False) and float(f0.t_in_state) > 1.0:
          args.j_dumped = True
          jn = list(robot.joint_names) if hasattr(robot, "joint_names") else None
          jp = robot.data.joint_pos[0].tolist()
          jvel = robot.data.joint_vel[0].tolist()
          jdf = robot.data.default_joint_pos[0].tolist()
          ja = a.tolist()
          lim = getattr(robot.data, "soft_joint_pos_limits", None)
          print("\n[getup] one-time joint dump (stuck at max effort)", flush=True)
          for k in range(len(jp)):
            nm = jn[k] if jn and k < len(jn) else str(k)
            l0 = l1 = float("nan")
            if lim is not None:
              l0 = float(lim[0, k, 0]); l1 = float(lim[0, k, 1])
            print(f"   {nm:<16s} pos={jp[k]:+.3f} vel={jvel[k]:+.3f} "
                  f"default={jdf[k]:+.3f} act={ja[k]:+.2f} lim=[{l0:+.2f},{l1:+.2f}]",
                  flush=True)
          print("", flush=True)
    obs, _, dones, _ = env.step(act)

    if video:
      f0 = fsms[args.focus]   # the env the camera is looking at, not env 0
      if not timeline or timeline[-1]["state"] != f0.state:
        timeline.append({"t": round(step * dt, 2), "state": f0.state,
                         "skill": names[args.focus]})

    if args.diag and not diag_done and fsms[0].state in ("FALLEN", "GETUP") \
       and fsms[0].t_in_state > 0.5:
      diag_done = True
      org = u.scene.env_origins[0]
      zs = (robot.data.body_link_pose_w[0, :, 2] - org[2]).tolist()
      xs = (robot.data.body_link_pose_w[0, :, 0] - org[0]).tolist()
      ys = (robot.data.body_link_pose_w[0, :, 1] - org[1]).tolist()
      floor = -args.drop
      print(f"\n[diag] fallen at dx={float(m['dx'][0]):+.3f} dy={ys[0]:+.3f} "
            f"lower floor z={floor:+.3f}")
      rows = sorted(zip(names_all, xs, ys, zs), key=lambda r: r[3])
      for n, x, y, z in rows:
        flag = "  <-- BELOW FLOOR" if z < floor - 0.001 else ""
        print(f"   {n:<14s} x={x:+.3f} y={y:+.3f} z={z:+.4f} "
              f"(rel floor {z-floor:+.4f}){flag}")
      mdl = getattr(u, "sim", None)
      ts = "n/a"
      try:
        ts = float(u.sim.model.opt.timestep)
      except Exception:
        pass
      print(f"   physics timestep={ts}  step_dt={dt}\n", flush=True)

    if args.trace and step % max(1, int(0.25 / dt)) == 0:
      print(f"t={step*dt:5.2f} {names[0]:8s} dx={float(m['dx'][0]):+.3f} "
            f"z={float(m['z'][0]):+.3f} zmin={float(m['zmin'][0]):+.3f} "
            f"zmax={float(m['zmax'][0]):+.3f} tilt={float(m['tilt'][0]):4.0f} "
            f"cmd={float(cmd_buf[0,0]):.2f}", flush=True)

    for i, f in enumerate(fsms):
      if bool(dones[i]) and done_count[i] < args.episodes:
        done_count[i] += 1
        outcomes.append({"env": i, "final": f.state,
                         "seconds": round(f.t, 2), "log": f.log[-8:]})
        fsms[i] = mk_fsm()
    if video is None and all(c >= args.episodes for c in done_count):
      break

  summary = {
    "walk": args.walk, "climb": args.climb, "standup": args.standup,
    "terrain": {"n_steps": duck_v8.N_STEPS, "riser_mm": RISER * 1000,
                "drop_mm": args.drop * 1000},
    "episodes": len(outcomes),
    "reached_done": sum(1 for o in outcomes if o["final"] == "DONE"),
    "final_states": {},
    "outcomes": outcomes[:20],
  }
  for o in outcomes:
    summary["final_states"][o["final"]] = summary["final_states"].get(o["final"], 0) + 1
  print(json.dumps(summary, ensure_ascii=False, indent=2))

  summary_out = (video / "fsm_summary.json") if video else Path("runs/fsm_last_summary.json")
  summary_out.parent.mkdir(parents=True, exist_ok=True)
  summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                         encoding="utf-8")
  if video and timeline:
    (video / "state_timeline.json").write_text(
      json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, seg in enumerate(timeline):
      nxt = timeline[k + 1]["t"] if k + 1 < len(timeline) else args.seconds
      print(f"   {seg['t']:5.2f}-{nxt:5.2f}s  {seg['state']:<9s} ({seg['skill']})")
  for o in outcomes[:6]:
    print(f"\n--- env {o['env']} ended in {o['final']} after {o['seconds']}s")
    for t, a, why in o["log"]:
      print(f"   t={t:5.2f}s {why}")


if __name__ == "__main__":
  main()
