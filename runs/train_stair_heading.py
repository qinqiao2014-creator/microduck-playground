"""Make the user's flat walking policy steerable for a square stair approach."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import RewardTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

import train_own_stair as stair


class StairApproachHeadingCommand(stair.mdp.SpawnHeadingVelocityCommand):
    def _resample_command(self, env_ids):
        previous_target = self._target_heading_w[env_ids]
        super()._resample_command(env_ids)
        continuing = self.command_counter[env_ids] > 0
        self._target_heading_w[env_ids] = torch.where(
            continuing, previous_target, self._target_heading_w[env_ids],
        )
        self.vel_command_b[env_ids[self.is_standing_env[env_ids]], :2] = 0.


@dataclass(kw_only=True)
class StairApproachHeadingCommandCfg(stair.mdp.SpawnHeadingVelocityCommandCfg):
    def build(self, env):
        return StairApproachHeadingCommand(self, env)


def build(args):
    cfg = load_env_cfg(stair.TASK, play=False)
    cfg.seed = args.seed
    cfg.scene.num_envs = args.envs
    cfg.episode_length_s = 6.
    cmd = cfg.commands["twist"]
    cmd.rel_standing_envs = .15
    cmd.rel_turn_in_place_envs = .30
    cmd.rel_heading_envs = 0.
    cmd.ranges.lin_vel_x = (.10, .20)
    cmd.ranges.lin_vel_y = (0., 0.)
    cmd.ranges.ang_vel_z = (-.65, .65)
    cmd.resampling_time_range = (2.0, 3.5)
    for name in ("running_speed_range", "action_rate_weight", "standing_envs", "head_pose_bias_weight"):
        cfg.curriculum.pop(name, None)
    cfg.events.pop("push_robot", None)
    for name in ("forward_progress", "heading_hold"):
        if name in cfg.rewards:
            cfg.rewards[name].weight = 0.
    cfg.rewards["track_linear_velocity"].weight = 3.
    cfg.rewards["track_linear_velocity"].params["std"] = math.sqrt(.05)
    cfg.rewards["track_angular_velocity"].weight = 4.5
    cfg.rewards["track_angular_velocity"].params["std"] = .25
    cfg.rewards["action_rate_l2"].weight = -.06
    cfg.rewards["foot_slip"].weight = -.12
    cfg.rewards["air_time"].weight = .6
    cfg.rewards["head_pose_tracking"].weight = 1.
    cfg.rewards["head_pose_bias"].weight = 3.
    if args.eval:
        cmd.rel_standing_envs = cmd.rel_turn_in_place_envs = 0.
        cmd.ranges.lin_vel_x = (args.eval_vx, args.eval_vx)
        cmd.ranges.ang_vel_z = (args.eval_yaw, args.eval_yaw)
        cmd.resampling_time_range = (8., 10.)
    if args.spawn_heading:
        cmd.rel_standing_envs = .30 if not args.eval else 0.
        cmd.rel_turn_in_place_envs = 0.
        cmd.rel_forward_envs = cmd.rel_world_envs = cmd.init_velocity_prob = 0.
        cmd.heading_command = False
        cmd.ranges.heading = None
        cmd.ranges.ang_vel_z = (0., 0.)
        cmd.resampling_time_range = (8., 10.) if args.eval else (1.4, 2.8)
        cfg.commands["twist"] = StairApproachHeadingCommandCfg(
            **vars(cmd), heading_error_clip=.45,
        )
        cfg.rewards["track_linear_velocity"].weight = 5.
        cfg.rewards["track_linear_velocity"].params["std"] = .10
        cfg.rewards.pop("track_angular_velocity")
        cfg.rewards["heading_hold"] = RewardTermCfg(
            func=stair.mdp.heading_tracking_reward,
            weight=8., params={"command_name": "twist", "std": .36},
        )
    agent = asdict(load_rl_cfg(stair.TASK))
    agent.update(logger="tensorboard", upload_model=False, seed=args.seed,
                 save_interval=40, run_name=args.out.name, max_iterations=args.iters)
    agent["algorithm"].update(learning_rate=args.lr, schedule="fixed", entropy_coef=.004)
    raw = ManagerBasedRlEnv(cfg, device="cuda:0")
    env = RslRlVecEnvWrapper(raw, clip_actions=agent["clip_actions"])
    return env, load_runner_cls(stair.TASK)(env, agent, str(args.out), "cuda:0")


@torch.inference_mode()
def evaluate(env, runner, args):
    raw = env.unwrapped
    obs, _ = env.reset()
    policy = runner.get_inference_policy(device=raw.device)
    robot = raw.scene["robot"].data
    dead = torch.zeros(raw.num_envs, device=raw.device, dtype=torch.bool)
    sums = torch.zeros((raw.num_envs, 2), device=raw.device)
    count = torch.zeros(raw.num_envs, device=raw.device)
    for frame in range(round(2.5 / raw.step_dt)):
        obs, _, done, _ = env.step(policy(obs))
        dead |= done.bool()
        if frame >= round(.7 / raw.step_dt):
            velocity = torch.stack([robot.root_link_lin_vel_b[:, 0], robot.root_link_ang_vel_w[:, 2]], dim=1)
            sums += torch.where(dead[:, None], 0., velocity)
            count += ~dead
    vx, yaw = (sums[~dead] / count[~dead, None].clamp_min(1)).median(dim=0).values.tolist() if (~dead).any() else (None, None)
    print("HEADING_EVAL " + json.dumps({"envs": raw.num_envs, "falls": int(dead.sum()),
        "requested_vx": args.eval_vx, "requested_yaw": args.eval_yaw, "median_vx": vx, "median_yaw": yaw}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=stair.SOURCE)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--spawn-heading", action="store_true",
                        help="Train to track the initial heading while walking or standing.")
    parser.add_argument("--eval-vx", type=float, default=.13)
    parser.add_argument("--eval-yaw", type=float, default=.35)
    parser.add_argument("--envs", type=int, default=768)
    parser.add_argument("--iters", type=int, default=210)
    parser.add_argument("--lr", type=float, default=.00009)
    parser.add_argument("--seed", type=int, default=3119)
    args = parser.parse_args()
    stair.configure_torch_backends()
    torch.set_num_threads(1)
    if not args.eval:
        args.out.mkdir(parents=True, exist_ok=False)
        recipe = dict(vars(args), source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest())
        (args.out / "recipe.json").write_text(json.dumps(recipe, default=str, indent=2), encoding="utf-8")
    env, runner = build(args)
    runner.load(str(args.source), load_cfg={"actor": True}, map_location="cuda:0")
    env.unwrapped.common_step_counter = 0
    if args.eval:
        evaluate(env, runner, args)
    else:
        actor = runner.alg.actor
        with torch.no_grad():
            # The source was trained only on zero yaw commands. Start that
            # previously unused channel at zero influence with finite scaling.
            actor.mlp[0].weight[:, 50] = 0.
            actor.obs_normalizer._mean[:, 50] = 0.
            yaw_scale = .16 if args.spawn_heading else .45
            actor.obs_normalizer._std[:, 50] = yaw_scale
            actor.obs_normalizer._var[:, 50] = yaw_scale**2
            actor.distribution.std_param.fill_(.20)
        env.reset()
        runner.learn(num_learning_iterations=args.iters, init_at_random_ep_len=False)
    env.close()


if __name__ == "__main__":
    main()
