"""Collect physically visited stair states for reverse-curriculum resets."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import torch

import run_ray_stairs as route
import train_own_stair as stair


@torch.inference_mode()
def collect(source: Path, seed: int, envs: int, goal_features: bool = False,
            climb_speed: float = .13, position_brake_time: float = .13,
            action_history: bool = False, match_route: bool = False, riser: float = .012,
            rise_tolerance: float = 0., ray_max_rise: float = .060) -> dict:
    args = SimpleNamespace(seed=seed, envs=envs, riser=riser, steps=2, walking_rewards=True,
                           lr=2e-5, save_every=5, iters=5, speed=.13, brake_distance=.035,
                           exit_accel=0., seconds=14. if match_route else 9., legacy_approach=False,
                           climb_speed=climb_speed, position_brake_time=position_brake_time,
                           rise_tolerance=rise_tolerance, ray_max_rise=ray_max_rise,
                           upper_climb_speed=.13 if match_route else None,
                           out=Path("logs/rsl_rl/own_stair/_state_bank"))
    env, runner = stair.build(args, configure_env=lambda cfg: route.configure(cfg, args))
    raw = env.unwrapped
    runner.load(str(stair.SOURCE), load_cfg={"actor": True}, map_location=raw.device)
    walk = deepcopy(runner.get_inference_policy(device=raw.device))
    runner.load(str(source), load_cfg={"actor": True}, map_location=raw.device)
    climb = runner.get_inference_policy(device=raw.device)
    raw.common_step_counter = 0
    obs, _ = env.reset()
    samples = {key: [] for key in ("approach", "lead", "pair", "near_pair", "stood",
                                   "second_start")}
    actions = {f"{key}_action": [] for key in samples} if action_history else {}
    ended = torch.zeros(envs, dtype=torch.bool, device=raw.device)
    recorded = {key: ended.clone() for key in samples}
    entered_first = ended.clone()
    valid_first = ended.clone()
    first_geom = raw.sim.mj_model.geom("terrain_1")
    actual_edge = float(first_geom.pos[0] - first_geom.size[0])
    for _ in range(round(args.seconds / raw.step_dt)):
        state = getattr(raw, "stair_route", None)
        if state is None:
            action = walk(obs)
        else:
            on_stair = (state["phase"] == 1) | (state["phase"] == 2)
            climb_obs = obs
            if goal_features:
                climb_obs = obs.clone()
                origin = raw.scene.env_origins
                climb_obs["actor"][:, -6:] = stair.mdp.stair_transfer_features(
                    raw, state["target_x"] - origin[:, 0], state["target_z"] - origin[:, 2],
                    stair.skill.TREAD,
                )
            action = torch.where(on_stair[:, None], climb(climb_obs), walk(obs))
        obs, _, done, _ = env.step(action)
        state = raw.stair_route
        contact = raw._single_stair_state[1]
        live = ~ended & ~done.bool() & ~state["skipped"]
        if match_route:
            first_entry = live & (state["phase"] == 1) & (state["index"] == 0) & ~entered_first
            entered_first |= first_entry
            _, toes = stair.mdp._stair_sole_extent_x(raw)
            gap = actual_edge - toes.amax(dim=1)
            speed = raw.scene["robot"].data.root_link_lin_vel_w[:, :2].norm(dim=1)
            valid_first |= first_entry & (gap >= .014) & (gap <= .040) & (speed < .035)
            live &= valid_first & ~state["premature_contact"]
        on_first = live & (state["phase"] == 1) & (state["index"] == 0)
        # The first frame of index 1 is the actual switch to the upper actor.
        on_second = live & (state["phase"] == 1) & (state["index"] == 1) & (state["completed"] >= 1)
        ready = round(.1 / raw.step_dt)
        qualified = {
            "approach": on_first & (first_entry if match_route else (state["ready_steps"] >= ready)),
            "lead": on_first & (contact["lead_steps"] >= 3) & contact["upright"],
            "pair": on_first & (state["hold_steps"] >= 8),
            "near_pair": on_first & contact["lead_ok"] & contact["upright"] & contact["support"].all(dim=1),
            "stood": live & (state["phase"] == 2) & (state["index"] == 0)
                     & (state["hold_steps"] >= round(1. / raw.step_dt)) & ~state["premature_contact"],
            "second_start": on_second & ~state["premature_contact"],
        }
        for key, mask in qualified.items():
            mask = mask & ~recorded[key]
            if bool(mask.any()):
                qpos = raw.sim.data.qpos[mask].clone()
                qpos[:, :3] -= raw.scene.env_origins[mask]
                qvel = raw.sim.data.qvel[mask]
                samples[key].append(torch.cat((qpos, qvel), dim=1).cpu())
                if action_history:
                    actions[f"{key}_action"].append(raw.action_manager.action[mask].cpu())
                recorded[key] |= mask
        ended |= done.bool()
        finished = ended | recorded["second_start"] if match_route else ended
        if bool(finished.all()):
            break
    env.close()
    return {**samples, **actions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--envs", type=int, default=512)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--goal-features", action="store_true")
    parser.add_argument("--action-history", action="store_true")
    parser.add_argument("--match-route", action="store_true",
                        help="Use fixed route timing and save only legal handoff states.")
    parser.add_argument("--allow-partial", action="store_true",
                        help="Save available legal states even when the first actor cannot reach the upper tread yet.")
    parser.add_argument("--climb-speed", type=float, default=.13)
    parser.add_argument("--riser", type=float, default=.012)
    parser.add_argument("--rise-tolerance", type=float, default=0.)
    parser.add_argument("--ray-max-rise", type=float, default=.060,
                        help="Tallest step the ray controller recognises, in meters. "
                             "Must be at least the riser being collected on.")
    parser.add_argument("--seed", type=int, default=1671)
    args = parser.parse_args()
    if not 0 <= args.rise_tolerance <= .0001:
        parser.error("Ray rise tolerance must be between zero and 0.1 mm.")
    if not .0035 <= args.ray_max_rise < float("inf"):
        parser.error("Ray max rise must be at least 3.5 mm.")
    stair.configure_torch_backends()
    torch.set_num_threads(1)
    merged = {}
    for i, path in enumerate(args.source):
        batch = collect(path, args.seed + i * 19, args.envs, args.goal_features, args.climb_speed,
                        action_history=args.action_history, match_route=args.match_route, riser=args.riser,
                        rise_tolerance=args.rise_tolerance,
                        ray_max_rise=args.ray_max_rise)
        print(path, {key: sum(len(group) for group in chunks) for key, chunks in batch.items()}, flush=True)
        for key, chunks in batch.items():
            merged.setdefault(key, []).extend(chunks)
    bank = {key: torch.cat(chunks) for key, chunks in merged.items() if chunks}
    if args.match_route and not args.allow_partial:
        required = ("approach", "lead", "pair", "second_start")
        missing = [key for key in required if key not in bank]
        if missing:
            raise RuntimeError(f"No legal route samples for {', '.join(missing)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bank, args.out)
    print(args.out, {key: len(value) for key, value in bank.items()}, flush=True)


if __name__ == "__main__":
    main()
