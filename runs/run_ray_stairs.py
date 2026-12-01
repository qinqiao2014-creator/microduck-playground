"""Evaluate flat walking, ray-triggered step-ups, and walking off the staircase."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch

from mjlab.managers import EventTermCfg
from mjlab.sensor import GridPatternCfg, ObjRef, RayCastSensorCfg

import train_own_stair as stair


def configure(cfg, args):
    cfg.episode_length_s = args.seconds
    cfg.events["reset_base"].params["pose_range"]["x"] = (-0.075, -0.005)
    cfg.events.pop("brake_on_tread")
    cfg.rewards.pop("loaded_landing")
    for sensor in cfg.scene.sensors:
        if sensor.name.startswith("stair_tread_contact_"):
            sensor.fields = ("found", "force", "normal")
            sensor.reduce = "maxforce"
    resolution = getattr(args, "ray_resolution", .0025)
    cfg.scene.sensors += (RayCastSensorCfg(
        name="stair_forward_scan",
        frame=ObjRef(type="body", name="trunk_base", entity="robot"),
        pattern=GridPatternCfg(size=(0.50, 2 * resolution), resolution=resolution),
        ray_alignment="yaw", include_geom_groups=(0,), max_distance=0.35,
    ),)
    cfg.events["ray_stair_route"] = EventTermCfg(
        func=stair.mdp.stair_route_command, mode="step",
        params={"num_treads": args.steps, "tread_depth": stair.skill.TREAD,
                "walk_speed": args.speed, "climb_speed": getattr(args, "climb_speed", None) or args.speed,
                "brake_distance": args.brake_distance, "exit_accel": args.exit_accel,
                "position_before_step": not args.legacy_approach,
                "position_stop_gap": getattr(args, "position_gap", .038),
                "position_brake_time": getattr(args, "position_brake_time", 0.),
                "upper_climb_speed": getattr(args, "upper_climb_speed", None),
                "follow_speed": getattr(args, "follow_speed", None),
                "follow_offset": getattr(args, "follow_offset", 0.),
                "heading_kp": getattr(args, "heading_kp", 0.),
                "hold_on_pair": getattr(args, "hold_on_pair", False),
                "heading_tolerance": getattr(args, "heading_tolerance", .16),
                "steer_exit": not bool(getattr(args, "exit_policy", None)),
                "rise_tolerance": getattr(args, "rise_tolerance", 0.),
                "ray_max_rise": getattr(args, "ray_max_rise", .060),
                "position_toe_prediction": getattr(args, "position_toe_prediction", 0.)},
    )


@torch.inference_mode()
def replay_rays(raw):
    scan = raw.scene["stair_forward_scan"].data
    points = scan.hit_pos_w.reshape(raw.num_envs, 3, -1, 3)[:, 1]
    distance = scan.distances.reshape(raw.num_envs, 3, -1)[:, 1]
    stride = max(1, points.shape[1] // 20)
    sample = slice(points.shape[1] // 2, None, stride)
    points, distance = points[:, sample], distance[:, sample]
    visible = (distance >= 0) & (points[..., 0] > scan.pos_w[:, :1] + .01)
    return torch.cat((points, torch.where(visible, distance, torch.nan)[..., None]), dim=2).half()


@torch.inference_mode()
def evaluate(env, walk, climb, args, trail=None, upper=None, exit_actor=None):
    raw = env.unwrapped
    robot = raw.scene["robot"].data
    obs, _ = env.reset()
    ended = torch.zeros(raw.num_envs, device=raw.device, dtype=torch.bool)
    passed, seen, engaged, resumed, fell, skipped = (ended.clone() for _ in range(6))
    premature = ended.clone()
    valid_start = ended.clone()
    second_started = ended.clone()
    last_position_gap = torch.zeros_like(robot.root_link_pos_w[:, 0])
    last_position_speed = last_position_gap.clone()
    highest = torch.zeros_like(ended, dtype=torch.long)
    toe_at_start = torch.zeros_like(robot.root_link_pos_w[:, 0])
    speed_at_start = toe_at_start.clone()
    edge_error_at_start = toe_at_start.clone()
    yaw_at_start = toe_at_start.clone()
    yaw_at_exit = toe_at_start.clone()
    furthest_on_top = torch.zeros_like(toe_at_start)
    position_seen = ended.clone()
    last_frame = torch.zeros_like(highest)
    treads = [raw.sim.mj_model.geom(f"terrain_{level}") for level in range(1, args.steps + 1)]
    first_geom = treads[0]
    actual_edge = float(first_geom.pos[0] - first_geom.size[0])
    platform = raw.sim.mj_model.geom(f"terrain_{args.steps + 1}")
    platform_edge = float(platform.pos[0] - platform.size[0])
    restore_flat_walk = getattr(args, "restore_flat_walk", False)
    platform_walk = ended.clone()
    restored = ended.clone()
    switch_distance = toe_at_start.clone()
    ground = raw.sim.mj_model.geom("terrain_0")
    top_heights = [float(geom.pos[2] + geom.size[2]) for geom in (ground, *treads)]
    geometry = {"rises_mm": [round(1000 * (high - low), 4)
                             for low, high in zip(top_heights, top_heights[1:])],
                "treads_mm": [round(2000 * float(geom.size[0]), 4) for geom in treads]}
    clear_action_on_handoff = getattr(args, "clear_action_on_handoff", False)
    clear_action_on_exit = getattr(args, "clear_action_on_exit", False)
    if clear_action_on_handoff or clear_action_on_exit:
        manager = raw.observation_manager
        action_term = manager.active_terms["actor"].index("actions")
        widths = [shape[0] for shape in manager.group_obs_term_dim["actor"]]
        start = sum(widths[:action_term])
        action_slice = slice(start, start + widths[action_term])
        previous_climb_index = torch.full_like(highest, -1)
        previous_exit = ended.clone()
    trail_on_pair = getattr(args, "trail_on_pair", False)
    using_trail = ended.clone()
    guard = None
    guard_strength = getattr(args, "foothold_guard", 0.)
    trailing_assist = getattr(args, "trailing_assist", 0.)
    load_gated_assist = getattr(args, "load_gated_assist", False)
    hip_heading_gain = getattr(args, "hip_heading", 0.)
    hip_heading = None
    if hip_heading_gain > 0:
        from stair_foothold_guard import StairHipHeading
        hip_heading = StairHipHeading(raw, hip_heading_gain)
    exit_bank = getattr(args, "collect_exit_starts", None)
    exit_poses, exit_actions = [], []
    demo_path = getattr(args, "collect_climb_examples", None)
    examples = {key: [] for key in ("actor", "action", "rollout", "target", "settling")}
    offset_options = getattr(args, "first_goal_offset_sweep", None)
    first_goal_offsets = getattr(args, "first_goal_offsets", (0., 0.))
    goal_offsets = None
    if offset_options or any(first_goal_offsets):
        options = torch.tensor(offset_options or [first_goal_offsets], device=raw.device)
        offset_groups = torch.arange(raw.num_envs, device=raw.device) % len(options)
        goal_offsets = options[offset_groups]
    if guard_strength > 0 or trailing_assist > 0:
        from stair_foothold_guard import StairFootholdGuard
        guard = StairFootholdGuard(raw, args.steps, guard_strength, trailing_assist, load_gated_assist)
    history = []
    if args.capture:
        history.append((raw.sim.data.qpos.clone(), torch.zeros_like(highest),
                        torch.zeros_like(highest), torch.zeros_like(highest),
                        torch.full_like(toe_at_start, torch.nan), speed_at_start.clone(),
                        robot.root_link_pos_w[:, 0] - platform_edge, premature.clone(), replay_rays(raw),
                        platform_walk.clone()))

    for frame in range(1, round(args.seconds / raw.step_dt) + 1):
        route = getattr(raw, "stair_route", None)
        if route is None:
            action = walk(obs)
        else:
            on_stairs = (route["phase"] == 1) | (route["phase"] == 2)
            climb_obs = obs
            if args.climb_goal_features:
                climb_obs = obs.clone()
                origin = raw.scene.env_origins
                target_x = route["target_x"] - origin[:, 0]
                if goal_offsets is not None:
                    contact = raw._single_stair_state[1]
                    lead = contact["lead_ok"] & (contact["target_index"] == route["index"])
                    trim = torch.where(lead, goal_offsets[:, 1], goal_offsets[:, 0])
                    target_x = target_x + torch.where(route["index"] == 0, trim, 0.)
                climb_obs["actor"][:, -6:] = stair.mdp.stair_transfer_features(
                    raw, target_x, route["target_z"] - origin[:, 2],
                    stair.skill.TREAD,
                )
            if clear_action_on_handoff:
                climb_index = torch.where(on_stairs, route["index"], -1)
                handoff = on_stairs & (climb_index != previous_climb_index)
                climb_obs["actor"][handoff, action_slice] = 0.
                previous_climb_index = climb_index
            contact_obs = climb_obs
            if args.climb_contact_features or args.upper_contact_features:
                contact_obs = climb_obs.clone()
                contact_obs["actor"][:, 53:55] = stair.mdp.stair_transfer_contact_observation(
                    raw, args.steps, route["index"],
                )[:, 2:]
            step_action = climb(contact_obs if args.climb_contact_features else climb_obs)
            if trail is not None:
                contact = raw._single_stair_state[1]
                lead_planted = contact["lead_ok"] & (contact["target_index"] == route["index"])
                if trail_on_pair:
                    needs_recovery = lead_planted & contact["support"].all(dim=1) & ~contact["pair"]
                    using_trail = on_stairs & (route["index"] == 0) & (using_trail | needs_recovery)
                else:
                    using_trail = lead_planted | (route["phase"] == 2)
                step_action = torch.where(using_trail[:, None], trail(climb_obs), step_action)
            if upper is not None:
                upper_obs = contact_obs if args.upper_contact_features else climb_obs
                step_action = torch.where((route["index"] > 0)[:, None], upper(upper_obs), step_action)
            if guard is not None:
                step_action = guard(step_action, route)
            if demo_path is not None:
                recording = ((route["phase"] == 1) & ~ended & ~passed & valid_start
                             & ~route["premature_contact"])
                rows = recording.nonzero().flatten()
                if len(rows):
                    label = step_action[rows]
                    if env.clip_actions is not None:
                        label = label.clamp(-env.clip_actions, env.clip_actions)
                    examples["actor"].append(climb_obs["actor"][rows].to(torch.float16).cpu())
                    examples["action"].append(label.to(torch.float16).cpu())
                    examples["rollout"].append(rows.cpu())
                    examples["target"].append(route["index"][rows].cpu())
                    examples["settling"].append((route["hold_steps"][rows] >= 8).cpu())
            walk_obs = obs
            if clear_action_on_exit:
                exiting = route["phase"] == 3
                walk_obs = obs.clone()
                walk_obs["actor"][exiting & ~previous_exit, action_slice] = 0.
                previous_exit = exiting
            walk_action = walk(walk_obs)
            if hip_heading is not None:
                walk_action = hip_heading(walk_action, route)
            if exit_actor is not None:
                exiting = route["phase"] == 3
                if restore_flat_walk:
                    heels, _ = stair.mdp._stair_sole_extent_x(raw)
                    # The final tread center was set by the ray-based route.
                    estimated_edge = route["target_x"] + .5 * stair.skill.TREAD
                    soles_clear = (heels >= estimated_edge[:, None] + .002).all(dim=1)
                    upright = robot.projected_gravity_b[:, 2] < -.96
                    moving_forward = robot.root_link_lin_vel_w[:, 0] > .025
                    switch = (exiting & ~ended & ~passed & ~platform_walk
                              & soles_clear & upright & moving_forward)
                    switch_distance = torch.where(switch, robot.root_link_pos_w[:, 0] - platform_edge,
                                                  switch_distance)
                    platform_walk = exiting & (platform_walk | switch)
                    restored |= switch
                walk_action = torch.where((exiting & ~platform_walk)[:, None], exit_actor(walk_obs), walk_action)
            action = torch.where(on_stairs[:, None], step_action, walk_action)
        obs, _, dones, _ = env.step(action)
        route = raw.stair_route
        live = ~ended & ~passed & ~dones.bool()
        speed = robot.root_link_lin_vel_w[:, :2].norm(dim=1)
        first_start = live & ~engaged & (route["phase"] == 1)
        _, toes = stair.mdp._stair_sole_extent_x(raw)
        toe_at_start = torch.where(first_start, actual_edge - toes.amax(dim=1), toe_at_start)
        speed_at_start = torch.where(first_start, speed, speed_at_start)
        edge_error_at_start = torch.where(first_start, (route["first_edge_x"] - actual_edge).abs(), edge_error_at_start)
        q = robot.root_link_quat_w
        yaw = torch.atan2(2. * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]),
                          1. - 2. * (q[:, 2].square() + q[:, 3].square()))
        yaw_at_start = torch.where(first_start, yaw.abs(), yaw_at_start)
        valid_start |= first_start & (toe_at_start >= .014) & (toe_at_start <= .040) & (speed < .035)
        positioning = live & (route["phase"] == 4)
        position_seen |= positioning
        last_position_gap = torch.where(positioning, actual_edge - toes.amax(dim=1), last_position_gap)
        last_position_speed = torch.where(positioning, speed, last_position_speed)
        seen |= live & route["seen"]
        engaged |= live & (route["phase"] == 1)
        second_started |= live & (route["phase"] == 1) & (route["index"] == 1)
        on_top = live & (route["phase"] == 3)
        if exit_bank is not None:
            entering_top = on_top & ~resumed & valid_start & ~route["premature_contact"]
            entering_top &= route["completed"] == args.steps
            if bool(entering_top.any()):
                pose = raw.sim.data.qpos[entering_top].clone()
                pose[:, :3] -= raw.scene.env_origins[entering_top]
                exit_poses.append(torch.cat((pose, raw.sim.data.qvel[entering_top]), dim=1).cpu())
                exit_actions.append(raw.action_manager.action[entering_top].cpu())
        yaw_at_exit = torch.where(on_top & ~resumed, yaw.abs(), yaw_at_exit)
        resumed |= on_top
        skipped |= live & route["skipped"]
        premature |= live & route["premature_contact"]
        highest = torch.where(live, torch.maximum(highest, route["completed"]), highest)
        top_distance = robot.root_link_pos_w[:, 0] - platform_edge
        furthest_on_top = torch.where(on_top, torch.maximum(furthest_on_top, top_distance), furthest_on_top)
        passed |= on_top & (highest == args.steps) & (top_distance >= .14) & valid_start & ~premature
        fell |= ~ended & ~passed & raw.termination_manager.terminated
        last_frame[(~ended & ~passed & dones.bool()) | (passed & (last_frame == 0))] = frame
        ended |= dones.bool()
        if args.capture:
            history.append((raw.sim.data.qpos.clone(), route["phase"].clone(),
                            route["index"].clone(), route["hold_steps"].clone(),
                            torch.where(route["seen"], route["toe_gap"], torch.nan), speed.clone(),
                            top_distance.clone(), premature.clone(), replay_rays(raw), platform_walk.clone()))
        if bool((ended | passed).all()):
            break

    if exit_bank is not None:
        if not exit_poses:
            raise RuntimeError("No rollout completed both ordered holds before the walk handoff.")
        exit_bank.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"approach": torch.cat(exit_poses), "approach_action": torch.cat(exit_actions)}, exit_bank)
        print(f"TOP_STARTS {sum(len(poses) for poses in exit_poses)}", flush=True)

    if demo_path is not None:
        if not examples["actor"]:
            raise RuntimeError("No rollout began from a verified toe-distance handoff.")
        tensors = {key: torch.cat(chunks) for key, chunks in examples.items()}
        qualified = torch.where(valid_start & ~premature, highest, 0).cpu()
        keep = qualified[tensors["rollout"]] > tensors["target"]
        if not bool(keep.any()):
            raise RuntimeError("No ordered one-second stands yielded climbing demonstrations.")
        demo_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({key: value[keep] for key, value in tensors.items()}, demo_path)
        print(f"CLIMB_EXAMPLES {int(keep.sum())} frames from {int((qualified > 0).sum())} rollouts", flush=True)

    if args.capture:
        eligible = passed if bool(passed.any()) else (engaged if bool(engaged.any()) else seen)
        rows = eligible.nonzero().flatten()
        if args.capture_env is not None:
            row = args.capture_env
        elif len(rows):
            row = int(rows[last_frame[rows].argsort()[len(rows) // 2]])
        else:
            row = 0
        stop = int(last_frame[row]) or len(history) - 1
        if bool(ended[row]) and not bool(passed[row]):
            stop -= 1  # The termination step can already contain a reset pose.
        args.capture.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            **{key: torch.stack([entry[i][row] for entry in history[:stop + 1]]).cpu()
               for i, key in enumerate(("qpos", "phase", "target", "hold_steps", "toe_gap", "speed",
                                        "top_distance", "premature_upper_contact", "scan_hits", "platform_walk"))},
            "origin": raw.scene.env_origins[row].cpu(), "dt": raw.step_dt,
            "steps": args.steps, "riser": args.riser, "row": row,
            "geometry": geometry, "first_actual_toe_gap": float(toe_at_start[row]),
            "ray_resolution": args.ray_resolution,
            "rise_tolerance": getattr(args, "rise_tolerance", 0.),
            "ray_max_rise": getattr(args, "ray_max_rise", .060),
            "walk": str(args.walk), "climb": str(args.climb), "passed": bool(passed[row]),
            "upper": str(args.upper) if args.upper else None,
            "exit_policy": str(args.exit_policy) if getattr(args, "exit_policy", None) else None,
            "stood": int(highest[row]), "fell": bool(fell[row]),
            "position_before_step": not args.legacy_approach,
            "clear_action_on_handoff": clear_action_on_handoff,
            "clear_action_on_exit": clear_action_on_exit,
            "foothold_guard": guard_strength, "trailing_assist": trailing_assist,
            "load_gated_assist": load_gated_assist,
            "hip_heading": hip_heading_gain,
            "position_toe_prediction": getattr(args, "position_toe_prediction", 0.),
            "first_goal_offsets": list(first_goal_offsets),
        }, args.capture)

    starts_in_band = engaged & (toe_at_start >= 0.014) & (toe_at_start <= 0.040)
    settled_start = starts_in_band & (speed_at_start < 0.035)
    stalled = position_seen & ~engaged
    valid_exit = resumed & (highest == args.steps) & valid_start & ~premature
    unfinished_exit = valid_exit & ~passed
    yaw_degrees = torch.rad2deg(yaw_at_start)
    yaw_bands = []
    for low, high in ((0, 10), (10, 20), (20, 35), (35, 181)):
        group = settled_start & (yaw_degrees >= low) & (yaw_degrees < high)
        yaw_bands.append({"range_deg": [low, high], "started": int(group.sum()),
                          "stood_first": int((group & (highest >= 1)).sum()),
                          "walked_on_platform": int((group & passed).sum())})
    toe_sweep = []
    if getattr(args, "position_toe_sweep", None):
        sizes = torch.arange(raw.num_envs, device=raw.device) % len(args.position_toe_sweep)
        for index, prediction in enumerate(args.position_toe_sweep):
            group = sizes == index
            toe_sweep.append({"seconds": prediction, "episodes": int(group.sum()),
                              "positioned": int((group & position_seen).sum()),
                              "valid_handoff": int((group & valid_start).sum()),
                              "stood_first": int((group & (highest >= 1)).sum()),
                              "walked_on_platform": int((group & passed).sum())})
    offset_sweep = []
    if offset_options:
        for index, offsets in enumerate(offset_options):
            group = offset_groups == index
            legal = group & valid_start & ~premature
            offset_sweep.append({"offsets_mm": [1000 * value for value in offsets],
                                 "episodes": int(group.sum()), "valid_handoff": int((group & valid_start).sum()),
                                 "stood_first": int((legal & (highest >= 1)).sum()),
                                 "stood_second": int((legal & (highest >= 2)).sum()),
                                 "early_upper": int((group & premature).sum()),
                                 "walked_on_platform": int((group & passed).sum())})
    print("RAY_ROUTE " + json.dumps({
        "episodes": raw.num_envs, "detected": int(seen.sum()), "engaged": int(engaged.sum()),
        "geometry": geometry,
        "positioned": int(position_seen.sum()), "started_in_band": int(starts_in_band.sum()),
        "started_still_in_band": int(settled_start.sum()),
        "started_second": int(second_started.sum()),
        "stalled_positioning": {
            "too_close": int((stalled & (last_position_gap < .014)).sum()),
            "too_far": int((stalled & (last_position_gap > .040)).sum()),
            "in_band": int((stalled & (last_position_gap >= .014) & (last_position_gap <= .040)).sum()),
            "in_band_slow": int((stalled & (last_position_gap >= .014) & (last_position_gap <= .040)
                                 & (last_position_speed < .035)).sum()),
        },
        "median_start_speed_mps": round(float(speed_at_start[engaged].median()), 3) if bool(engaged.any()) else None,
        "p90_edge_error_mm": round(float(edge_error_at_start[engaged].quantile(.9)) * 1000, 2) if bool(engaged.any()) else None,
        "p90_start_yaw_deg": round(float(yaw_degrees[engaged].quantile(.9)), 1) if bool(engaged.any()) else None,
        "handoff_by_yaw": yaw_bands,
        "toe_prediction_sweep": toe_sweep,
        "first_goal_offset_sweep": offset_sweep,
        "stood_by_level": [int((highest >= level).sum()) for level in range(1, args.steps + 1)],
        "resumed": int(resumed.sum()), "walked_on_platform": int(passed.sum()),
        "verified_stands_before_exit": int(valid_exit.sum()),
        **({"restored_flat_walk": int((valid_exit & restored).sum()),
            "passed_using_flat_walk": int((passed & restored).sum()),
            "median_flat_walk_switch_mm": round(float(switch_distance[valid_exit & restored].median()) * 1000, 1)
            if bool((valid_exit & restored).any()) else None} if restore_flat_walk else {}),
        "failed_exit_falls": int((unfinished_exit & fell).sum()),
        "failed_exit_median_distance_mm": round(float(furthest_on_top[unfinished_exit].median()) * 1000, 1) if bool(unfinished_exit.any()) else None,
        "failed_exit_median_yaw_deg": round(float(torch.rad2deg(yaw_at_exit[unfinished_exit].median())), 1) if bool(unfinished_exit.any()) else None,
        "fell_before_finish": int(fell.sum()), "stepped_ahead": int(skipped.sum()),
        "premature_upper_contact": int(premature.sum()),
        "foothold_guard_interventions": int(guard.intervened.sum()) if guard is not None else 0,
        "trailing_assist_interventions": int(guard.trailing_intervened.sum()) if guard is not None else 0,
    }), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walk", type=Path, default=stair.SOURCE)
    parser.add_argument("--climb", type=Path, default=Path(
        "logs/rsl_rl/own_stair/own6798_6mm_calibrated/model_10.pt"))
    parser.add_argument("--trail", type=Path, help="A goal-aware actor for following the planted foot.")
    parser.add_argument("--trail-on-pair", action="store_true",
                        help="Hand off only when both feet are loaded but the stance overhangs.")
    parser.add_argument("--upper", type=Path, help="A goal-aware actor for steps that start on a tread.")
    parser.add_argument("--exit-policy", type=Path, help="The walking actor used after both verified stands.")
    parser.add_argument("--restore-flat-walk", action="store_true",
                        help="Use the exit actor to clear the stair edge, then restore the original walk actor.")
    parser.add_argument("--collect-exit-starts", type=Path,
                        help="Save actual states at the verified top-platform handoff.")
    parser.add_argument("--collect-climb-examples", type=Path,
                        help="Record the observations and applied actions of verified ordered stands.")
    parser.add_argument("--out", type=Path, default=Path("logs/rsl_rl/own_stair/_ray_route"))
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--capture-env", type=int)
    parser.add_argument("--legacy-approach", action="store_true",
                        help="Compare against switching on trunk distance alone.")
    parser.add_argument("--climb-goal-features", action="store_true",
                        help="Use the trained climbing actor's six tread-relative goal features.")
    parser.add_argument("--first-goal-offsets", type=float, nargs=2, default=(0., 0.), metavar=("LEAD", "TRAIL"),
                        help="Trim first-tread aiming before and after the leading sole plants, in meters.")
    parser.add_argument("--first-goal-offset-sweep", type=float, nargs=2, action="append", metavar=("LEAD", "TRAIL"),
                        help="Compare first-tread aim settings in one simulation batch.")
    parser.add_argument("--climb-contact-features", action="store_true")
    parser.add_argument("--upper-contact-features", action="store_true")
    parser.add_argument("--clear-action-on-handoff", action="store_true",
                        help="Clear the climbing actor's previous-action observation for one handoff frame.")
    parser.add_argument("--clear-action-on-exit", action="store_true",
                        help="Clear the walking actor's previous-action observation for one exit frame.")
    parser.add_argument("--envs", type=int, default=128)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--riser", type=float, default=0.006)
    parser.add_argument("--speed", type=float, default=0.13)
    parser.add_argument("--climb-speed", type=float)
    parser.add_argument("--upper-climb-speed", type=float)
    parser.add_argument("--follow-speed", type=float,
                        help="Forward speed once the first foot has planted on the current tread.")
    parser.add_argument("--follow-offset", type=float, default=0.,
                        help="Extra fore-aft brake target while waiting for the trailing sole.")
    parser.add_argument("--hold-on-pair", action="store_true",
                        help="Stop commanding forward motion as soon as the full stance is on the tread.")
    parser.add_argument("--foothold-guard", type=float, default=0.,
                        help="Correct learned swing targets predicted to cross the next riser.")
    parser.add_argument("--trailing-assist", type=float, default=0.,
                        help="Assist the trailing sole in clearing the riser and reaching the tread.")
    parser.add_argument("--load-gated-assist", action="store_true",
                        help="Assist only when the leading sole can support the weight transfer.")
    parser.add_argument("--heading-kp", type=float, default=0.,
                        help="Closed-loop yaw gain for a walking actor trained to turn.")
    parser.add_argument("--brake-distance", type=float, default=0.035)
    parser.add_argument("--position-gap", type=float, default=0.038)
    parser.add_argument("--hip-heading", type=float, default=0.,
                        help="Correct approach heading through the inherited hip yaw actions.")
    parser.add_argument("--heading-tolerance", type=float, default=.16,
                        help="Largest heading error in radians allowed at handoff with steering enabled.")
    parser.add_argument("--position-brake-time", type=float, default=0.)
    parser.add_argument("--rise-tolerance", type=float, default=0.,
                        help="Numerical tolerance in meters at the ray step-height limit.")
    parser.add_argument("--ray-max-rise", type=float, default=.060,
                        help="Maximum step height recognized by the ray controller, in meters.")
    parser.add_argument("--position-toe-prediction", type=float, default=0.,
                        help="Account for moving toe tips when choosing when to start braking.")
    parser.add_argument("--position-toe-sweep", type=float, nargs="+",
                        help="Compare toe predictions in simultaneous independent environments.")
    parser.add_argument("--ray-resolution", type=float, default=.0025)
    parser.add_argument("--exit-accel", type=float, default=0.0,
                        help="Optional speed ramp on the top platform, in m/s^2.")
    parser.add_argument("--seed", type=int, default=1207)
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()
    if args.restore_flat_walk and not args.exit_policy:
        parser.error("Restoring flat walking requires an exit policy for the transition.")
    if (args.steps < 1 or args.riser < 0 or args.envs < 1 or args.seconds <= 0
            or args.exit_accel < 0 or args.speed <= 0 or args.brake_distance <= 0):
        parser.error("Expected positive steps, environments, duration, speed and brake distance.")
    if args.capture_env is not None and not 0 <= args.capture_env < args.envs:
        parser.error("--capture-env must name an existing environment.")
    if not .001 <= args.ray_resolution <= .025:
        parser.error("Ray spacing must be between 1 and 25 mm.")
    if not -.025 <= args.follow_offset <= .025:
        parser.error("Trailing-foot brake offset must be within ±25 mm.")
    if args.heading_kp < 0:
        parser.error("Heading feedback gain must be nonnegative.")
    if not 0 <= args.hip_heading <= 1:
        parser.error("Hip heading correction gain must be between zero and one.")
    if not 0 < args.heading_tolerance <= 3.15:
        parser.error("Heading tolerance must be above zero and at most 3.15 radians.")
    if not 0 <= args.position_toe_prediction <= .20:
        parser.error("Toe prediction must be between zero and .20 seconds.")
    if not 0 <= args.rise_tolerance <= .0001:
        parser.error("Ray rise tolerance must be between zero and 0.1 mm.")
    if not .0035 <= args.ray_max_rise < float("inf"):
        parser.error("The ray step-height limit must be finite and at least 3.5 mm.")
    if args.position_toe_sweep and (args.capture or args.envs < len(args.position_toe_sweep)
                                    or any(not 0 <= value <= .20 for value in args.position_toe_sweep)):
        parser.error("Toe prediction sweeps need one or more environments per setting and no replay capture.")
    if not 0 <= args.foothold_guard <= 2:
        parser.error("Foothold correction strength must be between zero and two.")
    if not 0 <= args.trailing_assist <= 1:
        parser.error("Trailing sole correction strength must be between zero and one.")
    if args.load_gated_assist and not args.trailing_assist:
        parser.error("The load gate requires trailing sole assistance.")
    if (args.trail or args.upper) and not args.climb_goal_features:
        parser.error("Additional climbing actors require --climb-goal-features.")
    if args.trail_on_pair and not args.trail:
        parser.error("Pair recovery requires a trailing policy.")
    if (args.climb_contact_features or args.upper_contact_features) and not args.climb_goal_features:
        parser.error("Contact observations require a goal-aware climbing actor.")
    if args.clear_action_on_handoff and not args.climb_goal_features:
        parser.error("Clearing handoff action observations requires a goal-aware climbing actor.")
    all_offsets = [args.first_goal_offsets, *(args.first_goal_offset_sweep or [])]
    if any(abs(value) > .015 for offsets in all_offsets for value in offsets):
        parser.error("First-tread aim trims must stay within 15 mm of the ray target.")
    if any(any(offsets) for offsets in all_offsets) and not args.climb_goal_features:
        parser.error("First-tread aim trims require a goal-aware climbing actor.")
    if args.first_goal_offset_sweep and (args.capture or args.envs < len(args.first_goal_offset_sweep)):
        parser.error("First-tread aim sweeps need environments for every setting and no replay capture.")
    if args.collect_climb_examples and (not args.climb_goal_features or args.climb_contact_features
                                        or args.upper_contact_features):
        parser.error("Climbing examples require the shared goal observation schema.")
    if args.upper_contact_features and not args.upper:
        parser.error("Upper contact features require an upper policy.")
    if any(value is not None and not 0 < value <= .35
           for value in (args.climb_speed, args.upper_climb_speed, args.follow_speed)):
        parser.error("Climbing speeds must be above zero and at most .35 m/s.")
    args.walking_rewards = True
    args.lr = 2e-5
    args.save_every = args.iters = 5
    stair.configure_torch_backends()
    torch.set_num_threads(1)
    env, runner = stair.build(args, configure_env=lambda cfg: configure(cfg, args))
    if args.position_toe_sweep:
        raw = env.unwrapped
        predictions = torch.tensor(args.position_toe_sweep, device=raw.device)
        groups = torch.arange(raw.num_envs, device=raw.device) % len(predictions)
        term = raw.event_manager.get_term_cfg("ray_stair_route")
        term.params["position_toe_prediction"] = predictions[groups]
    runner.load(str(args.walk), load_cfg={"actor": True}, map_location="cuda:0")
    walk = deepcopy(runner.get_inference_policy(device="cuda:0"))
    runner.load(str(args.climb), load_cfg={"actor": True}, map_location="cuda:0")
    climb = runner.get_inference_policy(device="cuda:0")
    trail = upper = exit_actor = None
    if args.trail or args.upper or args.exit_policy:
        climb = deepcopy(climb)
    if args.trail:
        runner.load(str(args.trail), load_cfg={"actor": True}, map_location="cuda:0")
        trail = deepcopy(runner.get_inference_policy(device="cuda:0"))
    if args.upper:
        runner.load(str(args.upper), load_cfg={"actor": True}, map_location="cuda:0")
        upper = runner.get_inference_policy(device="cuda:0")
    if args.exit_policy:
        if upper is not None:
            upper = deepcopy(upper)
        runner.load(str(args.exit_policy), load_cfg={"actor": True}, map_location="cuda:0")
        exit_actor = runner.get_inference_policy(device="cuda:0")
    env.unwrapped.common_step_counter = 0
    evaluate(env, walk, climb, args, trail, upper, exit_actor)
    env.close()


if __name__ == "__main__":
    main()
