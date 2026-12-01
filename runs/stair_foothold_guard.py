"""Kinematic guard for a learned stair actor approaching the next riser."""

from __future__ import annotations

import torch

import train_own_stair as stair


class StairFootholdGuard:
    def __init__(self, env, num_treads: int, strength: float, trailing_strength: float = 0.,
                 load_gated: bool = False):
        self.env = env
        self.num_treads = num_treads
        self.strength = strength
        self.trailing_strength = trailing_strength
        self.load_gated = load_gated
        self.robot = env.scene["robot"]
        self.term = env.action_manager.get_term("joint_pos")
        names = tuple(f"{side}_{joint}" for side in ("left", "right")
                      for joint in ("hip_pitch", "knee", "ankle"))
        leg_joints, _ = self.robot.find_joints(names, preserve_order=True)
        self.joints = torch.tensor(leg_joints, device=env.device).reshape(2, 3)
        self.sim_joints = self.robot.indexing.joint_ids[self.joints]
        self.action_cols = torch.tensor([self.term.target_names.index(name) for name in names],
                                        device=env.device).reshape(2, 3)
        geoms, _ = self.robot.find_geoms(("left_foot_collision", "right_foot_collision"),
                                          preserve_order=True)
        self.soles = torch.tensor(geoms, device=env.device)
        if load_gated:
            bodies, _ = self.robot.find_bodies(("trunk_base",), preserve_order=True)
            self.trunk = int(self.robot.indexing.body_ids[bodies[0]])
            model = env.sim.mj_model
            self.weight = float(model.body_subtreemass[self.trunk] * abs(model.opt.gravity[2]))
        self.intervened = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.trailing_intervened = self.intervened.clone()

    def __call__(self, action: torch.Tensor, route: dict[str, torch.Tensor]) -> torch.Tensor:
        robot = self.robot.data
        heel_x, toe_x = stair.mdp._stair_sole_extent_x(self.env)
        bottom = stair.mdp._stair_foot_bottom(self.env)
        toe_point = robot.geom_pos_w[:, self.soles].clone()
        toe_point[:, :, 0] = toe_x
        anchor = self.env.sim.data.xanchor[:, self.sim_joints]
        axis = self.env.sim.data.xaxis[:, self.sim_joints]
        jacobian = torch.cross(axis, toe_point[:, :, None] - anchor, dim=-1)
        jac_x, jac_z = jacobian[..., 0], jacobian[..., 2]

        scale, offset = self.term.scale, self.term.offset
        if isinstance(scale, torch.Tensor):
            scale = scale[:, self.action_cols]
        if isinstance(offset, torch.Tensor):
            offset = offset[:, self.action_cols]
        policy_target = action[:, self.action_cols] * scale + offset - robot.encoder_bias[:, self.joints]
        commanded_delta = (policy_target - robot.joint_pos[:, self.joints]).clamp(-.25, .25)
        advance = .65 * (jac_x * commanded_delta).sum(dim=-1)
        prior = self.env._single_stair_state[1]
        target_matches = prior["target_index"] == route["index"]
        planted = target_matches[:, None] & prior["support"]
        if self.trailing_strength > 0:
            rise = .65 * (jac_z * commanded_delta).sum(dim=-1)
            assist = self._guide_trailing(route, prior, planted, heel_x, toe_x, bottom,
                                          jac_x, jac_z, advance, rise)
            action[:, self.action_cols] += assist / scale
        if not self.strength:
            return action

        drift = .055 * robot.root_link_lin_vel_w[:, :1].clamp(0., .3)
        limit = route["target_x"][:, None] + stair.skill.TREAD * .5 - .005
        overshoot = (toe_x + advance + drift - limit).clamp(0., .025)

        active = (route["phase"] == 1) & (route["index"] + 1 < self.num_treads)
        swing = (bottom >= route["target_z"][:, None] - .003) & ~planted
        amount = overshoot * (active[:, None] & swing).float()
        self.intervened |= (amount > .0005).any(dim=1)

        # Shift the swing backward while keeping its height to first order.
        z_component = (jac_x * jac_z).sum(dim=-1) / (jac_z.square().sum(dim=-1) + .00004)
        horizontal = jac_x - z_component[..., None] * jac_z
        gain = (jac_x * horizontal).sum(dim=-1) + .00012
        correction = (-self.strength * amount[..., None] * horizontal / gain[..., None]).clamp(-.22, .22)
        action[:, self.action_cols] += correction / scale
        return action

    def _guide_trailing(self, route, prior, planted, heel, toe, bottom, jac_x, jac_z, advance, rise):
        lead = prior["lead_foot"]
        rows = torch.arange(self.env.num_envs, device=self.env.device)
        lead_loaded = (lead >= 0) & planted[rows, lead.clamp_min(0)]
        trailing = torch.arange(2, device=self.env.device) != lead[:, None]
        center = (heel + toe) * .5
        goal_x = route["target_x"][:, None]
        goal_z = route["target_z"][:, None]
        edge = goal_x - stair.skill.TREAD * .5
        near_riser = (toe > edge - .025) & (heel < edge + .004)
        active = ((route["phase"] == 1) & lead_loaded & ~prior["pair"])[:, None] & trailing & near_riser
        confidence = self._support_confidence(route, lead, heel, toe) if self.load_gated else 1.

        # Clear the riser before moving forward. Lower once the full sole is inside.
        clear = bottom >= goal_z + .005
        forward = (goal_x - center).clamp(0., .012)
        desired_x = torch.where(clear, forward, torch.minimum(forward, (edge - toe).clamp_min(0.)))
        inside = heel >= edge + .002
        desired_z = (goal_z + torch.where(inside, .001, .008) - bottom).clamp(-.007, .010)
        error_x = (desired_x - advance).clamp(-.010, .014)
        error_z = (desired_z - rise).clamp(-.008, .012)

        xx = jac_x.square().sum(dim=-1) + .00020
        zz = jac_z.square().sum(dim=-1) + .00020
        xz = (jac_x * jac_z).sum(dim=-1)
        denominator = xx * zz - xz.square()
        x_weight = (zz * error_x - xz * error_z) / denominator
        z_weight = (xx * error_z - xz * error_x) / denominator
        correction = x_weight[..., None] * jac_x + z_weight[..., None] * jac_z
        strength = active.float() * confidence
        self.trailing_intervened |= (strength > 0).any(dim=1)
        return (correction * self.trailing_strength).clamp(-.18, .18) * strength[..., None]

    def _support_confidence(self, route, lead, heel, toe):
        rows = torch.arange(self.env.num_envs, device=self.env.device)
        stance = lead.clamp_min(0)
        forces = []
        for tread in range(self.num_treads):
            contact = self.env.scene[f"stair_tread_contact_{tread}"].data
            vertical = contact.force[..., 0].clamp_min(0.) * contact.normal[..., 2].abs()
            forces.append(torch.where(contact.found > 0, vertical, 0.))
        support = torch.stack(forces, dim=1)[rows, route["index"], stance]
        load = ((support / self.weight - .22) / .40).clamp(0., 1.)
        capture = (self.env.sim.data.subtree_com[:, self.trunk, :2]
                   + .10 * self.robot.data.root_link_lin_vel_w[:, :2])
        stance_y = self.robot.data.geom_pos_w[:, self.soles, 1][rows, stance]
        above_stance = ((capture[:, 0] >= heel[rows, stance] - .015)
                        & ((capture[:, 1] - stance_y).abs() < .042))
        below_next_riser = toe[rows, stance] <= route["target_x"] + stair.skill.TREAD * .5 + .003
        return (load * above_stance.float() * below_next_riser.float())[:, None]


class StairHipHeading:
    """Steer the inherited walking action through the yaw joints of the feet."""

    def __init__(self, env, gain: float):
        self.env, self.gain = env, gain
        self.robot = env.scene["robot"]
        self.term = env.action_manager.get_term("joint_pos")
        names = ("left_hip_yaw", "right_hip_yaw")
        joints, _ = self.robot.find_joints(names, preserve_order=True)
        self.joints = torch.tensor(joints, device=env.device)
        self.sim_joints = self.robot.indexing.joint_ids[self.joints]
        self.action_cols = [self.term.target_names.index(name) for name in names]
        self.bias = torch.zeros((env.num_envs, 2), device=env.device)

    def __call__(self, action: torch.Tensor, route: dict[str, torch.Tensor]) -> torch.Tensor:
        data = self.robot.data
        forward = stair.mdp.matrix_from_quat(data.root_link_quat_w)[:, :, 0]
        yaw = torch.atan2(forward[:, 1], forward[:, 0])
        error = stair.mdp.wrap_to_pi(route["approach_heading"] - yaw)
        on_approach = (route["phase"] == 0) | (route["phase"] == 4)
        sole_height = stair.mdp._stair_foot_bottom(self.env) - self.env.scene.env_origins[:, 2:3]
        grounded = sole_height < .004
        axis_z = self.env.sim.data.xaxis[:, self.sim_joints, 2]
        # A fixed sole turns the trunk opposite to the hinge direction. A
        # swinging sole turns with it and can land facing the desired heading.
        direction = torch.where(grounded, -axis_z, axis_z)
        target_bias = (self.gain * error[:, None] * direction).clamp(-.24, .24)
        target_bias *= on_approach[:, None] & grounded.any(dim=1, keepdim=True)
        self.bias.lerp_(target_bias, .33)
        self.bias[self.env.episode_length_buf <= 1] = 0.

        scale, offset = self.term.scale, self.term.offset
        if isinstance(scale, torch.Tensor):
            scale = scale[:, self.action_cols]
        if isinstance(offset, torch.Tensor):
            offset = offset[:, self.action_cols]
        base = action[:, self.action_cols] * scale + offset
        limits = data.soft_joint_pos_limits[:, self.joints]
        corrected = (base + self.bias).clamp(limits[..., 0], limits[..., 1])
        action[:, self.action_cols] = torch.where(on_approach[:, None], (corrected - offset) / scale,
                                                 action[:, self.action_cols])
        return action
