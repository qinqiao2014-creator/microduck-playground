"""Does the walk policy actually walk forward on flat ground?  Measure, don't assume."""
import os, sys, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataclasses import asdict
import torch, numpy as np
import mjlab_microduck.tasks  # noqa
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

TASK = "Mjlab-Running-Flat-MicroDuck"
CK = sys.argv[1]; VX = float(sys.argv[2]) if len(sys.argv) > 2 else 0.10
WZ = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
configure_torch_backends()
cfg = load_env_cfg(TASK, play=True)
cfg.scene.num_envs = 4
cfg.episode_length_s = 20.0
cmd = cfg.commands["twist"]
cmd.ranges.lin_vel_x = (VX, VX); cmd.ranges.lin_vel_y = (0.0, 0.0)
cmd.ranges.ang_vel_z = (WZ, WZ)
cmd.rel_standing_envs = 0.0; cmd.rel_heading_envs = 0.0
cmd.resampling_time_range = (40.0, 40.0)
if len(sys.argv) > 3 and sys.argv[3] == "podium":
    import skill_climb_rise as sk
    sk.apply_climb_rise(cfg, riser=0.006, n_steps=2, terrain="podium")
    print("[walktest] podium terrain + climb_rise config applied")
pr = cfg.events["reset_base"].params["pose_range"]
pr["x"] = (0.0, 0.0); pr["y"] = (0.0, 0.0); pr["yaw"] = (0.0, 0.0)
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
env = RslRlVecEnvWrapper(env, clip_actions=load_rl_cfg(TASK).clip_actions)
u = env.unwrapped; robot = u.scene["robot"]; dt = u.step_dt
runner = load_runner_cls(TASK)(env, asdict(load_rl_cfg(TASK)), device="cuda:0")
runner.load(CK, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = copy.deepcopy(runner.get_inference_policy(device="cuda:0")).eval()
obs, _ = env.reset()
x00=[0.0]
org = u.scene.env_origins
print(f"walk test vx={VX} wz={WZ} dt={dt} ck={os.path.basename(CK)}")
print(f"{'t':>5} {'x0':>7} {'y0':>7} {'dx':>7} {'z':>7} {'yaw':>7} {'tilt':>5}")
for k in range(int(4.0 / dt)):
    with torch.no_grad():
        a = policy(obs)
    obs, _, dones, _ = env.step(a)
    if k % int(0.25 / dt) == 0:
        p = robot.data.root_link_pos_w - org
        q = robot.data.root_link_quat_w
        # yaw from quaternion (w,x,y,z)
        w, x, y, z = q[0,0], q[0,1], q[0,2], q[0,3]
        yaw = torch.rad2deg(torch.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)))
        g = robot.data.projected_gravity_b
        tilt = torch.rad2deg(torch.acos((-g[0,2]).clamp(-1,1)))
        print(f"{k*dt:5.2f} {p[0,0]:+7.3f} {p[0,1]:+7.3f} {p[0,0]-x00[0]:+7.3f} "
              f"{p[0,2]:+7.3f} {yaw:+7.1f} {tilt:5.1f}")
        if k == 0: x00[0] = float(p[0,0])
    if bool(dones.any()):
        print("  reset at t=%.2f" % (k*dt))
