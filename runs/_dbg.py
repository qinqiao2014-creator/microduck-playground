import os,sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataclasses import asdict
import torch
import mjlab_microduck.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
import skill_climb_step as sk
TASK="Mjlab-Running-Flat-MicroDuck"
configure_torch_backends()
cfg=load_env_cfg(TASK,play=True); ag=load_rl_cfg(TASK)
cfg.scene.num_envs=2; cfg.seed=0
sk.apply_climb_step(cfg,riser=0.012,n_steps=2,terrain="stair")
c=cfg.commands["twist"]; c.rel_standing_envs=0.0; c.resampling_time_range=(1e6,1e6)
cfg.episode_length_s=8.0
env=ManagerBasedRlEnv(cfg=cfg,device="cuda:0"); env=RslRlVecEnvWrapper(env,clip_actions=ag.clip_actions)
r=load_runner_cls(TASK)(env,asdict(ag),device="cuda:0")
r.load("logs/rsl_rl/velocity_v9/2026-11-03_23-28-59_v10_climb1c/model_10842.pt",load_cfg={"actor":True},strict=True,map_location="cuda:0")
pol=r.get_inference_policy(device="cuda:0")
obs,_=env.reset(); u=env.unwrapped; rob=u.scene["robot"]
fc=sk.SceneEntityCfg("robot",body_names=sk.FOOT_BODIES)
ids=__import__("duck_v8").ankle_indices(u,fc)
cb=u.command_manager.get_command("twist")
ox=u.scene.env_origins[:,0]; oz=u.scene.env_origins[:,2]
for k in range(200):
  with torch.no_grad(): a=pol(obs)
  obs,_,d,_=env.step(a)
  if k%15==0 or k<3:
    rx=(rob.data.root_link_pos_w[:,0]-ox)
    rz=(rob.data.root_link_pos_w[:,2]-oz)
    fz=rob.data.body_link_pose_w[:,ids,2]-oz[:,None]
    lv=sk.level_now(u,fc,0.012,2)
    print(f"k={k:3d} cmd={float(cb[0,0]):.2f}/{float(cb[1,0]):.2f} x={float(rx[0]):+.3f} z={float(rz[0]):.3f} feet={[round(float(v)*1000,1) for v in fz[0]]} lv={float(lv[0]):.0f} done={bool(d[0])}")
