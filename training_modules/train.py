import argparse
import os
from gymEnv import CarEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize, VecVideoRecorder

import tensorboard
from training_modules.mlp_mpc_policy import MlpMpcPolicy

ROOT_DIR = r"D:\\Gproject\\code-py"

def make_env(seed: int, dt: float, episode_steps: int,):
    def _thunk():
        env = CarEnv(dt=dt, episode_steps=episode_steps)
        env.seed(seed)
        return env

    return _thunk


def train(args):
    os.environ["ACMPC_T"] = str(args.mpc_horizon)
    policy_cls = MlpMpcPolicy
    env_fns = [
        make_env(
            seed=args.seed + i,
            dt=args.dt,
            episode_steps=args.episode_steps,
        )
        for i in range(args.n_envs)
    ]
    vec_env = VecMonitor(DummyVecEnv(env_fns))
    vec_norm_env = None
    if args.norm_reward:
        vec_norm_env = VecNormalize(
            vec_env,
            norm_obs=True,
            norm_reward=True,
            clip_reward=10.0,
            gamma=args.gamma,
        )
        vec_env = vec_norm_env

    if args.record_video:
        metadata = vec_env.get_attr("metadata")[0]
        render_modes = metadata.get("render.modes", metadata.get("render_modes", []))
        if "rgb_array" not in render_modes:
            print("Video recording disabled: env metadata does not include render mode 'rgb_array'.")
        else:
            # Compatibility shim for gym video recorder APIs that expect:
            # 1) env.render_mode attribute
            # 2) env.render() (no args) returning an rgb array
            vec_env.render_mode = "rgb_array"
            _base_render = vec_env.render
            vec_env.render = lambda *args, **kwargs: _base_render(mode="rgb_array")

            video_folder = os.path.join(args.video_dir, args.run_name)
            vec_env = VecVideoRecorder(
                vec_env,
                video_folder=video_folder,
                record_video_trigger=lambda step: step % args.video_interval == 0,
                video_length=args.video_length,
                name_prefix=args.run_name,
            )


    tb_log = args.tensorboard_log


    model = PPO(
        policy_cls,
        vec_env,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        verbose=1,
        seed=args.seed,
        device=args.device,
        tensorboard_log=tb_log,
        policy_kwargs=dict(log_std_init=args.log_std_init),
    )

    os.makedirs(args.save_dir, exist_ok=True)
    save_path = os.path.join(args.save_dir, args.run_name)
    try:
        model.learn(total_timesteps=args.total_timesteps)
        model.save(save_path)
        print(f"Model saved: {save_path}.zip")
        if vec_norm_env is not None:
            vec_norm_env.save(save_path + "_vecnormalize.pkl")
            print(f"VecNormalize stats saved: {save_path}_vecnormalize.pkl")
    except KeyboardInterrupt:
        interrupt_path = save_path + "_interrupt"
        model.save(interrupt_path)
        print(f"Training interrupted. Model saved: {interrupt_path}.zip")
        if vec_norm_env is not None:
            vec_norm_env.save(interrupt_path + "_vecnormalize.pkl")
            print(f"VecNormalize stats saved: {interrupt_path}_vecnormalize.pkl")
    finally:
        vec_env.close()
def parse_args():
    parser = argparse.ArgumentParser(description="Train PPO on Figure-8 CarEnv.")

    parser.add_argument("--policy", type=str, default="mlp_mpc", choices=["mlp_mpc", "mlp_only"])
    parser.add_argument("--total_timesteps", type=int, default=500000)
    parser.add_argument("--n_envs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")

    parser.add_argument("--run_name", type=str, default="ppo_car_figure8")
    parser.add_argument("--save_dir", type=str, default=os.path.join(ROOT_DIR, "checkpoints"))
    parser.add_argument("--tensorboard_log", type=str, default=os.path.join(ROOT_DIR, "tb_logs"))

    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--episode_steps", type=int, default=400)
    parser.add_argument("--mpc_horizon", type=int, default=5)

    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--n_steps", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_epochs", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--clip_range", type=float, default=0.2)
    parser.add_argument("--ent_coef", type=float, default=0.0)
    parser.add_argument("--vf_coef", type=float, default=0.5)
    parser.add_argument("--max_grad_norm", type=float, default=0.5)
    parser.add_argument("--log_std_init", type=float, default=-0.5)
    parser.add_argument("--norm_reward", action="store_true")
    parser.add_argument("--record_video", dest="record_video", action="store_true")
    parser.add_argument("--no_record_video", dest="record_video", action="store_false")
    parser.set_defaults(record_video=True)
    parser.add_argument("--video_dir", type=str, default=os.path.join(ROOT_DIR, "videos"))
    parser.add_argument("--video_interval", type=int, default=1024)
    parser.add_argument("--video_length", type=int, default=400)

    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
