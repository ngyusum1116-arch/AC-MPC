import argparse
import os
import sys
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT_DIR = r"E:\\Gproject\\code-py"
ACMPC_DIR = os.path.join(ROOT_DIR, "acmpc")
if ACMPC_DIR not in sys.path:
    sys.path.append(ACMPC_DIR)

from acmpc.il_env import IL_Env
from training_modules.train import CarEnv


def normalize_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def unwrap_track_heading(psi_wrapped: np.ndarray) -> np.ndarray:
    return np.unwrap(psi_wrapped.astype(np.float64)).astype(np.float32)


def nearest_unwrapped_heading(psi_unwrapped: np.ndarray, idx: int, psi_now: float) -> float:
    base = float(psi_unwrapped[idx])
    candidates = [base - 2.0 * np.pi, base, base + 2.0 * np.pi]
    return min(candidates, key=lambda v: abs(v - psi_now))


def build_cost(
    env: CarEnv,
    ref_idx: int,
    psi_unwrapped: np.ndarray,
    psi_now_unwrapped: float,
    horizon: int,
    device: torch.device,
    q_diag: Tuple[float, float, float, float, float, float, float],
) -> Tuple[torch.Tensor, torch.Tensor]:
    q_x, q_y, q_psi, q_v, q_delta, q_a, q_omega = q_diag
    n_tau = 7
    Q = torch.zeros(horizon, 1, n_tau, n_tau, device=device, dtype=torch.float32)
    p = torch.zeros(horizon, 1, n_tau, device=device, dtype=torch.float32)

    for t in range(horizon):
        ridx = (ref_idx + t) % env.n_track
        x_ref = float(env.track_x[ridx])
        y_ref = float(env.track_y[ridx])
        psi_ref = nearest_unwrapped_heading(psi_unwrapped, ridx, psi_now_unwrapped)
        v_ref = float(env.v_ref)
        delta_ref = 0.0

        q_vec = torch.tensor(
            [q_x, q_y, q_psi, q_v, q_delta, q_a, q_omega],
            device=device,
            dtype=torch.float32,
        )
        Q[t, 0] = torch.diag(q_vec)
        p[t, 0, 0] = -q_x * x_ref
        p[t, 0, 1] = -q_y * y_ref
        p[t, 0, 2] = -q_psi * psi_ref
        p[t, 0, 3] = -q_v * v_ref
        p[t, 0, 4] = -q_delta * delta_ref
        # Linear terms for controls are 0 by default.

    return Q, p


def physical_to_env_action(env: CarEnv, u0: torch.Tensor) -> np.ndarray:
    a_lim = max(abs(float(env.dx.a_min)), abs(float(env.dx.a_max)))
    omega_lim = float(env.dx.omega_max)
    action = np.array(
        [
            float(u0[0].item()) / a_lim,
            float(u0[1].item()) / omega_lim,
        ],
        dtype=np.float32,
    )
    return np.clip(action, env.action_space.low, env.action_space.high)


def run_episode(
    env: CarEnv,
    mpc_env: IL_Env,
    horizon: int,
    max_steps: int,
    lqr_iter: int,
    deterministic_init: bool,
) -> Tuple[dict, float]:
    obs = env.reset()
    if deterministic_init:
        env.state = np.array(
            [float(env.track_x[0]), float(env.track_y[0]), float(env.track_psi[0]), env.v_ref, 0.0],
            dtype=np.float32,
        )
        env.prev_ref_idx = 0
        env.steps = 0
        obs = env._obs_from_state(env.state)
        _ = obs

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    psi_unwrapped = unwrap_track_heading(env.track_psi)
    q_diag = (120.0, 260.0, 140.0, 2.5, 6.0, 1.0, 1.0)
    u_init = torch.zeros(horizon, 1, env.dx.n_ctrl, device=device, dtype=torch.float32)

    xs: List[float] = []
    ys: List[float] = []
    eys: List[float] = []
    epsis: List[float] = []
    vs: List[float] = []
    ep_reward = 0.0
    done_reason = "max_steps"

    for _ in range(max_steps):
        state = env.state.copy()
        ref_idx, _, _, _, _, _, _ = env._tracking_terms(state)
        psi_now_unwrapped = nearest_unwrapped_heading(psi_unwrapped, ref_idx, float(state[2]))

        Q, p = build_cost(
            env=env,
            ref_idx=ref_idx,
            psi_unwrapped=psi_unwrapped,
            psi_now_unwrapped=psi_now_unwrapped,
            horizon=horizon,
            device=device,
            q_diag=q_diag,
        )
        x_init = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        x_mpc, u_mpc = mpc_env.mpc(
            env.dx,
            x_init,
            Q,
            p,
            u_init=u_init,
            lqr_iter_override=lqr_iter,
        )
        u0 = u_mpc[0, 0]
        u_init = u_mpc.detach()

        action = physical_to_env_action(env, u0)
        obs, reward, done, info = env.step(action)
        _ = obs
        ep_reward += float(reward)

        s = info["state"]
        xs.append(float(s[0]))
        ys.append(float(s[1]))
        vs.append(float(s[3]))
        eys.append(float(info["cross_track_error"]))
        epsis.append(float(info["heading_error"]))

        if done:
            done_reason = info.get("done_reason", "env_done")
            break

    traj = {
        "x": np.array(xs, dtype=np.float32),
        "y": np.array(ys, dtype=np.float32),
        "e_y": np.array(eys, dtype=np.float32),
        "e_psi": np.array(epsis, dtype=np.float32),
        "v": np.array(vs, dtype=np.float32),
        "done_reason": done_reason,
    }
    return traj, ep_reward


def save_plots(env: CarEnv, traj: dict, save_dir: str, tag: str) -> None:
    os.makedirs(save_dir, exist_ok=True)

    fig1, ax1 = plt.subplots(figsize=(7, 6))
    ax1.plot(env.track_x, env.track_y, "--", color="gray", linewidth=1.0, label="reference")
    ax1.plot(traj["x"], traj["y"], color="#1f77b4", linewidth=1.6, label="mpc")
    ax1.set_title("Figure-8 Tracking (MPC Only)")
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("y [m]")
    ax1.axis("equal")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    fig1.tight_layout()
    fig1.savefig(os.path.join(save_dir, f"traj_{tag}.png"), dpi=150)
    plt.close(fig1)

    t = np.arange(len(traj["e_y"]), dtype=np.float32) * env.dt
    fig2, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    axes[0].plot(t, traj["e_y"], color="#1f77b4")
    axes[0].set_ylabel("e_y [m]")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(t, traj["e_psi"], color="#ff7f0e")
    axes[1].set_ylabel("e_psi [rad]")
    axes[1].grid(True, alpha=0.3)
    axes[2].plot(t, traj["v"], color="#2ca02c")
    axes[2].set_ylabel("v [m/s]")
    axes[2].set_xlabel("time [s]")
    axes[2].grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(os.path.join(save_dir, f"errors_{tag}.png"), dpi=150)
    plt.close(fig2)


def parse_args():
    parser = argparse.ArgumentParser(description="Run CarEnv with MPC-only controller.")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max_steps", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mpc_horizon", type=int, default=12)
    parser.add_argument("--lqr_iter", type=int, default=20)
    parser.add_argument("--deterministic_init", action="store_true")
    parser.add_argument("--save_dir", type=str, default=os.path.join(ROOT_DIR, "test_outputs_mpc"))

    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--episode_steps", type=int, default=400)
    parser.add_argument("--v_ref", type=float, default=5.0)
    parser.add_argument("--track_a", type=float, default=20.0)
    parser.add_argument("--track_b", type=float, default=10.0)
    parser.add_argument("--n_track", type=int, default=2000)
    parser.add_argument("--search_window", type=int, default=80)
    return parser.parse_args()


def main():
    args = parse_args()
    env = CarEnv(
        dt=args.dt,
        episode_steps=args.episode_steps,
        v_ref=args.v_ref,
        track_a=args.track_a,
        track_b=args.track_b,
        n_track=args.n_track,
        search_window=args.search_window,
    )
    env.seed(args.seed)

    mpc_env = IL_Env("car", lqr_iter=max(args.lqr_iter, 10), mpc_T=args.mpc_horizon)

    rewards = []
    for ep in range(args.episodes):
        traj, ep_reward = run_episode(
            env=env,
            mpc_env=mpc_env,
            horizon=args.mpc_horizon,
            max_steps=args.max_steps,
            lqr_iter=args.lqr_iter,
            deterministic_init=args.deterministic_init,
        )
        rewards.append(ep_reward)
        save_plots(env, traj, args.save_dir, tag=f"ep{ep+1}")
        print(
            f"[Episode {ep+1}] reward={ep_reward:.3f}, "
            f"steps={len(traj['x'])}, done_reason={traj['done_reason']}"
        )

    print(f"Mean reward over {args.episodes} episode(s): {np.mean(rewards):.3f}")
    print(f"Plots saved to: {args.save_dir}")
    env.close()


if __name__ == "__main__":
    main()
