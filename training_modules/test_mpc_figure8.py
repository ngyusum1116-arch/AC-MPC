import argparse
import os
import sys
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT_DIR = r"E:\\Gproject\\code-py"
ACMPC_DIR = os.path.join(ROOT_DIR, "acmpc")
if ACMPC_DIR not in sys.path:
    sys.path.append(ACMPC_DIR)

from acmpc.car import Cardx
from acmpc.il_env import IL_Env


def normalize_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def build_figure8(track_a: float, track_b: float, n_track: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    theta = np.linspace(0.0, 2.0 * np.pi, n_track, endpoint=False)
    x = track_a * np.sin(theta)
    y = track_b * np.sin(theta) * np.cos(theta)
    dx_dtheta = track_a * np.cos(theta)
    dy_dtheta = track_b * np.cos(2.0 * theta)
    psi = np.arctan2(dy_dtheta, dx_dtheta)
    return x.astype(np.float32), y.astype(np.float32), psi.astype(np.float32)


def nearest_idx(track_x: np.ndarray, track_y: np.ndarray, x: float, y: float, prev: int, window: int) -> int:
    if prev < 0:
        d2 = (track_x - x) ** 2 + (track_y - y) ** 2
        return int(np.argmin(d2))
    offsets = np.arange(-window, window + 1)
    cand = (prev + offsets) % track_x.shape[0]
    d2 = (track_x[cand] - x) ** 2 + (track_y[cand] - y) ** 2
    return int(cand[int(np.argmin(d2))])


def main():
    parser = argparse.ArgumentParser(description="Normal MPC test on figure-8 trajectory.")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--mpc_horizon", type=int, default=10)
    parser.add_argument("--track_a", type=float, default=20.0)
    parser.add_argument("--track_b", type=float, default=10.0)
    parser.add_argument("--n_track", type=int, default=2000)
    parser.add_argument("--v_ref", type=float, default=8.0)
    parser.add_argument("--save_dir", type=str, default=os.path.join(ROOT_DIR, "test_outputs"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dx = Cardx(dt=args.dt, device=device)
    mpc_env = IL_Env("car", lqr_iter=30, mpc_T=args.mpc_horizon)

    tx, ty, tpsi = build_figure8(args.track_a, args.track_b, args.n_track)

    state = np.array([tx[0], ty[0], tpsi[0], args.v_ref, 0.0], dtype=np.float32)
    prev_idx = 0
    T = args.mpc_horizon

    # Hand-crafted MPC cost.
    qx, qy, qpsi, qv, qdelta = 60.0, 120.0, 50.0, 5.0, 2.0
    qa, qomega = 0.3, 0.3

    xs, ys = [float(state[0])], [float(state[1])]
    for _ in range(args.steps):
        idx = nearest_idx(tx, ty, float(state[0]), float(state[1]), prev_idx, window=80)
        prev_idx = idx

        Q = torch.zeros(T, 1, 7, 7, device=device, dtype=torch.float32)
        p = torch.zeros(T, 1, 7, device=device, dtype=torch.float32)

        for t in range(T):
            ridx = (idx + t) % args.n_track
            xr = float(tx[ridx])
            yr = float(ty[ridx])
            psir = float(tpsi[ridx])
            vr = float(args.v_ref)
            deltaref = 0.0

            qdiag = torch.tensor([qx, qy, qpsi, qv, qdelta, qa, qomega], device=device, dtype=torch.float32)
            Q[t, 0] = torch.diag(qdiag)
            p[t, 0, 0] = -qx * xr
            p[t, 0, 1] = -qy * yr
            p[t, 0, 2] = -qpsi * psir
            p[t, 0, 3] = -qv * vr
            p[t, 0, 4] = -qdelta * deltaref

        xinit = torch.tensor(state, device=device, dtype=torch.float32).unsqueeze(0)
        x_mpc, u_mpc = mpc_env.mpc(dx, xinit, Q, p, lqr_iter_override=20)
        u0 = u_mpc[0, 0].detach()

        x_next = dx(xinit, u0.unsqueeze(0)).squeeze(0).detach().cpu().numpy().astype(np.float32)
        x_next[2] = normalize_angle(float(x_next[2]))
        state = x_next
        xs.append(float(state[0]))
        ys.append(float(state[1]))

    os.makedirs(args.save_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(tx, ty, "--", color="gray", label="reference")
    ax.plot(xs, ys, "-", color="#d62728", label="normal mpc")
    ax.set_title("Figure-8 tracking with normal MPC")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend()
    out_path = os.path.join(args.save_dir, "mpc_figure8.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
