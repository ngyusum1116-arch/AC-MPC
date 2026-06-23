import argparse
import os
import sys
from typing import Optional, Tuple

import numpy as np
import torch

import gym


from acmpc.car import Cardx
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize

ROOT_DIR = r"E:\\Gproject\\code-py"

def _normalize_angle(angle: float) -> float:
    # Normalize an angle to the range [-pi, pi].
    return (angle + np.pi) % (2 * np.pi) - np.pi

def _unnormalize_action(action: np.ndarray, a_max: np.ndarray, omega_max: np.ndarray,) -> np.ndarray:
    # Unnormalize an action from the range [-1, 1] to the original range defined by low and high.
    action[0]=action[0] * a_max
    action[1]=action[1] * omega_max
    return action

class CarEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        dt: float = 0.1,
        episode_steps: int = 400,
        v_ref: float = 8.0,

        a_max: Optional[float] = None,
        omega_max: Optional[float] = None,

        track_a: float = 20.0,
        track_b: float = 10.0,
        n_track: int = 2000,
        search_window: int = 80,

        render_mode: Optional[str] = None,
    ):
        super().__init__()
        self.render_mode = render_mode 

        self.T = int(os.environ["ACMPC_T"])

        self.dx = Cardx(dt=dt)
        self.dt = dt
        self.episode_steps = episode_steps
        self.v_ref = v_ref

        self.a_max = float(self.dx.a_max) if a_max is None else float(a_max)
        self.omega_max = float(self.dx.omega_max) if omega_max is None else float(omega_max)

        self.track_a =track_a
        self.track_b = track_b
        self.n_track = n_track
        self.search_window = search_window

        self.track_x, self.track_y, self.track_psi = self._build_figure8_track()

        self.action_space = gym.spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Observation:
        # [ex, ey, epsi, ev, v, theta, v_ref, psi_ref，ex1, ey1, expsi1, ex2, ey2, epsi2，...]
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(17,), dtype=np.float32)
        self.state_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32)
        self.state_ref_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.T, 5), dtype=np.float32)
        self.state: Optional[np.ndarray] = None
        self.state_ref: Optional[np.ndarray] = None
        self.steps = 0
        self.prev_ref_idx: Optional[int] = None
        self.np_random = np.random.RandomState()

        self.max_cross_track_error = 2.0
        self.max_heading_error = 0.3 * np.pi

    def seed(self, seed: Optional[int] = None):
        if seed is None:
            seed = np.random.randint(0, 2**31 - 1)
        self.np_random = np.random.RandomState(seed)
        return [seed]

    def _build_figure8_track(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        theta = np.linspace(0.0, 2.0 * np.pi, self.n_track, endpoint=False)
        x = self.track_a * np.sin(theta)
        y = self.track_b * np.sin(theta) * np.cos(theta)
        dx_dtheta = self.track_a * np.cos(theta)
        dy_dtheta = self.track_b * np.cos(2.0 * theta)
        # Unwrap to avoid +/-pi discontinuity in the absolute reference heading.
        psi = np.unwrap(np.arctan2(dy_dtheta, dx_dtheta))
        return x, y, psi

    def _nearest_ref_index(self, x: float, y: float) -> Tuple[int, int]:
        if self.prev_ref_idx is None:
            dist2 = (self.track_x - x) ** 2 + (self.track_y - y) ** 2
            idx = int(np.argmin(dist2))
            return idx, 0

        offsets = np.arange(-self.search_window-1, self.search_window + 1)
        candidates = (self.prev_ref_idx + offsets) % self.n_track
        dist2 = (self.track_x[candidates] - x) ** 2 + (self.track_y[candidates] - y) ** 2
        best = int(np.argmin(dist2))
        idx = int(candidates[best])
        delta_idx = int(offsets[best])
        return idx,delta_idx
    
    def _get_future_indices(self, ref_idx, state):
        x, y, psi, v, _ = state
        
        offsets = [20, 40, 80] 
        future_indices = []
        
        for offset in offsets:
            fut_idx = (ref_idx + offset) % self.n_track
            future_indices.append(fut_idx)
            
        return future_indices
    
    def _get_goal_state(self):
        goal_state = np.zeros((self.T, 5), dtype=np.float32)
        step_s = self.v_ref * self.dt
        cur_idx=self.prev_ref_idx

        for t in range(self.T):
            acc = 0.0
            j = cur_idx

            while acc < step_s:
                j_next = (j + 1) % self.n_track
                ds = float(np.hypot(self.track_x[j_next] - self.track_x[j], self.track_y[j_next] - self.track_y[j]))
                if ds < 1e-8:
                    j = j_next
                    if j == cur_idx:
                        break
                    continue
                acc += ds
                j = j_next

            cur_idx = j

            goal_state[t, 0] = self.track_x[cur_idx]
            goal_state[t, 1] = self.track_y[cur_idx]
            goal_state[t, 2] = self.track_psi[cur_idx]
            goal_state[t, 3] = self.v_ref
            goal_state[t, 4] = 0.0

        return goal_state
    
    def _tracking_terms(self, state: np.ndarray):
        x, y, psi, v, _ = state
        ref_idx ,delta_idx= self._nearest_ref_index(x, y)
        x_ref = self.track_x[ref_idx]
        y_ref = self.track_y[ref_idx]
        psi_ref = self.track_psi[ref_idx]

        dx = x_ref - x
        dy = y_ref - y
        c = np.cos(psi)
        s = np.sin(psi)

        # Error in body frame: +x forward, +y left.
        e_x = c * dx + s * dy
        e_y = -s * dx + c * dy
        e_psi= psi_ref-psi
        e_psi = np.arctan2(np.sin(e_psi), np.cos(e_psi))
        e_v = self.v_ref - v

        future_tracking_terms = []
        for idx in self._get_future_indices(ref_idx, state):
            x_ref_future = self.track_x[idx]
            y_ref_future = self.track_y[idx]
            psi_ref_future = self.track_psi[idx]

            dx_future = x_ref_future - x
            dy_future = y_ref_future - y
            c_future = np.cos(psi)
            s_future = np.sin(psi)

            e_x_future = c_future * dx_future + s_future * dy_future
            e_y_future = -s_future * dx_future + c_future * dy_future
            e_psi_future= psi_ref_future-psi
            e_psi_future = np.arctan2(np.sin(e_psi_future), np.cos(e_psi_future))
            future_tracking_terms.extend([e_x_future, e_y_future, e_psi_future])
        return ref_idx, delta_idx, e_x, e_y, e_psi, e_v, psi_ref, future_tracking_terms

    def _get_obs(self, state: np.ndarray) -> np.ndarray:
        _, _, e_x, e_y, e_psi, e_v, psi_ref, future_tracking_terms = self._tracking_terms(state)
        
        obs = np.array(
            [
                e_x,
                e_y,
                e_psi,
                e_v,
                state[3],  # v
                state[4],  # delta
                self.v_ref,
                psi_ref,
                ###future trajectory tracking terms (relative to future reference points)
                future_tracking_terms[0], future_tracking_terms[1], future_tracking_terms[2],
                future_tracking_terms[3], future_tracking_terms[4], future_tracking_terms[5],
                future_tracking_terms[6], future_tracking_terms[7], future_tracking_terms[8],
            ],
            dtype=np.float32,
        )
        return obs


    def _reward(self, state: np.ndarray, action_phy: np.ndarray, delta_idx: int) -> float:
        _, _, _, v, delta = state
        a, omega = action_phy
        _, _, e_x, e_y, e_psi, e_v, _,_ = self._tracking_terms(state)
        

        reward = (
            delta_idx * 1.0
        )
        return reward

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, dict]:
        action_phy = _unnormalize_action(np.asarray(action, dtype=np.float32), self.a_max, self.omega_max)
        x_t = torch.tensor(self.state, dtype=torch.float32).unsqueeze(0)
        u_t = torch.tensor(action_phy, dtype=torch.float32).unsqueeze(0)
        print(f"Step {self.steps}: state={self.state}, action={action_phy}")
        next_state = self.dx(x_t, u_t).detach().cpu().numpy().squeeze(0)
        next_state[2] = _normalize_angle(next_state[2])
        self.state = next_state
        self.steps += 1

        ref_idx, delta_idx, _, e_y, e_psi, _, _, _= self._tracking_terms(self.state)
        reward = self._reward(self.state, action_phy, delta_idx)
        self.prev_ref_idx = ref_idx
        self.state_ref = self._get_goal_state()

        done = False
        done_reason = "running"
        if self.steps >= self.episode_steps:
            done = True
            done_reason = "timeout"
        if abs(e_y) > self.max_cross_track_error:
            reward-=min(-25,-5*self.state[3])
            done = True
            done_reason = "cross_track_limit"
        if abs(e_psi) > self.max_heading_error:
            done = True
            done_reason = "heading_limit"
        if done and done_reason != "timeout":
            reward -= 100.0

        obs = self._get_obs(self.state)
        info = {
            "state": self.state.copy(),
            "state_ref": self.state_ref.copy(),
            "action_phy": action_phy.copy(),
            "ref_idx": ref_idx,
            "cross_track_error": float(e_y),
            "heading_error": float(e_psi),
            "done_reason": done_reason,
        }
        return obs, reward, done, info

    def reset(self):
        start_idx = self.np_random.randint(0, self.n_track)
        x_ref = self.track_x[start_idx]
        y_ref = self.track_y[start_idx]
        psi_ref = self.track_psi[start_idx]

        x0 = x_ref + self.np_random.uniform(low=-0.5, high=0.5)
        y0 = y_ref + self.np_random.uniform(low=-0.5, high=0.5)
        psi0 = psi_ref 
        v0 = 0.0
        delta0 = self.np_random.uniform(low=-0.05, high=0.05)

        self.state = np.array([x0, y0, psi0, v0, delta0], dtype=np.float32)

        self.steps = 0
        self.prev_ref_idx = start_idx
        self.state_ref = self._get_goal_state()
        return self._get_obs(self.state)

    def render(self, mode="human"):
        if self.state is None:
            return None

        if mode == "human":
            _, _, _, e_y, e_psi, _, _, _ = self._tracking_terms(self.state)
            x, y, psi, v, delta = self.state
            print(
                f"x={x:.2f}, y={y:.2f}, psi={psi:.2f}, v={v:.2f}, delta={delta:.2f}, "
                f"e_y={e_y:.2f}, e_psi={e_psi:.2f}"
            )
            return None

        if mode == "rgb_array":
            if not hasattr(self, "_cached_bg"):
                height, width = 480, 640
                self._img_height = height
                self._img_width = width
                
                x_margin = max(2.0, 0.2 * self.track_a)
                y_margin = max(2.0, 0.2 * self.track_b)
                self._x_min = -self.track_a - x_margin
                self._x_max = self.track_a + x_margin
                self._y_min = -self.track_b - y_margin
                self._y_max = self.track_b + y_margin

                bg = np.full((height, width, 3), 255, dtype=np.uint8)
                
                def to_pix(xw, yw):
                    px = ((xw - self._x_min) / (self._x_max - self._x_min) * (width - 1)).astype(np.int32)
                    py = ((1.0 - (yw - self._y_min) / (self._y_max - self._y_min)) * (height - 1)).astype(np.int32)
                    return np.clip(px, 0, width - 1), np.clip(py, 0, height - 1)

                t_px, t_py = to_pix(self.track_x, self.track_y)
                for x, y in zip(t_px, t_py):
                    bg[y, x] = [200, 200, 200]
                
                self._cached_bg = bg
                self._to_pix = to_pix

            img = self._cached_bg.copy()
            
            x, y, psi, _, _ = self.state
            to_pix = self._to_pix
            
            c_px, c_py = to_pix(np.array([x]), np.array([y]))
            cx, cy = int(c_px[0]), int(c_py[0])
            
            radius = 4
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    if dx*dx + dy*dy <= radius*radius:
                        px, py = cx + dx, cy + dy
                        if 0 <= py < self._img_height and 0 <= px < self._img_width:
                            img[py, px] = [220, 50, 50] # 红色

            ref_idx, _, _, _, _, _, _, _ = self._tracking_terms(self.state)
            future_indices = self._get_future_indices(ref_idx, self.state)

            def draw_dot(px_center: int, py_center: int, color, dot_radius: int = 3) -> None:
                for ddy in range(-dot_radius, dot_radius + 1):
                    for ddx in range(-dot_radius, dot_radius + 1):
                        if ddx * ddx + ddy * ddy <= dot_radius * dot_radius:
                            px = px_center + ddx
                            py = py_center + ddy
                            if 0 <= py < self._img_height and 0 <= px < self._img_width:
                                img[py, px] = color

            ref_px, ref_py = to_pix(np.array([self.track_x[ref_idx]]), np.array([self.track_y[ref_idx]]))
            draw_dot(int(ref_px[0]), int(ref_py[0]), [40, 200, 40], dot_radius=4)

            for idx in future_indices:
                fut_px, fut_py = to_pix(np.array([self.track_x[idx]]), np.array([self.track_y[idx]]))
                draw_dot(int(fut_px[0]), int(fut_py[0]), [240, 150, 40], dot_radius=3)

            heading_len_world = 2.0
            hx = x + heading_len_world * np.cos(psi)
            hy = y + heading_len_world * np.sin(psi)
            h_px, h_py = to_pix(np.array([hx]), np.array([hy]))
            hx_i, hy_i = int(h_px[0]), int(h_py[0])
            

            num_points = max(abs(hx_i - cx), abs(hy_i - cy), 1)
            line_x = np.linspace(cx, hx_i, num=num_points, dtype=np.int32)
            line_y = np.linspace(cy, hy_i, num=num_points, dtype=np.int32)
            
            for lx, ly in zip(line_x, line_y):
                if 0 <= ly < self._img_height and 0 <= lx < self._img_width:
                    img[ly, lx] = [50, 80, 220]

            return img

        raise NotImplementedError(f"Unsupported render mode: {mode}")

    def close(self):
        return None