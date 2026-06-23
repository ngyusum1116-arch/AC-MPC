from torch import nn
import casadi as ca
import numpy as np
from scipy.optimize import root_scalar

def detect(EV,SV_list):
    ego_x = EV.state[0]
    ahead, aft = EV.scan_range
    x_min = ego_x + aft
    x_max = ego_x + ahead
    detect_range = np.array([x_min, x_max])

    SV_in_range = []

    for SV in SV_list:
        SV_x = SV.state[0]
        SV_phi = SV.state[3]

        longitudinal_offsets_global = SV_x + np.cos(SV_phi) * np.array(SV.longitudinal_offsets)

        diff = longitudinal_offsets_global[:, None] - detect_range[None, :]
        prod_vals = np.prod(diff, axis=1)

        if np.any(prod_vals < 0):
            SV_in_range.append(SV)

    return SV_in_range

class Car(nn.Module):
    def __init__(self,name,size,state,u_set,cir_num,mode='lane_follow'):
        super().__init__()
        self.name = name
        self.id = 'car'
        self.size = np.array(size)  # [L, W]
        self.state = np.array(state)  # [x, y, psi, v, delta]
        self.u_set = np.array(u_set)
        self.k = int(cir_num)  # number of circles (>=3)
        self.detect_range = [20,-5]
        self.hazard_zone = np.array([20.0, 3.0])  # [longitudinal, lateral]
        self.Kv = 1.0
        self.Ksteer = 1.0
        self.Kpsi = 1.0
        self.Ky = 1.0
        self.Krep = 1.0
        self.x_bound = type('', (), {})()  # dummy object for bounds
        self.u_bound = type('', (), {})()
        self.CBF_gamma = 1.0
        self.CBF_slack_ub = 1.0
        self.dist_to_road_bound = None
        self.hrsym = None
        self.hsym_group = []
        self.dhsym_group = []
        self.pred_traj = None
        self.x_ref = np.zeros(5)
        self.x_ref_rec = []
        self.traj_rec = []
        self.u_rec = []
        self.pred_traj_rec = []
        self.goal = np.zeros(5)
        self.lane_idx = 0

        self._get_circle_radius(size[1],size[2])

        # kinematics
        self.dt = 0.1
        self._kinematics_casadi()

        # Mode validation
        self._modeset(mode)

    # Init
    def _get_circle_radius(self, L, W):
        def fun(r):
            return L - 2 * np.sqrt(r ** 2 - (0.5 * W) ** 2) - (self.k - 1) * r

        try:
            sol = root_scalar(fun, bracket=[0.5 * W + 1e-6, 10 * L], method='brentq')
            if not sol.converged:
                raise RuntimeError("Failed to find r")
            self.r = sol.root
        except Exception as e:
            raise RuntimeError(f"Circle radius computation failed: {e}")

        offset = np.sqrt(self.r ** 2 - (0.5 * W) ** 2)
        self.longitudinal_offsets = offset + np.linspace(0, (self.k - 1) * self.r, self.k)

    def _kinematics_casadi(self):
        u_sym = ca.SX.sym('u', 2)
        x_sym = ca.SX.sym('x', 5)
        x_dot = ca.SX(5, 1)
        x_dot[0] = x_sym[3] * ca.cos(x_sym[2])
        x_dot[1] = x_sym[3] * ca.sin(x_sym[2])
        x_dot[2] = x_sym[3] * ca.tan(x_sym[4]) / self.size[0]
        x_dot[3] = u_sym[0]
        x_dot[4] = u_sym[1]
        xp_expr = x_sym + x_dot * self.dt
        self.xpsym = ca.Function('xp', [x_sym, u_sym], [xp_expr])


    def _modeset(self,mode):
        valid_modes = {'stopped', 'lane_follow', 'trajectory_track'}
        if mode not in valid_modes:
            raise ValueError(f"Invalid mode. Must be one of: {valid_modes}")
        self.mode = mode

    # Update
    def update_Lane_Index(self, centerlines):
        self.lane_idx = int(np.argmin(np.abs(self.state[1] - np.array(centerlines))))

    def get_Ref_State(self, t):
        if self.mode == 'stopped':
            x_ref = self.state.copy()
            x_ref[3] = 0.0
            x_ref[4] = 0.0
        elif self.mode == 'lane_follow':
            v_ref = 10.0
            x_ref = np.array([v_ref * t, 3.6 * 1.5, 0.0, v_ref, 0.0])
        elif self.mode == 'trajectory_track':
            x_ref = self.goal
        else:
            raise ValueError("Unknown mode")
        return x_ref

    def trajPred(self):
        """Predict trajectory using open-loop (for testing)"""
        # Example: constant control input
        u_test = np.array([0.0, 1.5 * 3.6])
        self.pred_traj = self.xpred_sym(self.state, np.hstack([u_test, 0, 5, 0])).full().T

    def CBF_update(self, EV, x_sym, Np):
        """Update CBF constraints along predicted trajectory"""
        self.hsym_group = []
        self.dhsym_group = []

        pose = self.state[:3]
        h = self.minD2(EV, x_sym, pose)
        self.hsym_group.append(ca.Function('h', [x_sym], [h]))
        self.dhsym_group.append(ca.Function('dh', [x_sym], [ca.jacobian(h, x_sym)]))

        if self.pred_traj is not None:
            for i in range(Np):
                pose = self.pred_traj[i, :3]
                h = self.minD2(EV, x_sym, pose)
                self.hsym_group.append(ca.Function('h', [x_sym], [h]))
                self.dhsym_group.append(ca.Function('dh', [x_sym], [ca.jacobian(h, x_sym)]))

    def minD2(self, EV, x, pose):
        """Minimum squared distance between EV and this car at given pose"""
        x_loc, y_loc, psi_loc = self.global2_Local(x, pose)
        local_test_p = np.kron(np.ones((self.k, 1)), np.array([[x_loc, y_loc]])) + \
                       np.outer(self.longitudinal_offsets, [np.cos(psi_loc), np.sin(psi_loc)])

        test_dist = ca.SX(self.k, EV.k)
        for i in range(EV.k):
            dx = EV.longitudinal_offsets[i] - local_test_p[:, 0]
            dy = local_test_p[:, 1]
            dist = ca.sqrt(dx ** 2 + dy ** 2) - (EV.r + self.r)
            test_dist[:, i] = dist

        return ca.mmin(test_dist ** 2)  # min over all pairs

    def symTrajGen(self, Np, n, u_bound):
        """Generate symbolic predicted trajectory under feedback policy"""
        dt = self.dt
        x0 = ca.SX.sym('x0', 5)
        xref = ca.SX.sym('xref', 5)
        x = x0
        xpred = ca.SX(Np, n)

        for i in range(Np):
            u1 = self.Kv * (x[3] - xref[3])
            u2 = self.Ky * (x[1] - xref[1]) + self.Kpsi * x[2] + self.Ksteer * x[4]
            u1 = ca.fmin(ca.fmax(u1, u_bound['lb'][0]), u_bound['ub'][0])
            u2 = ca.fmin(ca.fmax(u2, u_bound['lb'][1]), u_bound['ub'][1])
            u = ca.vertcat(u1, u2)
            x = x + self.kinematics(x, u) * dt
            xpred[i, :] = x.T

        self.xpred_sym = ca.Function('xpred_sym', [x0, xref], [xpred])

    def keepLaneTrackV(self, centerlines, u_bound):
        u1 = self.Kv * (self.state[3] - self.x_ref[3])
        u2 = self.Ky * (self.state[1] - centerlines[self.lane_idx]) + \
             self.Kpsi * self.state[2] + self.Ksteer * self.state[4]
        u1 = np.clip(u1, u_bound['lb'][0], u_bound['ub'][0])
        u2 = np.clip(u2, u_bound['lb'][1], u_bound['ub'][1])
        return np.array([u1, u2])

    def changeLaneTrackV(self, target_lane_idx, centerlines, u_bound):
        u1 = self.Kv * (self.state[3] - self.x_ref[3])
        u2 = self.Ky * (self.state[1] - centerlines[target_lane_idx]) + \
             self.Kpsi * self.state[2] + self.Ksteer * self.state[4]
        u1 = np.clip(u1, u_bound['lb'][0], u_bound['ub'][0])
        u2 = np.clip(u2, u_bound['lb'][1], u_bound['ub'][1])
        return np.array([u1, u2])

    def evasiveManeuver(self, u_bound):
        Fx_sum, Fy_sum = self.sumForce()
        vx_ref = self.x_ref[3] + Fx_sum
        vy_ref = Fy_sum
        self.x_ref[3] = np.clip(vx_ref, 0, self.x_bound.ub[3])
        psi_ref = self.x_ref[2] + np.arctan2(vy_ref, vx_ref + 1e-6)
        self.x_ref[2] = np.clip(psi_ref, self.x_bound.lb[2], self.x_bound.ub[2])

        u1 = self.Kv * (self.state[3] - self.x_ref[3])
        u2 = self.Kpsi * (self.state[2] - self.x_ref[2]) + self.Ksteer * self.state[4]
        u1 = np.clip(u1, u_bound['lb'][0], u_bound['ub'][0])
        u2 = np.clip(u2, u_bound['lb'][1], u_bound['ub'][1])
        return np.array([u1, u2])

    def avoidRoadShoulder(self, u_bound):
        wall_force = 0.1 / (self.dist_to_road_bound ** 2 + 1e-6)
        if self.state[3] >= 0:
            Fx = -np.sum(wall_force * np.sin(self.state[2]))
            Fy = -np.sum(wall_force * np.cos(self.state[2]))
        else:
            Fx = -np.sum(wall_force * np.sin(-self.state[2]))
            Fy = np.sum(wall_force * np.cos(-self.state[2]))

        vx_ref = self.x_ref[3] + Fx
        vy_ref = Fy
        self.x_ref[3] = np.clip(vx_ref, 0, self.x_bound.ub[3])
        psi_ref = self.x_ref[2] + np.arctan2(vy_ref, vx_ref + 1e-6)
        self.x_ref[2] = np.clip(psi_ref, self.x_bound.lb[2], self.x_bound.ub[2])

        u1 = self.Kv * (self.state[3] - self.x_ref[3])
        u2 = self.Kpsi * (self.state[2] - self.x_ref[2]) + self.Ksteer * self.state[4]
        u1 = np.clip(u1, u_bound['lb'][0], u_bound['ub'][0])
        u2 = np.clip(u2, u_bound['lb'][1], u_bound['ub'][1])
        return np.array([u1, u2])

    def move(self, u):
        self.state = self.xpsym(self.state, u).full().flatten()

    def get_Local_OBSs(self, ENTITIES):
        """Transform other entities to ego vehicle's local frame"""
        obs_local = []
        T = np.array([[1, 0, -self.state[0]],
                      [0, 1, -self.state[1]],
                      [0, 0, 1]])
        R = np.array([[np.cos(self.state[2]), np.sin(self.state[2]), 0],
                      [-np.sin(self.state[2]), np.cos(self.state[2]), 0],
                      [0, 0, 1]])

        for ent in ENTITIES:
            if ent.name == self.name:
                continue
            if ent.id == "ped":
                local_ped = R @ T @ np.array([ent.pos[0], ent.pos[1], 1])
                obs_local.append({
                    'name': ent.name,
                    'id': ent.id,
                    'longitudinal_offsets': local_ped[:2],
                    'r': ent.r
                })
            else:  # car
                local_car = R @ T @ np.array([ent.state[0], ent.state[1], 1])
                psi_local = ent.state[2] - self.state[2]
                local_test_p = np.kron(np.ones((ent.k, 1)), local_car[:2]) + \
                               np.outer(ent.longitudinal_offsets, [np.cos(psi_local), np.sin(psi_local)])
                obs_local.append({
                    'name': ent.name,
                    'id': ent.id,
                    'longitudinal_offsets': local_test_p,
                    'r': ent.r
                })
        return obs_local

    def global2_Local(self, x, pose):
        """Transform global pose to local frame of x"""
        T = np.array([[1, 0, -x[0]],
                      [0, 1, -x[1]],
                      [0, 0, 1]])
        R = np.array([[np.cos(x[2]), np.sin(x[2]), 0],
                      [-np.sin(x[2]), np.cos(x[2]), 0],
                      [0, 0, 1]])
        local_car = R @ T @ np.array([pose[0], pose[1], 1])
        x_loc, y_loc = local_car[0], local_car[1]
        psi_loc = pose[2] - x[2]
        return x_loc, y_loc, psi_loc

    def hazardObsDetection(self, ENTITIES):
        """Detect obstacles in hazard zone"""
        OBSs = [e for e in ENTITIES if e.name != self.name]
        obs_local = self.getLocalOBSs(OBSs)
        self.hazard_obs = []

        xl, xr = 0, self.hazard_zone[0]
        ylow, yup = -0.5 * self.hazard_zone[1], 0.5 * self.hazard_zone[1]

        for i, obs in enumerate(obs_local):
            if obs['id'] == 'car':
                for j in range(len(obs['longitudinal_offsets'])):
                    xc, yc = obs['longitudinal_offsets'][j]
                    rc = obs['r']
                    if (xl - rc < xc < xr + rc) and (ylow - rc < yc < yup + rc):
                        self.hazard_obs.append((OBSs[i], obs['longitudinal_offsets']))
                        break
            else:  # pedestrian
                xc, yc = obs['longitudinal_offsets']
                rc = obs['r']
                if (xl - rc < xc < xr + rc) and (ylow - rc < yc < yup + rc):
                    self.hazard_obs.append((OBSs[i], obs['longitudinal_offsets']))

    def calculateRepulsiveForce(self, sources, target, Krep, r_obs):
        Fx, Fy = 0.0, 0.0
        for src in sources:
            dx = target[0] - src[0]
            dy = target[1] - src[1]
            r_ = np.sqrt(dx ** 2 + dy ** 2) - r_obs - self.r
            if r_ <= 1e-6:
                continue
            Fx += Krep * dx / (r_ ** 3)
            Fy += Krep * dy / (r_ ** 3)
        return Fx, Fy

    def sumForce(self):
        Fx_sum, Fy_sum = 0.0, 0.0
        for obstacle, sources in self.hazard_obs:
            for j in range(self.k):
                target = np.array([self.longitudinal_offsets[j], 0.0])
                Fx, Fy = self.calculateRepulsiveForce(sources, target, obstacle.Krep, obstacle.r)
                Fx_sum += Fx
                Fy_sum += Fy
        return Fx_sum, Fy_sum

    def getRoadShoulderDist(self, road_bound):
        yl, yu = road_bound
        if self.state[2] >= 0:
            self.dist_to_road_bound = yu - self.state[1] - self.r - self.longitudinal_offsets * np.sin(self.state[2])
        else:
            self.dist_to_road_bound = self.state[1] - yl - self.r - self.longitudinal_offsets * np.sin(-self.state[2])