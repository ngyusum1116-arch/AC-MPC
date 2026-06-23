import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.integrate import odeint

# =================配置参数=================
class Config:
    # 车辆参数
    L = 2.5          # 轴距 (m)
    MAX_STEER = np.deg2rad(30.0)  # 最大转向角
    MAX_SPEED = 20.0   # 最大速度 (m/s)
    MIN_SPEED = 0.0    # 最小速度
    
    # MPC 参数
    N_HORIZON = 10     # 预测时域步数
    DT = 0.1           # 时间步长 (s)
    
    # 权重矩阵 (Q: 状态误差, R: 控制输入, Rd: 控制变化率)
    Q = np.diag([1.0, 1.0, 0.1])      # [x, y, yaw] 误差权重
    R = np.diag([0.1, 0.1])           # [v, delta] 输入权重
    RD = np.diag([0.1, 1.0])          # [dv, ddelta] 输入变化权重

cfg = Config()

# =================车辆模型=================
def kinematic_bicycle_model(state, control, dt):
    """
    运动学自行车模型
    state: [x, y, yaw, v]
    control: [a, delta] (加速度, 转向角)
    """
    x, y, yaw, v = state
    a, delta = control

    # 限制控制量
    delta = np.clip(delta, -cfg.MAX_STEER, cfg.MAX_STEER)
    v_next = v + a * dt
    v_next = np.clip(v_next, cfg.MIN_SPEED, cfg.MAX_SPEED)
    
    # 避免除零和奇异点，简化模型
    if abs(v) < 0.01:
        x_next = x
        y_next = y
        yaw_next = yaw
    else:
        x_next = x + v * np.cos(yaw) * dt
        y_next = y + v * np.sin(yaw) * dt
        yaw_next = yaw + (v / cfg.L) * np.tan(delta) * dt

    return np.array([x_next, y_next, yaw_next, v_next])

# =================参考轨迹生成=================
def generate_figure_eight_trajectory(t_total, dt):
    """生成八字形轨迹"""
    t = np.arange(0, t_total, dt)
    # 参数方程: x = A * sin(w*t), y = A * sin(2*w*t) / 2 (典型的8字)
    # 或者使用更平滑的 Lissajous 曲线
    A = 10.0
    w = 0.2
    cx = A * np.sin(w * t)
    cy = A * np.sin(2 * w * t) / 2
    
    # 计算参考航向角 (数值微分)
    dx = np.gradient(cx, dt)
    dy = np.gradient(cy, dt)
    cyaw = np.arctan2(dy, dx)
    
    # 参考速度 (假设恒定或根据曲率调整，这里设为恒定)
    cv = np.ones_like(t) * 5.0 
    
    return cx, cy, cyaw, cv

# =================MPC 优化核心=================
def mpc_cost_function(u_seq, x0, ref_traj, n_horizon, dt):
    """
    计算MPC代价函数
    u_seq: 优化变量，展平的控制序列 [a0, d0, a1, d1, ...]
    x0: 当前状态 [x, y, yaw, v]
    ref_traj: 参考轨迹列表 [(x_ref, y_ref, yaw_ref, v_ref), ...]
    """
    cost = 0.0
    state = x0.copy()
    
    # 重塑控制序列
    controls = u_seq.reshape(-1, 2)
    
    for i in range(n_horizon):
        if i >= len(ref_traj):
            break
            
        a, delta = controls[i]
        
        # 1. 状态预测
        state = kinematic_bicycle_model(state, [a, delta], dt)
        
        # 2. 状态误差代价
        x_ref, y_ref, yaw_ref, v_ref = ref_traj[i]
        
        # 处理yaw误差 (保持在 -pi 到 pi)
        dyaw = state[2] - yaw_ref
        dyaw = np.arctan2(np.sin(dyaw), np.cos(dyaw))
        
        error = np.array([state[0] - x_ref, state[1] - y_ref, dyaw])
        cost += float(error.T @ cfg.Q @ error)
        
        # 3. 控制输入代价
        u_vec = np.array([a, delta])
        cost += float(u_vec.T @ cfg.R @ u_vec)
        
        # 4. 控制变化率代价 (平滑性)
        if i > 0:
            a_prev, d_prev = controls[i-1]
            du = np.array([a - a_prev, delta - d_prev])
            cost += float(du.T @ cfg.RD @ du)
            
    return cost

def solve_mpc(x0, ref_traj):
    """求解MPC优化问题"""
    n_horizon = cfg.N_HORIZON
    n_vars = n_horizon * 2  # 每个步骤2个控制量: a, delta
    
    # 初始猜测 (全零或保持上一轮控制)
    u0 = np.zeros(n_vars)
    
    # 变量边界: [a_min, a_max, delta_min, delta_max] * N
    # 假设加速度范围 -2.0 到 2.0
    bounds = []
    for _ in range(n_horizon):
        bounds.append((-2.0, 2.0))          # Acceleration
        bounds.append((-cfg.MAX_STEER, cfg.MAX_STEER)) # Steering
        
    # 优化
    result = minimize(
        mpc_cost_function, 
        u0, 
        args=(x0, ref_traj, n_horizon, cfg.DT),
        method='SLSQP',
        bounds=bounds,
        options={'ftol': 1e-4, 'maxiter': 100}
    )
    
    if result.success:
        opt_controls = result.x.reshape(-1, 2)
        return opt_controls[0] # 只返回第一步控制量
    else:
        # 优化失败时的fallback (例如使用PID或上一控制量)
        print("MPC Optimization Failed!")
        return np.array([0.0, 0.0])

# =================主仿真循环=================
def main():
    # 1. 生成轨迹
    T_TOTAL = 40.0
    cx, cy, cyaw, cv = generate_figure_eight_trajectory(T_TOTAL, cfg.DT)
    ref_traj = list(zip(cx, cy, cyaw, cv))
    
    # 2. 初始化车辆状态
    # 从轨迹起点开始，稍微偏移一点以测试跟踪能力
    x0 = np.array([cx[0], cy[0] - 1.0, cyaw[0], cv[0]]) 
    state = x0.copy()
    
    # 存储历史数据用于绘图
    hist_x, hist_y, hist_yaw, hist_v = [], [], [], []
    hist_x.append(state[0])
    hist_y.append(state[1])
    
    current_idx = 0
    
    print("开始 MPC 八字形轨迹跟踪仿真...")
    
    for t in np.arange(0, T_TOTAL, cfg.DT):
        # 获取当前时刻及未来N步的参考轨迹
        end_idx = min(current_idx + cfg.N_HORIZON, len(ref_traj))
        local_ref = ref_traj[current_idx:end_idx]
        
        # 如果参考轨迹不足，用最后一个点填充
        while len(local_ref) < cfg.N_HORIZON:
            local_ref.append(local_ref[-1])
            
        # 求解MPC
        control = solve_mpc(state, local_ref)
        a, delta = control
        
        # 执行控制 (更新状态)
        state = kinematic_bicycle_model(state, [a, delta], cfg.DT)
        
        # 记录数据
        hist_x.append(state[0])
        hist_y.append(state[1])
        hist_yaw.append(state[2])
        hist_v.append(state[3])
        
        # 更新参考轨迹索引 (简单的最近点搜索逻辑，实际项目中应使用投影)
        # 这里简单按时间步进，假设速度匹配良好
        current_idx += 1
        if current_idx >= len(ref_traj):
            break

    # =================绘图=================
    plt.figure(figsize=(10, 8))
    
    # 轨迹对比
    plt.plot(cx, cy, 'r--', label='Reference Trajectory (Figure 8)', linewidth=2)
    plt.plot(hist_x, hist_y, 'b-', label='MPC Controlled Path', linewidth=1.5)
    plt.plot(hist_x[0], hist_y[0], 'go', markersize=10, label='Start')
    plt.plot(hist_x[-1], hist_y[-1], 'mo', markersize=10, label='End')
    
    plt.title('MPC Vehicle Tracking Figure-8 Trajectory')
    plt.xlabel('X [m]')
    plt.ylabel('Y [m]')
    plt.axis('equal')
    plt.grid(True)
    plt.legend()
    
    plt.tight_layout()
    plt.show()
    
    # 可选：绘制速度和转向角
    fig, ax1 = plt.subplots()
    time_steps = np.linspace(0, len(hist_v)*cfg.DT, len(hist_v))
    
    color = 'tab:red'
    ax1.set_xlabel('Time [s]')
    ax1.set_ylabel('Velocity [m/s]', color=color)
    ax1.plot(time_steps, hist_v, color=color, label='Velocity')
    ax1.tick_params(axis='y', labelcolor=color)
    
    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('Steering Angle [deg]', color=color)
    # 由于没有保存历史delta，这里仅做示意，实际需保存hist_delta
    ax2.tick_params(axis='y', labelcolor=color)
    
    plt.title('State Evolution')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()