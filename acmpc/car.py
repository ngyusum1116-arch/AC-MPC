import torch
from torch.autograd import Function, Variable
from torch import nn

from mpc import util

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.style.use('bmh')

class Cardx(nn.Module):
    """
    state: [x, y, ψ, v, δ]
      - x, y: position
      - ψ: heading angle
      - v: velocity
      - δ: steer angle

    control: [a, ω]
      - a: acceleration
      - ω: wheel angle rate
    """
    def __init__(
            self,L=2.3,W=1.2,
            dt=0.1,

            a_min=-7.0, a_max=7.0,
            omega_max=float(torch.pi/3),

            cir_num=2,
            device="cpu"
    ):
        super().__init__()
        self.params = Variable(torch.tensor([]))
        self.this_device = device

        self.dt=dt

        self.L = L
        self.W = W

        self.a_min=a_min
        self.a_max=a_max
        self.omega_max=omega_max

        self.cir_num=cir_num

        self.n_state = 5
        self.n_ctrl = 2


    def forward(self,x,u):
        return self.forward_AR(x,u)

    def forward_AR(self,x,u):
        if x.is_cuda:
            this_device = "cuda:0"
        else:
            this_device = "cpu"

        squeeze=x.ndimension()==1

        if squeeze:
            x = x.unsqueeze(0)
            u = u.unsqueeze(0)

        assert x.ndimension() == 2
        assert x.shape[0] == u.shape[0]
        assert x.shape[1] == self.n_state
        assert u.shape[1] == self.n_ctrl
        assert u.ndimension() == 2

        n_batch = x.shape[0]

        if x.is_cuda and not self.params.is_cuda:
            self.params = self.params.cuda()

        px,py,psi,v,delta= torch.unbind(x, dim=1)
        a=u[:,0]
        omega=u[:,1]

        new_px=px+self.dt*v*torch.cos(psi)
        new_py=py+self.dt*v*torch.sin(psi)
        new_psi=psi+self.dt*v*torch.tan(delta)/self.L
        new_v=v+self.dt*a
        new_delta=delta+self.dt*omega

        state=torch.stack([new_px,new_py,new_psi,new_v,new_delta]).t()
        if squeeze:
            state = state.squeeze(0)
        return state

    def get_frame(self, x, ax=None):
        x = util.get_data_maybe(x.view(-1))
        assert len(x) == self.n_state


        px,py,psi,v,delta = torch.unbind(x)

        if ax is None:
            fig, ax = plt.subplots(figsize=(6,6))
        else:
            fig = ax.get_figure()


        ax.plot((0,px), (0, py), color='k')
        ax.set_xlim((-10.0, 10.0))
        ax.set_ylim((-10.0, 10.0))
        return fig, ax
    
    def get_A_B_mat_AR(self, x, u):
        if x.is_cuda:
            this_device = "cuda:0"
        else:
            this_device = "cpu"

        n_grad = x.shape[0]
        A = torch.zeros((n_grad, self.n_state, self.n_state), device=this_device, dtype=x.dtype)
        B = torch.zeros((n_grad, self.n_state, self.n_ctrl), device=this_device, dtype=x.dtype)

        psi = x[:, 2]
        v = x[:, 3]
        delta = x[:, 4]

        cos_psi = torch.cos(psi)
        sin_psi = torch.sin(psi)
        tan_delta = torch.tan(delta)
        sec_delta_sq = 1.0 / (torch.cos(delta) ** 2)

        A[:, 0, 0] = 1.0
        A[:, 0, 2] = -self.dt * v * sin_psi
        A[:, 0, 3] = self.dt * cos_psi

        A[:, 1, 1] = 1.0
        A[:, 1, 2] = self.dt * v * cos_psi
        A[:, 1, 3] = self.dt * sin_psi

        A[:, 2, 2] = 1.0
        A[:, 2, 3] = self.dt * tan_delta / self.L
        A[:, 2, 4] = self.dt * v * sec_delta_sq / self.L

        A[:, 3, 3] = 1.0
        A[:, 4, 4] = 1.0

        B[:, 3, 0] = self.dt
        B[:, 4, 1] = self.dt

        return A, B
    
    def grad_input(self, x, u):
        squeeze = x.ndimension() == 1
        if squeeze:
            x = x.unsqueeze(0)
            u = u.unsqueeze(0)

        R_vec, S_vec = self.get_A_B_mat_AR(x, u)

        if squeeze:
            R_vec = R_vec.squeeze(0)
            S_vec = S_vec.squeeze(0)

        return R_vec, S_vec

if __name__ == '__main__':
    # For debugging
    dx = Cardx()
    n_batch, T = 8, 50
    # print(dx.get_true_obj())
    # u = torch.zeros(T, n_batch, dx.n_ctrl)
    u = torch.full((T, n_batch, dx.n_ctrl), 0.0)
    u[:, :, 0] += 0.752 * 9.806
    u[:, :, 1] += 0.1
    xinit = torch.zeros(n_batch, dx.n_state)
    xinit[:, 3] = 1.0   # q_w = 1.0
    x = xinit
    for t in range(T):
        x = dx(x, u[t])
        print("x")
        print(x)
        fig, ax = dx.get_frame(x[0])
        fig.savefig('../img/{:03d}.png'.format(t))
        plt.close(fig)

    vid_file = 'car_vid.mp4'
    if os.path.exists(vid_file):
        os.remove(vid_file)
    cmd = ('(D:/ffmpeg-8.0.1-essentials_build/bin/ffmpeg '
            '-r 32 -f image2 -i ../img/%03d.png -vcodec '
            'libx264 -crf 25 -pix_fmt yuv420p {}) &').format(
        vid_file
    )
    os.system(cmd)
    # for t in range(T):
    #     os.remove('img/{:03d}.png'.format(t))
