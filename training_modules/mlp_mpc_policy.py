import sys
import os
import torch

CAR_PATH = "./acmpc/"


sys.path.append(CAR_PATH)

import car
import il_env

from typing import Callable, Dict, List, Optional, Tuple, Type, Union

from gym import spaces
import torch as th
from torch import nn

from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy


class CustomNetwork(nn.Module):
    """
    Custom network for policy and value function.
    It receives as input the features extracted by the features extractor.

    :param feature_dim: dimension of the features extracted with the features_extractor (e.g. features from a CNN)
    :param last_layer_dim_pi: (int) number of units for the last layer of the policy network
    :param last_layer_dim_vf: (int) number of units for the last layer of the value network
    """

    def __init__(
        self,
        feature_dim: int,
        last_layer_dim_pi: int = 2,
        last_layer_dim_vf: int = 512,
    ):
        super().__init__()

        self.features_in_dim = feature_dim

        # IMPORTANT:
        # Save output dimensions, used to create the distributions
        self.latent_dim_pi = last_layer_dim_pi
        self.latent_dim_vf = last_layer_dim_vf


        self.T = int(os.environ["ACMPC_T"])
        self.n_o = 7
        self.n_output = self.n_o * self.T
        self.device = th.device("cuda" if th.cuda.is_available() else "cpu")
        self.predictions = th.zeros((self.T, 1, 7), device=self.device)

        # Policy network
        self.policy_net = nn.Sequential(
            nn.Linear(self.features_in_dim, 512), nn.GELU(),
            nn.Linear(512, 512), nn.GELU(),
            nn.Linear(512, 512), nn.GELU(),
            nn.Linear(512, self.n_output), nn.Sigmoid()
        )
        # Value network
        self.value_net = nn.Sequential(
            nn.Linear(self.features_in_dim, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU()
        )


        self.mpc_env = il_env.IL_Env("car", mpc_T=self.T)
        self.dx = car.Cardx(device=self.device)
        self.a_max = self.dx.a_max
        self.omega_max =  self.dx.omega_max
        self.u_prev = None

        print(self.policy_net)
        print(self.value_net)


    def forward(self, features: th.Tensor, states: th.Tensor, states_ref: th.Tensor) -> Tuple[th.Tensor, th.Tensor]:
        """
        :return: (th.Tensor, th.Tensor) latent_policy, latent_value of the specified network.
            If all layers are shared, then ``latent_policy == latent_value``
        """
        return self.forward_actor(features, states, states_ref), self.forward_critic(features)

    def forward_actor(self, features: th.Tensor, states: th.Tensor, states_ref: th.Tensor) -> th.Tensor:

        states = states.to(self.device).float()
        states_ref = states_ref.to(self.device).float()
        features_in = features[:, :self.features_in_dim]
        if (states.ndimension() == 1):
            states = th.unsqueeze(states, dim=0)

        if states_ref.ndimension() == 2:
            # PPO minibatch stores state_ref flattened as [B, T*5].
            if states_ref.shape[1] == self.T * 5:
                states_ref = states_ref.reshape(states_ref.shape[0], self.T, 5)
            # Single sample inference path: [T, 5].
            elif states_ref.shape[0] == self.T and states_ref.shape[1] == 5:
                states_ref = states_ref.unsqueeze(0)
            else:
                raise ValueError(
                    f"Unexpected states_ref shape {tuple(states_ref.shape)} for T={self.T}."
                )
        elif states_ref.ndimension() != 3:
            raise ValueError(
                f"states_ref must be 2D or 3D, got shape {tuple(states_ref.shape)}."
            )

        # [x, y, psi, v, theta]
        states = states[:, 0:5]

        states_ref = states_ref[:, :, 0:5].clone()
        # Keep psi_ref on the nearest branch to current psi to avoid +/-2pi artifacts.
        psi_now = states[:, 2:3]
        psi_ref = states_ref[:, :, 2]
        states_ref[:, :, 2] = psi_now + th.atan2(
            th.sin(psi_ref - psi_now),
            th.cos(psi_ref - psi_now),
        )
        # Forward MLP to get cost function for MPC
        sigmoid_cost_all = self.policy_net(features_in)

        # Solve optimization in smaller batches
        n_batch = features.shape[0]

        chunk_length = 1024
        # n_chunks = n_batch // chunk_length + 1
        chunks = th.split(sigmoid_cost_all, chunk_length, dim=0)

        # Keep Q/p in a numerically safer range to reduce PNQP non-convergence.
        epsilon = 0.1
        range_Q = 10000.0
        n_tau = 7


        if (self.u_prev is None):
            self.u_prev = th.zeros(self.dx.n_ctrl, n_batch).to(device=self.device)


        # Containers for full solution
        nom_x = th.zeros((n_batch, self.T, self.dx.n_state)).to(device=self.device)
        nom_u = th.zeros((n_batch, self.T, self.dx.n_ctrl)).to(device=self.device)
        idx_start = 0

        for idx, sigmoid_cost in enumerate(chunks):
            n_chunk = sigmoid_cost.shape[0]
            idx_end = idx_start + n_chunk
            x_Q = sigmoid_cost[:, :7*self.T].to(device=self.device)  # these are between 0 and 1 right now

            q_x = x_Q[:, :1*self.T] * range_Q + epsilon
            q_y = x_Q[:, 1*self.T:2*self.T] * range_Q + epsilon
            q_psi = x_Q[:, 2*self.T:3*self.T] * range_Q + epsilon
            q_v = x_Q[:, 3*self.T:4*self.T] * range_Q + epsilon
            q_theta = x_Q[:, 4*self.T:5*self.T] * range_Q + epsilon
            q_a = x_Q[:, 5 * self.T:6 * self.T] * range_Q + epsilon
            q_omega = x_Q[:, 6 * self.T:7 * self.T] * range_Q + epsilon
            

            u_prev_chunk = self.u_prev[:,idx_start:idx_end]

            _Q = th.zeros(self.T, n_chunk, n_tau, n_tau, device=self.device)
            _p= th.zeros(self.T, n_chunk, n_tau, device=self.device)

            states_chunk = states[idx_start:idx_end, :]

            for i in range(self.T):

                Q_diag_embed_i = th.diag_embed(th.cat([
                    q_x[:, i:i + 1],
                    q_y[:, i:i + 1],
                    q_psi[:, i:i + 1],
                    q_v[:, i:i + 1],
                    q_theta[:, i:i + 1],
                    q_a[:, i:i + 1],
                    q_omega[:, i:i + 1],
                ], dim=1))


                _Q[i, :,:,:] = Q_diag_embed_i
                # mpc cost is 0.5 * tau^T C tau + c^T tau, so use c = -Q * ref.
                _p[i, :, :5] = -th.cat([
                    q_x[:, i:i + 1],
                    q_y[:, i:i + 1],
                    q_psi[:, i:i + 1],
                    q_v[:, i:i + 1],
                    q_theta[:, i:i + 1]
                ], dim=1) * states_ref[idx_start:idx_end, i, :]
            # Run MPC
            nom_x_chunk, nom_u_chunk = self.mpc_env.mpc(
                self.dx, states_chunk, _Q, _p,
                # u_init=train_warmstart[idxs].transpose(0,1),
                u_init=u_prev_chunk.transpose(0,1),
                # eps_override=0.1,
                lqr_iter_override=2,
            )

            nom_x[idx_start:idx_end, :, :] = nom_x_chunk.transpose(0,1)
            nom_u[idx_start:idx_end, :, :] = nom_u_chunk.transpose(0,1)
            idx_start = idx_end


        self.u_prev = nom_u[:, 0, :].transpose(0,1)

        self.predictions = th.cat((nom_x, nom_u), dim=2).detach()


        # Return actions from MPC. These actions will be taken into account to create a gaussian distribution.
        # Units of first control input are thrust normalized by mass
        a = nom_u[:, 0, 0]
        # The other 1 control inputs are the body rates, in rad/s
        omegas = nom_u[:, 0, 1:2]

        # Now we normalize the units, since the simulation environment later will unnormalize them by default
        a_normalized = a / self.a_max

        # print("normalized_thrust_origin")
        # print(thrust_normalized)


        omegas_normalized = omegas / self.omega_max
        inputs_normalized = th.cat((a_normalized.unsqueeze(1), omegas_normalized), dim=1).to(self.device)


        return inputs_normalized


    def forward_critic(self, features: th.Tensor) -> th.Tensor:
        features_in = features[:, :self.features_in_dim]
        return self.value_net(features_in)


class MlpMpcPolicy(ActorCriticPolicy):
    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Callable[[float], float],
        *args,
        **kwargs,
    ):
        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            distr_identity = True, # We have a distribution identity such that there is no extra neural network after the MPC output
            # Pass remaining arguments to base class
            *args,
            **kwargs,
        )

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = CustomNetwork(self.features_dim)

