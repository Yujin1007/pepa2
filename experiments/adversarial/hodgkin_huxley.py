from typing import Callable, List, Optional, Tuple
import tensorflow as tf
import tensorflow_probability as tfp
import torch
from torch import Tensor, nn
from torchdiffeq import odeint

from .base import InferenceTask, Simulator


# https://github.com/mackelab/RABI/blob/main/src/rbibm/rbibm/tasks/hh_task.py
class HodgkinHuxleyTask(InferenceTask):
    """Hodgkin huxley inference task."""

    def __init__(
        self,
        observation_noise: float = 0.5,
        prior_min: List[float] = [1.0, 1e-4, 1e-4, 0.9, -80, 10, -120],
        prior_max: List[float] = [100.0, 5.0, 0.5, 1.2, -50, 80, -90],
        time_points_observed: int = 200,
        I_on: float = 10.0,
        g_leak: float = 0.1,
        Vt: float = -60.0,
        I_off: float = 50.0,
        t_max: float = 60.0,
    ) -> None:
        """Hodgkin huxley inference task.

        Args:
            observation_noise (float, optional): Observation noise. Defaults to 0.5.
            prior_min (List[float], optional): Prior minimum bounds. Defaults to [1.0, 1e-4, 1e-4, 0.9, -80, 10, -120].
            prior_max (List[float], optional): Prior maximum bounds.. Defaults to [100.0, 5.0, 0.5, 1.2, -50, 80, -90].
            time_points_observed (int, optional): Time points observed. Defaults to 200.
            internal_noise (float, optional): Initial condition noise. Defaults to 0.0.
            I_on (float, optional): Input voltage start. Defaults to 10.0.
            g_leak (float, optional): Fixed parameter g_leak. Defaults to 0.1.
            Vt (float, optional): Fixed parameter Vt. Defaults to -60.0.
            I_off (float, optional): Input voltage stop. Defaults to 50.0.
            t_max (float, optional): Simulated form [0,t_max]. Defaults to 60.0.
        """

        self.prior_min = prior_min
        self.prior_max = prior_max
        prior = torch.distributions.Independent(
            torch.distributions.Uniform(
                low=torch.as_tensor(prior_min), high=torch.as_tensor(prior_max)
            ),
            1,
        )
        self.observation_noise = observation_noise
        self.ode = torch.jit.script(  # type: ignore
            HodgkinHuxleyODE(g_leak=g_leak, I_on=I_on, I_off=I_off, Vt=Vt)
        )
        self.t_max = t_max
        self.I_on = I_on
        self.I_off = I_off
        self.g_leak = g_leak
        self.Vt = Vt
        self.time_points_observed = time_points_observed
        self.input_dim = time_points_observed
        self.output_dim = 7

        def solve_ode(theta):
            batch_shape = theta.shape[:-1]
            theta = theta.reshape(-1, theta.shape[-1])
            self.ode.set_theta(theta)  # type: ignore
            x0 = self.ode.get_initial_state()  # type: ignore
            try:
                V, _, _, _, _ = odeint(  # type: ignore
                    self.ode,
                    x0,
                    torch.linspace(
                        0.0, self.t_max, self.time_points_observed, device=theta.device
                    ),
                    method="bosh3",
                    atol=1e-4,
                    rtol=1e-3,
                )
            except:
                V, _, _, _, _ = odeint(  # type: ignore
                    self.ode,
                    x0,
                    torch.linspace(
                        0.0, self.t_max, self.time_points_observed, device=theta.device
                    ),
                    method="euler",
                    options={"step_size": 1e-3},
                )
            V = V.squeeze(-1).transpose(0, 1)
            mask = torch.isfinite(V)
            V[~mask] = -70.0
            return V.reshape(*batch_shape, -1)

        def simulator(theta):
            V = solve_ode(theta)
            V += torch.randn_like(V) * self.observation_noise
            return V

        def likelihood_fn(theta):
            y = solve_ode(theta)
            return torch.distributions.Independent(
                torch.distributions.Normal(y, self.observation_noise), 1
            )

        super().__init__(prior, likelihood_fn, simulator)

    def solve_ode(self, theta):
        batch_shape = theta.shape[:-1]
        theta = theta.reshape(-1, theta.shape[-1])
        self.ode.set_theta(theta)  # type: ignore
        x0 = self.ode.get_initial_state()  # type: ignore
        try:
            V, _, _, _, _ = odeint(  # type: ignore
                self.ode,
                x0,
                torch.linspace(
                    0.0, self.t_max, self.time_points_observed, device=theta.device
                ),
                method="bosh3",
                atol=1e-4,
                rtol=1e-3,
            )
        except:
            V, _, _, _, _ = odeint(  # type: ignore
                self.ode,
                x0,
                torch.linspace(
                    0.0, self.t_max, self.time_points_observed, device=theta.device
                ),
                method="euler",
                options={"step_size": 1e-3},
            )
        V = V.squeeze(-1).transpose(0, 1)
        mask = torch.isfinite(V)
        V[~mask] = -70.0
        return V.reshape(*batch_shape, -1)

    def get_simulator(
        self, batch_size: Optional[int] = 100000, device: str = "cpu"
    ) -> Simulator:
        self.ode.to(device)  # type: ignore
        return super().get_simulator(batch_size, device)

    def get_loglikelihood_fn(self, device: str = "cpu") -> Callable:
        self.ode.to(device)  # type: ignore
        return super().get_loglikelihood_fn(device)

    def get_true_posterior(self, device: str = "cpu"):
        return HHPosterior(
            self.get_potential_fn(device=device),
            device,
            self.observation_noise,
            tuple(self.prior_min),
            tuple(self.prior_max),
            self.time_points_observed,
            self.I_on,
            self.g_leak,
            self.Vt,
            self.I_off,
            self.t_max,
        )


# https://github.com/mackelab/RABI/blob/main/src/rbibm/rbibm/tasks/hh_task.py
class HodgkinHuxleyODE(nn.Module):
    def __init__(
        self,
        g_leak: float = 0.1,
        V0: float = -70.0,
        Vt: float = -60.0,
        tau_max: float = 6e2,
        I_on: float = 10.0,
        I_off: float = 50.0,
        curr_level=5e-4,
    ) -> None:
        super().__init__()
        self.batch_size = 1
        self.register_buffer("gbar_Na", torch.ones(1))
        self.register_buffer("gbar_K", torch.ones(1))
        self.register_buffer("gbar_M", torch.ones(1))
        self.register_buffer("C", torch.ones(1))
        self.register_buffer("E_leak", torch.ones(1))
        self.register_buffer("E_Na", torch.ones(1))
        self.register_buffer(
            "E_K",
            torch.ones(
                1,
            ),
        )
        self.register_buffer("g_leak", torch.as_tensor(g_leak))
        self.register_buffer("Vt", torch.as_tensor(Vt))
        self.register_buffer("V0", torch.as_tensor(V0))
        self.register_buffer("tau_max", torch.as_tensor(tau_max))
        self.register_buffer("I_on", torch.as_tensor(I_on))
        self.register_buffer("I_off", torch.as_tensor(I_off))
        self.register_buffer("curr_level", torch.as_tensor(curr_level))
        self.register_buffer(
            "A_soma", torch.as_tensor(3.141592653589793 * ((70.0 * 1e-4) ** 2))
        )

    @torch.jit.export  # type: ignore
    def set_theta(self, theta: Tensor) -> None:
        theta = theta.reshape(-1, 7)
        params = theta.split(1, dim=-1)
        self.batch_size = theta.shape[0]
        self.gbar_Na = params[0]
        self.gbar_K = params[1]
        self.gbar_M = params[2]
        self.C = params[3]
        self.E_leak = params[4]
        self.E_Na = params[5]
        self.E_K = params[6]

    @torch.jit.export  # type: ignore
    def get_initial_state(self):
        V0 = self.V0.repeat(self.batch_size, 1)  # type: ignore
        return V0, self.n_inf(V0), self.m_inf(V0), self.h_inf(V0), self.p_inf(V0)

    @torch.jit.export  # type: ignore
    def efun(self, z: Tensor) -> Tensor:
        mask = torch.abs(z) < 1e-4
        new_z = torch.zeros_like(z, device=z.device)
        new_z[mask] = 1 - z[mask] / 2
        new_z[~mask] = z[~mask] / (torch.exp(z[~mask]) - 1)
        return new_z

    @torch.jit.export  # type: ignore
    def I_in(self, t: float) -> Tensor:
        if t > self.I_on and t < self.I_off:  # type: ignore
            return self.curr_level / self.A_soma  # type: ignore
        else:
            return torch.zeros(1, device=self.A_soma.device)  # type: ignore

    @torch.jit.export  # type: ignore
    def alpha_m(self, x: Tensor) -> Tensor:
        v1 = x - self.Vt - 13.0
        return 0.32 * self.efun(-0.25 * v1) / 0.25

    @torch.jit.export  # type: ignore
    def beta_m(self, x: Tensor) -> Tensor:
        v1 = x - self.Vt - 40
        return 0.28 * self.efun(0.2 * v1) / 0.2

    @torch.jit.export  # type: ignore
    def alpha_h(self, x: Tensor) -> Tensor:
        v1 = x - self.Vt - 17.0
        return 0.128 * torch.exp(-v1 / 18.0)

    @torch.jit.export  # type: ignore
    def beta_h(self, x: Tensor) -> Tensor:
        v1 = x - self.Vt - 40.0
        return 4.0 / (1 + torch.exp(-0.2 * v1))

    @torch.jit.export  # type: ignore
    def alpha_n(self, x: Tensor) -> Tensor:
        v1 = x - self.Vt - 15.0
        return 0.032 * self.efun(-0.2 * v1) / 0.2

    @torch.jit.export  # type: ignore
    def beta_n(self, x: Tensor) -> Tensor:
        v1 = x - self.Vt - 10.0
        return 0.5 * torch.exp(-v1 / 40)

    @torch.jit.export  # type: ignore
    def tau_n(self, x: Tensor) -> Tensor:
        return 1 / (self.alpha_n(x) + self.beta_n(x))

    @torch.jit.export  # type: ignore
    def n_inf(self, x: Tensor) -> Tensor:
        return self.alpha_n(x) / (self.alpha_n(x) + self.beta_n(x))

    @torch.jit.export  # type: ignore
    def tau_m(self, x: Tensor) -> Tensor:
        return 1 / (self.alpha_m(x) + self.beta_m(x))

    @torch.jit.export  # type: ignore
    def m_inf(self, x: Tensor) -> Tensor:
        return self.alpha_m(x) / (self.alpha_m(x) + self.beta_m(x))

    @torch.jit.export  # type: ignore
    def tau_h(self, x: Tensor) -> Tensor:
        return 1 / (self.alpha_h(x) + self.beta_h(x))

    @torch.jit.export  # type: ignore
    def h_inf(self, x: Tensor) -> Tensor:
        return self.alpha_h(x) / (self.alpha_h(x) + self.beta_h(x))

    @torch.jit.export  # type: ignore
    def p_inf(self, x: Tensor) -> Tensor:
        v1 = x + 35.0
        return 1.0 / (1.0 + torch.exp(-0.1 * v1))

    @torch.jit.export  # type: ignore
    def tau_p(self, x: Tensor) -> Tensor:
        v1 = x + 35.0
        return self.tau_max / (3.3 * torch.exp(0.05 * v1) + torch.exp(-0.05 * v1))

    def forward(
        self, t: float, state: Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        V, n, m, h, p = state

        dV = (
            (m**3) * self.gbar_Na * h * (self.E_Na - V)
            + (n**4) * self.gbar_K * (self.E_K - V)
            + self.gbar_M * p * (self.E_K - V)
            + self.g_leak * (self.E_leak - V)
            + self.I_in(t)
        )
        dV = self.C * dV
        dn = (self.n_inf(V) - n) / self.tau_n(V)
        dm = (self.m_inf(V) - m) / self.tau_m(V)
        dh = (self.h_inf(V) - h) / self.tau_h(V)
        dp = (self.p_inf(V) - p) / self.tau_p(V)

        return dV, dn, dm, dh, dp


class TFHodgkinHuxleyODE(tf.Module):
    def __init__(
        self,
        theta: tf.Tensor,
        g_leak: float = 0.1,
        V0: float = -70.0,
        Vt: float = -60.0,
        tau_max: float = 6e2,
        I_on: float = 10.0,
        I_off: float = 50.0,
        curr_level=5e-4,
    ):
        super().__init__()
        self.batch_size = tf.shape(theta)[0]
        self.gbar_Na = theta[:, 0]
        self.gbar_K = theta[:, 1]
        self.gbar_M = theta[:, 2]
        self.C = theta[:, 3]
        self.E_leak = theta[:, 4]
        self.E_Na = theta[:, 5]
        self.E_K = theta[:, 6]
        self.g_leak = tf.fill((self.batch_size,), g_leak)
        self.Vt = tf.constant(Vt)
        self.V0 = tf.constant(V0)
        self.tau_max = tf.constant(tau_max)
        self.I_on = tf.constant(I_on)
        self.I_off = tf.constant(I_off)
        self.curr_level = tf.constant(curr_level)
        self.A_soma = tf.constant(3.141592653589793 * ((70.0 * 1e-4) ** 2))

    @tf.function
    def get_initial_state(self):
        V0 = tf.repeat(self.V0, repeats=self.batch_size, axis=0)
        return V0, self.n_inf(V0), self.m_inf(V0), self.h_inf(V0), self.p_inf(V0)

    @tf.function
    def efun(self, z: tf.Tensor) -> tf.Tensor:
        mask = tf.abs(z) < 1e-4
        new_z = tf.where(mask, 1 - z / 2, z / (tf.exp(z) - 1))
        return new_z

    @tf.function
    def I_in(self, t: float) -> tf.Tensor:
        return tf.cond(
            tf.logical_and(t > self.I_on, t < self.I_off),
            lambda: self.curr_level / self.A_soma,
            lambda: tf.constant(0.0, dtype=tf.float32),
        )

    @tf.function
    def alpha_m(self, x: tf.Tensor) -> tf.Tensor:
        v1 = x - self.Vt - 13.0
        return 0.32 * self.efun(-0.25 * v1) / 0.25

    @tf.function
    def beta_m(self, x: tf.Tensor) -> tf.Tensor:
        v1 = x - self.Vt - 40
        return 0.28 * self.efun(0.2 * v1) / 0.2

    @tf.function
    def alpha_h(self, x: tf.Tensor) -> tf.Tensor:
        v1 = x - self.Vt - 17.0
        return 0.128 * tf.exp(-v1 / 18.0)

    @tf.function
    def beta_h(self, x: tf.Tensor) -> tf.Tensor:
        v1 = x - self.Vt - 40.0
        return 4.0 / (1 + tf.exp(-0.2 * v1))

    @tf.function
    def alpha_n(self, x: tf.Tensor) -> tf.Tensor:
        v1 = x - self.Vt - 15.0
        return 0.032 * self.efun(-0.2 * v1) / 0.2

    @tf.function
    def beta_n(self, x: tf.Tensor) -> tf.Tensor:
        v1 = x - self.Vt - 10.0
        return 0.5 * tf.exp(-v1 / 40)

    @tf.function
    def tau_n(self, x: tf.Tensor) -> tf.Tensor:
        return 1 / (self.alpha_n(x) + self.beta_n(x))

    @tf.function
    def n_inf(self, x: tf.Tensor) -> tf.Tensor:
        return self.alpha_n(x) / (self.alpha_n(x) + self.beta_n(x))

    @tf.function
    def tau_m(self, x: tf.Tensor) -> tf.Tensor:
        return 1 / (self.alpha_m(x) + self.beta_m(x))

    @tf.function
    def m_inf(self, x: tf.Tensor) -> tf.Tensor:
        return self.alpha_m(x) / (self.alpha_m(x) + self.beta_m(x))

    @tf.function
    def tau_h(self, x: tf.Tensor) -> tf.Tensor:
        return 1 / (self.alpha_h(x) + self.beta_h(x))

    @tf.function
    def h_inf(self, x: tf.Tensor) -> tf.Tensor:
        return self.alpha_h(x) / (self.alpha_h(x) + self.beta_h(x))

    @tf.function
    def p_inf(self, x: tf.Tensor) -> tf.Tensor:
        v1 = x + 35.0
        return 1.0 / (1.0 + tf.exp(-0.1 * v1))

    @tf.function
    def tau_p(self, x: tf.Tensor) -> tf.Tensor:
        v1 = x + 35.0
        return self.tau_max / (3.3 * tf.exp(0.05 * v1) + tf.exp(-0.05 * v1))

    @tf.function
    def forward(
        self,
        t: float,
        state: Tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor],
    ):
        V, n, m, h, p = state
        dV = (
            (m**3) * self.gbar_Na * h * (self.E_Na - V)
            + (n**4) * self.gbar_K * (self.E_K - V)
            + self.gbar_M * p * (self.E_K - V)
            + self.g_leak * (self.E_leak - V)
            + self.I_in(t)
        )

        dV = self.C * dV
        dn = (self.n_inf(V) - n) / self.tau_n(V)
        dm = (self.m_inf(V) - m) / self.tau_m(V)
        dh = (self.h_inf(V) - h) / self.tau_h(V)
        dp = (self.p_inf(V) - p) / self.tau_p(V)

        return dV, dn, dm, dh, dp


def solve_ode(theta: tf.Tensor):
    theta = tf.reshape(theta, (-1, 7))
    ode = TFHodgkinHuxleyODE(theta)
    x0 = ode.get_initial_state()

    t_initial = 0.0
    t_final = 60.0
    solution_times = tf.linspace(t_initial, t_final, num=200)

    solver = tfp.math.ode.BDF(atol=1e-4, rtol=1e-3)

    results = solver.solve(
        ode.forward,
        initial_time=t_initial,
        initial_state=x0,
        solution_times=solution_times,
    )

    return results
