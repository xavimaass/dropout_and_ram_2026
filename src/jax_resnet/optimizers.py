"""Stateful optimizer directions for the finite ResNet (residual scale alpha=1)."""

import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .model import FiniteResNetParams


def _normalize_residual_grads(grads):
    # Each residual unit contributes 1/(L*M) in the forward pass.
    L, M, _ = grads.U.shape
    return grads._replace(U=(L * M) * grads.U, V=(L * M) * grads.V)


class AdamState(NamedTuple):
    step: jax.Array
    first: FiniteResNetParams
    second: FiniteResNetParams


@dataclass(frozen=True)
class Adam:
    """Bias-corrected Adam with epsilon in normalized gradient units."""

    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8

    def __post_init__(self):
        if not (0 <= self.beta1 < 1 and 0 <= self.beta2 < 1):
            raise ValueError("Adam betas must be in [0, 1)")
        if not (math.isfinite(self.eps) and self.eps > 0):
            raise ValueError("Adam eps must be finite and positive")

    def init(self, params):
        zeros = jax.tree.map(jnp.zeros_like, params)
        return AdamState(jnp.int32(0), zeros, zeros)

    def update(self, grads, state):
        """Transform raw, already masked (for RaM) gradients into descent directions."""
        grads = _normalize_residual_grads(grads)
        step = state.step + 1
        first = jax.tree.map(lambda m, g: self.beta1 * m + (1 - self.beta1) * g,
                             state.first, grads)
        second = jax.tree.map(lambda v, g: self.beta2 * v + (1 - self.beta2) * jnp.square(g),
                              state.second, grads)
        # expm1 retains precision for beta close to one.
        bias1 = -jnp.expm1(step * math.log(self.beta1)) if self.beta1 else 1.0
        bias2 = -jnp.expm1(step * math.log(self.beta2)) if self.beta2 else 1.0
        direction = jax.tree.map(lambda m, v: (m / bias1) / (jnp.sqrt(v / bias2) + self.eps),
                                 first, second)
        return direction, AdamState(step, first, second)


@dataclass(frozen=True)
class ParticleMuon:
    """Finite Newton–Schulz Muon with width-normalized residual updates."""

    beta: float = 0.95
    ns_steps: int = 5
    eps: float = 1e-7
    nesterov: bool = True

    def __post_init__(self):
        if not 0 <= self.beta < 1:
            raise ValueError("Muon beta must be in [0, 1)")
        if not (isinstance(self.ns_steps, int) and self.ns_steps >= 0):
            raise ValueError("Muon ns_steps must be a nonnegative integer")
        if not (math.isfinite(self.eps) and self.eps > 0):
            raise ValueError("Muon eps must be finite and positive")

    def init(self, params):
        return jax.tree.map(jnp.zeros_like, params)

    def _newton_schulz(self, matrix, width_scale):
        # Leading axes index independent matrices. Use the smaller Gram matrix.
        transpose = matrix.shape[-2] > matrix.shape[-1]
        x = matrix.mT if transpose else matrix
        x = x / (jnp.linalg.norm(x, axis=(-2, -1), keepdims=True) + self.eps * width_scale)

        def iteration(_, x):
            gram = x @ x.mT
            return 3.4445 * x + ((-4.775 * gram + 2.0315 * (gram @ gram)) @ x)

        x = jax.lax.fori_loop(0, self.ns_steps, iteration, x)
        return width_scale * (x.mT if transpose else x)

    def update(self, grads, momentum):
        """Update the EMA of the supplied gradient, then transform each matrix."""
        grads = _normalize_residual_grads(grads)
        momentum = jax.tree.map(lambda m, g: self.beta * m + (1 - self.beta) * g,
                                momentum, grads)
        matrix = momentum
        if self.nesterov:
            matrix = jax.tree.map(lambda m, g: self.beta * m + (1 - self.beta) * g,
                                  momentum, grads)

        # U and V are stored as (L, M, D), with particles in rows.
        width_scale = math.sqrt(grads.U.shape[1])
        direction = FiniteResNetParams(
            W_in=self._newton_schulz(matrix.W_in, 1.0),
            W_out=self._newton_schulz(matrix.W_out, 1.0),
            U=self._newton_schulz(matrix.U, width_scale),
            V=self._newton_schulz(matrix.V, width_scale),
        )
        return direction, momentum
