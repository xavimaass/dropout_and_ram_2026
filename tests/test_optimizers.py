import jax
import jax.numpy as jnp
import numpy as np
import pytest

from src.jax_resnet.dropout_masks import sample_dropout_mask
from src.jax_resnet.model import init_params
from src.jax_resnet.optimizers import Adam, ParticleMuon
from src.jax_resnet.training import (
    cross_entropy_loss,
    cross_entropy_loss_dropout,
    optimizer_step,
    train_dropout_scan_ce_jit,
    train_ram_scan_ce_jit,
    train_scan_ce_jit,
)


def test_adam_dropped_unit_retains_history():
    params = init_params(jax.random.key(1), 2, 2, D=2, L=2, M=3)
    opt = Adam(beta1=0.8, beta2=0.9, eps=0.2)
    state = opt.init(params)

    def linear_loss(p, x, y):
        return p.U.sum() + p.V.sum()

    # The first unit is active at step one (r=2), then dropped at step two.
    for step, r in enumerate(([2, 0, 0], [0, 0, 2]), start=1):
        mask = dict(eta_lmd=jnp.broadcast_to(jnp.array(r)[:, None] - 1, params.U.shape),
                    eta_in=jnp.zeros(2), eta_out=jnp.zeros(2))
        previous = params
        params, state, _ = optimizer_step(params, state, None, None, 0.1, linear_loss,
                                          mask, "ram", opt)
        g1 = 2 * 2 * 3  # inverted mask times L*M times raw gradient of one
        m = (1 - opt.beta1) * g1 * opt.beta1 ** (step - 1)
        v = (1 - opt.beta2) * g1**2 * opt.beta2 ** (step - 1)
        expected = (m / (1 - opt.beta1**step)) / (np.sqrt(v / (1 - opt.beta2**step)) + opt.eps)
        for name in ("U", "V"):
            np.testing.assert_allclose(getattr(state.first, name)[:, 0], m)
            np.testing.assert_allclose(getattr(state.second, name)[:, 0], v)
            delta = getattr(previous, name) - getattr(params, name)
            np.testing.assert_allclose(delta[:, 0], 0.1 * expected, atol=2e-7)
            np.testing.assert_array_equal(delta[:, 1], 0)


def reference_ns(matrix, width_scale, opt):
    # Direct column-oriented formula in float64 for one matrix.
    x = np.asarray(matrix.T, dtype=np.float64) / width_scale
    x = x / (np.linalg.norm(x) + opt.eps)
    for _ in range(opt.ns_steps):
        gram = x @ x.T
        x = 3.4445 * x - 4.775 * gram @ x + 2.0315 * gram @ gram @ x
    return width_scale * x.T


@pytest.mark.parametrize("M,D,nesterov", [(5, 2, True), (2, 5, False)])
def test_muon_matches_independent_matrices(M, D, nesterov):
    L = 2
    raw = init_params(jax.random.key(2), 4, 3, D, L, M)
    opt = ParticleMuon(beta=0.6, nesterov=nesterov, eps=0.15, ns_steps=3)
    state = opt.init(raw)
    reference_momentum = jax.tree.map(np.zeros_like, raw)
    for active in (jnp.arange(M) % 2 == 0, jnp.arange(M) % 2 == 1):
        r = 2 * active[:, None]
        masked = raw._replace(U=raw.U * r, V=raw.V * r)
        direction, state = opt.update(masked, state)
        for name in raw._fields:
            residual = name in ("U", "V")
            g = np.asarray(getattr(masked, name)) * (L * M if residual else 1)
            m = getattr(reference_momentum, name)
            m[:] = opt.beta * m + (1 - opt.beta) * g
            np.testing.assert_allclose(getattr(state, name), m, atol=1e-6)
            a = opt.beta * m + (1 - opt.beta) * g if nesterov else m
            if residual:
                expected = np.stack([reference_ns(layer, np.sqrt(M), opt) for layer in a])
            else:
                expected = reference_ns(a, 1.0, opt)
            np.testing.assert_allclose(getattr(direction, name), expected, atol=2e-5)


@pytest.mark.parametrize("opt", [Adam(eps=0.1), ParticleMuon(eps=0.1)])
@pytest.mark.parametrize("q", [1.0, 0.5])
def test_coupled_training_scans(opt, q):
    L, M, D = 2, 3, 2
    params = init_params(jax.random.key(3), 3, 2, D, L, M)
    x = jax.random.normal(jax.random.key(4), (8, 3))
    y = jnp.arange(len(x)) % 2
    key = jax.random.key(5)
    steps, batch_size, lr = 3, 4, 0.03
    common = dict(params=params, X_train=x, Y_train=y, X_test=x, Y_test=y, lr=lr,
                  lr_in=0., lr_out=0., n_steps=steps, batch_size=batch_size,
                  key=key, optimizer=opt, track_outputs=False)
    mask_key, batch_key = jax.random.split(key)
    step_keys = list(zip(jax.random.split(mask_key, steps), jax.random.split(batch_key, steps)))
    for scan, is_dropout in ((train_dropout_scan_ce_jit, True), (train_ram_scan_ce_jit, False)):
        result, history = scan(**common, q_layers=q, q_in=1., q_out=1.)
        # Replay the shared batch/mask stream outside the compiled trainer.
        expected, state = params, opt.init(params)
        for mk, bk in step_keys:
            ix = jax.random.choice(bk, len(x), (batch_size,), replace=False)
            mask = sample_dropout_mask(mk, L, M, D, q, 1., 1., "full_unit_dropout")
            if is_dropout:
                grads = jax.grad(cross_entropy_loss_dropout)(expected, x[ix], y[ix], mask)
            else:
                grads = jax.grad(cross_entropy_loss)(expected, x[ix], y[ix])
                r = 1. + mask["eta_lmd"]
                grads = grads._replace(U=grads.U * r, V=grads.V * r)
            direction, state = opt.update(grads, state)
            expected = expected._replace(U=expected.U - lr * direction.U,
                                         V=expected.V - lr * direction.V)
        for actual, ref in zip(result, expected):
            np.testing.assert_allclose(actual, ref, atol=2e-6)
        assert np.isfinite(history["test_loss"]).all()
        if q == 1:
            clean, _ = train_scan_ce_jit(**common)
            for actual, ref in zip(result, clean):
                np.testing.assert_allclose(actual, ref, atol=2e-6)
