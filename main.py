import argparse
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
from jax import random

from src.jax_resnet.model import init_params
from src.jax_resnet.optimizers import Adam, ParticleMuon
from src.jax_resnet.training import train_scan_ce_jit, train_dropout_scan_ce_jit, train_ram_scan_ce_jit
from src.utils import align_tracked_particle_across_layers

DATASET = "mnist"  # Default task: "mnist", "cifar10", or "cifar100"
mask_distribution = "rescaled_bernoulli" # Distribution for sampling the dropout mask. Options: "rescaled_bernoulli" or "centered_gaussian"

def loop_experiment(num_repetitions, loop_seed, train_fn, params0, kwargs, variants, dropout = True):
    final_params = {}
    histories = {}
    for variant in variants:
        print("Running variant:", variant)
        final_params_repeats = []
        histories_repeats = []
        for rep in range(num_repetitions):
            print(f"Repetition {rep+1}/{num_repetitions}")
            if dropout:
                fp, his = train_fn(
                    params0, 
                    internal_dropout_variant=variant, 
                    key=random.PRNGKey(loop_seed+rep),
                    **kwargs)
            else:
                fp, his = train_fn(
                    params0, 
                    key=random.PRNGKey(loop_seed+rep),
                    **kwargs)
                
            _ = jax.block_until_ready(his)
            final_params_repeats.append(fp)
            histories_repeats.append(his)
        final_params[variant] = final_params_repeats
        histories[variant] = histories_repeats
    return final_params, histories

def save_results(final_params_gd, histories_gd, final_params_do, histories_do,
                 final_params_ram, histories_ram, setting_str, data_dir):
    (Path("data") / data_dir).mkdir(parents=True, exist_ok=True)
    with open(f'data/{data_dir}/final_params_gd_{setting_str}.pkl', 'wb') as f:
        pickle.dump(final_params_gd, f)
    with open(f'data/{data_dir}/histories_gd_{setting_str}.pkl', 'wb') as f:
        pickle.dump(histories_gd, f)
    with open(f'data/{data_dir}/final_params_do_{setting_str}.pkl', 'wb') as f:
        pickle.dump(final_params_do, f)
    with open(f'data/{data_dir}/histories_do_{setting_str}.pkl', 'wb') as f:
        pickle.dump(histories_do, f)
    with open(f'data/{data_dir}/final_params_ram_{setting_str}.pkl', 'wb') as f:
        pickle.dump(final_params_ram, f)
    with open(f'data/{data_dir}/histories_ram_{setting_str}.pkl', 'wb') as f:
        pickle.dump(histories_ram, f)

def main(optimizer_name="sgd", lr=None, shapes=None, steps=None, repetitions=None, keep_rate=None,
         dataset=None):
    dataset = DATASET if dataset is None else dataset
    if dataset == "mnist":
        import mnist_config as config
    elif dataset == "cifar10":
        import cifar10_config as config
    elif dataset == "cifar100":
        import cifar100_config as config
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    optimizer = {"sgd": None, "adam": Adam(), "muon": ParticleMuon()}[optimizer_name]
    if lr is None:
        lr = config.tau if optimizer is None else 1e-3
    n_steps = config.n_steps if steps is None else steps
    num_repetitions = config.num_repetitions if repetitions is None else repetitions
    q = config.q if keep_rate is None else keep_rate
    if not 0 < q <= 1 or min(n_steps, num_repetitions) < 1:
        raise ValueError("Keep rate must be in (0, 1] and steps and repetitions must be positive")
    if shapes is not None and any(min(shape) < 1 for shape in shapes):
        raise ValueError("Depth and width must be positive")

    lr_in, lr_out = config.lr_in, config.lr_out
    data_dir = Path(dataset) / mask_distribution
    if optimizer is not None:
        # Respect frozen embeddings; trainable ones use the adaptive outer rate.
        lr_in = lr if lr_in else 0.0
        lr_out = lr if lr_out else 0.0
        data_dir /= optimizer_name

    D = 10 if dataset == "mnist" else 50
    SHAPES = [
        (D,4,4),
        (D,4,8),
        # UNCOMMENT TO MAKE FULL RUN:
        # (D,4,16),
        # (D,4,32),
        # (D,4,64),
        # (D,4,128),
        # (D,4,256),
        # (D,4,512),
        # (D,4,1024),
        # (D,8,4),
        # (D,8,8),
        # (D,8,16),
        # (D,8,32),
        # (D,8,64),
        # (D,8,128),
        # (D,8,256),
        # (D,8,512),
        # (D,8,1024),
        # (D,16,4),
        # (D,16,8),
        # (D,16,16),
        # (D,16,32),
        # (D,16,64),
        # (D,16,128),
        # (D,16,256),
        # (D,16,512),
        # (D,16,1024),
        # (D,32,4),
        # (D,32,8),
        # (D,32,16),
        # (D,32,32),
        # (D,32,64),
        # (D,32,128),
        # (D,32,256),
        # (D,32,512),
        # (D,32,1024),
        # (D,64,4),
        # (D,64,8),
        # (D,64,16),
        # (D,64,32),
        # (D,64,64),
        # (D,64,128),
        # (D,64,256),
        # (D,64,512),
        # (D,64,1024),
        # (D,128,4),
        # (D,128,8),
        # (D,128,16),
        # (D,128,32),
        # (D,128,64),
        (D,128,128),
        # (D,128,256),
        # (D,128,512),
        # (D,128,1024),
        # (D,256,4),
        # (D,256,8),
        # (D,256,16),
        # (D,256,32),
        # (D,256,64),
        # (D,256,128),
        # (D,256,256),
        # (D,256,512),
        # (D,256,1024),
        # (D,512,4),
        # (D,512,8),
        # (D,512,16),
        # (D,512,32),
        # (D,512,64),
        # (D,512,128),
        # (D,512,256),
        # (D,512,512),
        # (D,512,1024),
        # (D,1024,4),
        # (D,1024,8),
        # (D,1024,16),
        # (D,1024,32),
        # (D,1024,64),
        # (D,1024,128),
        # (D,1024,256),
        # (D,1024,512),
        # (D,1024,1024),
        ]

    if shapes is not None:
        SHAPES = [(D, L, M) for L, M in shapes]
    for D,L,M in SHAPES:
        print(f"Running experiment with D={D}, L={L}, M={M}")
        VARML = 9*(M.bit_length()-1-2) + (L.bit_length()-1-2) # unique L and M identifier
        # init_seed = seed + 44 + VARML # make initialization different for each L and M (requires more repetitions to get good estimates)
        init_seed = config.seed + 44
        params0 = init_params(random.PRNGKey(init_seed), config.d_in, config.d_out, D, L, M)
        params0 = align_tracked_particle_across_layers(params0, particle_idx=-1)
        general_kwargs = dict(
            X_train=config.X_train, Y_train=config.Y_train, X_test=config.X_test, Y_test=config.Y_test,
            lr=lr, lr_in=lr_in, lr_out=lr_out, n_steps=n_steps, eval_every=config.eval_every,
            print_every=config.eval_every, batch_size=config.batch_size, track_outputs=False,
            activation=config.ACTIVATION, optimizer=optimizer,
        )
        kwargs_do = general_kwargs | dict(
            q_layers=q * jnp.ones(L), q_in=1.0, q_out=1.0,
            single_source_last_particle=config.last_particle_single_source, mask_distribution=mask_distribution,
        )
        variants = [
            "full_unit_dropout",
            "stochastic_depth",
            "single_source_M",
        ]
        # loop_seed = LOOP_SEED + VARML  # use different seeds for each M and L realizations (does not change the behaviour much)
        loop_seed = config.LOOP_SEED
        print(f"Running {optimizer_name} baseline")
        final_params_gd, histories_gd = loop_experiment(num_repetitions, loop_seed, train_scan_ce_jit, params0, general_kwargs, ["gd"], dropout=False)
        print("Running Dropout")
        final_params_do, histories_do = loop_experiment(num_repetitions, loop_seed, train_dropout_scan_ce_jit, params0, kwargs_do, variants, dropout=True)
        print("Running RAM")
        final_params_ram, histories_ram = loop_experiment(num_repetitions, loop_seed, train_ram_scan_ce_jit, params0, kwargs_do, variants, dropout=True)

        for variant in variants:
            gaps = []
            for dropout, ram in zip(final_params_do[variant], final_params_ram[variant]):
                squared_distance = (dropout.U - ram.U) ** 2 + (dropout.V - ram.V) ** 2
                gaps.append(jnp.sqrt(squared_distance.sum(axis=-1).max()))
            print(f"{variant} mean final ΔZ = {float(jnp.mean(jnp.stack(gaps))):.6g}")

        ### Save results from this run
        setting_str = f'L{L}_M{M}_D{D}' + config.setting_str(lr, q, n_steps, num_repetitions)
        ### BEWARE: We write the entire resulting network parameters to disk (which can be large).
        save_results(
            final_params_gd, histories_gd, 
            final_params_do, histories_do, 
            final_params_ram, histories_ram, 
            setting_str, data_dir=data_dir
            )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare coupled Dropout and RaM training runs.")
    parser.add_argument("--dataset", choices=("mnist", "cifar10", "cifar100"), default=DATASET)
    parser.add_argument("--optimizer", choices=("sgd", "adam", "muon"), default="sgd")
    parser.add_argument("--lr", type=float, help="Outer learning rate (adaptive default 0.001)")
    parser.add_argument("--shape", dest="shapes", type=int, nargs=2, action="append",
                        metavar=("L", "M"), help="Depth and width; repeat to compare sizes")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--repetitions", type=int)
    parser.add_argument("--keep-rate", type=float)
    args = parser.parse_args()
    main(args.optimizer, args.lr, args.shapes, args.steps, args.repetitions, args.keep_rate,
         dataset=args.dataset)
