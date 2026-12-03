from src.utils import make_dataset_cifar100
from src.jax_resnet.model import tanh

d_in, seed = 3072, 42
N = None
classes = None          # Fine labels 0..99; e.g. [0, 1] for a 2-class subset.
d_out = 100 if classes is None else len(classes)
X_train, Y_train, X_test, Y_test = make_dataset_cifar100(N=N, seed=seed, classes=classes)
print(X_train.shape, Y_train.shape, X_test.shape, Y_test.shape)

# Match CIFAR-10's experiment settings and embedding learning-rate convention.
tau = 0.4
n_steps = 50
lr_in, lr_out = 0.4/d_in, 0.1*d_out
q = 0.5
batch_size = 64
last_particle_single_source = True
eval_every = 1
ACTIVATION = tanh
num_repetitions = 15
LOOP_SEED = 48


def setting_str(tau=tau, q=q, n_steps=n_steps, num_repetitions=num_repetitions):
    class_suffix = '' if classes is None else '_classes' + '-'.join(map(str, classes))
    return (
        f'_cifar100_tau{tau}_q{q}_nsteps{n_steps}_din{d_in}_dout{d_out}'
        f'_seed{seed}_N{N}_numrepetitions{num_repetitions}_loopseed{LOOP_SEED}'
        f'_batchsize{batch_size}_lpss{last_particle_single_source}_evalevery{eval_every}'
        f'{class_suffix}'
    )


BASE_SETTING_STR = setting_str()
