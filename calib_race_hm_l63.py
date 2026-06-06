# %%
import jax
import numpy as np 
jax.config.update("jax_enable_x64",True)
jax.config.update('jax_platforms','cpu')
import jax.numpy as jnp
import matplotlib.pyplot as plt
from typing import List, Callable
from lorenz import * 
import xarray as xr
import h5py

SEED = 42

theta = jnp.array([10.0, # sigma
                    28.0,#rho 
                    8/3, #beta
                ])
key = jax.random.PRNGKey(SEED)
subkey, key = jax.random.split(key)
r0 = jax.random.normal(subkey,(3,))
dt = 0.01

# %%
N = 360
T = 10
N_warm = int(N*T/dt)
T_spinup = 30
N_spinup = int(T_spinup/dt)

N_total = N_warm + N_spinup 
traj_true = integrate(rk4_step, lorenz_63_step,N_total,dt,r0,theta)
traj_true = traj_true[N_spinup:].reshape(N, int(T/dt),3)

@jax.jit
def l63_moments(traj):
    means= traj.mean(axis=0) # 1,3
    vars = traj.var(axis=0) # 1,3
    covars = jnp.array([
         jnp.mean(traj[:,0]*traj[:,1],axis=0),
         jnp.mean(traj[:,0]*traj[:,2],axis=0),
         jnp.mean(traj[:,1]*traj[:,2],axis=0)
    ])
    return jnp.concatenate([means,vars,covars])

l63_moments_batched = jax.jit(jax.vmap(l63_moments))

true_moments = l63_moments_batched(traj_true)
mu_z = jnp.mean(true_moments,axis=0)
Rd = jnp.cov(true_moments,rowvar=False)


# %%
@jax.jit
def implausibility_sq(y, z, R): 
    return (y-z)@jnp.linalg.solve(R,y-z)

@jax.jit 
def implausibility(y,z,R):
    return implausibility_sq(y,z,R)**0.5 
    
@jax.jit
def batch_implausibility(mu_batch: jnp.ndarray, var_batch: jnp.ndarray, z_obs: jnp.ndarray, R_d: jnp.ndarray) -> jnp.ndarray:
    """
    Vmaps the implausibility calculation over M candidates.
    mu_batch: (M, n_out), var_batch: (M, n_out), R_d: (n_out, n_out)
    """
    def single_imp(mu, var):
        # Construct the full covariance matrix for a single point
        R_total = R_d + jnp.diag(var)
        return implausibility_sq(mu, z_obs, R_total)
    return jax.vmap(single_imp)(mu_batch, var_batch)


# %% [markdown]
# Fixed Sigma

# %%
SIGMA = 10 

@jax.jit
def forward_2d(theta):
    full_theta = jnp.array([SIGMA, theta[0],theta[1]])
    N_warm = int(T/dt)
    N_points = N_spinup + N_warm
    traj = integrate(rk4_step, lorenz_63_step,N_points,dt,r0,full_theta)
    traj = traj[N_spinup:]
    return l63_moments(traj)


# %%
def latin_hypercube_sample(D, N, key):
    """
    Generates a Latin Hypercube Sample from the unit hypercube [0, 1]^D.
    
    Args:
        D (int): Number of dimensions.
        N (int): Number of samples.
        key (jax.random.PRNGKey, optional): JAX random key. Defaults to PRNGKey(0).
        
    Returns:
        jnp.ndarray: An (N, D) array of Latin Hypercube samples.
    """
    perm_key, jitter_key = jax.random.split(key)
    rand_unif = jax.random.uniform(perm_key, shape=(N, D))
    perms = jnp.argsort(rand_unif, axis=0)
    jitter = jax.random.uniform(jitter_key, shape=(N, D))
    samples = (perms + jitter) / N  
    return samples




# %% [markdown]
# We assumng a log normal prior with __independent__ parameters. So we can inverse transform to make latin hyper cube samples, prior samples

# %%
from functools import partial 
PRIOR_MEAN = jnp.array([3.3,1.2])
PRIOR_STD = jnp.asarray([0.5, 0.15])

@jax.jit
def transform_to_lognorm(samples,mu,std):
    """
    Unit hypercube samples
    """
    return jnp.exp(mu[None,:] + jax.scipy.stats.norm.ppf(samples)*std[None,:])

@jax.jit
def lognormal_prior(key,mu,std):
    return jnp.exp(jax.random.normal(key,shape=std.shape)*std + mu )
    

def lognorm_var(mu,std):
    return (jnp.exp(std**2) - 1)*jnp.exp(2*mu + std**2)


std = jnp.sqrt(lognorm_var(PRIOR_MEAN,PRIOR_STD))
parameter_prior = partial(lognormal_prior, mu=PRIOR_MEAN,std=PRIOR_STD)

# %%
from dataclasses import dataclass
import gpjax as gpx
import scipy
import optax

class NotConvergedError(Exception):
    pass

@dataclass
class OutputScaler:
    mean: jnp.ndarray  # (n_out,)
    std:  jnp.ndarray  # (n_out,)


@dataclass
class WaveState:
    """All fitted state for one wave — enough to evaluate implausibility later."""
    wave_id:        int
    stacked_post:   gpx.gps.ConjugatePosterior   # batched pytree, leading axis = n_out
    stacked_y:      jnp.ndarray                  # (n_out, N, 1) normalised targets
    X_train:        jnp.ndarray                  # (N, D)
    scaler:         OutputScaler
    theta_ensemble: jnp.ndarray                  # (N, D)


def make_scaler(y: jnp.ndarray) -> OutputScaler:
    return OutputScaler(mean=y.mean(0), std=y.std(0).clip(1e-8))

def scale(y: jnp.ndarray, sc: OutputScaler) -> jnp.ndarray:
    return (y - sc.mean) / sc.std

def unscale_mean(mu: jnp.ndarray, sc: OutputScaler) -> jnp.ndarray:
    return mu * sc.std + sc.mean

def unscale_var(var: jnp.ndarray, sc: OutputScaler) -> jnp.ndarray:
    return var * sc.std ** 2


def _make_posterior(n_data: int, n_dims: int) -> gpx.gps.ConjugatePosterior:
    kernel = gpx.kernels.RBF(
        active_dims=list(range(n_dims)), # fit 1 per dimension
        lengthscale=std,
    )
    prior = gpx.gps.Prior(mean_function=gpx.mean_functions.Zero(), kernel=kernel)
    return gpx.likelihoods.Gaussian(num_datapoints=n_data) * prior


def fit_gps(
    theta:     jnp.ndarray,   # (N, D)
    results:   jnp.ndarray,   # (N, n_out)
    num_iters: int   = 500,
    lr:        float = 0.05,
    key:       jax.Array = jax.random.PRNGKey(0),
) -> tuple[gpx.gps.ConjugatePosterior, jnp.ndarray, OutputScaler]:
    """
    Fit one GP per output. Returns a *stacked* posterior pytree (leading axis
    = n_out) ready for vmap, the normalised training targets (n_out, N, 1),
    and the output scaler.

    The Python loop over outputs is unavoidable: gpx.fit runs an optax loop
    in Python. Everything downstream (predict, implausibility) is vmap'd.
    """
    N, n_out = results.shape
    sc       = make_scaler(results)
    y_norm   = scale(results, sc)      # (N, n_out)
    keys     = jax.random.split(key, n_out)

    fitted = []
    for i, k in enumerate(keys):
        ds = gpx.Dataset(theta, y_norm[:, i:i+1])
        opt_post, _ = gpx.fit(
            model=_make_posterior(N, theta.shape[1]),
            objective=lambda m, d: -gpx.objectives.conjugate_mll(m, d),
            train_data=ds,
            optim=optax.adam(lr),
            num_iters=num_iters,
            key=k,
            verbose=False,
        )
        fitted.append(opt_post)

    stacked_post = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *fitted)
    stacked_y    = jnp.stack([y_norm[:, i:i+1] for i in range(n_out)])  # (n_out, N, 1)
    return stacked_post, stacked_y, sc

def make_predict_fn(
    stacked_post: gpx.gps.ConjugatePosterior,
    train_x: jnp.ndarray,
    train_y: jnp.ndarray,
    scaler, # Assuming OutputScaler exists in your namespace
) -> Callable[[jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]]:
    """
    Returns a jit-compiled function  (M, D) -> ((M, n_out), (M, n_out))
    using standard GPJax prediction, bypassing the manual linear algebra.
    """
    @jax.jit
    def predict(X_test: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        # Vectorize standard GP prediction across the n_out independent GPs
        def predict_single_gp(post,train_yi):
            # GPJax returns a distribution object which has mean and variance
            train_ds = gpx.Dataset(train_x,train_yi)
            latent = post.predict(X_test,train_data=train_ds,return_covariance_type="diagonal")
            predictive_dist =  post.likelihood(latent)
            return predictive_dist.mean, predictive_dist.variance

        mu_std, var_std = jax.vmap(predict_single_gp)(stacked_post,train_y)
        
        # mu_std, var_std: (n_out, M) -> transpose to (M, n_out)
        return unscale_mean(mu_std.T, scaler), unscale_var(var_std.T, scaler)

    return predict


# ---------------------------------------------------------------------------
# NROY rejection sampler — jit + vmap over independent chains
# ---------------------------------------------------------------------------

def make_nroy_sampler(
    predict_fns:   List[Callable],                      # All waves up to now
    prior_sampler: Callable[[jax.Array], jnp.ndarray], 
    z_obs:         jnp.ndarray,
    R_d:           jnp.ndarray,                         # Now expects full matrix
    threshold:     float,
    max_samples: int, 
) -> Callable[[jnp.ndarray], jnp.ndarray]:             
    """
    Vmapped rejection sampler that checks ALL past and present prediction functions.
    """


    def sample_one(key):
        def cond(state):
            i, _, theta = state
            not_failure = i < max_samples 
            is_implausible = jnp.array(False)
            
            # Unroll loop over the static list of predict functions.
            # A point is rejected if it exceeds the threshold in ANY wave.
            for p_fn in predict_fns:
                mu, var = p_fn(theta[None])   # (1, n_out)
                R_total = R_d + jnp.diag(var[0])
                imp = implausibility_sq(mu[0], z_obs, R_total)
                is_implausible = is_implausible | (imp >= threshold)
                
            return is_implausible & not_failure 

        def body(state):
            i, key, _ = state
            key, subkey = jax.random.split(key)
            return i+1, key, prior_sampler(subkey)

        subkey, key = jax.random.split(key)
        init_sample = prior_sampler(subkey)
        i, _, sample = jax.lax.while_loop(
            cond, body, (0,key, init_sample)
        )

        return sample, (i == max_samples)

    return jax.jit(jax.vmap(sample_one))



# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_history_matching(
    forward_model:  Callable,            
    prior_sampler:  Callable,            
    z_obs:          jnp.ndarray,         # (n_out,)
    R_d:            jnp.ndarray,         # (n_out, n_out) full covariance
    init_ensemble = None,
    max_waves:      int   = 6,
    max_samples:    int   = 1_000_000,
    n_ensemble:     int   = 20,
    n_candidates:   int   = 10_000,
    gp_iters:       int   = 500,
    confidence:     float = 0.95,
    key:            jax.Array = jax.random.PRNGKey(0),
    early_stopping = 1.0
    ):


    n_out     = len(z_obs)
    threshold = float(scipy.stats.chi2.isf(1 - confidence, df=n_out))
    history   = []
    predict_fns = []

    batched_prior = jax.jit(jax.vmap(prior_sampler))
    batched_forward_model = jax.jit(jax.vmap(forward_model))

    # initialize theta_ens
    if init_ensemble is not None:
        theta_ens = init_ensemble
    else:
        k_ens, key = jax.random.split(key)
        nroy_sampler = make_nroy_sampler(
                predict_fns, prior_sampler, z_obs, R_d, threshold,max_samples
            )
        theta_ens, is_fail = nroy_sampler(jax.random.split(k_ens, n_ensemble))
        if is_fail.any():
            raise NotConvergedError

    for wave_id in range(max_waves):
        key, k_ens, k_fit = jax.random.split(key, 3)


        # 1. Draw ensemble -------------------------------------------------
        print(f"Wave: {wave_id} ENS")
        nroy_sampler = make_nroy_sampler(
            predict_fns, prior_sampler, z_obs, R_d, threshold,max_samples
        )
        theta_ens,is_fail = nroy_sampler(jax.random.split(k_ens, n_ensemble))
        if is_fail.any():
            raise NotConvergedError

        # 2. Forward model -------------------------------------------------
        print(f"Wave: {wave_id} FWD")
        results = batched_forward_model(theta_ens)

        # 3. Fit GPs -------------------------------------------------------
        # Assuming fit_gps is implemented correctly on your end
        print(f"Wave: {wave_id} GP")
        stacked_post, stacked_y, scaler = fit_gps(
            theta_ens, results, num_iters=gp_iters, key=k_fit
        )



        # 4. Build predict function and append to history ------------------
        current_predict_fn = make_predict_fn(stacked_post, theta_ens, stacked_y, scaler)
        predict_fns.append(current_predict_fn)
        print(f"Wave: {wave_id} HISTORY")
        
        history.append(WaveState(
            wave_id        = wave_id,
            stacked_post   = stacked_post,
            stacked_y      = stacked_y,
            X_train        = theta_ens,
            scaler         = scaler,
            theta_ensemble = theta_ens,
        ))
        print(f"Wave: {wave_id} DONE")

        if early_stopping > 0.0 :
            ens_mean = theta_ens.mean(axis=0)
            ens_y = forward_model(ens_mean)
            rmse = implausibility(ens_y,mu_z,2*R_d)**0.5 / (jnp.sqrt(n_out))
            print(f"RMSE of mean point: {rmse:.3f}")
            if rmse < early_stopping:
                break
    

    return history



# %%
def make_nroy_fn(
    history:   List[WaveState],
    z_obs:     jnp.ndarray,   # (n_out,)
    R_d:       jnp.ndarray,   # (n_out, n_out)
    threshold: float,
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """
    Returns a jit+vmapped function (N*N, D) -> (N*N,) bool.
    A point is NROY if it passes ALL waves.
    """
    predict_fns = [
        make_predict_fn(w.stacked_post, w.X_train, w.stacked_y, w.scaler)
        for w in history
    ]

    def is_nroy_single(theta: jnp.ndarray) -> jnp.ndarray:   # (D,) -> scalar bool
        nroy = jnp.array(True)
        for p_fn in predict_fns:
            mu, var = p_fn(theta[None])           # (1, n_out)
            R_total = R_d + jnp.diag(var[0])
            imp     = implausibility_sq(mu[0], z_obs, R_total)
            nroy    = nroy & (imp < threshold)
        return nroy

    return jax.jit(jax.vmap(is_nroy_single))


SEED = 0 
RMSE = [1.0,1.1,1.2]
ENSES = [10,20,50]
NSEEDS = 25
key = jax.random.PRNGKey(SEED)


metric = np.zeros((len(ENSES),len(RMSE),NSEEDS))
theta_ensembles = []
for ie, e in enumerate(ENSES):
    theta_ensembles_e = np.zeros((len(RMSE),NSEEDS,e,2))
    for jr,r in enumerate(RMSE):
        rkey, key = jax.random.split(key)
        for ks, seed_key in enumerate(jax.random.split(rkey,num=NSEEDS)):
            print(f'ie,jr,ks:({ie,jr,ks})')
            init_sample_key, seed_key = jax.random.split(seed_key)
            samples = latin_hypercube_sample(2,e,init_sample_key)
            samples = transform_to_lognorm(samples,PRIOR_MEAN,PRIOR_STD)
            try:
                history = run_history_matching(
                    forward_2d,
                    parameter_prior ,
                    mu_z,
                    Rd,
                    init_ensemble=samples,
                    key=seed_key,
                    max_waves=20,
                    max_samples=1_000_000,
                    n_ensemble=e,
                    early_stopping=r
                )
            except NotConvergedError as _:
                metric[ie,jr,ks] = -1 
                print("Failed calibration! Skipping")
                continue
            number_of_waves = len(history)
            metric[ie,jr,ks] = number_of_waves*e
            theta_ensembles_e[jr,ks] = history[-1].theta_ensemble
    theta_ensembles.append(theta_ensembles_e)
            



ds = xr.Dataset(
    {
        'metric':( ('ensemble_size','rmse_target', 'random_seed'),metric.astype(int)),
    },
    coords={
        'ensemble_size':ENSES,
        'rmse_target':RMSE,
        'random_seed':range(NSEEDS)
    },
)
ds.to_netcdf("output/l63_hm.nc")

for i,e in enumerate(ENSES):
    ds = xr.Dataset(
        {
            'samples':( ('rmse_target', 'random_seed','ens_member','param'),theta_ensembles[i]),
        },
        coords={
            'rmse_target':RMSE,
            'random_seed':range(NSEEDS)
        },
    )

    ds.to_netcdf(f"output/l63_hm_samples_N{e}.nc")



