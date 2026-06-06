import jax 
import jax.numpy as jnp

@jax.jit
def lorenz_63_step(r, theta, t=None):
    x,y,z = r
    sigma,rho,beta = theta
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return jnp.array([dxdt, dydt, dzdt])

@jax.jit
def lorenz_96_step_constant(r,theta,t=None):
    phi, = theta 
    return jnp.roll(r,-1)* ( jnp.roll(r,1) - jnp.roll(r,-2) ) - r + phi

@jax.jit
def lorenz_96_step_varying(r,theta,t=None):
    return jnp.roll(r,-1)* ( jnp.roll(r,1) - jnp.roll(r,-2) ) - r + theta


def sine_forcing(D,offset=8,amp=6):
    return offset + amp*jnp.sin((4*jnp.pi*(1+jnp.arange(D))/D))

def forward_euler_step(func, x, theta, t, dt):
    return x + dt*func(x, theta, t)

def rk4_step(func, x,theta, t, dt):
    """
    Takes a function input. Not JIT-able
    """
    k1 = func(x,theta,t)
    k2 = func(x + dt/2 * k1, theta,t + dt/2)
    k3 = func(x + dt/2 * k2,theta, t + dt/2)
    k4 = func(x + dt * k3,theta,  t + dt)
    x_next = x + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
    return x_next


@jax.jit(static_argnames=['stepper','dynamics','n_steps'])
def integrate(stepper, dynamics, n_steps, dt,r0, theta):
    t = jnp.arange(n_steps-1) * dt

    def scan_f(r,t):
        x_next = stepper(dynamics, r,theta,t, dt)
        return x_next, x_next
    
    _, traj = jax.lax.scan(scan_f, r0, t)
    traj = jnp.vstack((r0, traj))
    return traj
