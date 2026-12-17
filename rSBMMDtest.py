import jax.numpy as jnp
from jax import jit, lax, random
from functools import partial

from SBMMDtest import _bandwidth_grid, _permutation_indicators, _sb_pvalue


@partial(jit, static_argnums=(5,6,7,8,9,10,11,12))
def rSBMMDtest(
    X,
    Y,
    key,
    seed,
    bandwidth=None,
    alpha=0.05,
    kernel='gaussian',
    R=20,
    stat_type='U',
    B=1999,
    value=False,
    s0=0,
    signed_ranks=False,
):
    """Run the single-batch adaptive Gaussian MMD test with Fourier features.

    X and Y contain samples in rows. The key controls frequencies, permutations,
    and tie-breaking. The unused seed is accepted for compatibility with other
    tests. B counts the random permutations, excluding the observed assignment.

    With bandwidth=None, use the dyadic grid for the smoothness bound s0.
    A scalar scales that grid. An array of shape (L,) gives L isotropic
    bandwidths, and a shape (L, d) array gives coordinatewise bandwidths.
    R is a frequency count or a tuple with one count per bandwidth.

    stat_type selects the U- or V-statistic. With equal sample sizes,
    signed_ranks ranks the signed feature quadratic forms directly.
    Return the rejection indicator and, if value=True, the p-value.
    """

    m, d = X.shape
    n = Y.shape[0]
    if kernel != 'gaussian':
        raise ValueError("The value of kernel must be 'gaussian'.")
    if stat_type not in ('U', 'V'):
        raise ValueError("The value of stat_type must be 'U' or 'V'.")
    if min(m, n) < (2 if stat_type == 'U' else 1):
        raise ValueError('Both samples must contain enough observations for the statistic.')
    if B < 1 or not 0 < alpha < 1:
        raise ValueError('B must be positive and alpha must be between 0 and 1.')
    if s0 < 0:
        raise ValueError('s0 must be nonnegative.')
    if signed_ranks and m != n:
        raise ValueError("Ranking signed quadratic forms requires equal sample sizes.")

    Z = jnp.concatenate((X, Y), axis=0)
    bandwidths = _bandwidth_grid(m, n, d, bandwidth, s0=s0)
    num_bandwidths = bandwidths.shape[0]
    dtype = jnp.result_type(Z, bandwidths, jnp.float32)

    tie_key, subkey_feature, subkey_permutation = random.split(key, num=3)

    I_X = _permutation_indicators(subkey_permutation, m, n, B)
    if signed_ranks:
        signs = 2 * I_X - 1
    else:
        I_Y = 1-I_X

    def permutation_statistics(bandwidth, subkey, R):
        # feature mapping (the positive kernel normalisation cancels in the ranks)
        omegas = (jnp.sqrt(2) / bandwidth) * random.normal(subkey, (R, d), dtype=dtype)
        scale = 1 / jnp.sqrt(R)
        phases = Z @ omegas.T
        features = jnp.concatenate((scale * jnp.cos(phases), scale * jnp.sin(phases)), axis=1)
        if signed_ranks:
            # For equal group sizes, this is the signed kernel quadratic form.
            # Its permutation ranks agree with those of both U and V.
            return jnp.sum((signs @ features) ** 2, axis=1)

        mean_X = (I_X @ features) / m
        mean_Y = (I_Y @ features) / n
        V = jnp.sum((mean_X - mean_Y) ** 2, axis=1)
        if stat_type == 'V':
            return V

        W_X = (1 - jnp.sum(mean_X ** 2, axis=1)) / (m-1)
        W_Y = (1 - jnp.sum(mean_Y ** 2, axis=1)) / (n-1)
        return V - W_X - W_Y

    # use the same permutations and a separate feature draw for each bandwidth
    feature_keys = random.split(subkey_feature, num_bandwidths)
    if isinstance(R, tuple):
        if len(R) != num_bandwidths or any(r < 1 for r in R):
            raise ValueError('R must give one positive count per bandwidth.')
        test_stats = jnp.stack([
            permutation_statistics(bandwidths[i], feature_keys[i], r)
            for i, r in enumerate(R)
        ])
    else:
        if R < 1:
            raise ValueError('R must be a positive integer.')
        test_stats = lax.map(
            lambda args: permutation_statistics(args[0], args[1], R),
            (bandwidths, feature_keys)
        )

    p_SB = _sb_pvalue(test_stats, tie_key)
    Delta = (p_SB <= alpha).astype(int)
    if value:
        return Delta, p_SB
    return Delta
