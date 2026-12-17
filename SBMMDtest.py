import math
import jax.numpy as jnp
from jax import lax, vmap, random, jit
from functools import partial

from MMDtest import jax_distances, kernel_matrix


@partial(jit, static_argnums=(5,6,7,8,9,10,11))
def SBMMDtest(
    X,
    Y,
    key,
    seed,
    bandwidth=None,
    alpha=0.05,
    kernel='gaussian',
    stat_type='U',
    B=1999,
    value=False,
    signed_ranks=False,
    s0=0,
):
    """Run the single-batch adaptive Gaussian MMD test.

    X and Y contain samples in rows. The key controls permutations and
    tie-breaking. The unused seed is accepted for compatibility with other
    tests. B counts the random permutations, excluding the observed assignment.

    With bandwidth=None, use the dyadic grid for the smoothness bound s0.
    A scalar scales that grid. An array of shape (L,) gives L isotropic
    bandwidths, and a shape (L, d) array gives coordinatewise bandwidths.

    stat_type selects the U- or V-statistic. With equal sample sizes,
    signed_ranks ranks the signed kernel quadratic forms directly.
    Return the rejection indicator and, if value=True, the p-value.
    """

    m, d = X.shape
    n = Y.shape[0]

    if kernel != 'gaussian':
        raise ValueError("kernel must be 'gaussian'.")
    if stat_type not in ('U', 'V'):
        raise ValueError("stat_type must be 'U' or 'V'.")
    if min(m, n) < (2 if stat_type == 'U' else 1):
        raise ValueError("The U-statistic needs at least two samples per group; the V-statistic needs one.")
    if B < 1 or not 0 < alpha < 1:
        raise ValueError("B must be positive and alpha must be between 0 and 1.")
    if s0 < 0:
        raise ValueError('s0 must be nonnegative.')
    if signed_ranks and m != n:
        raise ValueError("Ranking signed quadratic forms requires equal sample sizes.")

    Z = jnp.concatenate((X, Y), axis=0)
    bandwidths = _bandwidth_grid(m, n, d, bandwidth, s0=s0)

    tie_key, permutation_key = random.split(key)
    I_X = _permutation_indicators(permutation_key, m, n, B).T
    if signed_ranks:
        signs = 2 * I_X - 1
    else:
        I_Y = 1-I_X

    if bandwidths.shape[1] == 1:
        pairwise_matrix = jax_distances(Z, Z, 'l2', matrix=True)

    def test_stats(bw):
        # The positive kernel normalizing factor cancels in each marginal rank.
        if bandwidths.shape[1] == 1:
            K = kernel_matrix(pairwise_matrix, 'l2', kernel, bw[0])
        else:
            Z_scaled = Z / bw
            distances = jax_distances(Z_scaled, Z_scaled, 'l2', matrix=True)
            K = kernel_matrix(distances, 'l2', kernel, 1)

        if stat_type == 'U':
            K = K.at[jnp.diag_indices(K.shape[0])].set(0)

        if signed_ranks:
            # With equal group sizes, U and V are increasing affine functions
            # of this quadratic form, with a common offset across permutations.
            return jnp.sum(signs * (K @ signs), axis=0)

        K_X = K @ I_X
        K_Y = K @ I_Y
        XX = jnp.sum(I_X * K_X, axis=0)
        YY = jnp.sum(I_Y * K_Y, axis=0)
        XY = jnp.sum(I_Y * K_X, axis=0)

        if stat_type == 'U':
            return XX / (m * (m-1)) + YY / (n * (n-1)) - 2 * XY / (m*n)
        return XX / (m*m) + YY / (n*n) - 2 * XY / (m*n)

    p_SB = _sb_pvalue(lax.map(test_stats, bandwidths), tie_key)
    Delta = (p_SB <= alpha).astype(int)

    if value:
        return Delta, p_SB
    return Delta


def _bandwidth_grid(m, n, d, bandwidth, s0=0):
    if d < 1:
        raise ValueError("The samples must have at least one coordinate.")

    if bandwidth is None:
        bandwidth = 1
    bandwidth = jnp.asarray(bandwidth, dtype=float)

    if bandwidth.ndim == 0:
        N = max(m+n, 3)
        L = max(1, math.ceil(2 / (4*s0+d) * math.log2(N / math.log(math.log(N)))))
        return (bandwidth * (2.0 ** -jnp.arange(1, L+1)))[:, None]
    if bandwidth.ndim == 1 and bandwidth.shape[0] > 0:
        return bandwidth[:, None]
    if bandwidth.ndim == 2 and bandwidth.shape[0] > 0 and bandwidth.shape[1] in (1, d):
        return bandwidth
    raise ValueError("bandwidth must be a scalar, a nonempty vector, or a (L, d) array.")


def _permutation_indicators(key, m, n, B):
    I_1 = jnp.concatenate((jnp.ones(m),jnp.zeros(n)))
    I = jnp.tile(I_1,(B+1,1))
    I_X = random.permutation(key, I, axis=1, independent=True)
    return I_X.at[0].set(I_1)


def _sb_pvalue(test_stats, tie_key):
    # Each row is a bandwidth and each column is a permutation.
    num_permutations = test_stats.shape[1]
    # A random order has the same ordering as independent continuous uniforms.
    # Reuse it at both stages, including for the observed statistic in column 0.
    priorities = random.permutation(tie_key, num_permutations)
    ranks = jnp.arange(num_permutations, 0, -1)

    def upper_ranks(stats):
        order = jnp.lexsort((priorities, stats))
        return jnp.zeros_like(order).at[order].set(ranks, unique_indices=True)

    # The common denominator B+1 can be applied after taking minimum ranks.
    min_ranks = jnp.min(vmap(upper_ranks)(test_stats), axis=0)
    as_extreme = (min_ranks < min_ranks[0]) | (
        (min_ranks == min_ranks[0]) & (priorities >= priorities[0])
    )
    return jnp.sum(as_extreme) / num_permutations
