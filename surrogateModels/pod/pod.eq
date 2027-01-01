OpenFOAM-style principal equations
==================================

Given N campaign fields U_i and their parameters (beta_i, U_i), form the
snapshot mean and centered fields:

    Ubar = (1/N) sum_i U_i
    U'_i = U_i - Ubar

The POD basis consists of the first r right singular vectors of the centered
snapshot matrix. The retained coefficients and reconstructed field are:

    U' = W Sigma V^T
    a_i = (U_i - Ubar) V_r^T
    Uhat(beta, U) = Ubar + ahat(beta, U) V_r

The regression input uses circular bearing coordinates:

    x(beta, U) = (cos(beta), sin(beta), U)

POD + RBF
---------

    ahat(x) = RBFInterpolator({x_i}, {a_i})(x)

The selected RBF kernel and smoothing parameter are read from pod.cfg.

POD + GPR
---------

For normalized inputs x and normalized POD coefficients a, the covariance is:

    k(x, x') = sigma_f^2 exp(-0.5 [((cos(beta)-cos(beta'))/ell_b)^2
                                      + ((sin(beta)-sin(beta'))/ell_b)^2
                                      + ((U-U')/ell_U)^2])
    K = [k(x_i, x_j)] + (sigma_n^2 + epsilon) I
    A = K^-1 a
    ahat(x*) = k(x*, X) A

Here ell_b and ell_U are the independently configured bearing and speed length
scales; ell_b applies equally to both circular bearing coordinates. Sigma_f is
signal amplitude, sigma_n^2 is the positive diagonal noise term, and epsilon
is a numerical jitter. The optional hyperparameter fit minimizes the exact
Gaussian negative log marginal likelihood. Coefficients and inputs are scaled
during fitting and restored before field reconstruction.

For a calm query, U = 0, the model returns Uhat = 0.