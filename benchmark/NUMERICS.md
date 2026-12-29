# Standalone numerical checks

Validate finite vector means and matching PSD covariances at every sweep, including both sides of each central difference. Require finite positive steps and tolerances. The hierarchy has its own response tests.

Match covariance, precision and Wishart rate dimensions before addition or contraction. Singleton axes can otherwise silently broadcast.

Form the residual second moment from centered endpoint covariance blocks, the outer product of the mean residual and the parameter uncertainty contraction on the full input second moment. Equal means of 1e8 with independent unit variances then give rate 2. For incoming precision R and process precision W, solve (R + W) X = W and use T = sym(R X). The backward natural contribution before projection is Xᵀη − T b for offset b. This avoids subtracting terms of order W when W = 1e16.

Keep the original covariance recursion for well-scaled positive definite future precision P. If Cholesky fails or dimension times machine epsilon times max|P| times max|P⁻¹| reaches one, use information form. The latter heuristic catches spurious positive pivots on dense rank-one costs. With process covariance Σ, solve (I + PΣ) against P and the future natural vector. These give the convolved precision and natural vector by continuity from positive definite P. Apply the offset after convolution and use the same uncertainty weighting as the selected control mode. The eliminated action block still needs to be positive definite. No state ridge is added.

Run `python -B -m unittest benchmark.test_numerics tests.test_ctransition_core` from the repository root for the six numerical tests and the six bundled upstream cases.
