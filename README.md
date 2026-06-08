## File descriptions

- `MMDtest.py`: Implements the permutation-based full MMD two-sample test [1].

- `lMMDtest.py`: Implements the linear-time MMD two-sample test [1].

- `rMMDtest.py`: Implements the random Fourier feature MMD two-sample test [2].

- `incMMDtest.py`: Implements the incomplete MMD two-sample test [3].

- `bMMDtest.py`: Implements the block MMD two-sample test [4].

- `utils.py`: Provides shared utilities for data generation, bandwidth selection, result plotting, and MNIST preparation.

- `sampler_MNIST.py`: Samples MNIST-based two-sample data from even-digit and odd-digit mixtures.

- `sampler_perturbations.py`: Samples perturbed uniform distributions used in the synthetic perturbation experiments.

- `Scenario_1_Gaussian.ipynb`: Runs the one-dimensional Gaussian experiments varying mean, variance, and sample size.

- `Scenario_2_HDgaussian.ipynb`: Runs the high-dimensional Gaussian experiments varying dimension, variance, and sample size.

- `Scenario_3_MNIST.ipynb`: Runs the MNIST experiments for downsampled and original images while varying mixture rate and sample size.

- `Scenario_4_Perturbed_Uniform.ipynb`: Runs the perturbed uniform experiments in one and two dimensions while varying perturbation scale and sample size.

- `Experiment_computational_time.ipynb`: Measures and plots computational runtimes for the compared MMD statistics.

- `Figure.ipynb`: Recreates the main figures from saved experiment results.


## References
[1] Gretton, A., Borgwardt, K. M., Rasch, M. J., Schölkopf, B., and Smola, A. (2012). A kernel two-sample test. Journal of Machine Learning Research, 13(25):723–773.

[2] Zhao, J. and Meng, D. (2015). FastMMD: Ensemble of circular discrepancy for efficient two-sample test. Neural Computation, 27(6):1345–1372.

[3] Schrab, A., Kim, I., Guedj, B., and Gretton, A. (2022). Efficient Aggregated Kernel Tests using Incomplete U-statistics. In Advances in Neural Information Processing Systems, volume 35, pages 18793–18807.

[4] Zaremba, W., Gretton, A., and Blaschko, M. (2013). B-test: A non-parametric, low variance kernel twosample test. In Advances in Neural Information Processing Systems, volume 26, page 755–763.
