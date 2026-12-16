# Validation of velocity estimates and trajectory predictions

The comparison uses commit `b5641d2` as the baseline.

`compute_velocity` evaluates the learned field at each cell's observation time
without integrating a trajectory. A local linear projection maps the velocities
to an existing two-dimensional embedding. Plotting leaves the input AnnData
unchanged; use `write_velocity` to store the vectors.

38 tests passed, including exact parameter/trajectory equality for all four mode combinations. Analytic field and affine projection tests check units and direction. CLI train/plot and notebook execution passed. Two 100-iteration toy demos generated AnnData and figures. These checks establish API functionality, not biological accuracy or convergence; only synthetic CPU runs were used.

The embedding projection is an approximation, not an analytic UMAP Jacobian or scVelo's transition-probability estimator. Full-stage plots evaluate cells at their own times; use a subset or common time for a more specific view. Arrow lengths are display-scaled; stored velocities retain numerical magnitudes. See velocity_usability.json and [UMAP flow and growth](https://shankswang953.github.io/COATI_website/velocity.html).
