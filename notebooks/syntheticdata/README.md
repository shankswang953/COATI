# Synthetic data

The Gaussian bump tutorials use the same observations and pretrained map.
BranchSync uses five paired snapshots with a branching pattern that is more
pronounced in the secondary space.

- [Balanced Gaussian bump](balancedGaussianbump.ipynb): compare trajectories
  with and without synchronization while keeping total mass constant.
- [Unbalanced Gaussian bump](unbalancedGaussianbump.ipynb): repeat the comparison
  with twice as much mass at the final time as at the start. Colors show the
  predicted local growth rate along each trajectory.
- [Cy comparison](cyComparison.ipynb): compare a primary-only model with three
  synchronized models at $C_y=0.1$, $0.5$ and $0.7$, all initialized identically.
- [BranchSync](BranchSync.ipynb): fit a time-dependent map and compare the
  separation of the two branches with and without synchronization.
  See the [validation results](https://shankswang953.github.io/COATI_website/validation.html) for settings and endpoint errors.
