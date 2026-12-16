# NMP pretrained models

The models in `notebooks/gastrulation/nmpTrajectoryComposition.ipynb` were
trained for 20,000 iterations on all stages of mouse gastrulation.
Both use seed 0, RNA PCA50, ATAC LSI14, the committed FiLM map, and `C_y=0.5`.

Only the vector-field state and iteration are stored. Optimizer state,
TensorBoard events, logs, and intermediate checkpoints are intentionally
excluded. Exact file hashes and model configurations are recorded in
`manifest.json`.
