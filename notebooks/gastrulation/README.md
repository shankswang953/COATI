# Gastrulation

These tutorials use paired RNA and ATAC measurements from four stages of
mouse gastrulation.

- [Mouse gastrulation](mouseGastrulation.ipynb): prepare the paired data, train COATI
  and visualize cell movement on a UMAP.
- [Pretrained full-data models](pretrainedModels.ipynb): fit a reference UMAP to the
  RNA principal components of 35,503 observed cells, then project predictions
  from the balanced and unbalanced models onto that UMAP.
- [Gastrulation dynamics and mass](gastrulationDynamics.ipynb): visualize growth and
  flow at E8.5. Estimate how much of the change in the neuromesodermal progenitor
  (NMP) population comes from cells entering, leaving or changing mass.
- [Held-out distribution reconstruction](heldoutDistribution.ipynb): compare RNA
  and ATAC predictions with observations at E8.0 and E8.5 using six metrics.
  Each stage is omitted from training in turn.
- [Off-lineage leakage](offLineageLeakage.ipynb): assign cell types using the five
  nearest observed cells at the held-out stage. For each starting cell type,
  estimate the mass assigned to lineages outside its expected descendants.
- [NMP trajectories and caudal epiblast composition](nmpTrajectoryComposition.ipynb):
  plot predicted RNA and ATAC trajectories and track the fates of 417 caudal
  epiblast cells from E7.5.
