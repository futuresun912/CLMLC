# CLMLC

[A Scalable Clustering-Based Local Multi-Label Classification Method](https://doi.org/10.3233/978-1-61499-672-9-261)

## Run the bundled example

Run from this repository's root in MATLAB or GNU Octave. The enhanced presets need no external binary solver. Keep the legacy dependencies in `func/` off the search path.

~~~matlab
test_clmlc
addpath('benchmarks')
names = {'corel5k'};
[R,C] = reproduce_clmlc('data','','v12',names,'recorded');
disp(C.delta)
disp([C.hits C.total])
~~~

The six columns of `R` are exact match, Hamming score, Macro-F1, Micro-F1, fit seconds and prediction seconds. Higher is better for the four scores. `C.delta` subtracts the published mean from each observed score. Reference values are read only after fitting and scoring.

## Train and predict

Use N rows of features in `X`, binary labels of shape L by N in `Y`, and D matching feature columns in `Xt`. Each output column contains the predictions for one test example.

Train a supervised projection, route each row to a cluster and combine a shared ridge fit with local label models. The enhanced model also scores recurring label sets. It extends the paper's two-chain local model.

V12 reuses sparse local targets and prediction constants, selects a dual calculation for wide designs, and bounds the projection cache at 8 MiB. The limit covers that cache only. The benchmark uses 20 clusters for the first six datasets and 100 for the remaining twelve. The projection dimension is at most 30.

~~~matlab
addpath('benchmarks')
o = clmlc_profile(20);
m = CLMLC_train(X,Y,o);
[P,scores,route] = CLMLC_predict(m,Xt,512);
assert(isequal(P,double(scores>=0.5)))
~~~

Use `clmlc_profile(100)` for the large suite. Requesting only the first output of `CLMLC_predict(m,Xt,512,'sparse')` avoids retaining a dense score matrix. The original `CLMLC(X,Y,Xt,opts)` entry point remains available.

## Reproduce the published-table comparison

The [data guide](benchmarks/datasets.md) documents the sources, checksums and preprocessing differences. The [reference file](benchmarks/paper_targets.csv) lists ECAI 2016, Table 2, with printed page numbers. Prepare the 18 datasets in a new directory with Python, NumPy and SciPy. Birds requires libarchive with RAR support and the Python package libarchive-c.

~~~sh
python3 benchmarks/fetch_data.py --suite CLMLC --out prepared --cache raw
~~~

~~~matlab
addpath('benchmarks')
seeds = [1 23 347 811 1559];
[R,C] = reproduce_clmlc('prepared','','v12',[],'recorded',seeds);
disp([C.hits C.total])
~~~

Each row averages five folds over all specified split seeds. All labels are included in Macro-F1. A zero denominator contributes zero. Pass a new output directory as the second argument to save detailed records containing test indices, labels and predictions. Keep those records private. The recorded plans enable the same splits across runtimes. They are independently generated because the papers did not provide the historical indices.

Comparisons are descriptive. Development used public benchmarks including examples from seed 1. The datasets, solver, hardware and random partitions can differ from the publication. Genbase excludes the protein ID. RCV1 has binary inputs here. Local measurements used Octave 9.4 and a single BLAS thread per process. Run each project in a separate session to keep the metric function signatures isolated.

## Citation

```bibtex
@inproceedings{sun2016clmlc,
  author    = {Sun, Lu and Kudo, Mineichi and Kimura, Keigo},
  title     = {A Scalable Clustering-Based Local Multi-Label Classification Method},
  booktitle = {Proceedings of the 22nd European Conference on Artificial Intelligence ({ECAI} 2016)},
  series    = {Frontiers in Artificial Intelligence and Applications},
  volume    = {285},
  publisher = {IOS Press},
  year      = {2016},
  pages     = {261--268},
  doi       = {10.3233/978-1-61499-672-9-261},
  url       = {https://doi.org/10.3233/978-1-61499-672-9-261}
}
```
