# CLMLC

[A Scalable Clustering-Based Local Multi-Label Classification Method](https://doi.org/10.3233/978-1-61499-672-9-261)

## Run the bundled example

Run from this repository's root in MATLAB or GNU Octave. The enhanced presets need no external binary solver. Keep the legacy dependencies in `func/` off the search path.

~~~matlab
test_clmlc
addpath('benchmarks')
names = {'corel5k'};
[R,C] = reproduce_clmlc('data','','v13',names,'recorded');
disp(C.delta)
disp([C.hits C.total])
~~~

The six columns of `R` are exact match, Hamming score, Macro-F1, Micro-F1, fit seconds and prediction seconds. Higher is better for the four scores. `C.delta` subtracts the published mean from each observed score. Reference values are read only after fitting and scoring.

## Train and predict

Use N rows of features in `X`, binary labels of shape L by N in `Y`, and D matching feature columns in `Xt`. Each output column contains the predictions for one test example.

Train a supervised projection, route each row to a cluster and combine a shared ridge fit with local label models. The enhanced model also scores recurring label sets. It extends the paper's two-chain local model.

V13 skips distance comparisons to stationary centers when the previous nearest center has not moved. It also stores more local classifiers in factored form, keeping sparse targets separate from the projection. The projection cache is limited to 8 MiB. The benchmark uses 20 clusters for the first six datasets and 100 for the remaining twelve. The projection dimension is at most 30. Use the explicit profile below to opt in. Omitting the second profile argument retains V12.

~~~matlab
addpath('benchmarks')
o = clmlc_profile(20,'v13');
m = CLMLC_train(X,Y,o);
[P,scores,route] = CLMLC_predict(m,Xt,512);
assert(isequal(P,double(scores>=0.5)))
~~~

Use `clmlc_profile(100,'v13')` for the large suite. Requesting only the first output of `CLMLC_predict(m,Xt,512,'sparse')` avoids retaining a dense score matrix. The original `CLMLC(X,Y,Xt,opts)` entry point remains available.

## Reproduce the published-table comparison

The [data guide](benchmarks/datasets.md) documents the sources, checksums and preprocessing differences. The [reference file](benchmarks/paper_targets.csv) lists ECAI 2016, Table 2, with printed page numbers. Prepare the 18 datasets in a new directory with Python, NumPy and SciPy. Birds requires libarchive with RAR support and the Python package libarchive-c.

~~~sh
python3 benchmarks/fetch_data.py --suite CLMLC --out prepared --cache raw
~~~

~~~matlab
addpath('benchmarks')
seeds = [1 23 347 811 1559];
[R,C] = reproduce_clmlc('prepared','','v13',[],'recorded',seeds);
disp([C.hits C.total])
~~~

Each row averages five folds over all specified split seeds. All labels are included in Macro-F1. A zero denominator contributes zero. Pass a new output directory as the second argument to save detailed records containing test indices, labels and predictions. Keep those records private. The recorded plans enable the same splits across runtimes. They are independently generated because the papers did not provide the historical indices.

Comparisons are descriptive. Development used public benchmarks including the splits from seeds 1 and 23. The other splits have also appeared in prior evaluation rounds. The datasets, solver, hardware and random partitions can differ from the publication. Genbase excludes the protein ID. RCV1 has binary inputs here. Local measurements used Octave 9.4 and a single BLAS thread per process. Run each project in a separate session to keep the metric function signatures isolated.

## Measured results

[MATLAB R2026b benchmark](https://github.com/futuresun912/CLMLC/actions/runs/50971641481) runs both versions on the same five recorded five-fold plans, alternating version order across datasets and seeds. Each count is the number of dataset and metric means at least as high as the published figure, before rounding. The Octave column is an independent run of the same code on the same plans. Different internal random draws and floating-point computations can change results.

| Preset | MATLAB V12 | MATLAB V13 | V13 excluding seeds 1 and 23 | Octave V13 | Faster datasets in MATLAB | Total time in MATLAB, V12 → V13 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v13` | 71/72 | **71/72** | 71/72 | 71/72 | 7/18 | 96.17 s → 95.25 s |

Times include training, calibration and prediction. The two versions ran on the same runner. Small timing changes can reflect measurement noise. The workflow runs on demand from Actions under **Published benchmark**. Its log emits one `PAPER_ROW` per fold.

All 72 MATLAB score means agreed with V12 within 1e-12. The counts above use the same preset for all datasets within each row. The subset excluding seeds 1 and 23 checks sensitivity to the split. It reuses public data.

Genbase Macro-F1 was 0.749949 against 0.761. These five plans give a conditional ceiling of 0.754074 if unseen training labels are never predicted positive and empty labels contribute zero.

On the five Delicious folds of seed 1, Octave reported a mean fitted model size of 54.76 MB for V12 and 41.38 MB for V13, down 24.4%. Cluster assignments and binary predictions agreed on all five folds. These sizes measure the trained variable with `whos`. Peak process memory was not measured.

<details>
<summary>MATLAB v13 scores and published means</summary>

Each cell shows the mean over 25 folds followed by the paper value. Bold cells meet the printed value using the unrounded mean.

| Dataset | Exact match | Hamming score | Macro-F1 | Micro-F1 |
| --- | ---: | ---: | ---: | ---: |
| birds | **0.54047** / 0.524 | **0.96011** / 0.954 | **0.39546** / 0.369 | **0.52972** / 0.474 |
| genbase | **0.98278** / 0.979 | **0.99928** / 0.999 | 0.74995 / 0.761 | **0.99233** / 0.987 |
| medical | **0.70328** / 0.688 | **0.98999** / 0.988 | **0.36574** / 0.358 | **0.81928** / 0.782 |
| enron | **0.16393** / 0.147 | **0.95084** / 0.940 | **0.20831** / 0.153 | **0.57707** / 0.480 |
| scene | **0.72721** / 0.627 | **0.92541** / 0.885 | **0.80282** / 0.689 | **0.79205** / 0.676 |
| yeast | **0.25222** / 0.205 | **0.80088** / 0.779 | **0.43768** / 0.400 | **0.66403** / 0.632 |
| corel5k | **0.03304** / 0.029 | **0.98770** / 0.986 | **0.04546** / 0.038 | **0.25841** / 0.173 |
| rcv1s1 | **0.23790** / 0.224 | **0.97233** / 0.969 | **0.23084** / 0.215 | **0.45090** / 0.401 |
| rcv1s2 | **0.34343** / 0.316 | **0.97587** / 0.973 | **0.23322** / 0.210 | **0.47153** / 0.423 |
| rcv1s3 | **0.34177** / 0.319 | **0.97601** / 0.973 | **0.22335** / 0.198 | **0.47080** / 0.422 |
| rcv1s4 | **0.44420** / 0.400 | **0.98083** / 0.979 | **0.21027** / 0.189 | **0.51559** / 0.472 |
| bibtex | **0.23402** / 0.172 | **0.98660** / 0.986 | **0.31529** / 0.210 | **0.46490** / 0.396 |
| corel16k1 | **0.03539** / 0.030 | **0.97895** / 0.977 | **0.06411** / 0.056 | **0.22907** / 0.164 |
| corel16k2 | **0.03453** / 0.029 | **0.98014** / 0.979 | **0.07060** / 0.057 | **0.23610** / 0.164 |
| corel16k3 | **0.03584** / 0.030 | **0.97933** / 0.978 | **0.06374** / 0.053 | **0.23387** / 0.160 |
| corel16k4 | **0.03785** / 0.028 | **0.98015** / 0.979 | **0.07016** / 0.051 | **0.23381** / 0.157 |
| corel16k5 | **0.03602** / 0.030 | **0.97978** / 0.979 | **0.05539** / 0.047 | **0.22585** / 0.148 |
| delicious | **0.01166** / 0.004 | **0.98150** / 0.979 | **0.18521** / 0.067 | **0.39339** / 0.214 |

</details>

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
