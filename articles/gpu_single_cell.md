# GPU-accelerated workflows for bixverse single cell

## Intro

This vignette walks through a GPU-accelerated single cell workflow on
the two-batch PBMC data set (pbmc3k + pbmc4k) used in the [batch
correction
vignette](https://gregorlueg.github.io/bixverse/articles/single_cell_batch_correction.html).
The point is to demonstrate how `bixverse.gpu` can drop into the heavier
steps of a standard pipeline: PCA, batch correction (Harmony v2,
fastMNN, BBKNN), and the kNN search. Two batches give us a natural
reason to run all three in sequence: PCA generates the embedding,
Harmony corrects it, and the kNN methods build the neighbour graph for
downstream clustering. If none of this single cell stuff makes sense in
the `bixverse` framework, please read
[this](https://gregorlueg.github.io/bixverse/articles/thinking_single_cell.html)
first.

The core idea behind `bixverse.gpu` is hardware-agnostic GPU code, hence
the use of [cubecl with the wpgu
backend](https://github.com/tracel-ai/cubecl). For small data sets the
host-to-device transfer and kernel launch overhead can outweigh the
speedup, but the larger the data, the more these methods pay off (if you
have sufficient VRAM/unified memory that is…).

`bixverse.gpu` currently provides:

- **GPU PCA** via
  [`calculate_pca_gpu_sc()`](https://gregorlueg.github.io/bixverse.gpu/reference/calculate_pca_gpu_sc.md):
  a sparse SVD where the large matrix multiplications run on GPU, exact
  via block Lanczos by default or randomised via
  `svd_solver = "randomised"`. Scaling (if desired) is applied without
  ever materialising the dense matrix. Also, option for the PFLogPF
  normalisation.
- **GPU Harmony v2** via
  [`harmony_gpu_sc()`](https://gregorlueg.github.io/bixverse.gpu/reference/harmony_gpu_sc.md):
  a GPU implementation of Harmony v2 ([Patikas et al.,
  2026](https://www.biorxiv.org/content/10.64898/2026.03.16.711825v1))
  with the Arrowhead matrix inversion. Single batch covariate only on
  the GPU path. R is refined via full-batch Jacobi sweeps rather than
  the blockwise updates of the original: faster, but results are very
  similar rather than bit-identical. GPU floating point reduction
  ordering adds small further deviations.
- **GPU kNN** via
  [`find_neighbours_gpu_sc()`](https://gregorlueg.github.io/bixverse.gpu/reference/find_neighbours_gpu_sc.md):
  **exhaustive** (exact brute force), **IVF** (inverted file index,
  approximate) and **nndescent**, which prunes an NNDescent graph into a
  CAGRA index and supports either direct kNN extraction or beam search.
- **GPU fast clustering** via
  [`fast_cluster_gpu_sc()`](https://gregorlueg.github.io/bixverse.gpu/reference/fast_cluster_gpu_sc.md):
  k-means coarsening on the GPU, then centroid kNN, optional sNN and
  Louvain over a resolution grid on the CPU. Only stage one is on the
  device, so the payoff scales with cell count.
- **GPU BBKNN** via
  [`bbknn_gpu_sc()`](https://gregorlueg.github.io/bixverse.gpu/reference/bbknn_gpu_sc.md):
  batch-balanced kNN, one index per batch queried by every cell on the
  device. Corrects the graph rather than the embedding, and the win
  grows with the number of batches.
- **GPU fastMNN** via
  [`fast_mnn_gpu_sc()`](https://gregorlueg.github.io/bixverse.gpu/reference/fast_mnn_gpu_sc.md):
  mutual nearest neighbour correction with the neighbour searches on the
  device. Unlike the CPU version it does not recompute the PCA; it
  corrects the one already in the object.

``` r

library(bixverse)
#> The bixverse agent skill at /Users/gregorlueg/.claude/skills/bixverse is from version unknown, the package is 0.10.0. Run `bixverse::install_agent_skill(overwrite = TRUE)` to update it.
library(bixverse.gpu)
library(bixverse.plots)
library(data.table)
#> 
#> Attaching package: 'data.table'
#> The following object is masked from 'package:base':
#> 
#>     %notin%
library(ggplot2)
```

> **Note**
>
> Vignettes were built locally on a MacBook Pro M1 Max. The GH runners
> were just too slow and do not have proper GPU support. This gives an
> idea of speed on a decent, but older machine.

## Loading the data

The pbmc3k and pbmc4k data sets share tissue but differ in sequencing
depth and cell counts, which produces a clear batch effect.

Code

``` r

dir_data <- download_pbmc_batches()

tempdir_gpu <- file.path(tempdir(), "gpu_workflow")
dir.create(tempdir_gpu, showWarnings = FALSE, recursive = TRUE)

h5ad_files <- list.files(dir_data)
h5ad_files <- h5ad_files[grepl(".h5ad", h5ad_files)]
h5ad_paths <- file.path(dir_data, h5ad_files)
names(h5ad_paths) <- c("pbmc3k", "pbmc4k")

h5_tasks <- prescan_h5ad_files(h5_paths = h5ad_paths)

sc_object <- SingleCells(dir_data = tempdir_gpu)

sc_object <- load_multi_h5ad(
  object = sc_object,
  prescan_result = h5_tasks,
  .verbose = TRUE
)
#>  Converting the cell-based data into the gene-based format.
#> Loading observation data from h5ad files into DuckDB.
#> Loading variable data into DuckDB.
```

## Quality control

Standard QC -\> mitochondrial proportions, library size and complexity
outliers.

Code

``` r

var <- get_sc_var(sc_object)

h5_metadata <- read_h5ad_metadata(h5ad_paths[[1]])

var <- merge(
  var,
  h5_metadata$var[, c("ENSEMBL_ID", "Symbol_TENx")],
  by.x = "gene_id",
  by.y = "ENSEMBL_ID"
)

setnames(var, old = "Symbol_TENx", new = "gene_symbol", skip_absent = TRUE)

gs_of_interest <- list(
  MT = var[grepl("^MT-", gene_symbol), gene_id],
  Ribo = var[grepl("^RPS|^RPL", gene_symbol), gene_id]
)

sc_object <- gene_set_proportions_sc(
  sc_object,
  gs_of_interest,
  streaming = FALSE,
  .verbose = TRUE
)

qc_df <- sc_object[[c("cell_id", "lib_size", "nnz", "MT")]]

metrics <- list(
  log10_lib_size = log10(qc_df$lib_size),
  log10_nnz = log10(qc_df$nnz),
  MT = qc_df$MT
)
directions <- c(
  log10_lib_size = "twosided",
  log10_nnz = "twosided",
  MT = "above"
)

qc <- run_cell_qc(
  metrics = metrics,
  cells_to_keep = get_cells_to_keep(sc_object),
  directions = directions,
  threshold = 3
)

sc_object[["outlier"]] <- qc$combined
cells_to_keep <- qc_df[!qc$combined, cell_id]
sc_object <- set_cells_to_keep(sc_object, cells_to_keep)
```

## Highly variable genes

HVG selection stays on the CPU.

``` r

sc_object <- find_hvg_sc(
  object = sc_object,
  hvg_no = 2000L,
  .verbose = TRUE
)
```

## GPU-accelerated PCA

However, with PCA things start changing. Let’s run first the CPU version
which you know

``` r

sc_object <- calculate_pca_sc(
  object = sc_object,
  no_pcs = 32L,
  sparse_svd = TRUE
)
#> Using sparse SVD solving on scaled data on 2000 HVG.
# extract the factors and singular values
cpu_res <- get_pca_factors(sc_object)
cpu_s <- get_pca_singular_val(sc_object)
```

The GPU version looks very similar. There are two solvers behind it,
picked via `svd_solver` in
[`params_sc_pca()`](https://gregorlueg.github.io/bixverse/reference/params_sc_pca.html).
`"randomised"` runs a randomised SVD: quick, but approximate in the
trailing PCs. Everything else (the default `"auto"`, `"exact"` and
`"covariance"`) runs an exact block Lanczos. There is no GPU covariance
path, so `"covariance"` also lands on Lanczos. Let’s run the randomised
one first and keep the singular values.

``` r

sc_object <- calculate_pca_gpu_sc(
  object = sc_object,
  no_pcs = 32L,
  pca_params = params_sc_pca(svd_solver = "randomised")
)
#> Using GPU-accelerated sparse SVD (randomised) with 2000 HVG.
gpu_s_rand <- get_pca_singular_val(sc_object)
```

The default is the exact path. It’s the slower of the two, and it
overwrites the PCA we just stored, so everything downstream uses it.

``` r

sc_object <- calculate_pca_gpu_sc(object = sc_object, no_pcs = 32L)
#> Using GPU-accelerated sparse SVD (block Lanczos) with 2000 HVG.
gpu_res <- get_pca_factors(sc_object)
gpu_s <- get_pca_singular_val(sc_object)
```

Let’s compare against the CPU version:

``` r

ggplot(
  data = data.table(PC1_cpu = cpu_res[, 1], PC1_gpu = gpu_res[, 1]),
  mapping = aes(x = PC1_cpu, y = PC1_gpu)
) +
  geom_point() +
  theme_bw() +
  xlab("PC1 (CPU)") +
  ylab("PC1 (GPU)") +
  ggtitle("CPU vs GPU")
```

![](gpu_single_cell_files/figure-html/cpu%20vs%20gpu%20-%20pc1-1.png)

``` r

ggplot(
  data = data.table(sv_cpu = cpu_s, sv_gpu = gpu_s),
  mapping = aes(x = sv_cpu, y = sv_gpu)
) +
  geom_point() +
  theme_bw() +
  xlab("Singular values (CPU)") +
  ylab("Singular values (GPU)") +
  ggtitle("CPU vs GPU")
```

![](gpu_single_cell_files/figure-html/cpu%20vs%20gpu%20-%20singular%20values-1.png)

You might see some slight differences here driven by floating operation
differences between CPU and GPU and sign shifts. The overall data
structure is however clearly captured.

How far does the randomised solver drift from the CPU singular values?

``` r

rel_err <- melt(
  data.table(
    pc = seq_along(cpu_s),
    exact = abs(gpu_s - cpu_s) / cpu_s,
    randomised = abs(gpu_s_rand - cpu_s) / cpu_s
  ),
  id.vars = "pc",
  variable.name = "solver",
  value.name = "rel_error"
)

ggplot(rel_err, mapping = aes(x = pc, y = rel_error, colour = solver)) +
  geom_line() +
  theme_bw() +
  scale_y_log10() +
  xlab("PC") +
  ylab("Relative error vs CPU")
#> Warning in scale_y_log10(): log-10 transformation introduced infinite values.
```

![](gpu_single_cell_files/figure-html/singular%20values%20-%20exact%20vs%20randomised-1.png)

The exact solver tracks the CPU to f32 precision. The randomised one is
looser, and the error grows towards the trailing PCs. Use it when you
only care about the leading components and want the speed.

## GPU-accelerated Harmony v2

With two batches we need batch correction.
[`harmony_gpu_sc()`](https://gregorlueg.github.io/bixverse.gpu/reference/harmony_gpu_sc.md)
runs Harmony v2 with the Arrowhead inversion on GPU and writes the
corrected embedding to the object as `"harmony_gpu"`.

``` r

sc_object <- harmony_gpu_sc(
  object = sc_object,
  batch_column = "exp_id",
  harmony_params = params_sc_harmony_v2_gpu()
)
#>  Auto-determined number of Harmony clusters: 100
```

For comparison, the CPU version of v2; stored as `"harmony"` so both
embeddings coexist.

``` r

sc_object <- harmony_sc(
  object = sc_object,
  batch_column = "exp_id",
  harmony_params = params_sc_harmony_v2()
)
#>  Auto-determined number of Harmony clusters: 100
```

We will compare the two below, but only once we have kNN graphs on each
embedding, since most of the batch correction metrics need a
neighbourhood structure to begin with. Which is a convenient segue.

## GPU-accelerated kNN

Four methods, each with different speed/precision trade-offs. Below we
run them against the GPU Harmony embedding to show the API. In practice,
pick one based on data size and how exact you need the neighbours to be.

### Exhaustive

Exact brute-force search on GPU. Best for smaller data sets or whenever
you need exact neighbours. Scales quadratically, so it gets painful on
large data.

``` r

sc_object <- find_neighbours_gpu_sc(
  object = sc_object,
  embd_to_use = "harmony_gpu",
  knn_method = "exhaustive",
  nn_params = params_nn_gpu(dist_metric = "euclidean"),
  k = 15L,
  .verbose = TRUE
)
#> Generating GPU kNN data with exhaustive method.
#> Generating the snn graph.
```

### IVF

Inverted file index. Partitions the embedding space into Voronoi cells
and probes only a subset at query time. Worthwhile on larger data sets.
The key knobs (`n_list` and `n_probes`) live in
[`params_nn_gpu()`](https://gregorlueg.github.io/bixverse.gpu/reference/params_nn_gpu.md);
defaults are fine here.

``` r

sc_object <- find_neighbours_gpu_sc(
  object = sc_object,
  embd_to_use = "harmony_gpu",
  knn_method = "ivf",
  nn_params = params_nn_gpu(),
  .verbose = TRUE
)
#> Generating GPU kNN data with ivf method.
#> Generating the snn graph.
```

### NN-descent and CAGRA

`knn_method = "nndescent"` (the default) hands back the NN-descent kNN
graph itself: no index, no search. Rows the descent left short get
topped up with an exact search of just those rows.

`knn_method = "cagra"` goes one step further and prunes that graph into
a CAGRA graph, based on the fantastic work by
[Nvidia](https://arxiv.org/pdf/2308.15136), then beam searches it. (Some
of the CUDA primitives are not available in wgpu, but it is still a fast
approximate kNN search on wgpu.) Beam search buys recall, which matters
more on larger, higher-dimensional data.

``` r

sc_object <- find_neighbours_gpu_sc(
  object = sc_object,
  embd_to_use = "harmony_gpu",
  knn_method = "cagra",
  .verbose = TRUE
)
#> Generating GPU kNN data with cagra method.
#> Generating the snn graph.
```

From here downstream methods, clustering, UMAP/tSNE, marker detection,
work without modification, exactly as after a
[`find_neighbours_sc()`](https://gregorlueg.github.io/bixverse/reference/find_neighbours_sc.html)
call.

## GPU-accelerated fast clustering

Clustering every cell directly gets painful fast.
[`fast_cluster_gpu_sc()`](https://gregorlueg.github.io/bixverse.gpu/reference/fast_cluster_gpu_sc.md)
coarsens instead: k-means over the embedding, a kNN (optionally sNN)
graph on the centroids, Louvain over a set of resolutions on that much
smaller graph, then the memberships projected back down to the cells.
Only the k-means runs on the device, so the win tracks how much of the
run k-means owns. On a few thousand PBMCs that share is small; on
millions of cells it is most of it.

`grid_search = TRUE` repeats the Louvain step across several seeds per
resolution and hands back stability numbers, which is how you pick a
resolution without eyeballing a UMAP.

``` r

fast_cluster_res <- fast_cluster_gpu_sc(
  object = sc_object,
  embd_to_use = "harmony_gpu",
  resolutions = c(2, 1.5, 1, 0.5),
  return_kmeans = TRUE,
  grid_search = TRUE,
  n_seeds = 25L
)
#> Warning: The `grid_search` argument of `fast_cluster_gpu_sc()` is deprecated as of
#> bixverse.gpu 0.6.0.
#> ℹ Please use the `n_seeds` argument instead.
#> ℹ The deprecated feature was likely used in the bixverse.gpu package.
#>   Please report the issue to the authors.

fast_cluster_res
#> SingleCellFastClusters: 6626 cells, 4 resolutions
#>   Resolutions: 2, 1.5, 1, 0.5
#>   Grid stats stored: TRUE
#>   k-means stored:    TRUE
```

One column per resolution, keyed by `cell_idx`:

``` r

head(get_data(fast_cluster_res))
#>    cell_idx res_2 res_1.5 res_1 res_0.5
#>       <int> <int>   <int> <int>   <int>
#> 1:        1     5       5     0       0
#> 2:        2     4       4     4       4
#> 3:        3     3       3     3       3
#> 4:        4     1       1     1       1
#> 5:        5     6       6     5       2
#> 6:        6     3       3     3       3
```

The grid stats are the interesting bit. `mean_ari` is how stable the
partition is across seeds, `mean_conductance` how well separated the
communities are (lower is better), and `mean_n_comms` how many you end
up with.

``` r

fast_cluster_res$stats
#>    resolution mean_ari median_ari mean_conductance median_conductance
#>         <num>    <num>      <num>            <num>              <num>
#> 1:        2.0 0.948915  0.9131219       0.16997483         0.14583199
#> 2:        1.5 0.984607  0.9711381       0.13017541         0.12612660
#> 3:        1.0 1.000000  1.0000000       0.08855522         0.10851608
#> 4:        0.5 1.000000  1.0000000       0.04937065         0.03889338
#>    mean_n_comms
#>           <num>
#> 1:          8.6
#> 2:          8.0
#> 3:          7.0
#> 4:          5.0
```

The k-means centroids and per-cell assignments are there too, if you
asked for them:

``` r

dim(get_centroids_sc(fast_cluster_res))
#> [1] 325  32

head(get_kmeans_clusters(fast_cluster_res))
#> [1] 149  78 130 297 312 248
```

Push the memberships onto the object and they behave like any other obs
column:

``` r

sc_object <- add_sc_new_obs(
  object = sc_object,
  obs_data = get_data(fast_cluster_res)
)

head(sc_object)
#>    cell_idx  cell_id exp_id barcode_type cell_ranger_version   chemistry
#>       <int>   <char> <char>       <fctr>              <fctr>      <fctr>
#> 1:        1 pbmc3k_0 pbmc3k      GemCode              v1.1.0 Chromium_v1
#> 2:        2 pbmc3k_1 pbmc3k      GemCode              v1.1.0 Chromium_v1
#> 3:        3 pbmc3k_2 pbmc3k      GemCode              v1.1.0 Chromium_v1
#> 4:        4 pbmc3k_3 pbmc3k      GemCode              v1.1.0 Chromium_v1
#> 5:        5 pbmc3k_4 pbmc3k      GemCode              v1.1.0 Chromium_v1
#> 6:        6 pbmc3k_5 pbmc3k      GemCode              v1.1.0 Chromium_v1
#>    date_published    individual sample sequence_platform          barcode
#>            <fctr>        <fctr> <fctr>            <fctr>           <char>
#> 1:     2016-05-26 HealthyDonor2 pbmc3k        NextSeq500 AAACATACAACCAC-1
#> 2:     2016-05-26 HealthyDonor2 pbmc3k        NextSeq500 AAACATTGAGCTAC-1
#> 3:     2016-05-26 HealthyDonor2 pbmc3k        NextSeq500 AAACATTGATCAGC-1
#> 4:     2016-05-26 HealthyDonor2 pbmc3k        NextSeq500 AAACCGTGCTTCCG-1
#> 5:     2016-05-26 HealthyDonor2 pbmc3k        NextSeq500 AAACCGTGTATGCG-1
#> 6:     2016-05-26 HealthyDonor2 pbmc3k        NextSeq500 AAACGCACTGGTAC-1
#>    library       sequence   nnz lib_size to_keep         MT      Ribo outlier
#>      <int>         <char> <num>    <num>  <lgcl>      <num>     <num>  <lgcl>
#> 1:       1 AAACATACAACCAC   771     2390    TRUE 0.03054393 0.4401674   FALSE
#> 2:       1 AAACATTGAGCTAC  1342     4890    TRUE 0.03803681 0.4243354   FALSE
#> 3:       1 AAACATTGATCAGC  1117     3135    TRUE 0.00893142 0.3180223   FALSE
#> 4:       1 AAACCGTGCTTCCG   946     2622    TRUE 0.01754386 0.2429443   FALSE
#> 5:       1 AAACCGTGTATGCG   514      965    TRUE 0.01243523 0.1502591   FALSE
#> 6:       1 AAACGCACTGGTAC   777     2159    TRUE 0.01667439 0.3626679   FALSE
#>    res_2 res_1.5 res_1 res_0.5
#>    <int>   <int> <int>   <int>
#> 1:     5       5     0       0
#> 2:     4       4     4       4
#> 3:     3       3     3       3
#> 4:     1       1     1       1
#> 5:     6       6     5       2
#> 6:     3       3     3       3
```

## Comparing GPU vs CPU Harmony

With the kNN graph in place on the GPU Harmony embedding, we can compute
batch metrics for it and then repeat the kNN step on the CPU embedding
to compare.

``` r

kbet_gpu <- calculate_kbet_sc(sc_object, batch_column = "exp_id")
asw_gpu <- calculate_batch_asw_sc(
  sc_object,
  embd_to_use = "harmony_gpu",
  batch_column = "exp_id"
)
lisi_gpu <- calculate_lisi_sc(
  sc_object,
  label_column = "exp_id",
  type = "batch"
)

kbet_gpu
#> kBET Scores
#>   Cells: 6626 | Batches: 2 | Threshold: 0.050
#>   Rejection rate:      0.2015 (1335 / 6626)
#>   Mean Chi-Square:     2.3755 (expected under H0: 1)
#>   Median Chi-Square:   1.6227
asw_gpu
#> Batch Silhouette Width
#>   Cells: 5000 | Batches: 2
#>   Mean ASW:    0.0094 (-1 = strong intermixing, 0 = mixed, 1 = separated)
#>   Median ASW:  0.0111
lisi_gpu
#> iLISI (batch)
#>   Cells: 6626 | Labels: 2
#>   Mean LISI:    1.5748
#>   Median LISI:  1.6423
#>   Normalised:   0.6423 (0 = worst, 1 = best)
```

Same kNN setup on the CPU Harmony embedding:

``` r

sc_object <- find_neighbours_gpu_sc(
  object = sc_object,
  embd_to_use = "harmony",
  knn_method = "nndescent",
  .verbose = TRUE
)
#> Generating GPU kNN data with nndescent method.
#> Generating the snn graph.

kbet_cpu <- calculate_kbet_sc(sc_object, batch_column = "exp_id")
asw_cpu <- calculate_batch_asw_sc(
  sc_object,
  embd_to_use = "harmony",
  batch_column = "exp_id"
)
lisi_cpu <- calculate_lisi_sc(
  sc_object,
  label_column = "exp_id",
  type = "batch"
)

kbet_cpu
#> kBET Scores
#>   Cells: 6626 | Batches: 2 | Threshold: 0.050
#>   Rejection rate:      0.2012 (1333 / 6626)
#>   Mean Chi-Square:     2.3741 (expected under H0: 1)
#>   Median Chi-Square:   1.6227
asw_cpu
#> Batch Silhouette Width
#>   Cells: 5000 | Batches: 2
#>   Mean ASW:    0.0088 (-1 = strong intermixing, 0 = mixed, 1 = separated)
#>   Median ASW:  0.0109
lisi_cpu
#> iLISI (batch)
#>   Cells: 6626 | Labels: 2
#>   Mean LISI:    1.5751
#>   Median LISI:  1.6423
#>   Normalised:   0.6423 (0 = worst, 1 = best)
```

Harmony has stochastic elements, so the two embeddings will not be
identical, but the batch correction quality should be in the same
ballpark across the metrics.

### UMAP on the GPU Harmony embedding

Everyone loves visuals, even if you should not over-interpret them
([Chari et al.,
2023](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011288)).
[`umap_gpu_sc()`](https://gregorlueg.github.io/bixverse.gpu/reference/umap_gpu_sc.md)
runs the full GPU-accelerated UMAP path: GPU kNN plus a GPU Adam
optimiser (`optimiser = "adam_gpu"` in
[`params_umap_gpu()`](https://gregorlueg.github.io/bixverse.gpu/reference/params_umap_gpu.md),
the default). The comparison above replaced the kNN with one on the CPU
Harmony embedding, so we rebuild the CAGRA kNN on the GPU one first and
then plug it straight in with `use_knn = TRUE`.

``` r

sc_object <- find_neighbours_gpu_sc(
  object = sc_object,
  embd_to_use = "harmony_gpu",
  knn_method = "cagra",
  .verbose = TRUE
)
#> Generating GPU kNN data with cagra method.
#> Generating the snn graph.

sc_object <- umap_gpu_sc(
  object = sc_object,
  embd_to_use = "harmony_gpu",
  slot_name = "umap_harm_gpu",
  use_knn = TRUE
)
#> Running GPU UMAP.
#> Using n_epochs = 500 (Adam optimiser or dataset <=10k samples)
#> Using provided kNN graph.
```

``` r

embedding_plot_sc(
  sc_object,
  embedding = "umap_harm_gpu",
  colour_by = "res_1",
  label_by = "res_1",
  discrete = TRUE
) +
  labs(
    title = "GPU Harmony v2 + GPU CAGRA kNN + GPU UMAP",
    colour = "Fast cluster:"
  )
```

![](gpu_single_cell_files/figure-html/umap%20plot-1.png)

Same embedding, coloured by batch, to check the correction held up:

``` r

embedding_plot_sc(
  sc_object,
  embedding = "umap_harm_gpu",
  colour_by = "exp_id",
  discrete = TRUE
) +
  labs(
    title = "GPU Harmony v2 + GPU CAGRA kNN + GPU UMAP",
    colour = "Batch:"
  )
```

![](gpu_single_cell_files/figure-html/umap%20plot%20batch-1.png)

### tSNE on the GPU Harmony embedding

[`tsne_gpu_sc()`](https://gregorlueg.github.io/bixverse.gpu/reference/tsne_gpu_sc.md)
mirrors the shape of
[`umap_gpu_sc()`](https://gregorlueg.github.io/bixverse.gpu/reference/umap_gpu_sc.md).
The kNN runs on the GPU, and with the default
`approx_type = "fft_3k_gpu"` so does the optimiser. Because t-SNE
derives `k` from `3 * perplexity` on the Rust side, `use_knn` defaults
to `FALSE` so that every call builds a fresh GPU kNN sized to the
requested perplexity. Handy when sweeping perplexities.

``` r

sc_object <- tsne_gpu_sc(
  object = sc_object,
  embd_to_use = "harmony_gpu",
  slot_name = "tsne_harm_gpu",
  perplexity = 30.0
)
#> Running GPU t-SNE.
```

``` r

embedding_plot_sc(
  sc_object,
  embedding = "tsne_harm_gpu",
  colour_by = "res_1",
  label_by = "res_1",
  discrete = TRUE
) +
  labs(
    title = "GPU Harmony v2 + GPU t-SNE",
    colour = "Fast cluster:"
  )
```

![](gpu_single_cell_files/figure-html/tsne%20plot-1.png)

### PHATE on the GPU Harmony embedding

PHATE is the one for continuous structure, and PBMCs are mostly discrete
cell types, so don’t expect it to shine here. It’s here to show the API.
[`phate_gpu_sc()`](https://gregorlueg.github.io/bixverse.gpu/reference/phate_gpu_sc.md)
runs the kNN search and the spectral landmark selection on the GPU, the
diffusion and MDS on the CPU. PHATE searches `6 * k + 5` neighbours (35
at the default `k = 5L`), far wider than the cached kNN, so `use_knn`
defaults to `FALSE` and every call builds a fresh GPU kNN of the right
width. See the [PHATE
vignette](https://gregorlueg.github.io/bixverse.gpu/articles/gpu_phate.md)
for the knobs.

``` r

sc_object <- phate_gpu_sc(
  object = sc_object,
  embd_to_use = "harmony_gpu",
  slot_name = "phate_harm_gpu"
)
#> Running GPU PHATE.
```

``` r

embedding_plot_sc(
  sc_object,
  embedding = "phate_harm_gpu",
  colour_by = "res_1",
  label_by = "res_1",
  discrete = TRUE
) +
  labs(
    title = "GPU Harmony v2 + GPU PHATE",
    colour = "Fast cluster:"
  )
```

![](gpu_single_cell_files/figure-html/phate%20plot-1.png)

## GPU-accelerated fastMNN

fastMNN ([Haghverdi et al.,
2018](https://www.nature.com/articles/nbt.4091)) merges the batches one
after the other. Mutual nearest neighbours between the merged block and
the next batch give correction vectors, those get smoothed with a
tricube kernel and applied to every cell of that batch.
[`fast_mnn_gpu_sc()`](https://gregorlueg.github.io/bixverse.gpu/reference/fast_mnn_gpu_sc.md)
moves the neighbour searches to the device: both MNN directions plus the
tricube search, so three index builds per merge. Pairing and the
correction itself are shared with the CPU code. On two batches and ~6k
cells there is nothing to win: the GPU merge took 0.18s here against
0.05s on the CPU. The payoff needs more cells and more batches.

> **Important**
>
> [`fast_mnn_gpu_sc()`](https://gregorlueg.github.io/bixverse.gpu/reference/fast_mnn_gpu_sc.md)
> does **not** regenerate the PCA on batch-aware HVGs.
> [`bixverse::fast_mnn_sc()`](https://gregorlueg.github.io/bixverse/reference/fast_mnn_sc.html)
> takes the batch-aware HVGs and recomputes the PCA inside the call. The
> GPU version corrects whatever PCA sits in the object, as is. Want the
> batch-aware flavour? Run
> [`find_hvg_batch_aware_sc()`](https://gregorlueg.github.io/bixverse/reference/find_hvg_batch_aware_sc.html)
> and
> [`calculate_pca_gpu_sc()`](https://gregorlueg.github.io/bixverse.gpu/reference/calculate_pca_gpu_sc.md)
> first, as below.

Mind the indexing:
[`find_hvg_batch_aware_sc()`](https://gregorlueg.github.io/bixverse/reference/find_hvg_batch_aware_sc.html)
hands back 0-indexed genes,
[`calculate_pca_gpu_sc()`](https://gregorlueg.github.io/bixverse.gpu/reference/calculate_pca_gpu_sc.md)
wants 1-indexed ones. This also replaces the PCA (and the HVGs) on the
object. The Harmony embeddings above are already computed, so nothing
breaks, but BBKNN below will run on the batch-aware PCA.

``` r

batch_aware_hvg <- find_hvg_batch_aware_sc(
  object = sc_object,
  batch_column = "exp_id"
)

sc_object <- calculate_pca_gpu_sc(
  object = sc_object,
  no_pcs = 32L,
  hvg = batch_aware_hvg$hvg_gene_idx + 1L
)
#> HVGs provided. Will use these ones and set the internal HVG to the provided genes.
#> Using GPU-accelerated sparse SVD (block Lanczos) with 3460 HVG.
```

With the PCA in place, the correction itself. The corrected embedding
lands in the object as `"mnn_gpu"`.

``` r

sc_object <- fast_mnn_gpu_sc(
  object = sc_object,
  batch_column = "exp_id",
  fastmnn_params = params_sc_fastmnn_gpu()
)
#> Running fastMNN on the GPU.
```

The default search is `"exhaustive"`, which is exact. Run the CPU
version on the same PCA (`use_precomputed_pca = TRUE`) and the two
should agree up to floating point noise, since the CPU default `"kmknn"`
is exact too. Swap in `"ivf"` or `"nndescent"` via
`params_sc_fastmnn_gpu(knn = list(knn_method = ...))` once the data gets
big, and accept that the results drift a bit.

``` r

sc_object <- fast_mnn_sc(
  object = sc_object,
  batch_column = "exp_id",
  batch_hvg_genes = batch_aware_hvg$hvg_gene_idx,
  use_precomputed_pca = TRUE
)
#> Using pre-computed PCA found in the object

mnn_cpu <- get_embedding(sc_object, "mnn")
mnn_gpu <- get_embedding(sc_object, "mnn_gpu")

diag(cor(mnn_cpu[, 1:5], mnn_gpu[, 1:5]))
#> [1] 1 1 1 1 1
```

Same batch metrics as for Harmony, on a kNN over the corrected
embedding:

``` r

sc_object <- find_neighbours_gpu_sc(
  object = sc_object,
  embd_to_use = "mnn_gpu",
  knn_method = "cagra",
  .verbose = TRUE
)
#> Generating GPU kNN data with cagra method.
#> Generating the snn graph.

kbet_mnn <- calculate_kbet_sc(sc_object, batch_column = "exp_id")
asw_mnn <- calculate_batch_asw_sc(
  sc_object,
  embd_to_use = "mnn_gpu",
  batch_column = "exp_id"
)
lisi_mnn <- calculate_lisi_sc(
  sc_object,
  label_column = "exp_id",
  type = "batch"
)

kbet_mnn
#> kBET Scores
#>   Cells: 6626 | Batches: 2 | Threshold: 0.050
#>   Rejection rate:      0.3100 (2054 / 6626)
#>   Mean Chi-Square:     3.1031 (expected under H0: 1)
#>   Median Chi-Square:   1.8718
asw_mnn
#> Batch Silhouette Width
#>   Cells: 5000 | Batches: 2
#>   Mean ASW:    0.0096 (-1 = strong intermixing, 0 = mixed, 1 = separated)
#>   Median ASW:  0.0113
lisi_mnn
#> iLISI (batch)
#>   Cells: 6626 | Labels: 2
#>   Mean LISI:    1.4863
#>   Median LISI:  1.4706
#>   Normalised:   0.4706 (0 = worst, 1 = best)
```

## GPU-accelerated BBKNN

Everything above corrects the embedding and then builds a neighbour
graph on it. BBKNN ([Polański et al.,
2020](https://academic.oup.com/bioinformatics/article/36/3/964/5545955))
takes the other route: leave the embedding alone and fix the graph
instead. It builds one index per batch, asks every cell for its
`neighbours_within_batch` nearest neighbours in each, and then runs the
UMAP connectivity calculations over the union to drop spurious edges.
Batch mixing falls out of the construction, because every cell is forced
to have neighbours in every batch.

[`bbknn_gpu_sc()`](https://gregorlueg.github.io/bixverse.gpu/reference/bbknn_gpu_sc.md)
puts the per-batch searches on the device. That is the part that scales
badly on CPU: the work grows as `n_cells * n_batches`, so two batches is
barely worth it and thirty samples very much is.

Note this overwrites the kNN and the graph on the object, which is why
it comes last here. The graph weights are the BBKNN connectivities, not
shared nearest neighbour counts.

``` r

sc_object <- bbknn_gpu_sc(
  object = sc_object,
  batch_column = "exp_id",
  no_neighbours_to_keep = 15L,
  bbknn_params = params_sc_bbknn_gpu(neighbours_within_batch = 10L)
)
#> Warning in .bbknn_gpu(object = object, batch_column = batch_column,
#> no_neighbours_to_keep = no_neighbours_to_keep, : Prior kNN matrix found. Will
#> be overwritten.
#> Running BBKNN algorithm on the GPU.
#> Generating graph based on BBKNN connectivities. Weights will be based on the connectivities and not shared nearest neighbour calculations.

dim(get_knn_mat(sc_object))
#> [1] 6626   15
```

Setting `no_neighbours_to_keep` below the total generated (10 per batch
across 2 batches, so 20) is what makes the distance filtering do
anything. Ask for more than that and you get a warning and all of them.

For the metrics, kBET is the wrong tool here. It compares each
neighbourhood against the global batch proportions, which is precisely
the quantity BBKNN manipulates by construction, so it will report
glowing results whether or not anything useful happened. LISI on the
stored kNN is the honest choice, and ASW needs an embedding that BBKNN
never produces.

``` r

lisi_bbknn <- calculate_lisi_sc(
  sc_object,
  label_column = "exp_id",
  type = "batch"
)
lisi_bbknn
#> iLISI (batch)
#>   Cells: 6626 | Labels: 2
#>   Mean LISI:    1.9912
#>   Median LISI:  1.9912
#>   Normalised:   0.9912 (0 = worst, 1 = best)
```

With two batches, perfect mixing means a LISI of 2 and no mixing means
1.

The GPU and CPU paths agree exactly when the search is exhaustive, since
both are exact and recompute their distances against the same embedding.
The approximate backends (`"ivf"`, `"nndescent"`) break ties differently
and will not, though they land in the same place.

## Conclusions

The full GPU path (PCA, Harmony v2, fastMNN, BBKNN, kNN, fast
clustering, UMAP with GPU Adam optimiser, t-SNE with GPU kNN) plugs into
the existing `SingleCells` workflow without any glue code. The
downstream object behaves identically to whatever you would get from the
CPU equivalents.

One caveat worth carrying forward on the kNN backends. NN-descent is a
low-`k` method on the GPU: its build degree tracks `k`, so the descent
does more work per node as `k` climbs, while the exhaustive scan barely
notices `k` at all. Past `k` of roughly 30 the exact search wins, and by
`k = 200` it wins by more than an order of magnitude. Reach for IVF
instead when brute force gets slow. Watch this space.

## Clean up

``` r

unlink(tempdir_gpu, recursive = TRUE, force = TRUE)
```
