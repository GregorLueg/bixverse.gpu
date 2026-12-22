# sc gpu workflows -------------------------------------------------------------

if (!gpu_available()) {
  exit_file("no GPU adapter available")
}

# DX12 compiles shaders with FXC, which rejects barriers it cannot prove
# uniform. Hits kernels in ann-search-rs and bixverse-rs.
if (.Platform$OS.type == "windows") {
  exit_file("kernels do not compile under DX12 / FXC yet")
}

library(magrittr)
library(bixverse)

set.seed(42L)

test_temp_dir <- file.path(
  tempdir(),
  "sc_gpu"
)

dir.create(test_temp_dir, recursive = TRUE, showWarnings = FALSE)
stopifnot("Test directory does not exist" = dir.exists(test_temp_dir))

## testing parameters ----------------------------------------------------------

min_lib_size <- 300L
min_genes_exp <- 45L
min_cells_exp <- 450L
hvg_to_keep <- 30L
no_pcs <- 15L
knn_k <- 10L

cell_markers <- list(
  cell_type_1 = list(marker_genes = 0:8L),
  cell_type_2 = list(marker_genes = 9:19L),
  cell_type_3 = list(marker_genes = 20:29L),
  cell_type_4 = list(marker_genes = 30:44L)
)

sc_qc_param <- params_sc_min_quality(
  min_unique_genes = min_genes_exp,
  min_lib_size = min_lib_size,
  min_cells = min_cells_exp,
  target_size = 1e3
)

## synthetic data --------------------------------------------------------------

# plain (no batches) for PCA / kNN structural tests
sc_data_plain <- generate_single_cell_test_data(
  syn_data_params = params_sc_synthetic_data(
    n_cells = 1000L,
    marker_genes = cell_markers
  )
)

sc_data_weak <- generate_single_cell_test_data(
  syn_data_params = params_sc_synthetic_data(
    n_cells = 1200L,
    marker_genes = cell_markers,
    n_batches = 3L,
    batch_effect_strength = "weak"
  )
)

sc_data_med <- generate_single_cell_test_data(
  syn_data_params = params_sc_synthetic_data(
    n_cells = 1200L,
    marker_genes = cell_markers,
    n_batches = 3L,
    batch_effect_strength = "medium"
  )
)

sc_data_strong <- generate_single_cell_test_data(
  syn_data_params = params_sc_synthetic_data(
    n_cells = 1200L,
    marker_genes = cell_markers,
    n_batches = 3L,
    batch_effect_strength = "strong"
  )
)

## pre-processing --------------------------------------------------------------

dir_data <- list(
  plain = file.path(test_temp_dir, "plain"),
  weak = file.path(test_temp_dir, "weak"),
  medium = file.path(test_temp_dir, "medium"),
  strong = file.path(test_temp_dir, "strong"),
  no_hvg = file.path(test_temp_dir, "no_hvg"),
  no_pca = file.path(test_temp_dir, "no_pca")
)
purrr::walk(dir_data, dir.create, showWarnings = FALSE, recursive = TRUE)

build_sc_object <- function(dir, data) {
  obj <- SingleCells(dir_data = dir)
  obj <- load_r_data(
    object = obj,
    counts = data$counts,
    obs = data$obs,
    var = data$var,
    sc_qc_param = sc_qc_param,
    .verbose = FALSE
  )
  obj <- find_hvg_sc(obj, hvg_no = hvg_to_keep, .verbose = FALSE)
  obj <- calculate_pca_sc(obj, no_pcs = no_pcs, .verbose = FALSE)
  obj
}

sc_obj_plain <- build_sc_object(dir_data$plain, sc_data_plain)
sc_obj_weak <- build_sc_object(dir_data$weak, sc_data_weak)
sc_obj_med <- build_sc_object(dir_data$medium, sc_data_med)
sc_obj_strong <- build_sc_object(dir_data$strong, sc_data_strong)

# tests ------------------------------------------------------------------------

## calculate_pca_gpu_sc --------------------------------------------------------

### warnings -------------------------------------------------------------------

sc_no_hvg <- SingleCells(dir_data = dir_data$no_hvg)
sc_no_hvg <- load_r_data(
  object = sc_no_hvg,
  counts = sc_data_plain$counts,
  obs = sc_data_plain$obs,
  var = sc_data_plain$var,
  sc_qc_param = sc_qc_param,
  .verbose = FALSE
)

expect_warning(
  current = calculate_pca_gpu_sc(
    object = sc_no_hvg,
    no_pcs = no_pcs,
    .verbose = FALSE
  ),
  info = "gpu pca - warning when no HVG present"
)

### standard run + comparison vs cpu -------------------------------------------

cpu_pca_factors <- get_pca_factors(sc_obj_plain)

sc_obj_plain <- calculate_pca_gpu_sc(
  object = sc_obj_plain,
  no_pcs = no_pcs,
  .verbose = FALSE
)

gpu_pca_factors <- get_pca_factors(sc_obj_plain)

expect_true(
  current = checkmate::testMatrix(
    gpu_pca_factors,
    mode = "numeric",
    ncols = no_pcs,
    row.names = "named",
    col.names = "named"
  ),
  info = "gpu pca - factor matrix of correct dim and named"
)

expect_true(
  current = checkmate::qtest(
    get_pca_singular_val(sc_obj_plain),
    sprintf("N%i", no_pcs)
  ),
  info = "gpu pca - singular values populated"
)

# fp / reduction-ordering deviations -> use absolute correlations
expect_true(
  current = all(
    abs(diag(cor(cpu_pca_factors[, 1:4], gpu_pca_factors[, 1:4]))) > 0.95
  ),
  info = "gpu pca - top 5 PCs strongly correlated with CPU PCA"
)

### solver dispatch ------------------------------------------------------------

sc_obj_plain <- calculate_pca_gpu_sc(
  object = sc_obj_plain,
  no_pcs = no_pcs,
  pca_params = bixverse::params_sc_pca(svd_solver = "randomised"),
  .verbose = FALSE
)

expect_true(
  current = all(
    abs(diag(cor(
      cpu_pca_factors[, 1:4],
      get_pca_factors(sc_obj_plain)[, 1:4]
    ))) >
      0.95
  ),
  info = "gpu pca - randomised solver top PCs correlated with CPU PCA"
)

### external HVG --------------------------------------------------------------

sc_obj_plain <- calculate_pca_gpu_sc(
  object = sc_obj_plain,
  no_pcs = no_pcs,
  hvg = 1L:hvg_to_keep,
  .verbose = FALSE
)

expect_equal(
  current = get_hvg(sc_obj_plain),
  target = 0L:(hvg_to_keep - 1L),
  info = "gpu pca - external HVG overwrites stored HVG"
)

### CLR / PFlogPF normalisation -----------------------------------------------

sc_obj_plain <- find_hvg_sc(
  sc_obj_plain,
  hvg_no = hvg_to_keep,
  .verbose = FALSE
)

sc_obj_plain <- calculate_pca_gpu_sc(
  object = sc_obj_plain,
  no_pcs = no_pcs,
  pca_params = bixverse::params_sc_pca(
    mean_center = FALSE,
    normalise_variance = FALSE,
    clr = TRUE,
    svd_solver = "randomised",
    size_factor = 1e3
  ),
  .verbose = FALSE
)

expect_true(
  current = checkmate::testMatrix(
    get_pca_factors(sc_obj_plain),
    mode = "numeric",
    ncols = no_pcs
  ),
  info = "gpu pca - PFlogPF run produces factors of correct dim"
)

### downstream clustering on gpu pca ------------------------------------------

sc_obj_plain <- calculate_pca_gpu_sc(
  object = sc_obj_plain,
  no_pcs = no_pcs,
  .verbose = FALSE
)
sc_obj_plain <- find_neighbours_sc(sc_obj_plain, .verbose = FALSE)
sc_obj_plain <- find_clusters_sc(sc_obj_plain)

expect_true(
  current = all(
    f1_score_confusion_mat(
      unlist(sc_obj_plain[["cell_grp"]]),
      unlist(sc_obj_plain[["leiden_clustering"]])
    ) >
      0.9
  ),
  info = "gpu pca - leiden recovers cell groups"
)

## harmony_gpu_sc -----------------------------------------------------------

### warnings -------------------------------------------------------------------

sc_no_pca <- SingleCells(dir_data = dir_data$no_pca)
sc_no_pca <- load_r_data(
  object = sc_no_pca,
  counts = sc_data_med$counts,
  obs = sc_data_med$obs,
  var = sc_data_med$var,
  sc_qc_param = sc_qc_param,
  .verbose = FALSE
)

expect_warning(
  current = harmony_gpu_sc(
    object = sc_no_pca,
    batch_column = "batch_index",
    .verbose = FALSE
  ),
  info = "gpu harmony v2 - warning when no PCA in object"
)

### batch correction quality ---------------------------------------------------

assess_harmony_gpu_impact <- function(object) {
  object <- find_neighbours_sc(
    object,
    neighbours_params = params_sc_neighbours(knn = list(k = 10L)),
    .verbose = FALSE
  )

  knn_original <- get_knn_mat(object)
  cell_types <- unlist(object[["cell_grp"]])
  batch_effects <- unlist(object[["batch_index"]])

  neighbours_uncor <- vapply(
    seq_along(cell_types),
    function(i) sum(cell_types[knn_original[i, ] + 1] == cell_types[i]),
    numeric(1)
  )

  kbet_original <- rs_kbet(
    knn_mat = knn_original,
    batch_vector = as.integer(batch_effects),
    verbose = FALSE
  )
  kbet_score_original <- mean(kbet_original$pval <= 0.05)

  object <- harmony_gpu_sc(
    object = object,
    batch_column = "batch_index",
    .verbose = FALSE
  )

  object <- find_neighbours_sc(
    object,
    embd_to_use = "harmony_gpu",
    neighbours_params = params_sc_neighbours(knn = list(k = 10L)),
    .verbose = FALSE
  )

  knn_corrected <- get_knn_mat(object)

  kbet_corrected <- rs_kbet(
    knn_mat = knn_corrected,
    batch_vector = as.integer(batch_effects),
    verbose = FALSE
  )
  kbet_score_corrected <- mean(kbet_corrected$pval <= 0.05)

  neighbours_cor <- vapply(
    seq_along(cell_types),
    function(i) sum(cell_types[knn_corrected[i, ] + 1] == cell_types[i]),
    numeric(1)
  )

  list(
    kbet_original = kbet_score_original,
    kbet_correct = kbet_score_corrected,
    neighbours_original = neighbours_uncor,
    neighbours_corrected = neighbours_cor,
    object = object
  )
}

#### weak ----------------------------------------------------------------------

weak_res <- assess_harmony_gpu_impact(sc_obj_weak)

expect_true(
  current = "harmony_gpu" %in% get_available_embeddings(weak_res$object),
  info = "gpu harmony v2 - harmony_gpu embedding added"
)

expect_true(
  current = weak_res$kbet_original > weak_res$kbet_correct,
  info = "gpu harmony v2 - weak batch effects get regressed out"
)

expect_true(
  current = mean(weak_res$neighbours_corrected) >
    (mean(weak_res$neighbours_original) - 1),
  info = "gpu harmony v2 - biological signal kept (weak)"
)

#### medium --------------------------------------------------------------------

med_res <- assess_harmony_gpu_impact(sc_obj_med)

expect_true(
  current = med_res$kbet_original > med_res$kbet_correct,
  info = "gpu harmony v2 - medium batch effects get regressed out"
)

expect_true(
  current = mean(med_res$neighbours_corrected) >
    (mean(med_res$neighbours_original) - 1),
  info = "gpu harmony v2 - biological signal kept (medium)"
)

#### strong --------------------------------------------------------------------

strong_res <- assess_harmony_gpu_impact(sc_obj_strong)

expect_true(
  current = strong_res$kbet_original > strong_res$kbet_correct,
  info = "gpu harmony v2 - strong batch effects get regressed out"
)

expect_true(
  current = mean(strong_res$neighbours_corrected) >
    (mean(strong_res$neighbours_original) - 1),
  info = "gpu harmony v2 - biological signal kept (strong)"
)

## generate_gpu_knn_sc ---------------------------------------------------------

### warning when embedding missing ---------------------------------------------

expect_warning(
  current = generate_gpu_knn_sc(
    object = sc_obj_plain,
    embd_to_use = "fake_embd"
  ),
  info = "generate_gpu_knn_sc - warning when embedding not found"
)

### exhaustive -----------------------------------------------------------------

knn_ex <- generate_gpu_knn_sc(
  object = sc_obj_plain,
  embd_to_use = "pca",
  knn_method = "exhaustive",
  k = knn_k,
  .verbose = FALSE
)

expect_true(
  current = checkmate::testMatrix(
    get_knn_mat(knn_ex),
    mode = "integer",
    ncols = knn_k
  ),
  info = "generate_gpu_knn_sc (exhaustive) - kNN matrix of correct dim"
)

### ivf ------------------------------------------------------------------------

knn_ivf <- generate_gpu_knn_sc(
  object = sc_obj_plain,
  embd_to_use = "pca",
  knn_method = "ivf",
  nn_params = params_nn_gpu(n_list = 3L, n_probes = 3L),
  k = knn_k,
  .verbose = FALSE
)

expect_true(
  current = checkmate::testMatrix(
    get_knn_mat(knn_ivf),
    mode = "integer",
    ncols = knn_k
  ),
  info = "generate_gpu_knn_sc (ivf) - kNN matrix of correct dim"
)

### nndescent ------------------------------------------------------------------

for (method in c("nndescent", "cagra", "pipnn")) {
  knn_cagra <- generate_gpu_knn_sc(
    object = sc_obj_plain,
    embd_to_use = "pca",
    knn_method = method,
    k = knn_k,
    .verbose = FALSE
  )

  expect_true(
    current = checkmate::testMatrix(
      get_knn_mat(knn_cagra),
      mode = "integer",
      ncols = knn_k
    ),
    info = sprintf(
      "generate_gpu_knn_sc (%s) - kNN matrix of correct dim",
      method
    )
  )
}

### cells_to_use ---------------------------------------------------------------

cells_subset <- get_cell_names(sc_obj_plain, filtered = TRUE)[1:300]

knn_subset <- generate_gpu_knn_sc(
  object = sc_obj_plain,
  embd_to_use = "pca",
  cells_to_use = cells_subset,
  knn_method = "exhaustive",
  k = knn_k,
  .verbose = FALSE
)

expect_equal(
  current = nrow(get_knn_mat(knn_subset)),
  target = length(cells_subset),
  info = "generate_gpu_knn_sc - cells_to_use restricts the search"
)

### no_embd_to_use -------------------------------------------------------------

knn_few_pcs <- generate_gpu_knn_sc(
  object = sc_obj_plain,
  embd_to_use = "pca",
  no_embd_to_use = 5L,
  knn_method = "exhaustive",
  k = knn_k,
  .verbose = FALSE
)

expect_true(
  current = checkmate::testMatrix(
    get_knn_mat(knn_few_pcs),
    mode = "integer",
    ncols = knn_k
  ),
  info = "generate_gpu_knn_sc - no_embd_to_use truncates dimensions"
)

## find_neighbours_gpu_sc ------------------------------------------------------

### warning when embedding missing ---------------------------------------------

expect_warning(
  current = find_neighbours_gpu_sc(
    object = sc_obj_plain,
    embd_to_use = "fake_embd",
    .verbose = FALSE
  ),
  info = "find_neighbours_gpu_sc - warning when embedding not found"
)

### exhaustive -----------------------------------------------------------------

obj_ex <- find_neighbours_gpu_sc(
  object = sc_obj_plain,
  knn_method = "exhaustive",
  k = knn_k,
  .verbose = FALSE
)

expect_true(
  current = checkmate::testMatrix(
    get_knn_mat(obj_ex),
    mode = "integer",
    ncols = knn_k
  ),
  info = "find_neighbours_gpu_sc (exhaustive) - kNN matrix set on object"
)

expect_true(
  current = checkmate::testClass(
    get_connectivities(obj_ex),
    "SingleCellConnectivity"
  ),
  info = "find_neighbours_gpu_sc (exhaustive) - connectivities generated"
)

### graph options --------------------------------------------------------------

# the graph comes from bixverse's own builder, so the same kNN has to give the
# same edges as the CPU path
knn_ex <- get_knn_obj(obj_ex)

for (knn_sym in c("snn", "umap", "knn")) {
  graph_params <- bixverse::params_knn_graph_defaults()
  graph_params$knn_sym <- knn_sym

  obj_sym <- find_neighbours_gpu_sc(
    object = sc_obj_plain,
    knn_method = "exhaustive",
    k = knn_k,
    graph_params = graph_params,
    .verbose = FALSE
  )
  g_gpu <- get_connectivities(obj_sym)
  g_cpu <- bixverse:::.knn_to_graph(
    knn = knn_ex,
    graph_params = graph_params,
    .verbose = FALSE
  )

  expect_equal(
    current = g_gpu$method,
    target = knn_sym,
    info = sprintf("find_neighbours_gpu_sc (%s) - method recorded", knn_sym)
  )

  expect_equal(
    current = bixverse::rs_graph_to_csr(g_gpu$ptr),
    target = bixverse::rs_graph_to_csr(g_cpu$ptr),
    info = sprintf(
      "find_neighbours_gpu_sc (%s) - matches the CPU graph",
      knn_sym
    )
  )
}

expect_warning(
  current = obj_dep <- find_neighbours_gpu_sc(
    object = sc_obj_plain,
    knn_method = "exhaustive",
    k = knn_k,
    snn_params = params_sc_neighbours(),
    .verbose = FALSE
  ),
  info = "find_neighbours_gpu_sc - deprecated snn_params warns"
)

expect_true(
  current = checkmate::testClass(
    get_connectivities(obj_dep),
    "SingleCellConnectivity"
  ),
  info = "find_neighbours_gpu_sc - deprecated snn_params still builds a graph"
)

### ivf ------------------------------------------------------------------------

obj_ivf <- find_neighbours_gpu_sc(
  object = sc_obj_plain,
  knn_method = "ivf",
  nn_params = params_nn_gpu(n_list = 3L, n_probes = 3L),
  k = knn_k,
  .verbose = FALSE
)

expect_true(
  current = checkmate::testMatrix(
    get_knn_mat(obj_ivf),
    mode = "integer",
    ncols = knn_k
  ),
  info = "find_neighbours_gpu_sc (ivf) - kNN matrix set on object"
)

expect_true(
  current = checkmate::testClass(
    get_connectivities(obj_ivf),
    "SingleCellConnectivity"
  ),
  info = "find_neighbours_gpu_sc (ivf) - connectivities generated"
)

### nndescent + downstream clustering ------------------------------------------

obj_cagra <- find_neighbours_gpu_sc(
  object = sc_obj_plain,
  knn_method = "nndescent",
  k = knn_k,
  .verbose = FALSE
)

expect_true(
  current = checkmate::testMatrix(
    get_knn_mat(obj_cagra),
    mode = "integer",
    ncols = knn_k
  ),
  info = "find_neighbours_gpu_sc (nndescent) - kNN matrix set on object"
)

expect_true(
  current = checkmate::testClass(
    get_connectivities(obj_cagra),
    "SingleCellConnectivity"
  ),
  info = "find_neighbours_gpu_sc (nndescent) - connectivities generated"
)

obj_cagra <- find_clusters_sc(obj_cagra)

expect_true(
  current = all(
    f1_score_confusion_mat(
      unlist(obj_cagra[["cell_grp"]]),
      unlist(obj_cagra[["leiden_clustering"]])
    ) >
      0.9
  ),
  info = "find_neighbours_gpu_sc (nndescent) - leiden recovers cell groups"
)

## deprecated cagra entry points -----------------------------------------------

expect_warning(
  current = generate_cagra_knn_sc(
    object = sc_obj_plain,
    embd_to_use = "pca",
    cagra_params = params_nn_gpu(),
    extract_knn = TRUE,
    .verbose = FALSE
  ),
  info = "generate_cagra_knn_sc - deprecation warning"
)

expect_warning(
  current = find_neighbours_cagra_sc(
    object = sc_obj_plain,
    cagra_params = params_nn_gpu(),
    extract_knn = FALSE,
    .verbose = FALSE
  ),
  info = "find_neighbours_cagra_sc - deprecation warning"
)

expect_warning(
  current = params_sc_cagra(k = knn_k),
  info = "params_sc_cagra - deprecation warning"
)

expect_warning(
  current = params_sc_ivf(k = knn_k),
  info = "params_sc_ivf - deprecation warning"
)

### old argument names still work ----------------------------------------------

# gpu_method / ivf_params / dist_metric were replaced by knn_method / nn_params.
# They warn and forward, so scripts written against 0.3.0 keep running.

expect_warning(
  current = generate_gpu_knn_sc(
    object = sc_obj_plain,
    embd_to_use = "pca",
    gpu_method = "exhaustive",
    k = knn_k,
    dist_metric = "euclidean",
    .verbose = FALSE
  ),
  info = "generate_gpu_knn_sc - gpu_method/dist_metric warn"
)

knn_old_args <- suppressWarnings(generate_gpu_knn_sc(
  object = sc_obj_plain,
  embd_to_use = "pca",
  gpu_method = "ivf",
  ivf_params = suppressWarnings(
    params_sc_ivf(k = knn_k, nlist = 3L, nprobe = 3L)
  ),
  .verbose = FALSE
))

expect_true(
  current = checkmate::testMatrix(
    get_knn_mat(knn_old_args),
    mode = "integer",
    ncols = knn_k
  ),
  info = "generate_gpu_knn_sc - ivf_params still carries k through"
)

expect_warning(
  current = find_neighbours_gpu_sc(
    object = sc_obj_plain,
    gpu_method = "exhaustive",
    k = knn_k,
    dist_metric = "euclidean",
    .verbose = FALSE
  ),
  info = "find_neighbours_gpu_sc - gpu_method/dist_metric warn"
)

## umap_gpu_sc ----------------------------------------------------------------

### error on missing embedding -------------------------------------------------

expect_error(
  current = umap_gpu_sc(
    object = sc_obj_plain,
    embd_to_use = "fake_embd",
    .verbose = FALSE
  ),
  info = "umap_gpu_sc - error when embedding not found"
)

### standard run (uses cached kNN) ---------------------------------------------

sc_obj_plain <- umap_gpu_sc(
  object = sc_obj_plain,
  k = knn_k,
  slot_name = "umap",
  .verbose = FALSE
)

umap_embd <- get_embedding(sc_obj_plain, "umap")

expect_true(
  current = checkmate::testMatrix(
    umap_embd,
    mode = "numeric",
    ncols = 2L,
    row.names = "named",
    col.names = "named"
  ),
  info = "umap_gpu_sc - embedding stored with correct shape and names"
)

expect_true(
  current = {
    sep <- manifoldsR::rs_check_cluster_separation(
      embd = umap_embd,
      cluster_membership = as.integer(factor(
        unlist(sc_obj_plain[["cell_grp"]])
      ))
    )
    mean(sep$within_dists) < mean(sep$between_dists)
  },
  info = "umap_gpu_sc - clusters separated in embedding"
)

### custom slot name -----------------------------------------------------------

sc_obj_plain <- umap_gpu_sc(
  object = sc_obj_plain,
  k = knn_k,
  slot_name = "umap_gpu_slot",
  .verbose = FALSE
)

expect_true(
  current = "umap_gpu_slot" %in% get_available_embeddings(sc_obj_plain),
  info = "umap_gpu_sc - custom slot name honoured"
)

### lock-free parallel SGD -----------------------------------------------------

sc_obj_plain <- umap_gpu_sc(
  object = sc_obj_plain,
  k = knn_k,
  min_dist = 0.1,
  umap_params = params_umap_gpu(optimiser = "sgd_parallel"),
  slot_name = "umap_sgd_parallel",
  .verbose = FALSE
)

umap_sgd_parallel_embd <- get_embedding(sc_obj_plain, "umap_sgd_parallel")

expect_true(
  current = checkmate::testMatrix(
    umap_sgd_parallel_embd,
    mode = "numeric",
    any.missing = FALSE,
    ncols = 2L,
    nrows = nrow(umap_embd),
    row.names = "named"
  ) &&
    all(is.finite(umap_sgd_parallel_embd)),
  info = "umap_gpu_sc - sgd_parallel embedding stored with correct shape"
)

## tsne_gpu_sc ----------------------------------------------------------------

### error on missing embedding -------------------------------------------------

expect_error(
  current = tsne_gpu_sc(
    object = sc_obj_plain,
    embd_to_use = "fake_embd",
    .verbose = FALSE
  ),
  info = "tsne_gpu_sc - error when embedding not found"
)

### standard run (fresh GPU kNN sized to perplexity) ---------------------------

sc_obj_plain <- tsne_gpu_sc(
  object = sc_obj_plain,
  perplexity = 15.0,
  slot_name = "tsne",
  .verbose = FALSE
)

tsne_embd <- get_embedding(sc_obj_plain, "tsne")

expect_true(
  current = checkmate::testMatrix(
    tsne_embd,
    mode = "numeric",
    ncols = 2L,
    row.names = "named",
    col.names = "named"
  ),
  info = "tsne_gpu_sc - embedding stored with correct shape and names"
)

expect_true(
  current = {
    sep <- manifoldsR::rs_check_cluster_separation(
      embd = tsne_embd,
      cluster_membership = as.integer(factor(
        unlist(sc_obj_plain[["cell_grp"]])
      ))
    )
    mean(sep$within_dists) < mean(sep$between_dists)
  },
  info = "tsne_gpu_sc - clusters separated in embedding"
)

## phate_gpu_sc ----------------------------------------------------------------

### error on missing embedding -------------------------------------------------

expect_error(
  current = phate_gpu_sc(
    object = sc_obj_plain,
    embd_to_use = "fake_embd",
    .verbose = FALSE
  ),
  info = "phate_gpu_sc - error when embedding not found"
)

### standard run (fresh GPU kNN at the search width) ---------------------------

sc_obj_plain <- phate_gpu_sc(
  object = sc_obj_plain,
  phate_params = params_phate_gpu(n_landmarks = 100L, n_svd = 20L),
  .verbose = FALSE
)

phate_embd <- get_embedding(sc_obj_plain, "phate")

expect_true(
  current = checkmate::testMatrix(
    phate_embd,
    mode = "numeric",
    ncols = 2L,
    row.names = "named",
    col.names = "named"
  ),
  info = "phate_gpu_sc - embedding stored with correct shape and names"
)

expect_equal(
  current = colnames(phate_embd),
  target = c("phate_1", "phate_2"),
  info = "phate_gpu_sc - column names"
)

expect_true(
  current = {
    sep <- manifoldsR::rs_check_cluster_separation(
      embd = phate_embd,
      cluster_membership = as.integer(factor(
        unlist(sc_obj_plain[["cell_grp"]])
      ))
    )
    mean(sep$within_dists) < mean(sep$between_dists)
  },
  info = "phate_gpu_sc - clusters separated in embedding"
)

### cached knn -----------------------------------------------------------------

# the cached kNN is `knn_k` wide, far below the 35 PHATE searches at k = 5
expect_warning(
  current = sc_obj_plain <- phate_gpu_sc(
    object = sc_obj_plain,
    use_knn = TRUE,
    slot_name = "phate_cached",
    phate_params = params_phate_gpu(n_landmarks = 100L, n_svd = 20L),
    .verbose = FALSE
  ),
  pattern = "35 wide",
  info = "phate_gpu_sc - narrow cached kNN warns"
)

expect_true(
  current = "phate_cached" %in% get_available_embeddings(sc_obj_plain),
  info = "phate_gpu_sc - custom slot name honoured"
)

## subsets and meta cells ------------------------------------------------------

sc_subset <- SingleCellsSubset(
  sc_object = sc_obj_med,
  grouping_column = "cell_grp",
  group = "cell_type_1"
)
mc_obj <- generate_seacells_gpu_sc(
  sc_obj_plain,
  seacell_params = params_sc_seacells(n_sea_cells = 60L, min_iter = 5L),
  .verbose = FALSE
)

for (obj_name in c("subset", "meta cells")) {
  obj <- if (obj_name == "subset") sc_subset else mc_obj
  obj <- find_hvg_sc(obj, hvg_no = hvg_to_keep, .verbose = FALSE)
  obj <- calculate_pca_sc(obj, no_pcs = 10L, .verbose = FALSE)
  n_obs <- nrow(get_embedding(obj, "pca"))

  obj <- find_neighbours_gpu_sc(
    obj,
    k = 10L,
    knn_method = "exhaustive",
    .verbose = FALSE
  )
  expect_equal(
    current = dim(get_knn_mat(obj)),
    target = c(n_obs, 10L),
    info = sprintf("find_neighbours_gpu_sc on %s", obj_name)
  )

  obj <- find_clusters_gpu_sc(obj, name = "gpu_clusters", .verbose = FALSE)
  expect_equal(
    current = length(unlist(obj[["gpu_clusters"]])),
    target = n_obs,
    info = sprintf("find_clusters_gpu_sc on %s", obj_name)
  )

  obj <- umap_gpu_sc(obj, k = 10L, .verbose = FALSE)
  obj <- densmap_gpu_sc(obj, k = 10L, .verbose = FALSE)
  obj <- tsne_gpu_sc(
    obj,
    perplexity = 5,
    knn_method = "exhaustive",
    .verbose = FALSE
  )
  obj <- phate_gpu_sc(
    obj,
    k = 2L,
    knn_method = "exhaustive",
    phate_params = params_phate_gpu(n_landmarks = NULL),
    .verbose = FALSE
  )
  for (embd_name in c("umap", "densmap", "tsne", "phate")) {
    embd <- get_embedding(obj, embd_name)
    expect_true(
      current = identical(dim(embd), c(n_obs, 2L)) &&
        all(is.finite(embd)) &&
        identical(rownames(embd), rownames(get_embedding(obj, "pca"))),
      info = sprintf("%s on %s", embd_name, obj_name)
    )
  }

  if (obj_name == "subset") {
    obj <- harmony_gpu_sc(obj, batch_column = "batch_index", .verbose = FALSE)
    expect_equal(
      current = dim(get_embedding(obj, "harmony_gpu")),
      target = c(n_obs, 10L),
      info = "harmony_gpu_sc on subset"
    )
  }
}

# clean up ---------------------------------------------------------------------

on.exit(unlink(test_temp_dir, recursive = TRUE, force = TRUE), add = TRUE)
