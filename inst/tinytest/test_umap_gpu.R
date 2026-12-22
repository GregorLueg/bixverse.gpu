# umap gpu tests ---------------------------------------------------------------

if (!gpu_available()) {
  exit_file("no GPU adapter available")
}

#' Helper function to check cluster separation
#'
#' Base R is unbearable slow, so, Rust...
check_cluster_separation <- function(embd, cluster_membership) {
  manifoldsR::rs_check_cluster_separation(
    embd = embd,
    cluster_membership = as.integer(cluster_membership)
  )
}

## synthetic data --------------------------------------------------------------

n_samples <- 200L

zeallot::`%<-%`(
  c(cluster_data, cluster_membership),
  manifoldsR::rs_data_clusters(
    n_samples = n_samples,
    dim = 32L,
    n_clusters = 3L,
    seed = 42L
  )
)

cluster_data_df <- as.data.frame(cluster_data)

# tests ------------------------------------------------------------------------

## umap gpu general ------------------------------------------------------------

### general wrapper (default optimiser: adam_gpu) ------------------------------

# exhaustive... nndescent is not deterministic
umap_gpu_res <- umap_gpu(
  data = cluster_data,
  knn_method = "exhaustive",
  k = 5L,
  .verbose = FALSE
)

umap_gpu_res_tests <- check_cluster_separation(
  embd = umap_gpu_res,
  cluster_membership = cluster_membership
)

expect_true(
  current = checkmate::testMatrix(
    x = umap_gpu_res,
    mode = "numeric",
    ncols = 2L,
    nrow = n_samples
  ),
  info = "umap gpu result correctly returned"
)

expect_true(
  current = mean(umap_gpu_res_tests$within_dists) <
    mean(umap_gpu_res_tests$between_dists),
  info = "umap gpu correctly separates clusters"
)

# exhaustive... nndescent is not deterministic
umap_gpu_res_from_df <- umap_gpu(
  data = cluster_data_df,
  knn_method = "exhaustive",
  k = 5L,
  .verbose = FALSE
)

expect_equal(
  current = umap_gpu_res,
  target = umap_gpu_res_from_df,
  info = "umap gpu df is the same as umap gpu matrix return results"
)

### lock-free parallel SGD ------------------------------------------------------

umap_sgd_parallel <- umap_gpu(
  data = cluster_data,
  k = 5L,
  min_dist = 0.1,
  umap_params = params_umap_gpu(optimiser = "sgd_parallel"),
  .verbose = FALSE
)

umap_sgd_parallel_tests <- check_cluster_separation(
  embd = umap_sgd_parallel,
  cluster_membership = cluster_membership
)

expect_true(
  current = checkmate::testMatrix(
    x = umap_sgd_parallel,
    mode = "numeric",
    any.missing = FALSE,
    ncols = 2L,
    nrows = n_samples
  ) &&
    all(is.finite(umap_sgd_parallel)),
  info = "umap gpu sgd_parallel result correctly returned"
)

expect_true(
  current = mean(umap_sgd_parallel_tests$within_dists) <
    mean(umap_sgd_parallel_tests$between_dists),
  info = "umap gpu sgd_parallel separates clusters"
)

### pipnn and ibumap -----------------------------------------------------------

variants <- list(
  pipnn = list(knn_method = "pipnn", optimiser = "adam_gpu"),
  ibumap_gpu = list(knn_method = "exhaustive", optimiser = "ibumap_gpu"),
  ibumap = list(knn_method = "exhaustive", optimiser = "ibumap"),
  ibumap_moments = list(
    knn_method = "exhaustive",
    optimiser = "ibumap_moments"
  )
)

for (variant in names(variants)) {
  embd <- umap_gpu(
    data = cluster_data,
    knn_method = variants[[variant]]$knn_method,
    k = 5L,
    umap_params = params_umap_gpu(optimiser = variants[[variant]]$optimiser),
    .verbose = FALSE
  )
  sep <- check_cluster_separation(embd, cluster_membership)

  expect_true(
    current = identical(dim(embd), c(n_samples, 2L)) && all(is.finite(embd)),
    info = sprintf("umap gpu %s - result correctly returned", variant)
  )
  expect_true(
    current = mean(sep$within_dists) < mean(sep$between_dists),
    info = sprintf("umap gpu %s - separates clusters", variant)
  )
}

expect_error(
  current = umap_gpu(
    data = cluster_data,
    n_dim = 3L,
    knn_method = "exhaustive",
    k = 5L,
    umap_params = params_umap_gpu(optimiser = "ibumap_gpu"),
    .verbose = FALSE
  ),
  info = "umap gpu ibumap_gpu - 2D only"
)

### mlx optimisers -------------------------------------------------------------

if (mlx_available()) {
  for (optimiser in c("adam_gpu", "adam_v06_gpu", "ibumap_gpu")) {
    embd <- umap_gpu(
      data = cluster_data,
      knn_method = "exhaustive",
      k = 5L,
      umap_params = params_umap_gpu(optimiser = optimiser),
      backend = "mlx",
      .verbose = FALSE
    )
    sep <- check_cluster_separation(embd, cluster_membership)

    expect_true(
      current = all(is.finite(embd)) &&
        mean(sep$within_dists) < mean(sep$between_dists),
      info = sprintf("umap mlx %s - separates clusters", optimiser)
    )
  }
}

## densmap gpu -----------------------------------------------------------------

# three blobs that differ in spread only, which plain UMAP flattens
set.seed(42L)
blob_sd <- rep(c(0.2, 1, 3), each = 100L)
blob_centre <- rep(c(-30, 0, 30), each = 100L)
blobs <- matrix(rnorm(300L * 10L), nrow = 300L) * blob_sd + blob_centre

#' Correlation of the log local radii in the input and in the embedding
density_cor <- function(embd, k = 15L) {
  radius <- function(x) {
    d <- as.matrix(dist(x))
    log(apply(d, 1, \(row) mean(sort(row)[2:(k + 1L)])))
  }
  cor(radius(blobs), radius(embd))
}

blobs_umap <- umap_gpu(blobs, knn_method = "exhaustive", .verbose = FALSE)
blobs_densmap <- densmap_gpu(blobs, knn_method = "exhaustive", .verbose = FALSE)
blobs_densmap_cpu <- manifoldsR::densmap(
  blobs,
  knn_method = "exhaustive",
  .verbose = FALSE
)

expect_true(
  current = identical(dim(blobs_densmap), c(300L, 2L)) &&
    all(is.finite(blobs_densmap)),
  info = "densmap gpu - result correctly returned"
)

expect_true(
  current = density_cor(blobs_densmap) > density_cor(blobs_umap),
  info = "densmap gpu - preserves density better than umap"
)

expect_true(
  current = density_cor(blobs_densmap) > density_cor(blobs_densmap_cpu) - 0.1,
  info = "densmap gpu - density preservation on par with the CPU"
)

blobs_knn <- generate_knn_graph_gpu(
  blobs,
  k = 15L,
  knn_method = "exhaustive",
  .verbose = FALSE
)

expect_true(
  current = density_cor(
    densmap_gpu(blobs, knn = blobs_knn, .verbose = FALSE)
  ) >
    density_cor(blobs_umap),
  info = "densmap gpu - pre-computed kNN"
)

for (optimiser in c("adam_v06_gpu", "ibumap_gpu")) {
  expect_error(
    current = densmap_gpu(
      blobs,
      knn_method = "exhaustive",
      umap_params = params_umap_gpu(optimiser = optimiser),
      .verbose = FALSE
    ),
    info = sprintf("densmap gpu - rejects %s", optimiser)
  )
}

## .prepare_umap_params_gpu ----------------------------------------------------

### n_epochs resolution --------------------------------------------------------

prep_auto_epochs <- .prepare_umap_params_gpu(
  n = 20000L,
  min_dist = 0.1,
  spread = 1.0,
  knn_method = "exhaustive",
  nn_params = params_nn_gpu(),
  umap_params = params_umap_gpu(),
  .verbose = FALSE
)

expect_null(
  current = prep_auto_epochs$n_epochs,
  info = "n_epochs = NULL is left for Rust to resolve"
)

prep_user_epochs <- .prepare_umap_params_gpu(
  n = 20000L,
  min_dist = 0.1,
  spread = 1.0,
  knn_method = "exhaustive",
  nn_params = params_nn_gpu(),
  umap_params = params_umap_gpu(n_epochs = 750L),
  .verbose = FALSE
)

expect_equal(
  current = prep_user_epochs$n_epochs,
  target = 750L,
  info = "user-defined n_epochs is respected"
)

expect_true(
  current = is.integer(prep_user_epochs$n_epochs),
  info = "user-defined n_epochs is coerced to integer"
)

### parameter composition ------------------------------------------------------

prep_composed <- .prepare_umap_params_gpu(
  n = 100L,
  min_dist = 0.2,
  spread = 1.5,
  knn_method = "exhaustive",
  nn_params = params_nn_gpu(dist_metric = "euclidean", node_degree_final = 20L),
  umap_params = params_umap_gpu(lr = 0.5, init = "pca"),
  .verbose = FALSE
)

expect_equal(
  current = prep_composed$min_dist,
  target = 0.2,
  info = "min_dist is overwritten correctly in final params"
)

expect_equal(
  current = prep_composed$spread,
  target = 1.5,
  info = "spread is overwritten correctly in final params"
)

expect_equal(
  current = prep_composed$knn_method,
  target = "exhaustive",
  info = "nn_method is set as knn_method in final params"
)

expect_equal(
  current = prep_composed$dist_metric,
  target = "euclidean",
  info = "nn_params fields are present in final params"
)

expect_equal(
  current = prep_composed$node_degree_final,
  target = 20L,
  info = "nn_params overrides are present in final params"
)

expect_equal(
  current = prep_composed$lr,
  target = 0.5,
  info = "umap_params fields are present in final params"
)

expect_equal(
  current = prep_composed$init,
  target = "pca",
  info = "umap_params overrides are present in final params"
)
