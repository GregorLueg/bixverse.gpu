use ann_search_rs::gpu::k_means_gpu::KMeansGpuParams;
use bixverse_r::gpu::graph::leiden_gpu::community_detection_gpu;
use bixverse_r::gpu::linalg::corr::{column_pairwise_cor_gpu, GpuCorCov};
use bixverse_r::gpu::sc_gpu::knn_gpu::knn_with_dist_gpu;
use bixverse_r::graph::graph_structures::edge_pairs_to_sparse_graph;
use bixverse_r::graph::leiden::LeidenParams;
#[cfg(mlx_available)]
use bixverse_r::mlx::linalg::corr::{column_pairwise_cor_mlx, MlxCorCov};
#[cfg(mlx_available)]
use bixverse_r::mlx::sc::knn::knn_with_dist_mlx;
use bixverse_r::prelude::*;
use burn::tensor::{Device as BurnDevice, DeviceKind};
use cubecl::wgpu::WgpuDevice;
use extendr_api::prelude::*;
use faer::{Mat, MatRef};
use manifolds_rs::parametric::model::TrainedUmapModel;
use std::panic::{self, AssertUnwindSafe};
use std::sync::OnceLock;

pub mod embeddings;
pub mod ml;
pub mod single_cell;
pub mod utils;

pub use single_cell::bbknn_gpu;
pub use single_cell::bonsai_gpu;
pub use single_cell::fast_clusters_gpu;
pub use single_cell::fast_mnn_gpu;
pub use single_cell::harmony_gpu;
pub use single_cell::nebula_gpu;
pub use single_cell::nmf_gpu;
pub use single_cell::pca_gpu;
pub use single_cell::scenic_gpu;
pub use single_cell::scrublet_gpu;
pub use single_cell::seacells_gpu;

use crate::embeddings::parametric_umap::*;
use crate::embeddings::phate_gpu::phate_manifold_gpu;
use crate::embeddings::tsne_gpu::tsne_manifold_gpu;
use crate::embeddings::umap_gpu::{get_params_dens, umap_manifold_gpu};
use crate::ml::clustering::*;
use crate::utils::{nearest_neighbours_to_rust, nn_list_to_knn_params_gpu};

/////////////
// extendR //
/////////////

extendr_module! {
    mod bixverse_gpu;
    // modules
    use pca_gpu;
    use harmony_gpu;
    use nmf_gpu;
    use scenic_gpu;
    use scrublet_gpu;
    use bonsai_gpu;
    use seacells_gpu;
    use fast_clusters_gpu;
    use bbknn_gpu;
    use fast_mnn_gpu;
    use nebula_gpu;
    // device
    fn rs_gpu_available;
    fn rs_gpu_plane_ops;
    fn rs_mlx_available;
    // knn
    fn rs_gpu_knn;
    // umap parametric
    fn rs_parametric_umap;
    fn rs_parametric_umap_predict;
    fn rs_serialise_parametric_umap;
    fn rs_deserialise_parametric_umap;
    // clustering
    fn rs_kmeans_gpu;

    fn rs_leiden_clustering_gpu;
    // correlations
    fn rs_cor_gpu;
    fn rs_cov_gpu;
    // umap gpu
    fn rs_umap_gpu;
    fn rs_umap_from_knn_gpu;
    // densmap gpu
    fn rs_densmap_gpu;
    fn rs_densmap_from_knn_gpu;
    // tsne gpu
    fn rs_tsne_gpu;
    fn rs_tsne_from_knn_gpu;
    // phate gpu
    fn rs_phate_gpu;
    fn rs_phate_from_knn_gpu;
}

///////////
// Types //
///////////

/// Backend-agnostic wrapper around `TrainedUmapModel`.
///
/// Allows the R-facing API to store a single `ExternalPtr<PUmapModel>` without
/// exposing the backend type parameter to the caller.
enum PUmapModel {
    /// Model trained on the WGPU backend
    Gpu(TrainedUmapModel<f32>),
    /// Model trained on the flex CPU backend
    Cpu(TrainedUmapModel<f32>),
}

impl PUmapModel {
    /// Run inference on new data, dispatching to the backend the model was
    /// trained on.
    ///
    /// ### Params
    ///
    /// * `data` - Reference to the input data matrix (samples x features)
    ///
    /// ### Returns
    ///
    /// Embeddings as `Vec<Vec<f32>>` in column-major layout
    /// `[n_components][n_samples]`
    fn predict(&self, data: MatRef<f32>) -> Vec<Vec<f32>> {
        match self {
            PUmapModel::Gpu(m) => m.predict(data),
            PUmapModel::Cpu(m) => m.predict(data),
        }
    }
}

////////////
// Device //
////////////

/// Check whether a usable GPU adapter is present
///
/// @description
/// Probes for a WGPU adapter by initialising the same client every GPU
/// function in this package goes through, so a `TRUE` here means those
/// functions will actually run rather than that a device merely exists.
/// The result is cached for the session and the client stays warm, so the
/// first real call after a successful probe skips the setup cost.
///
/// @returns Boolean. `TRUE` when a WGPU adapter could be initialised.
///
/// @keywords internal
#[extendr]
fn rs_gpu_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        // cubecl gives no fallible entry point: `request_adapter` ends in an
        // `expect`, so the absence of a GPU arrives as a panic rather than an
        // Err. Catching it is the only probe available. The hook is swapped
        // out first because extendr installs one that prints, and here a
        // failed probe is the expected answer on a CPU-only machine, not a
        // fault worth reporting.
        let hook = panic::take_hook();
        panic::set_hook(Box::new(|_| {}));
        let probe = panic::catch_unwind(AssertUnwindSafe(|| {
            let device = WgpuDevice::default();
            let _ = cubecl::Device::from(device.clone()).client();
        }));
        panic::set_hook(hook);
        probe.is_ok()
    })
}

/// Hard error when no GPU adapter is present.
///
/// The backstop for the R-side `assert_gpu()`: `rs_*` wrappers are exported,
/// so they are reachable without going through the R user API. Without this
/// the missing adapter surfaces as a panic out of cubecl rather than an R
/// condition. Free after the first call, the probe is cached.
pub(crate) fn ensure_gpu() -> extendr_api::Result<()> {
    if rs_gpu_available() {
        Ok(())
    } else {
        Err(extendr_api::Error::Other(
            "no usable GPU adapter found. bixverse.gpu needs a working WGPU \
             adapter; check your GPU drivers and \
             https://burn.dev/books/cubecl/getting-started/installation.html. \
             Probe with `gpu_available()`."
                .to_string(),
        ))
    }
}

mod plane_check {
    use cubecl::prelude::*;
    use cubecl_utils_rs::prelude::*;

    /// Writes one plane's width, counted by a plane reduction.
    #[cube(launch_unchecked)]
    fn plane_width(out: &mut Tensor<u32>) {
        let n = plane_sum(1u32);
        if UNIT_POS_X == 0 {
            out[0] = n;
            out[1] = PLANE_DIM;
        }
    }

    /// `true` if a plane reduction runs and agrees with the plane width.
    pub(crate) fn plane_ops_run(client: &Client) -> bool {
        let limits = GpuLimits::from_client(client);
        let Ok(out) = GpuTensor::<u32>::from_slice(&[0, 0], vec![2], client) else {
            return false;
        };
        unsafe {
            plane_width::launch_unchecked(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(limits.plane_size_max.max(1)),
                out.into_tensor_arg(),
            );
        }
        match out.read(client) {
            Ok(got) => got[0] != 0 && got[0] == got[1],
            Err(_) => false,
        }
    }
}

/// Check whether the GPU adapter runs plane (subgroup) operations
///
/// @description
/// Advertising plane operations is not enough: the paravirtualised GPU of a
/// macOS VM, as on the macos-15-intel GitHub runners, reports planes of 4 to
/// 64 lanes but silently drops every dispatch that uses one. This launches a
/// single plane reduction and checks the answer. The result is cached for the
/// session.
///
/// @returns Boolean. `TRUE` when a GPU adapter is present and a plane
/// reduction on it returns the plane width.
///
/// @keywords internal
#[extendr]
fn rs_gpu_plane_ops() -> bool {
    static PLANE_OPS: OnceLock<bool> = OnceLock::new();
    rs_gpu_available()
        && *PLANE_OPS.get_or_init(|| {
            plane_check::plane_ops_run(&cubecl::Device::from(WgpuDevice::default()).client())
        })
}

/// Hard error when the GPU adapter does not run plane operations.
///
/// For kernels that reduce within a plane: NEBULA and Sanity. On a device that
/// drops those dispatches they would return whatever their output buffers
/// held rather than fail.
pub(crate) fn ensure_plane_ops() -> extendr_api::Result<()> {
    ensure_gpu()?;
    if rs_gpu_plane_ops() {
        Ok(())
    } else {
        Err(extendr_api::Error::Other(
            "this GPU adapter advertises plane (subgroup) operations but does \
             not run them, as the paravirtualised GPU of a macOS VM does. Use \
             the CPU version instead."
                .to_string(),
        ))
    }
}

/// Check whether the MLX backend was compiled in
///
/// @description
/// The MLX backend (Apple Silicon only, via mlx-c) is opt-in at install time:
/// set `BIXVERSE_GPU_MLX=true` and have mlx-c installed
/// (`brew install mlx-c`, or `MLX_C_PREFIX` pointing at an install prefix).
///
/// @returns Boolean. `TRUE` when the package was built with the MLX backend.
///
/// @keywords internal
#[extendr]
fn rs_mlx_available() -> bool {
    cfg!(mlx_available)
}

/// Device backend for the functions that have an MLX path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    /// WGPU via cubecl, the default and only portable backend
    Wgpu,
    /// MLX via mlx-c, Apple Silicon only, f32 only
    Mlx,
}

/// Parse the R-side `backend` string and check the backend is usable.
///
/// ### Params
///
/// * `backend` - `"wgpu"` or `"mlx"`
///
/// ### Returns
///
/// The [Backend], or an error when the string is unknown, no GPU adapter is
/// present (`"wgpu"`) or the package was built without MLX (`"mlx"`).
pub(crate) fn parse_backend(backend: &str) -> extendr_api::Result<Backend> {
    match backend {
        "wgpu" => {
            ensure_gpu()?;
            Ok(Backend::Wgpu)
        }
        "mlx" if rs_mlx_available() => Ok(Backend::Mlx),
        "mlx" => Err(extendr_api::Error::Other(
            "bixverse.gpu was built without the MLX backend. Reinstall on Apple \
             Silicon with BIXVERSE_GPU_MLX=true and mlx-c installed \
             (`brew install mlx-c`, or MLX_C_PREFIX pointing at an install)."
                .to_string(),
        )),
        other => Err(extendr_api::Error::Other(format!(
            "unknown backend '{other}'; expected 'wgpu' or 'mlx'"
        ))),
    }
}

/////////
// kNN //
/////////

/// Generate a GPU-accelerated kNN graph
///
/// @description
/// `r lifecycle::badge("experimental")`
/// Builds a kNN graph from an embedding matrix on the GPU. Five searches are
/// available: an exact brute-force scan, an IVF index that probes a subset of
/// Voronoi cells, the NN-descent kNN graph itself (no index, no search), a
/// CAGRA graph pruned from the NN-descent build and beam searched, and a PiPNN
/// graph built on the CPU and beam searched on the GPU. Rows the descent left
/// short are topped up with an exact search of only those rows.
///
/// Euclidean distances come back as true L2, not squared.
///
/// @param embd Numeric matrix of embeddings, cells x features.
/// @param k Integer. Number of neighbours to return, self excluded.
/// @param knn_method String. One of
/// `c("nndescent", "cagra", "exhaustive", "ivf", "pipnn")`.
/// @param nn_params A named list with the parameters, see
/// [bixverse.gpu::params_nn_gpu()]
/// @param seed Integer. Random seed for reproducibility.
/// @param backend String. `"wgpu"` or `"mlx"` (Apple Silicon, needs a build
/// with the MLX backend, see [mlx_available()]).
/// @param verbose Integer. `0L` - quiet; `1L` - normal verbosity; `2L` -
/// detailed verbosity.
///
/// @return A named list with:
/// \itemize{
///  \item `indices` - Integer matrix of shape cells x k with 0-based neighbour
///  indices.
///  \item `dist` - Numeric matrix of shape cells x k with distances to the
///  neighbours.
///  \item `dist_metric` - Character. The distance metric used.
/// }
///
/// @export
#[extendr]
fn rs_gpu_knn(
    embd: RMatrix<f64>,
    k: usize,
    knn_method: String,
    nn_params: List,
    seed: usize,
    #[extendr(default = "\"wgpu\"")] backend: &str,
    verbose: usize,
) -> Result<List, extendr_api::Error> {
    let backend = parse_backend(backend)?;

    let data = r_matrix_to_faer_fp32(&embd);
    let params = nn_list_to_knn_params_gpu(nn_params, &knn_method, k)?;

    let (indices, dist) = match backend {
        #[cfg(mlx_available)]
        Backend::Mlx => knn_with_dist_mlx(data.as_ref(), k, &params, seed, verbose).to_extendr()?,
        _ => {
            let device: WgpuDevice = Default::default();
            let res = knn_with_dist_gpu(
                data.as_ref(),
                k,
                &params,
                device.clone().into(),
                seed,
                verbose,
            )
            .to_extendr()?;
            // The indices are large enough that leaving the pool behind starves
            // the next call.
            let client = cubecl::Device::from(device).client();
            let _ = client.memory_cleanup();
            res
        }
    };

    // The NN-descent graph is topped up in bixverse-rs, but IVF probing too
    // few lists can still hand back a short row. Indexing straight into it
    // would panic, which takes the whole R session with it.
    if let Some(short) = indices.iter().find(|row| row.len() < k) {
        return Err(extendr_api::Error::Other(format!(
            "The kNN search returned {} neighbours where {} were asked for. \
             Widen the search (`n_probes` for IVF, `node_degree_final` for \
             cagra) or lower k.",
            short.len(),
            k
        )));
    }

    let index_mat = Mat::from_fn(embd.nrows(), k, |i, j| indices[i][j] as i32);
    let dist_mat = Mat::from_fn(embd.nrows(), k, |i, j| dist[i][j] as f64);

    Ok(list!(
        indices = faer_to_r_matrix(index_mat.as_ref()),
        dist = faer_to_r_matrix(dist_mat.as_ref()),
        dist_metric = params.ann_dist
    ))
}

/////////////////////
// Parametric UMAP //
/////////////////////

/// Parametric UMAP implementation
///
/// @description
/// `r lifecycle::badge("experimental")`
/// Trains a neural network encoder to learn a mapping from the input space to a
/// low-dimensional embedding that preserves the UMAP graph structure. Supports
/// both GPU (wgpu) and CPU (burn flex CPU) backends. For small to medium data
/// sets (fewer than ~10k samples or narrow hidden layers), the CPU backend is
/// typically faster owing to GPU kernel dispatch overhead.
///
/// @param data Numerical matrix. Data of dimensions samples x features.
/// @param n_dim Integer. Number of embedding dimensions.
/// @param k Integer. Number of nearest neighbours for graph construction.
/// @param min_dist Numeric. Minimum distance between embedded points.
/// @param spread Numeric. Effective scale of embedded points.
/// @param parametric_params Named list. Merged parametric UMAP parameters
/// containing nearest neighbour, graph, and training configuration.
/// @param seed Integer. Seed for reproducibility.
/// @param verbose Integer. `0L` - quiet; `1L` - normal verbosity; `2L` -
/// detailed verbosity.
/// @param use_gpu Logical. If \code{TRUE}, trains on the wgpu backend. If
/// \code{FALSE}, trains on the CPU via flex. Defaults to \code{TRUE}.
///
/// @return A named list with two elements: `embedding` (numerical matrix of
/// dimensions samples x n_dim) and `model` (external pointer to the trained
/// encoder for use with `rs_parametric_umap_predict`).
///
/// @export
#[extendr]
#[allow(clippy::too_many_arguments)]
fn rs_parametric_umap(
    data: RMatrix<f64>,
    n_dim: usize,
    k: usize,
    min_dist: f64,
    spread: f64,
    parametric_params: List,
    seed: usize,
    verbose: usize,
    use_gpu: bool,
) -> Result<List, extendr_api::Error> {
    let data = r_matrix_to_faer_fp32(&data);

    if use_gpu {
        ensure_gpu()?;

        let device = BurnDevice::wgpu(DeviceKind::default());
        let (res, model) = parametric_umap_manifold(
            data.as_ref(),
            n_dim,
            k,
            min_dist as f32,
            spread as f32,
            parametric_params,
            &device,
            seed,
            verbose,
        )?;

        Ok(list!(
            embedding = faer_to_r_matrix(res.as_ref()),
            model = ExternalPtr::new(PUmapModel::Gpu(model))
        ))
    } else {
        let device = BurnDevice::flex();
        let (res, model) = parametric_umap_manifold(
            data.as_ref(),
            n_dim,
            k,
            min_dist as f32,
            spread as f32,
            parametric_params,
            &device,
            seed,
            verbose,
        )?;

        Ok(list!(
            embedding = faer_to_r_matrix(res.as_ref()),
            model = ExternalPtr::new(PUmapModel::Cpu(model))
        ))
    }
}

/// Predict new data using a trained parametric UMAP model
///
/// @description
/// `r lifecycle::badge("experimental")`
/// Runs forward inference through the trained encoder network. The prediction
/// automatically uses whichever backend (GPU or CPU) the model was trained on.
///
/// @param model External pointer to the trained parametric UMAP model, as
/// returned by `rs_parametric_umap`.
/// @param data Numerical matrix. New data of dimensions samples x features.
/// The number of features must match the training data.
///
/// @return Numerical matrix of dimensions samples x n_dim with the predicted
/// embeddings.
///
/// @export
#[extendr]
fn rs_parametric_umap_predict(model: Robj, data: RMatrix<f64>) -> RMatrix<f64> {
    let model: ExternalPtr<PUmapModel> = model
        .try_into()
        .expect("failed to convert to ExternalPtr<PUmapModel>");
    let data = r_matrix_to_faer_fp32(&data);
    let res = model.predict(data.as_ref());

    let ncol = res.len();
    let nrow = res[0].len();
    let mat = Mat::from_fn(nrow, ncol, |i, j| res[j][i]);
    faer_to_r_matrix(mat.as_ref())
}

/// Takes in a parametric UMAP and serialises it to raw bytes
///
/// @description
/// `r lifecycle::badge("experimental")`
/// Serialises a trained parametric UMAP model to bytes for saving the data.
///
/// @param model Robject. The trained parametric UMAP model to serialise.
///
/// @returns The raw bytes of the model
///
/// @keywords internal
#[extendr]
fn rs_serialise_parametric_umap(model: Robj) -> Result<Vec<u8>, extendr_api::Error> {
    let model: ExternalPtr<PUmapModel> = model.try_into()?;
    let (tag, mut bytes) = match &*model {
        PUmapModel::Gpu(m) => (
            0u8,
            m.to_bytes()
                .map_err(|e| extendr_api::Error::Other(e.to_string()))?,
        ),
        PUmapModel::Cpu(m) => (
            1u8,
            m.to_bytes()
                .map_err(|e| extendr_api::Error::Other(e.to_string()))?,
        ),
    };
    let mut out = Vec::with_capacity(bytes.len() + 1);
    out.push(tag);
    out.append(&mut bytes);
    Ok(out)
}

/// Deserialises raw bytes to a trained UMAP model.
///
/// @description
/// `r lifecycle::badge("experimental")`
/// Deserialises a trained parametric UMAP model from raw bytes and returns an R
/// object.
///
/// @param bytes The raw byte sequence. The leading byte tags the backend the
/// model was trained on: `0` for wgpu, `1` for the flex CPU backend.
///
/// @returns An external pointer to the restored model, for use with
/// `rs_parametric_umap_predict`.
///
/// @keywords internal
#[extendr]
fn rs_deserialise_parametric_umap(bytes: Vec<u8>) -> Result<Robj, extendr_api::Error> {
    if bytes.is_empty() {
        return Err(extendr_api::Error::Other("empty payload".into()));
    }
    let (tag, payload) = (bytes[0], &bytes[1..]);
    let model = match tag {
        0 => {
            ensure_gpu()?;
            PUmapModel::Gpu(
                TrainedUmapModel::from_bytes(payload, BurnDevice::wgpu(DeviceKind::default()))
                    .map_err(|e| extendr_api::Error::Other(e.to_string()))?,
            )
        }
        1 => PUmapModel::Cpu(
            TrainedUmapModel::from_bytes(payload, BurnDevice::flex())
                .map_err(|e| extendr_api::Error::Other(e.to_string()))?,
        ),
        t => {
            return Err(extendr_api::Error::Other(format!(
                "unknown backend tag: {}",
                t
            )))
        }
    };
    Ok(ExternalPtr::new(model).into())
}

///////////////////
// K-means (GPU) //
///////////////////

/// GPU-accelerated k-means
///
/// @description
/// `r lifecycle::badge("experimental")`
/// A GPU-accelerated k-means version leveraging the wgpu backend via cubecl.
///
/// @param data Numeric matrix. Samples x features.
/// @param dist String. Distance metric to use. One of
/// `c("euclidean", "cosine")`.
/// @param n_centroids Integer. Number of clusters, centroids to identify.
/// @param kmeans_params Named list. Contains specific parameters for the GPU-
/// accelerated k-means.
/// @param seed Integer. Seed for reproducibility.
/// @param verbose Boolean. Controls verbosity of the function.
///
/// @returns A list with
/// \itemize{
///   \item centroids - The centroids matrix (centroids x features)
///   \item assignments - The cluster assignments of the data. (1-indexed.)
/// }
///
/// @export
#[extendr]
fn rs_kmeans_gpu(
    data: RMatrix<f64>,
    dist: &str,
    n_centroids: usize,
    kmeans_params: List,
    seed: usize,
    verbose: bool,
) -> Result<List, extendr_api::Error> {
    ensure_gpu()?;

    let data = r_matrix_to_faer_fp32(&data);

    let kmeans_params = KMeansGpuParams::from_r_list(kmeans_params)?;

    let (centroids, assignments) = kmeans_gpu_internal(
        data.as_ref(),
        dist,
        n_centroids,
        Some(kmeans_params),
        seed,
        verbose,
    )?;

    Ok(list!(
        centroids = faer_to_r_matrix(centroids.as_ref()),
        assignments = assignments.r_int_convert_shift()
    ))
}

//////////////////////////
// Leiden/Louvain (GPU) //
//////////////////////////

/// GPU-accelerated Leiden and Louvain clustering
///
/// @description
/// `r lifecycle::badge("experimental")`
/// GPU twin of `bixverse::rs_leiden_clustering`. Level-0 local moving runs on
/// the wgpu backend; coarser levels, refinement and aggregation stay on the
/// CPU. Graphs below 50,000 nodes, or with a node of degree above 512, run
/// fully on the CPU with coloured local moving. On one device the result
/// depends on the seed only.
///
/// @param edges Integer vector. Flattened edge pairs (1-indexed!),
/// `c(from_1, to_1, from_2, to_2, ...)`, as `bixverse::rs_graph_to_edges()`
/// returns them.
/// @param weights Numeric vector. One weight per pair.
/// @param n_nodes Integer. Number of nodes in the graph.
/// @param leiden_params List. Named list with the optional fields `resolution`,
/// `beta`, `n_iterations` (negative: until stable), `min_gain`, `refine`
/// (`TRUE` for Leiden, `FALSE` for Louvain), `local_moving` and `node_order`
/// (coarser levels only) and `seed`.
///
/// @returns Integer vector with the 1-based community of each node; `1` is the
/// largest community.
///
/// @export
#[extendr]
fn rs_leiden_clustering_gpu(
    edges: &[i32],
    weights: &[f64],
    n_nodes: usize,
    leiden_params: List,
) -> extendr_api::Result<Vec<i32>> {
    // the kernels reduce within a plane; a device that drops those dispatches
    // would hand back an unmoved partition rather than fail
    ensure_plane_ops()?;

    if edges.len() != 2 * weights.len() {
        return Err(Error::Other(format!(
            "edges ({}) must hold two entries per weight ({}).",
            edges.len(),
            weights.len()
        )));
    }
    let params = LeidenParams::from_r_list(leiden_params)?;

    let mut pairs = Vec::with_capacity(edges.len());
    for &x in edges {
        if x < 1 || x as usize > n_nodes {
            return Err(Error::Other(format!(
                "Node index {} is outside 1..={}.",
                x, n_nodes
            )));
        }
        pairs.push((x - 1) as usize);
    }

    let graph = edge_pairs_to_sparse_graph(&pairs, weights, n_nodes);

    let device: WgpuDevice = Default::default();
    let client = cubecl::Device::from(device).client();
    let membership =
        community_detection_gpu(&graph, &params, usize::MAX, true, &client).to_extendr()?;
    let _ = client.memory_cleanup();

    Ok(membership.iter().map(|&x| (x + 1) as i32).collect())
}

/////////////
// Cor/Cov //
/////////////

/// Pairwise column correlation or covariance on the chosen backend.
///
/// ### Params
///
/// * `data` - Samples x features matrix
/// * `cor_type` - Correlation or covariance variant
/// * `backend` - Device backend
/// * `verbose` - Print timings
///
/// ### Returns
///
/// The features x features matrix.
fn column_cor(
    data: MatRef<f32>,
    cor_type: GpuCorCov,
    backend: Backend,
    verbose: bool,
) -> extendr_api::Result<Mat<f32>> {
    #[cfg(mlx_available)]
    if backend == Backend::Mlx {
        let cor_type = match cor_type {
            GpuCorCov::Pearson => MlxCorCov::Pearson,
            GpuCorCov::Spearman => MlxCorCov::Spearman,
            GpuCorCov::Covariance => MlxCorCov::Covariance,
        };
        return column_pairwise_cor_mlx(data, cor_type, verbose).to_extendr();
    }
    debug_assert_eq!(backend, Backend::Wgpu);

    let device: WgpuDevice = Default::default();
    let res = column_pairwise_cor_gpu::<f32>(data, cor_type, device.clone().into(), verbose)
        .to_extendr()?;

    let client = cubecl::Device::from(device.clone()).client();
    let _ = client.memory_cleanup();

    Ok(res)
}

/// GPU-accelerated correlation calculations
///
/// @description
/// `r lifecycle::badge("experimental")`
/// GPU-accelerated pairwise column correlations. Has the options of Pearson and
/// Spearman correlation coefficient calculations.
///
/// @param x Numerical matrix. The matrix for which to calculate the column
/// pairwise correlation matrix.
/// @param spearman Boolean. Shall the Spearman correlation be calculated
/// instead of Pearson.
/// @param backend String. `"wgpu"` or `"mlx"` (Apple Silicon, needs a build
/// with the MLX backend, see [mlx_available()]).
/// @param verbose Boolean. Controls verbosity of the function.
///
/// @returns The correlation matrix
///
/// @export
#[extendr]
fn rs_cor_gpu(
    x: RMatrix<f64>,
    spearman: bool,
    #[extendr(default = "\"wgpu\"")] backend: &str,
    verbose: bool,
) -> Result<RMatrix<f64>, extendr_api::Error> {
    let backend = parse_backend(backend)?;

    let data = r_matrix_to_faer_fp32(&x);

    let cor_type = if spearman {
        GpuCorCov::Spearman
    } else {
        GpuCorCov::Pearson
    };

    let mut res = column_cor(data.as_ref(), cor_type, backend, verbose)?;

    // set the diagonals to 1
    for i in 0..res.nrows().min(res.ncols()) {
        res[(i, i)] = 1.0;
    }

    Ok(faer_to_r_matrix(res.as_ref()))
}

/// GPU-accelerated covariance calculations
///
/// @description
/// `r lifecycle::badge("experimental")`
/// GPU-accelerated pairwise column co-variance calculation.
///
/// @param x Numerical matrix. The matrix for which to calculate the column
/// pairwise covariance matrix.
/// @param backend String. `"wgpu"` or `"mlx"` (Apple Silicon, needs a build
/// with the MLX backend, see [mlx_available()]).
/// @param verbose Boolean. Controls verbosity of the function.
///
/// @returns The covariance matrix
///
/// @export
#[extendr]
fn rs_cov_gpu(
    x: RMatrix<f64>,
    #[extendr(default = "\"wgpu\"")] backend: &str,
    verbose: bool,
) -> Result<RMatrix<f64>, extendr_api::Error> {
    let backend = parse_backend(backend)?;

    let data = r_matrix_to_faer_fp32(&x);
    let res = column_cor(data.as_ref(), GpuCorCov::Covariance, backend, verbose)?;

    Ok(faer_to_r_matrix(res.as_ref()))
}

//////////////////////////
// GPU-accelerated UMAP //
//////////////////////////

/// UMAP implementation
///
/// @description
/// `r lifecycle::badge("experimental")`
/// This is the wrapper function into the Rust interface for GPU-accelerated
/// UMAP. Leverages GPU acceleration in the kNN search and also in the
/// optimisation.
///
/// @param embd Numerical matrix. The data to use to generate the embeddings.
/// Should be of dimensions samples x features.
/// @param n_dim Integer. Number of UMAP dimensions to return.
/// @param min_dist Numeric. Minimum distance to use.
/// @param spread Numeric. Spread parameter to use.
/// @param k Integer. Number of nearest neighbours to consider
/// @param umap_params Named list. List that contains all of the key parameters
/// for the UMAP generation.
/// @param seed Integer. Seed for reproducibility.
/// @param backend String. `"wgpu"` or `"mlx"`. `"mlx"` runs the kNN search and
/// the `_gpu` optimisers on MLX (Apple Silicon, needs a build with the MLX
/// backend, see [mlx_available()]); CPU optimisers stay on the CPU.
/// @param verbose Integer. If `0L` -> silent or `1L` for normal verbosity; `2L`
/// for detailed verbosity.
///
/// @return The UMAP embeddings.
///
/// @export
#[extendr]
#[allow(clippy::too_many_arguments)]
fn rs_umap_gpu(
    embd: RMatrix<f64>,
    n_dim: usize,
    min_dist: f64,
    spread: f64,
    k: usize,
    umap_params: List,
    seed: usize,
    #[extendr(default = "\"wgpu\"")] backend: &str,
    verbose: usize,
) -> extendr_api::Result<RMatrix<f64>> {
    let backend = parse_backend(backend)?;
    let embd = r_matrix_to_faer_fp32(&embd);

    let res = umap_manifold_gpu::<f32>(
        embd.as_ref(),
        None,
        n_dim,
        k,
        min_dist,
        spread,
        umap_params,
        None,
        seed,
        backend,
        verbose,
    )
    .to_extendr()?;

    Ok(faer_to_r_matrix(res.as_ref()))
}

/// UMAP implementation from a pre-computed kNN graph
///
/// @description
/// `r lifecycle::badge("experimental")`
/// This is the wrapper function into the Rust interface for UMAP and takes a
/// pre-computed kNN graph, skipping the graph build. GPU acceleration applies
/// to the optimisation.
///
/// @param embd Numerical matrix. The data to use to generate the embeddings.
/// Should be of dimensions samples x features.
/// @param knn_data `NearestNeighbours` class from R.
/// @param n_dim Integer. Number of UMAP dimensions to return.
/// @param min_dist Numeric. Minimum distance to use.
/// @param spread Numeric. Spread parameter to use.
/// @param k Integer. Number of nearest neighbours to consider
/// @param umap_params Named list. List that contains all of the key parameters
/// for the UMAP generation.
/// @param seed Integer. Seed for reproducibility.
/// @param backend String. `"wgpu"` or `"mlx"`. `"mlx"` runs the kNN search and
/// the `_gpu` optimisers on MLX (Apple Silicon, needs a build with the MLX
/// backend, see [mlx_available()]); CPU optimisers stay on the CPU.
/// @param verbose Integer. If `0L` -> silent or `1L` for normal verbosity; `2L`
/// for detailed verbosity.
///
/// @return The UMAP embeddings.
///
/// @export
#[extendr]
#[allow(clippy::too_many_arguments)]
fn rs_umap_from_knn_gpu(
    embd: RMatrix<f64>,
    knn_data: List,
    n_dim: usize,
    min_dist: f64,
    spread: f64,
    k: usize,
    umap_params: List,
    seed: usize,
    #[extendr(default = "\"wgpu\"")] backend: &str,
    verbose: usize,
) -> extendr_api::Result<RMatrix<f64>> {
    let backend = parse_backend(backend)?;
    let embd = r_matrix_to_faer_fp32(&embd);
    let knn = nearest_neighbours_to_rust(knn_data);

    let res = umap_manifold_gpu::<f32>(
        embd.as_ref(),
        knn,
        n_dim,
        k,
        min_dist,
        spread,
        umap_params,
        None,
        seed,
        backend,
        verbose,
    )
    .to_extendr()?;

    Ok(faer_to_r_matrix(res.as_ref()))
}

/////////////
// densMAP //
/////////////

/// densMAP implementation
///
/// @description
/// `r lifecycle::badge("experimental")`
/// This is the wrapper function into the Rust interface for GPU-accelerated
/// densMAP: UMAP plus a density-preserving term over the last epochs. GPU
/// acceleration applies to the kNN search and the optimisation.
///
/// @param embd Numerical matrix. The data to use to generate the embeddings.
/// Should be of dimensions samples x features.
/// @param n_dim Integer. Number of densMAP dimensions to return.
/// @param min_dist Numeric. Minimum distance to use.
/// @param spread Numeric. Spread parameter to use.
/// @param k Integer. Number of nearest neighbours to consider
/// @param densmap_params Named list. List that contains all of the key parameters
/// for the UMAP generation, plus `lambda`, `frac` and `var_shift`, see
/// [manifoldsR::params_densmap()].
/// @param seed Integer. Seed for reproducibility.
/// @param backend String. `"wgpu"` or `"mlx"`. `"mlx"` runs the kNN search and
/// the `_gpu` optimisers on MLX (Apple Silicon, needs a build with the MLX
/// backend, see [mlx_available()]); CPU optimisers stay on the CPU.
/// @param verbose Integer. If `0L` -> silent or `1L` for normal verbosity; `2L`
/// for detailed verbosity.
///
/// @return The densMAP embeddings.
///
/// @export
#[extendr]
#[allow(clippy::too_many_arguments)]
fn rs_densmap_gpu(
    embd: RMatrix<f64>,
    n_dim: usize,
    min_dist: f64,
    spread: f64,
    k: usize,
    densmap_params: List,
    seed: usize,
    #[extendr(default = "\"wgpu\"")] backend: &str,
    verbose: usize,
) -> extendr_api::Result<RMatrix<f64>> {
    let backend = parse_backend(backend)?;
    let embd = r_matrix_to_faer_fp32(&embd);

    let dens_params = get_params_dens(densmap_params.clone());

    let res = umap_manifold_gpu::<f32>(
        embd.as_ref(),
        None,
        n_dim,
        k,
        min_dist,
        spread,
        densmap_params,
        Some(dens_params),
        seed,
        backend,
        verbose,
    )
    .to_extendr()?;

    Ok(faer_to_r_matrix(res.as_ref()))
}

/// densMAP implementation from a pre-computed kNN graph
///
/// @description
/// `r lifecycle::badge("experimental")`
/// This is the wrapper function into the Rust interface for densMAP and takes a
/// pre-computed kNN graph, skipping the graph build. GPU acceleration applies
/// to the optimisation.
///
/// @param embd Numerical matrix. The data to use to generate the embeddings.
/// Should be of dimensions samples x features.
/// @param knn_data `NearestNeighbours` class from R.
/// @param n_dim Integer. Number of densMAP dimensions to return.
/// @param min_dist Numeric. Minimum distance to use.
/// @param spread Numeric. Spread parameter to use.
/// @param k Integer. Number of nearest neighbours to consider
/// @param densmap_params Named list. List that contains all of the key parameters
/// for the UMAP generation, plus `lambda`, `frac` and `var_shift`, see
/// [manifoldsR::params_densmap()].
/// @param seed Integer. Seed for reproducibility.
/// @param backend String. `"wgpu"` or `"mlx"`. `"mlx"` runs the kNN search and
/// the `_gpu` optimisers on MLX (Apple Silicon, needs a build with the MLX
/// backend, see [mlx_available()]); CPU optimisers stay on the CPU.
/// @param verbose Integer. If `0L` -> silent or `1L` for normal verbosity; `2L`
/// for detailed verbosity.
///
/// @return The densMAP embeddings.
///
/// @export
#[extendr]
#[allow(clippy::too_many_arguments)]
fn rs_densmap_from_knn_gpu(
    embd: RMatrix<f64>,
    knn_data: List,
    n_dim: usize,
    min_dist: f64,
    spread: f64,
    k: usize,
    densmap_params: List,
    seed: usize,
    #[extendr(default = "\"wgpu\"")] backend: &str,
    verbose: usize,
) -> extendr_api::Result<RMatrix<f64>> {
    let backend = parse_backend(backend)?;
    let embd = r_matrix_to_faer_fp32(&embd);
    let knn = nearest_neighbours_to_rust(knn_data);

    let dens_params = get_params_dens(densmap_params.clone());

    let res = umap_manifold_gpu::<f32>(
        embd.as_ref(),
        knn,
        n_dim,
        k,
        min_dist,
        spread,
        densmap_params,
        Some(dens_params),
        seed,
        backend,
        verbose,
    )
    .to_extendr()?;

    Ok(faer_to_r_matrix(res.as_ref()))
}

//////////
// tSNE //
//////////

/// Swap the t-SNE optimiser string for the MLX one when asked.
///
/// Only the three-kernel FFT optimiser has an MLX twin; the CPU optimisers stay
/// on the CPU whatever the backend.
///
/// ### Params
///
/// * `approx_type` - The t-SNE approximation string from R
/// * `backend` - Device backend
///
/// ### Returns
///
/// The approximation string to hand to manifolds-rs.
fn tsne_approx_for_backend(approx_type: String, backend: Backend) -> String {
    match (backend, approx_type.as_str()) {
        (Backend::Mlx, "fft_3k_gpu") => "fft_3k_mlx".to_string(),
        _ => approx_type,
    }
}

/// tSNE implementation
///
/// @description
/// `r lifecycle::badge("experimental")`
/// Wraps the tSNE implementation in manifolds-rs. The kNN search runs on the
/// GPU. `"fft_3k_gpu"` runs the optimiser on the GPU as well; `"bh"`,
/// `"bh_qd"`, `"fft"` and `"fft_3k"` keep it on the CPU.
///
/// @param embd Numerical matrix. The data to use to generate the embeddings.
/// Should be of dimensions samples x features.
/// @param n_dim Integer. Number of tSNE dimensions to return. Needs to be two,
/// others are not supported.
/// @param perplexity Numeric. The tSNE perplexity parameter.
/// @param approx_type String. One of
/// `c("fft_3k_gpu", "bh", "bh_qd", "fft", "fft_3k")`. Which repulsive-force
/// approximation to use; `"bh_qd"` is the depth-capped quick-and-dirty
/// Barnes-Hut.
/// @param tsne_params Named list. List that contains all of the key parameters
/// for the tSNE generation.
/// @param seed Integer. Seed for reproducibility.
/// @param backend String. `"wgpu"` or `"mlx"`. `"mlx"` runs the kNN search and
/// the `"fft_3k_gpu"` optimiser on MLX (Apple Silicon, needs a build with the
/// MLX backend, see [mlx_available()]); CPU optimisers stay on the CPU.
/// @param verbose Integer. If `0L` -> silent or `1L` for normal verbosity; `2L`
/// for detailed verbosity.
///
/// @return The tSNE embeddings.
///
/// @export
#[extendr]
#[allow(clippy::too_many_arguments)]
fn rs_tsne_gpu(
    embd: RMatrix<f64>,
    n_dim: usize,
    perplexity: f64,
    approx_type: String,
    tsne_params: List,
    seed: usize,
    #[extendr(default = "\"wgpu\"")] backend: &str,
    verbose: usize,
) -> extendr_api::Result<RMatrix<f64>> {
    let backend = parse_backend(backend)?;
    let approx_type = tsne_approx_for_backend(approx_type, backend);
    let embd = r_matrix_to_faer_fp32(&embd);

    let res = tsne_manifold_gpu(
        embd.as_ref(),
        None,
        n_dim,
        &approx_type,
        perplexity as f32,
        tsne_params,
        seed,
        backend,
        verbose,
    )
    .to_extendr()?;

    Ok(faer_to_r_matrix(res.as_ref()))
}

/// tSNE implementation from a pre-computed kNN graph
///
/// @description
/// `r lifecycle::badge("experimental")`
/// Wraps the tSNE implementation in manifolds-rs. `"fft_3k_gpu"` runs the
/// optimiser on the GPU; `"bh"`, `"bh_qd"`, `"fft"` and `"fft_3k"` keep it on
/// the CPU.
/// This version takes a pre-computed kNN graph, please see
/// [new_nearest_neighbour()].
///
/// @param embd Numerical matrix. The data to use to generate the embeddings.
/// Should be of dimensions samples x features.
/// @param knn_data `NearestNeighbours` class from R.
/// @param n_dim Integer. Number of tSNE dimensions to return. Needs to be two,
/// others are not supported.
/// @param perplexity Numeric. The tSNE perplexity parameter.
/// @param approx_type String. One of
/// `c("fft_3k_gpu", "bh", "bh_qd", "fft", "fft_3k")`. Which repulsive-force
/// approximation to use; `"bh_qd"` is the depth-capped quick-and-dirty
/// Barnes-Hut.
/// @param tsne_params Named list. List that contains all of the key parameters
/// for the tSNE generation.
/// @param seed Integer. Seed for reproducibility.
/// @param backend String. `"wgpu"` or `"mlx"`. `"mlx"` runs the kNN search and
/// the `"fft_3k_gpu"` optimiser on MLX (Apple Silicon, needs a build with the
/// MLX backend, see [mlx_available()]); CPU optimisers stay on the CPU.
/// @param verbose Integer. If `0L` -> silent or `1L` for normal verbosity; `2L`
/// for detailed verbosity.
///
/// @return The tSNE embeddings.
///
/// @export
#[extendr]
#[allow(clippy::too_many_arguments)]
fn rs_tsne_from_knn_gpu(
    embd: RMatrix<f64>,
    knn_data: List,
    n_dim: usize,
    perplexity: f64,
    approx_type: String,
    tsne_params: List,
    seed: usize,
    #[extendr(default = "\"wgpu\"")] backend: &str,
    verbose: usize,
) -> extendr_api::Result<RMatrix<f64>> {
    let backend = parse_backend(backend)?;
    let approx_type = tsne_approx_for_backend(approx_type, backend);
    let embd = r_matrix_to_faer_fp32(&embd);
    let knn = nearest_neighbours_to_rust(knn_data);

    let res = tsne_manifold_gpu(
        embd.as_ref(),
        knn,
        n_dim,
        &approx_type,
        perplexity as f32,
        tsne_params,
        seed,
        backend,
        verbose,
    )
    .to_extendr()?;

    Ok(faer_to_r_matrix(res.as_ref()))
}

///////////
// PHATE //
///////////

/// PHATE implementation
///
/// @description
/// `r lifecycle::badge("experimental")`
/// Wraps the GPU PHATE in manifolds-rs. The kNN search (`6 * k + 5` wide) and,
/// for spectral landmarks, the randomised SVD and k-means run on the GPU. The
/// diffusion time, the powering, MDS and the landmark interpolation stay on the
/// CPU.
///
/// @param embd Numerical matrix. The data to use to generate the embeddings.
/// Should be of dimensions samples x features.
/// @param n_dim Integer. Number of PHATE dimensions to return.
/// @param k Integer. Number of neighbours that set the kernel bandwidth.
/// @param phate_params Named list. The merged GPU kNN and PHATE parameters plus
/// `knn_method`. Missing keys fall back to the manifolds-rs defaults.
/// @param seed Integer. Seed for reproducibility.
/// @param backend String. `"wgpu"` or `"mlx"`. `"mlx"` runs the kNN search and
/// the spectral landmark selection on MLX (Apple Silicon, needs a build with
/// the MLX backend, see [mlx_available()]).
/// @param verbose Integer. If `0L` -> silent or `1L` for normal verbosity; `2L`
/// for detailed verbosity.
///
/// @return The PHATE embeddings.
///
/// @export
#[extendr]
#[allow(clippy::too_many_arguments)]
fn rs_phate_gpu(
    embd: RMatrix<f64>,
    n_dim: usize,
    k: usize,
    phate_params: List,
    seed: usize,
    #[extendr(default = "\"wgpu\"")] backend: &str,
    verbose: usize,
) -> extendr_api::Result<RMatrix<f64>> {
    let backend = parse_backend(backend)?;
    let embd = r_matrix_to_faer_fp32(&embd);

    let res = phate_manifold_gpu(
        embd.as_ref(),
        None,
        n_dim,
        k,
        phate_params,
        seed,
        backend,
        verbose,
    )
    .to_extendr()?;

    Ok(faer_to_r_matrix(res.as_ref()))
}

/// PHATE implementation from a pre-computed kNN graph
///
/// @description
/// `r lifecycle::badge("experimental")`
/// Wraps the GPU PHATE in manifolds-rs. This version takes a pre-computed kNN
/// graph, please see [new_nearest_neighbour()]. Neighbours past `k` join the
/// kernel while their affinity clears `thresh`, so the graph should be
/// `6 * k + 5` wide. Spectral landmark selection still runs on the GPU.
///
/// @param embd Numerical matrix. The data to use to generate the embeddings.
/// Should be of dimensions samples x features.
/// @param knn_data `NearestNeighbours` class from R.
/// @param n_dim Integer. Number of PHATE dimensions to return.
/// @param k Integer. Number of neighbours that set the kernel bandwidth.
/// @param phate_params Named list. The merged GPU kNN and PHATE parameters plus
/// `knn_method`. Missing keys fall back to the manifolds-rs defaults.
/// @param seed Integer. Seed for reproducibility.
/// @param backend String. `"wgpu"` or `"mlx"`. `"mlx"` runs the spectral
/// landmark selection on MLX (Apple Silicon, needs a build with the MLX
/// backend, see [mlx_available()]).
/// @param verbose Integer. If `0L` -> silent or `1L` for normal verbosity; `2L`
/// for detailed verbosity.
///
/// @return The PHATE embeddings.
///
/// @export
#[extendr]
#[allow(clippy::too_many_arguments)]
fn rs_phate_from_knn_gpu(
    embd: RMatrix<f64>,
    knn_data: List,
    n_dim: usize,
    k: usize,
    phate_params: List,
    seed: usize,
    #[extendr(default = "\"wgpu\"")] backend: &str,
    verbose: usize,
) -> extendr_api::Result<RMatrix<f64>> {
    let backend = parse_backend(backend)?;
    let embd = r_matrix_to_faer_fp32(&embd);
    let knn = nearest_neighbours_to_rust(knn_data);

    let res = phate_manifold_gpu(
        embd.as_ref(),
        knn,
        n_dim,
        k,
        phate_params,
        seed,
        backend,
        verbose,
    )
    .to_extendr()?;

    Ok(faer_to_r_matrix(res.as_ref()))
}
