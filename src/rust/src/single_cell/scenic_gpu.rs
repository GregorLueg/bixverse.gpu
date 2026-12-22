use crate::ensure_gpu;
use crate::single_cell::sc_utils::mc_counts_from_r_list;
use bixverse_r::gpu::sc_gpu::scenic_gpu::{
    run_scenic_grn_gpu, run_scenic_grn_streaming_gpu, ScenicGpuParams,
};
use bixverse_r::prelude::*;
use bixverse_r::single_cell::sc_analysis::scenic::ScenicParams;
use bixverse_r::single_cell::sc_data::store::in_memory::InMemoryCounts;
use cubecl::wgpu::WgpuDevice;
use extendr_api::*;

/////////////
// extendr //
/////////////

extendr_module! {
    // module
    mod scenic_gpu;
    // functions
    fn rs_scenic_grn_gpu;
    fn rs_scenic_grn_streaming_gpu;
    fn rs_mc_scenic_gpu;
}

////////////
// Params //
////////////

/// Build the GPU-side SCENIC params from a single R-provided knob.
fn create_gpu_scenic_params(wave_byte_budget: f64) -> ScenicGpuParams {
    ScenicGpuParams {
        wave_byte_budget: wave_byte_budget as usize,
    }
}

///////////////////
// SingleCells   //
///////////////////

/// GPU: SCENIC gene-regulatory network inference (disk-backed)
///
/// @description
/// `r lifecycle::badge("experimental")`
/// GPU equivalent of `bixverse::rs_scenic_grn`. Reads the target genes from
/// disk in chunks and dispatches per-batch tree fits to the WGPU backend.
/// GBM is not supported on GPU; use the CPU version.
///
/// @param f_path_genes String. Path to the `counts_genes.bin` file.
/// @param cell_indices Integer vector. 0-indexed positions of cells to
/// include.
/// @param gene_indices Integer vector. 0-indexed positions of target genes.
/// @param tf_indices Integer vector. 0-indexed positions of TF predictors.
/// @param scenic_params Named list. See [bixverse::params_scenic()].
/// @param wave_byte_budget Double. VRAM ceiling for per-wave histogram +
/// cumulative tensors (bytes). Default 4 GiB.
/// @param seed Integer. Random seed.
/// @param verbose Integer. `0L` - quiet; `1L` - normal; `2L` - detailed.
///
/// @returns A gene x TF importance matrix.
///
/// @export
///
/// @keywords internal
#[extendr]
#[allow(clippy::too_many_arguments)]
fn rs_scenic_grn_gpu(
    f_path_genes: String,
    cell_indices: Vec<i32>,
    gene_indices: Vec<i32>,
    tf_indices: Vec<i32>,
    scenic_params: List,
    wave_byte_budget: f64,
    seed: usize,
    verbose: usize,
) -> Result<RArray<f64, 2>> {
    ensure_gpu()?;

    let cell_indices = cell_indices.r_int_convert();
    let gene_indices = gene_indices.r_int_convert();
    let tf_indices = tf_indices.r_int_convert();

    let scenic_params = ScenicParams::from_r_list(scenic_params)?;
    let gpu_params = create_gpu_scenic_params(wave_byte_budget);

    let device: WgpuDevice = Default::default();

    let reader = ParallelSparseReader::new(&f_path_genes).to_extendr()?;

    let grn_matrix = run_scenic_grn_gpu::<_>(
        &reader,
        &cell_indices,
        &gene_indices,
        &tf_indices,
        &scenic_params,
        &gpu_params,
        seed,
        device.clone().into(),
        verbose,
    )
    .to_extendr()?;

    // force VRAM memory clean up to avoid memory leaks
    let client = cubecl::Device::from(device.clone()).client();
    let _ = client.memory_cleanup();

    Ok(faer_to_r_matrix(grn_matrix.as_ref()))
}

/// GPU: SCENIC GRN inference (streaming; bounded host memory)
///
/// @description
/// `r lifecycle::badge("experimental")`
/// Streaming GPU equivalent of `bixverse::rs_scenic_grn_streaming`. Reads
/// targets in I/O chunks and dispatches each in-chunk batch serially to the
/// GPU. Peak host memory is bounded to one chunk of sparse columns.
/// GBM is not supported on GPU; use the CPU version.
///
/// @param f_path_genes String. Path to the `counts_genes.bin` file.
/// @param cell_indices Integer vector. 0-indexed positions of cells to
/// include.
/// @param gene_indices Integer vector. 0-indexed positions of target genes.
/// @param tf_indices Integer vector. 0-indexed positions of TF predictors.
/// @param scenic_params Named list. See [bixverse::params_scenic()].
/// @param wave_byte_budget Double. VRAM ceiling for per-wave histogram +
/// cumulative tensors (bytes). Default 4 GiB.
/// @param seed Integer. Random seed.
/// @param verbose Integer. `0L` - quiet; `1L` - normal; `2L` - detailed.
///
/// @returns A gene x TF importance matrix.
///
/// @export
///
/// @keywords internal
#[extendr]
#[allow(clippy::too_many_arguments)]
fn rs_scenic_grn_streaming_gpu(
    f_path_genes: String,
    cell_indices: Vec<i32>,
    gene_indices: Vec<i32>,
    tf_indices: Vec<i32>,
    scenic_params: List,
    wave_byte_budget: f64,
    seed: usize,
    verbose: usize,
) -> Result<RArray<f64, 2>> {
    ensure_gpu()?;

    let cell_indices = cell_indices.r_int_convert();
    let gene_indices = gene_indices.r_int_convert();
    let tf_indices = tf_indices.r_int_convert();

    let scenic_params = ScenicParams::from_r_list(scenic_params)?;
    let gpu_params = create_gpu_scenic_params(wave_byte_budget);

    let device: WgpuDevice = Default::default();

    let reader = ParallelSparseReader::new(&f_path_genes).to_extendr()?;

    let grn_matrix = run_scenic_grn_streaming_gpu::<_>(
        &reader,
        &cell_indices,
        &gene_indices,
        &tf_indices,
        &scenic_params,
        &gpu_params,
        seed,
        device.clone().into(),
        verbose,
    )
    .to_extendr()?;

    // force VRAM memory clean up to avoid memory leaks
    let client = cubecl::Device::from(device.clone()).client();
    let _ = client.memory_cleanup();

    Ok(faer_to_r_matrix(grn_matrix.as_ref()))
}

/////////////////
// MetaCells   //
/////////////////

/// GPU: SCENIC GRN inference on MetaCells (in-memory sparse)
///
/// @description
/// `r lifecycle::badge("experimental")`
/// GPU equivalent of `bixverse::rs_mc_scenic`. Assumes the sparse data is
/// pre-filtered for the genes / cells to include. Indices are 0-indexed.
/// GBM is not supported on GPU; use the CPU version.
///
/// @param sparse_data List. The meta cell counts, see
/// [bixverse::mc_counts_to_list()].
/// @param tf_indices Integer vector. 0-indexed positions of TF predictors.
/// @param scenic_params Named list. See [bixverse::params_scenic()].
/// @param wave_byte_budget Double. VRAM ceiling for per-wave histogram +
/// cumulative tensors (bytes). Default 4 GiB.
/// @param seed Integer. Random seed.
/// @param verbose Integer. `0L` - quiet; `1L` - normal; `2L` - detailed.
///
/// @returns A gene x TF importance matrix.
///
/// @export
///
/// @keywords internal
#[extendr]
fn rs_mc_scenic_gpu(
    sparse_data: List,
    tf_indices: Vec<i32>,
    scenic_params: List,
    wave_byte_budget: f64,
    seed: usize,
    verbose: usize,
) -> Result<RArray<f64, 2>> {
    ensure_gpu()?;

    let tf_indices = tf_indices.r_int_convert();
    let sparse = mc_counts_from_r_list(sparse_data)?;
    let counts = InMemoryCounts::from_sparse(&sparse, None)
        .to_extendr()?
        .with_minor_cache();
    let cell_indices: Vec<usize> = (0..sparse.shape.0).collect();
    let gene_indices: Vec<usize> = (0..sparse.shape.1).collect();
    let scenic_params = ScenicParams::from_r_list(scenic_params)?;
    let gpu_params = create_gpu_scenic_params(wave_byte_budget);

    let device: WgpuDevice = Default::default();

    let grn_matrix = run_scenic_grn_gpu(
        &counts.genes(),
        &cell_indices,
        &gene_indices,
        &tf_indices,
        &scenic_params,
        &gpu_params,
        seed,
        device.clone().into(),
        verbose,
    )
    .to_extendr()?;

    // force VRAM memory clean up to avoid memory leaks
    let client = cubecl::Device::from(device.clone()).client();
    let _ = client.memory_cleanup();

    Ok(faer_to_r_matrix(grn_matrix.as_ref()))
}
