//! GPU-accelerated SEACells.
//!
//! Mirrors `bixverse::rs_get_seacells`: the cell mapping, kNN rebuild and
//! aggregation are `seacells_on_store_with` from `bixverse-rs`, only the fit is
//! swapped. Both Frank-Wolfe solves, the B-gradient argmin and the per-cell A
//! columns, move to the device; kernel construction, archetype initialisation,
//! the `K²B` bookkeeping and the RSS evaluation stay on the CPU. Each solve
//! falls back to its CPU sibling for that iteration when no workgroup tier
//! covers `k`. With `backend = "mlx"` the fit runs on MLX instead.

use crate::{parse_backend, Backend};
use bixverse_r::gpu::sc_gpu::seacells_gpu::seacells_fit_gpu;
use bixverse_r::prelude::*;
use bixverse_r::sc_r_wrappers::assignments_to_r_list;
use bixverse_r::single_cell::mc_generation::generate::seacells_on_store_with;
use bixverse_r::single_cell::mc_generation::seacells::SEACellsParams;
use cubecl::wgpu::WgpuDevice;
use extendr_api::*;

#[cfg(mlx_available)]
use bixverse_r::mlx::sc::seacells::seacells_fit_mlx;

use crate::single_cell::sc_utils::knn_data_to_rust;

/////////////
// extendr //
/////////////

extendr_module! {
    // module
    mod seacells_gpu;
    // functions
    fn rs_seacells_gpu;
}

//////////////
// SEACells //
//////////////

/// GPU: SEACells meta cell generation
///
/// @description
/// `r lifecycle::badge("experimental")`
/// GPU equivalent of `bixverse::rs_get_seacells`. Both Frank-Wolfe solves, the
/// B-gradient argmin and the per-cell A columns, are dispatched to the WGPU
/// backend. The kNN graph, the kernel matrix, the RSS evaluation and the
/// aggregation into pseudo-bulk counts all stay on the CPU.
///
/// @param f_path String. Path to the `counts_cells.bin` file.
/// @param embd Numeric matrix. Cells x components embedding, one row per
/// QC-passing cell.
/// @param cells_to_keep Optional integer vector. 0-indexed original row indices
/// the embedding was built from, in embedding row order.
/// @param cells_to_use Optional integer vector. 0-indexed original row indices
/// to narrow the run to. Forces a kNN rebuild on that subset.
/// @param knn_data Optional list. Precomputed kNN graph with `indices`, `dist`,
/// `dist_metric` and `k`. Ignored when `cells_to_use` is set.
/// @param seacells_params Named list. See [bixverse::params_sc_seacells()].
/// @param target_size Double. Library target size the meta cells are
/// normalised to.
/// @param seed Integer. Random seed.
/// @param backend String. `"wgpu"` or `"mlx"` (Apple Silicon, needs a build
/// with the MLX backend, see [mlx_available()]).
/// @param verbose Integer. `0L` - quiet; `1L` - normal; `2L` - detailed.
///
/// @returns A list with the cell assignments, the aggregated meta cell counts
/// in compressed sparse form, the RSS history and the archetype cell indices.
///
/// @export
///
/// @references Persad, et al., Nat. Biotechnol., 2023.
///
/// @keywords internal
#[extendr]
#[allow(clippy::too_many_arguments)]
fn rs_seacells_gpu(
    f_path: String,
    embd: RMatrix<f64>,
    cells_to_keep: Option<Vec<i32>>,
    cells_to_use: Option<Vec<i32>>,
    knn_data: Nullable<List>,
    seacells_params: List,
    target_size: f64,
    seed: usize,
    #[extendr(default = "\"wgpu\"")] backend: &str,
    verbose: usize,
) -> Result<List> {
    let backend = parse_backend(backend)?;

    let seacells_params = SEACellsParams::from_r_list(seacells_params)?;
    let embd = r_matrix_to_faer_fp32(&embd);
    let knn = match knn_data {
        Nullable::NotNull(l) => {
            let (idx, dist, _, _) = knn_data_to_rust(l)?;
            Some((idx, dist))
        }
        Nullable::Null => None,
    };
    let knn = knn.as_ref().map(|(i, d)| (i.as_slice(), d.as_slice()));
    let cells_to_keep = cells_to_keep.map(|v| v.r_int_convert());
    let cells_to_use = cells_to_use.map(|v| v.r_int_convert());

    let res = match backend {
        #[cfg(mlx_available)]
        Backend::Mlx => seacells_on_store_with(
            &f_path,
            embd.as_ref(),
            knn,
            cells_to_keep.as_deref(),
            cells_to_use.as_deref(),
            &seacells_params,
            target_size as f32,
            seed,
            verbose,
            |e, idx, dist| seacells_fit_mlx(e, idx, dist, &seacells_params, seed, verbose),
        )
        .to_extendr()?,
        #[cfg(not(mlx_available))]
        Backend::Mlx => unreachable!("parse_backend rejects mlx without the MLX build"),
        Backend::Wgpu => {
            let device: WgpuDevice = Default::default();
            let res = seacells_on_store_with(
                &f_path,
                embd.as_ref(),
                knn,
                cells_to_keep.as_deref(),
                cells_to_use.as_deref(),
                &seacells_params,
                target_size as f32,
                seed,
                verbose,
                |e, idx, dist| {
                    seacells_fit_gpu(
                        e,
                        idx,
                        dist,
                        &seacells_params,
                        seed,
                        device.clone().into(),
                        verbose,
                    )
                },
            )
            .to_extendr()?;

            // force VRAM memory clean up to avoid memory leaks
            let client = cubecl::Device::from(device).client();
            let _ = client.memory_cleanup();
            res
        }
    };

    let mut assignments = vec![None; res.base.n_total];
    for (mc, cells) in res.base.metacells.iter().enumerate() {
        for &cell in cells {
            assignments[cell] = Some(mc);
        }
    }
    let aggregated = res.base.aggregated;
    let norm_counts = aggregated
        .data_2
        .ok_or_else(|| Error::Other("aggregation returned no normalised counts".into()))?;

    Ok(list!(
        assignments = assignments_to_r_list(&assignments, res.base.n_total),
        aggregated = list!(
            indptr = aggregated
                .indptr
                .iter()
                .map(|&p| p as i32)
                .collect::<Vec<i32>>(),
            indices = aggregated.indices.r_int_convert(),
            raw_counts = aggregated.data.r_int_convert(),
            norm_counts = norm_counts.r_float_convert(),
            nrow = aggregated.shape.0,
            ncol = aggregated.shape.1
        ),
        rss = res.rss,
        archetypes = res.archetypes.r_int_convert()
    ))
}
