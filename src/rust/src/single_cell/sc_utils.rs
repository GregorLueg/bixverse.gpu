//! Shared R-bridge helpers for the single cell GPU entry points.
//!
//! These are ports of helpers that live in the `bixverse` R package's own crate
//! (`single_cell/r_sc_metacells.rs` and `single_cell/utils.rs`) rather than in
//! `bixverse-rs`, so this crate cannot import them. Keep them in sync with the
//! CPU originals: a divergence here means the GPU and CPU paths silently
//! aggregate different cells, or the NEBULA results come back in a shape the
//! R side does not expect.

use bixverse_r::prelude::*;
use bixverse_r::single_cell::sc_analysis::nebula::NebulaScRes;
use extendr_api::*;
use rustc_hash::FxHashMap;

///////////
// Types //
///////////

/// Results data from the neighbours class.
///
/// ### Fields
///
/// * `0` - The kNN indices
/// * `1` - The kNN distances
/// * `2` - Number of neighbours
/// * `3` - Distance metric
pub type NeighboursData = Result<(Vec<Vec<usize>>, Vec<Vec<f32>>, usize, String)>;

/////////////////
// Meta cells  //
/////////////////

/// Read the meta cell counts from R.
///
/// `list_to_sparse_matrix()` only knows a single value layer, so the
/// normalised one is read here.
///
/// ### Params
///
/// * `sparse_data` - The list from `bixverse::mc_counts_to_list()`: `data` (raw
///   counts), `data_2` (normalised counts), `indptr`, `indices`, `cs_type`,
///   `nrow` and `ncol`.
///
/// ### Returns
///
/// Meta cells x genes with the raw counts in `data` and the normalised counts
/// in `data_2`.
pub fn mc_counts_from_r_list(sparse_data: List) -> Result<CompressedSparseData2<f64, f32>> {
    let norm: Vec<f32> = sparse_data
        .dollar("data_2")?
        .as_real_slice()
        .ok_or_else(|| Error::Other("Meta cell counts: 'data_2' missing or not double".into()))?
        .r_float_convert();
    let raw: CompressedSparseData2<f64> = list_to_sparse_matrix(sparse_data, false).to_extendr()?;

    if raw.data.len() != norm.len() {
        return Err(Error::Other(
            "Meta cell counts: 'data' and 'data_2' differ in length".into(),
        ));
    }

    Ok(CompressedSparseData2::from_parts(
        raw.data,
        raw.indices,
        raw.indptr,
        Some(norm),
        raw.cs_type,
        raw.shape,
    ))
}

/////////
// kNN //
/////////

/// Process R kNN indices to the Rust variant.
///
/// ### Params
///
/// * `knn_mat` - Samples x indices of the k-nearest neighbours (0-indexed!)
///
/// ### Returns
///
/// A `Vec<Vec<usize>>`, one entry per cell.
pub fn knn_indices_processing(knn_mat: RMatrix<i32>) -> Vec<Vec<usize>> {
    let nrow = knn_mat.nrows();
    let ncol = knn_mat.ncols();
    let data = knn_mat.data();

    let mut out: Vec<Vec<usize>> = (0..nrow).map(|_| Vec::with_capacity(ncol)).collect();
    for i in 0..ncol {
        let col_offset = i * nrow;
        for j in 0..nrow {
            out[j].push(data[col_offset + j] as usize);
        }
    }
    out
}

/// Process R kNN distances to the Rust variant.
///
/// ### Params
///
/// * `knn_dist` - Samples x distances of the k-nearest neighbours
///
/// ### Returns
///
/// A `Vec<Vec<f32>>`, one entry per cell.
pub fn knn_distances_processing(knn_dist: RMatrix<f64>) -> Vec<Vec<f32>> {
    let nrow = knn_dist.nrows();
    let ncol = knn_dist.ncols();
    let data = knn_dist.data();

    let mut out: Vec<Vec<f32>> = (0..nrow).map(|_| Vec::with_capacity(ncol)).collect();
    for i in 0..ncol {
        let col_offset = i * nrow;
        for j in 0..nrow {
            out[j].push(data[col_offset + j] as f32);
        }
    }
    out
}

/// Transform R kNN data to Rust data.
///
/// ### Params
///
/// * `knn_data` - R list with the kNN data, holding `indices`, `dist`,
///   `dist_metric` and `k`.
///
/// ### Returns
///
/// The [NeighboursData] or an error when a field is missing or has the wrong
/// type.
pub fn knn_data_to_rust(knn_data: List) -> NeighboursData {
    let data: FxHashMap<&str, Robj> = knn_data.iter().collect();

    let knn_indices: RArray<i32, 2> = data
        .get("indices")
        .ok_or_else(|| Error::Other("missing 'indices'".into()))?
        .as_matrix()
        .ok_or_else(|| Error::Other("'indices' is not a matrix".into()))?;

    let knn_dist: RArray<f64, 2> = data
        .get("dist")
        .ok_or_else(|| Error::Other("missing 'dist'".into()))?
        .as_matrix()
        .ok_or_else(|| Error::Other("'dist' is not a matrix".into()))?;

    let dist_metric = data
        .get("dist_metric")
        .ok_or_else(|| Error::Other("missing 'dist_metric'".into()))?
        .as_str()
        .ok_or_else(|| Error::Other("'dist_metric' is not a string".into()))?
        .to_string();

    let k = data
        .get("k")
        .ok_or_else(|| Error::Other("missing 'k'".into()))?
        .as_integer()
        .ok_or_else(|| Error::Other("'k' is not an integer".into()))? as usize;

    let knn_indices = knn_indices_processing(knn_indices);
    let knn_dist = knn_distances_processing(knn_dist);

    Ok((knn_indices, knn_dist, k, dist_metric))
}

////////////
// NEBULA //
////////////

/// Converts the NEBULA results into an R list.
///
/// Port of `nebula_res_to_r_list` in the `bixverse` R package's
/// `single_cell/utils.rs`. `bixverse:::.nebula_res_to_class()` consumes the
/// list, so the element names have to match the CPU original exactly.
///
/// ### Params
///
/// * `res` - The per-gene NEBULA fits and Wald test.
///
/// ### Returns
///
/// A named list with `gene_idx` (0-indexed), the `coefficients` and `se`
/// matrices of genes x coefficients, both overdispersions, the optional shrunk
/// cell-level overdispersion, the diagnostics and the Wald test columns.
pub fn nebula_res_to_r_list(res: NebulaScRes) -> List {
    let n_kept = res.gene_idx.len();
    let n_coef = res.n_coef;

    let coefficients = RMatrix::new_matrix(n_kept, n_coef, |r, c| res.coefficients[r * n_coef + c]);
    let se = RMatrix::new_matrix(n_kept, n_coef, |r, c| res.se[r * n_coef + c]);

    // `Nullable` keeps an absent shrinkage an R `NULL` rather than a zero-length
    // vector, which would read as "every gene shrank to nothing".
    let shrunk = match res.cell_overdispersion_shrunk {
        Some(v) => Nullable::NotNull(v),
        None => Nullable::Null,
    };

    list!(
        gene_idx = res.gene_idx.r_int_convert(),
        coefficients = coefficients,
        se = se,
        subject_overdispersion = res.subject_overdispersion,
        cell_overdispersion = res.cell_overdispersion,
        cell_overdispersion_shrunk = shrunk,
        convergence = res.convergence,
        sigma_at_bound = res.sigma_at_bound,
        log_fc = res.log_fc,
        effect_se = res.effect_se,
        z = res.z,
        p_values = res.p_val,
        fdr = res.fdr
    )
}
