# *bixverse.gpu package* <img src="man/figures/logo.png" align="right" height="138" alt="bixverse.gpu logo" />

[![r_package](https://img.shields.io/github/r-package/v/bixverse/bixverse.gpu?label=R_package&color=orange)](https://github.com/bixverse/bixverse.gpu/blob/main/DESCRIPTION)
[![bixverse status badge](https://bixverse.r-universe.dev/bixverse.gpu/badges/version)](https://bixverse.r-universe.dev/bixverse.gpu)
[![CI](https://github.com/bixverse/bixverse.gpu/actions/workflows/R-cmd-check.yml/badge.svg)](https://github.com/bixverse/bixverse.gpu/actions/workflows/R-cmd-check.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![pkgdown](https://img.shields.io/badge/pkgdown-website-1b5e9f?logo=github)](https://bixverse.github.io/bixverse.gpu/)
[![extendr](https://img.shields.io/badge/extendr-^0.9.0-276DC2)](https://extendr.github.io/extendr/extendr_api/)
[![Lifecycle: experimental](https://img.shields.io/badge/lifecycle-experimental-orange.svg)](https://lifecycle.r-lib.org/articles/stages.html#experimental)

## What this is

GPU-accelerated methods for [bixverse](https://github.com/GregorLueg/bixverse)
and [manifoldsR](https://github.com/bixverse/manifoldsR), written in Rust on
[cubecl](https://github.com/tracel-ai/cubecl)/[Burn](https://burn.dev) with the
WGPU backend. All you need is a GPU that WGPU can talk to: Metal on macOS,
Vulkan on Linux, DX12 or Vulkan on Windows. No CUDA, no vendor lock-in, no
separate GPU toolchain to install.

Check with `gpu_available()` after installing. If that returns `TRUE`, you're
good to go. If it returns `FALSE`, your drivers are the problem, and the
[cubecl book](https://burn.dev/books/cubecl/getting-started/installation.html)
covers the set up per platform.

This is **not** a stand-alone package. Most functions take a `bixverse`
`SingleCells` or `MetaCells` object and slot into the same workflow as their
CPU counterparts. If you only want the GPU kNN searches or a parametric UMAP,
the `rs_` functions and `parametric_umap()` work on plain matrices.

Heads up: the R-facing API can still shift between versions.
`lifecycle: experimental` covers the whole surface and means it.

## What's in it

| Domain | What's in there | Read more |
|---|---|---|
| Single cell core | Sparse PCA (exact Lanczos or randomised), kNN graphs (NN-descent, CAGRA, IVF, exhaustive, PiPNN), Harmony, fastMNN, BBKNN, fast clustering | [single cell](https://bixverse.github.io/bixverse.gpu/articles/gpu_single_cell.html) |
| Meta cells | SEACells, both Frank-Wolfe solves on the GPU | [SEACells](https://bixverse.github.io/bixverse.gpu/articles/gpu_metacells.html) |
| Regulons | SCENIC with ExtraTrees and random forest learners on the GPU. grnboost2 stays on the CPU, it does not gain much | [SCENIC](https://bixverse.github.io/bixverse.gpu/articles/gpu_scenic.html) |
| QC and DGE | Scrublet doublet detection, NEBULA mixed models | [Scrublet](https://bixverse.github.io/bixverse.gpu/articles/gpu_scrublet.html), [NEBULA](https://bixverse.github.io/bixverse.gpu/articles/gpu_nebula.html) |
| Factorisation | NMF, stabilised and consensus NMF, k sweeps | [NMF](https://bixverse.github.io/bixverse.gpu/articles/gpu_nmf.html) |
| Trees | Bonsai, with Sanity running on the GPU; tree search and layout stay on the CPU | `?bonsai_gpu_sc` |
| Embeddings | UMAP (Adam or ibUMAP optimisers), densMAP, tSNE (Barnes-Hut and FFT), PHATE, parametric UMAP with GPU and CPU backends | [UMAP](https://bixverse.github.io/bixverse.gpu/articles/gpu_umap.html), [tSNE](https://bixverse.github.io/bixverse.gpu/articles/gpu_tsne.html), [PHATE](https://bixverse.github.io/bixverse.gpu/articles/gpu_phate.html), [parametric UMAP](https://bixverse.github.io/bixverse.gpu/articles/parametric_umap.html) |
| General | k-means, Pearson and Spearman correlations, covariance | [other methods](https://bixverse.github.io/bixverse.gpu/articles/other_gpu.html) |

## The "bixverse ecosystem"

- [bixverse](https://github.com/GregorLueg/bixverse) is the parent package.
  Single cell, bulk, gene set enrichment, ontologies, graphs. Everything here
  plugs into its classes.
- [bixverse.plots](https://github.com/GregorLueg/bixverse.plots) for plotting,
  with a large number of single cell helpers.
- [manifoldsR](https://github.com/bixverse/manifoldsR) for manifold learning.
  The GPU UMAP, densMAP, tSNE, PHATE and parametric UMAP here sit next to its CPU
  versions.

## Installation

You need `bixverse` >= 0.11.0 and `manifoldsR` >= 0.8.0. The latter is on
[CRAN](https://CRAN.R-project.org/package=manifoldsR), `bixverse` comes from
r-universe.

On the GPU side there is nothing extra to install beyond working drivers;
whatever your OS ships is what WGPU picks up. The CPU path of the neural net
methods used to go through ndarray with OpenBLAS (Linux) or Accelerate (Mac).
It now runs on Burn's [flex](https://github.com/tracel-ai/burn/pull/4761)
backend, so no BLAS set up either.

The easy route is r-universe. You get a pre-built binary, so no Rust toolchain
and no compile:

```r
install.packages(
  "bixverse.gpu",
  repos = c("https://bixverse.r-universe.dev", "https://cloud.r-project.org")
)
```

### From source

Building from source needs Rust on your system. Install guide
[here](https://www.rust-lang.org/tools/install), and the rextendr guys have
written a lot of further help on the Rust set up
[here](https://extendr.github.io/rextendr/index.html).

1. In the terminal, install [Rust](https://www.rust-lang.org/tools/install)

```
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

2. In R, install [rextendr](https://extendr.github.io/rextendr/index.html):

```
install.packages("rextendr")
```

3. Install bixverse.gpu. Keep the r-universe repo in the list: `bixverse` is
not on CRAN.

```r
options(repos = c("https://bixverse.r-universe.dev", getOption("repos")))
devtools::install_github("https://github.com/bixverse/bixverse.gpu")
```

### Windows

Windows builds and installs, but the GPU side only partly works there for now.
On the DX12 backend wgpu compiles shaders with Microsoft's FXC, which is
stricter about barriers in branching code than Metal or Vulkan. A handful of
kernels fail to compile, so k-means, IVF kNN, tSNE, NMF,
Scrublet, SCENIC, SEACells and parts of the single-cell suite error out. UMAP,
parametric UMAP, fastMNN and exhaustive / NNDescent kNN run fine. Forcing
Vulkan with `Sys.setenv(WGPU_BACKEND = "vulkan")` before the first GPU call
should sidestep FXC, but that's untested. The tests for the affected methods
are skipped on Windows until the kernels are fixed upstream. PHATE is untested
there: its default spectral landmarks run the same GPU k-means, so expect it to
hit the same wall; `landmark_method = "random"` or `"density"` avoids it.

The FFT-accelerated tSNE used to be the one thing missing on Windows, since
FFTW did not come along for the ride. It now runs on the pure-Rust rustfft, so
`approx_type = "fft"` and `"fft_3k"` work everywhere.

### MLX on Apple Silicon

On Apple Silicon there is an optional second backend: MLX, via mlx-c. It is
off by default because mlx-c is a system library the package cannot ship, so
you opt in at install time:

```
brew install mlx-c
```

```r
Sys.setenv(BIXVERSE_GPU_MLX = "true")
# MLX_C_PREFIX if mlx-c is not under /opt/homebrew
devtools::install_github("https://github.com/bixverse/bixverse.gpu")
```

This needs a source build, the r-universe binaries are WGPU only. Check with
`mlx_available()`. Functions with an MLX path then take `backend = "mlx"`:
PCA, kNN graphs, Harmony, SEACells, NMF, UMAP, densMAP, tSNE, PHATE and the
correlations.
MLX runs in fp32 only. Everything else stays on WGPU.

### Older Intel Macs

Likely not a good time. A Mac without a native GPU that Metal can drive
properly, such as a macOS VM with a paravirtualised GPU, may advertise
subgroup (plane) operations and then silently drop every kernel that uses
them. The macos-15-intel GitHub runners do exactly that. NEBULA and Bonsai
check for this and refuse to run; other methods pass CI on those runners, but
treat results on such a machine with suspicion and compare against the CPU
version in `bixverse`.

## Where to start

The [package website](https://bixverse.github.io/bixverse.gpu/) is the main
entry point. The
[single cell article](https://bixverse.github.io/bixverse.gpu/articles/gpu_single_cell.html)
is the obvious first stop: it runs the standard workflow with the GPU versions
swapped in. What changed in each release:
[the changelog](https://bixverse.github.io/bixverse.gpu/news/index.html).

Working with an LLM coding agent? `install_agent_skill_gpu()` drops a skill into
your agent set up so it stops guessing at the API.

## Roadmap

**Implemented**

- [x] GPU-based kNN graph generation (for single cells)
- [x] k-means clustering on GPU
- [x] Sparse SVD for single cells (exact block Lanczos and randomised)
- [x] GPU-accelerated Harmony, fastMNN and BBKNN batch correction (single cells)
- [x] GPU-accelerated correlations (Spearman and Pearson)
- [x] GPU-accelerated UMAP, densMAP, tSNE and PHATE embedding generation
- [x] SCENIC with GPU-accelerated ExtraTrees and random forest learners
- [x] GPU-accelerated SEACells meta cell generation
- [x] Scrublet with GPU acceleration
- [x] GPU-accelerated NMF
- [x] GPU-accelerated NEBULA
- [x] Sanity processing with GPU acceleration before Bonsai

**General**

- [x] ~~More vignettes on some of the implemented functions.~~ Got a bit better.

If you have some other ideas, please feel free to open an issue.

*Last update to the read-me: 22.12.2026*

---

<p align="center">
  <a href="https://github.com/bixverse">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/bixverse/.github/main/profile/assets/bixverse-dark.png">
      <img alt="Part of bixverse" src="https://raw.githubusercontent.com/bixverse/.github/main/profile/assets/bixverse-light.png" width="240">
    </picture>
  </a>
</p>
