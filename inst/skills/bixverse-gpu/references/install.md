# Installing bixverse.gpu

## The package itself

r-universe gives a pre-built binary, no Rust toolchain and no compile:

```r
install.packages(
  "bixverse.gpu",
  repos = c("https://bixverse.r-universe.dev", "https://cloud.r-project.org")
)
```

`bixverse` (>= 0.11.0) and `manifoldsR` (>= 0.8.0) are hard dependencies.
`bixverse` resolves from the same r-universe repo, `manifoldsR` installs from
CRAN. Keep both in the repos list.

### From source

Needs Rust (`rustc >= 1.95`), cargo and `xz`, plus rextendr in R:

```sh
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

```r
install.packages("rextendr")
options(repos = c("https://bixverse.r-universe.dev", getOption("repos")))
devtools::install_github("https://github.com/bixverse/bixverse.gpu")
```

The first source build compiles the whole Rust dependency tree (burn, cubecl,
wgpu, hdf5) and takes a while. That is not a hang.

## The GPU

Nothing to install beyond working drivers. WGPU picks up Metal on macOS,
Vulkan on Linux, DX12 or Vulkan on Windows. No CUDA, no vendor SDK.

```r
bixverse.gpu::gpu_available()
```

`FALSE` means WGPU could not initialise an adapter. That is a driver problem,
not a package problem. The cubecl book covers per-platform set-up:
https://burn.dev/books/cubecl/getting-started/installation.html. On a headless
Linux box that usually means installing the Vulkan loader and a driver
(`libvulkan1`, `mesa-vulkan-drivers` on Debian/Ubuntu) and, if several
backends are present, forcing one with `WGPU_BACKEND=vulkan`.

## MLX (Apple Silicon, optional)

Off by default, since mlx-c is a system library the package cannot ship.
Install it (`brew install mlx-c`, or point `MLX_C_PREFIX` at a prefix) and
reinstall from source with `BIXVERSE_GPU_MLX=true`. `mlx_available()` tells you
whether the build has it. Functions with an MLX path take `backend = "mlx"`
(see `?fn`); it is fp32 only. Switching an existing
checkout between MLX and non-MLX needs a forced recompile.

## Windows

Supported. The HDF5 build used to hit `MAX_PATH`; the cargo target directory
now lives in `~/.bixverse-gpu-cargo` to stay clear of it. Older answers saying
Windows does not work predate that.

The CPU FFT t-SNE (`approx_type = "fft"` and `"fft_3k"`) runs on the
pure-Rust rustfft now, so it works there too; older answers about FFTW are out
of date.

The real gap is the DX12 backend: wgpu compiles shaders with FXC, which rejects
a handful of kernels. k-means, IVF kNN, t-SNE, NMF, Scrublet, SCENIC, SEACells
and parts of the single cell suite error out; UMAP, parametric UMAP, fastMNN
and exhaustive / NN-descent kNN run. PHATE is untested there; its default
spectral landmarks use the GPU k-means, so try
`params_phate_gpu(landmark_method = "random")` if it fails.
`Sys.setenv(WGPU_BACKEND = "vulkan")` before the first GPU call should sidestep
FXC, but that is untested.

## CPU training for parametric UMAP

`parametric_umap(use_gpu = FALSE)` trains on the CPU via burn's `flex`
backend. No OpenBLAS or Accelerate set-up is needed any more; older
instructions mentioning them are out of date.
