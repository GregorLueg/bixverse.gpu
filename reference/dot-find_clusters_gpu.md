# Run the GPU graph clustering and write it to the obs table

Run the GPU graph clustering and write it to the obs table

## Usage

``` r
.find_clusters_gpu(
  object,
  cluster_algorithm,
  res,
  name,
  modality,
  seed,
  .verbose,
  ...
)
```

## Arguments

- object:

  `SingleCells` or `SingleCellsSubset` class.

- cluster_algorithm:

  String. One of `c("leiden", "louvain")`.

- res:

  Numeric. The modularity resolution parameter.

- name:

  Optional string. The name of the obs column.

- modality:

  String. One of `c("rna", "adt", "atac", "wnn")`.

- seed:

  Integer. For reproducibility.

- .verbose:

  Boolean or integer. Controls verbosity.

- ...:

  Passed to
  [`leiden_clustering_gpu()`](https://gregorlueg.github.io/bixverse.gpu/reference/leiden_clustering_gpu.md).

## Value

The object with the added clustering in the obs table.
