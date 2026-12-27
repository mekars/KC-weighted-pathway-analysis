# Biologically Weighted Pathway Association Analysis in Keratoconus

This repository contains scripts for constructing cornea-informed gene–pathway weights, evaluating their statistical performance through simulations, and performing pathway association testing in keratoconus (KC).

The `raw/` and `results/` directories are generated or populated during analysis. Run all commands below from the repository root.

## Installation

The workflow requires Python 3, Bash, and `wget`. Python dependencies can be installed in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scipy anndata h5py pyarrow
```

## 1. Biological weighting

Run the following scripts in order:

```bash
bash 01_biological_weighting/01_download_resources.sh
python 01_biological_weighting/02_prepare_reactome.py
python 01_biological_weighting/03_prepare_giant.py
python 01_biological_weighting/04_select_czi_cells.py
python 01_biological_weighting/05_extract_czi_expression.py
python 01_biological_weighting/06_integrate_weights.py
python 01_biological_weighting/07_generate_reference.py
```

| Script | Description | Default output |
| --- | --- | --- |
| `01_download_resources.sh` | Downloads Reactome, GIANT cornea, CZI ocular surface and HGNC resources. | `raw/` |
| `02_prepare_reactome.py` | Retains human Ensembl gene memberships and removes duplicate pathway gene sets, preferring leaf pathways. | `results/reactome_unique_membership.tsv` |
| `03_prepare_giant.py` | Calculates within-pathway connectivity scores using GIANT edges (default threshold 0.5). | `results/reactome_within_pathway_giant.tsv` |
| `04_select_czi_cells.py` | Selects corneal epithelial cells, keratocytes and fibroblasts; filters donor–cell-type groups with fewer than 20 cells by default. | `results/selected_local_h5ad_cells.parquet` |
| `05_extract_czi_expression.py` | Calculates donor-balanced gene detection fractions within each cell type, using at least two donors per cell type by default. | `results/cornea_gene_expression.tsv` |
| `06_integrate_weights.py` | Integrates expression and network scores into gene–pathway weights. | `results/reactome_czi_giant_weights.tsv` |
| `07_generate_reference.py` | Generates the reference file containing integrated weights per gene for each pathway | `results/reference.tsv` |

## 2. Pathway simulations

The simulation script compares unweighted and integrated weighted pathway score tests using the observed binary gene-carrier matrix and matched-set structure.

### Required inputs

```text
results/
├── carriers/
│   └── ensembl_mapping/
│       ├── carrier_matrix_ensembl.npz
│       ├── genes_ensembl.tsv
│       └── samples_aligned.tsv
├── matching/
│   └── matched_set_assignments.tsv
└── reactome_czi_giant_weights.tsv
```

- The NPZ matrix must have samples as rows and genes as columns, aligned to the corresponding TSV files.
- `genes_ensembl.tsv` must contain `ensembl_gene_id`; `samples_aligned.tsv` must contain `SAMPLE`.
- Matching metadata must contain `SAMPLE`, `subclass` (matched-set ID), and `KC` (binary case status).

### Run simulations

```bash
python 02_simulations/pathway_simulation.py \
    --n-pathways 100 \
    --n-reps 200 \
    --seed 20261101
```
### Outputs

Default directory: `results/simulations/pathway_weighting_factorial/`.

| File | Contents |
| --- | --- |
| `simulation_score_tests.tsv.gz` | Replicate-level score-test results |
| `simulation_rates.tsv` | Nominal power and type I error estimates |
| `simulation_paired_differences.tsv` | Paired detection-rate differences and pathway-bootstrap confidence intervals |
| `simulation_selected_pathways.tsv` | Selected pathway identifiers |

## 3. Pathway association testing

The association script constructs integrated weighted pathway burdens from binary gene-carrier data and tests their association with case status within matched sets. It reports asymptotic and permutation-based p-values, Benjamini–Hochberg FDR adjustments, and gene-level contributions and carrier annotations.

### Input formats

| Input | Required fields or format |
| --- | --- |
| Long carrier TSV | `SAMPLE`, `gene_id`; optional binary `carrier` column |
| Sparse carrier NPZ | Sample-by-gene sparse matrix; positive entries are converted to binary carrier indicators |
| Sample TSV | `SAMPLE`; `row_index` for NPZ input; `phenotype` and `matched_set` if no separate metadata is provided |
| Gene mapping TSV (NPZ only) | `GENE`, `col_index` |
| Separate matching metadata (optional) | `SAMPLE`, `KC`, `subclass` or `SAMPLE`, `phenotype`, `matched_set` |
| Weight reference | `pathway_id`, `ensembl_gene_id`, `combined_weight` |

### Run association testing

Example using a sparse carrier matrix (replace the example input paths with your own):

```bash
python 03_association_testing/01_pathway_association.py \
    --carriers /path/to/carrier_matrix.npz \
    --samples /path/to/samples.tsv \
    --genes /path/to/genes.tsv \
    --metadata results/matching/matched_set_assignments.tsv \
    --reference results/reference.tsv \
    --permutations 100000 \
    --seed 20261125 \
    --output results/association
```

Alternatively, use a long-format carrier TSV with `--carriers` and omit `--genes`. Omit `--metadata` if the sample table already includes phenotype and matched-set assignments.

### Outputs

Default directory: `results/association/`.

| File | Contents |
| --- | --- |
| `association_results.tsv` | Integrated weighted pathway association results and FDR-adjusted p-values |
| `pathways.tsv` | Pathway ordering for the burden matrix |
| `integrated_weighted_burden.npz` | Sparse weighted pathway burden matrix |
| `gene_contributions.tsv` | Gene-level contributions to pathway association scores |
| `association_results_carrier_genes.tsv` | Association results annotated with carrier genes |
| `pathway_carrier_gene_details.tsv.gz` | Detailed pathway-level carrier gene annotations |
