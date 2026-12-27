#!/usr/bin/env python3
##Pathway-based association testing

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse, stats


def read_inputs(carrier_file, sample_file, reference_file, gene_file=None,
                metadata_file=None):
    """Load NPZ or long TSV carriers, aligned identifiers and matched metadata."""
    carrier_file = Path(carrier_file)
    samples = pd.read_csv(sample_file, sep="\t", dtype={"SAMPLE": str,
                                                         "matched_set": str})

    if samples.SAMPLE.isna().any() or samples.SAMPLE.duplicated().any():
        raise ValueError("Sample IDs must be nonmissing and unique")

    if carrier_file.suffix.lower() == ".npz":
        if gene_file is None:
            gene_file = carrier_file.parent / "genes.tsv"
        genes = pd.read_csv(gene_file, sep="\t", dtype={"GENE": str})

        C = sparse.load_npz(carrier_file).tocsr()
        if C.shape != (len(samples), len(genes)):
            raise ValueError(f"NPZ shape {C.shape} != metadata dimensions "
                             f"({len(samples)}, {len(genes)})")

        def ordered(df, index_col, count, label):
            indices = pd.to_numeric(df[index_col], errors="raise").to_numpy()
            if not np.array_equal(np.sort(indices), np.arange(count)):
                raise ValueError(f"{label}.{index_col} must be a permutation of 0..{count-1}")
            return df.iloc[np.argsort(indices)].reset_index(drop=True)

        samples = ordered(samples, "row_index", C.shape[0], "samples")
        genes = ordered(genes, "col_index", C.shape[1], "genes")
        if genes.GENE.isna().any() or genes.GENE.duplicated().any():
            raise ValueError("Missing or duplicate gene identifiers")
        C.sum_duplicates()
        C.eliminate_zeros()
        if not np.isfinite(C.data).all() or (C.data < 0).any():
            raise ValueError("Carrier matrix contains negative/nonfinite values")
        C.data[:] = 1.0
        carriers = C
        gene_ids = genes.GENE.astype(str).to_numpy()
    else:
        carriers = pd.read_csv(carrier_file, sep="\t",
                               dtype={"SAMPLE": str, "gene_id": str})
        if carriers[["SAMPLE", "gene_id"]].isna().any().any():
            raise ValueError("Missing sample or gene ID in carriers")
        if "carrier" in carriers:
            carriers["carrier"] = pd.to_numeric(carriers.carrier, errors="raise")
            if not carriers.carrier.isin([0, 1]).all():
                raise ValueError("carrier must be 0/1")
            carriers = carriers.loc[carriers.carrier == 1]
        carriers = carriers.drop_duplicates(["SAMPLE", "gene_id"])
        unknown = set(carriers.SAMPLE) - set(samples.SAMPLE)
        if unknown:
            raise ValueError(f"{len(unknown)} carrier IDs absent from samples")
        gene_ids = None

    if metadata_file is not None:
        meta = pd.read_csv(metadata_file, sep="\t",
                           dtype={"SAMPLE": str, "subclass": str,
                                  "matched_set": str})
# MatchIt-style case-control assignments -- subclass is set ID.
        if {"KC", "subclass"}.issubset(meta.columns):
            meta = meta.rename(columns={"KC": "phenotype",
                                        "subclass": "matched_set"})
        if meta.SAMPLE.isna().any() or meta.SAMPLE.duplicated().any():
            raise ValueError("Metadata SAMPLE IDs must be unique and nonmissing")
        samples = samples.drop(columns=["phenotype", "matched_set"], errors="ignore")
        keep = samples.SAMPLE.isin(meta.SAMPLE).to_numpy()
        if not keep.any():
            raise ValueError("No matching sample IDs between matrix and metadata")
        if sparse.issparse(carriers):
            carriers = carriers[keep].tocsr()
        else:
            carriers = carriers.loc[carriers.SAMPLE.isin(samples.loc[keep, "SAMPLE"])].copy()
        samples = samples.loc[keep].copy()
        samples = samples.merge(meta[["SAMPLE", "phenotype", "matched_set"]],
                                on="SAMPLE", how="left", validate="one_to_one", sort=False)
        print(f"Matched samples included: {len(samples)}")

    if samples[["phenotype", "matched_set"]].isna().any().any():
        raise ValueError("Missing phenotype/matched_set after sample alignment")

    samples["phenotype"] = pd.to_numeric(samples.phenotype, errors="raise")
    if not samples.phenotype.isin([0, 1]).all():
        raise ValueError("phenotype must be binary 0/1")

    ref = pd.read_csv(reference_file, sep="\t",
                      dtype={"pathway_id": str, "ensembl_gene_id": str})
    if ref[["pathway_id", "ensembl_gene_id"]].isna().any().any():
        raise ValueError("Missing reference pathway or gene IDs")
    if ref.duplicated(["pathway_id", "ensembl_gene_id"]).any():
        raise ValueError("Duplicate gene-pathway memberships")
    ref["combined_weight"] = pd.to_numeric(ref.combined_weight, errors="raise")
    if not np.isfinite(ref.combined_weight).all() or (ref.combined_weight <= 0).any():
        raise ValueError("Reference weights must be finite and positive")
    return carriers, samples, ref, gene_ids


def normalize_ensembl(values):
    """Remove Ensembl version suffixes and surrounding whitespace."""
    return pd.Index(values).astype(str).str.strip().str.replace(
        r"\.\d+$", "", regex=True
    )


def map_symbols_to_ensembl(symbols, hgnc_file):
    """Map approved HGNC symbols uniquely to unversioned Ensembl IDs."""
    h = pd.read_csv(hgnc_file, sep="\t", dtype=str, low_memory=False)
    h = h.loc[h["status"].eq("Approved")].copy()
    for col in ("symbol", "ensembl_gene_id", "hgnc_id"):
        h[col] = h[col].astype("string").str.strip()
    h["ensembl_gene_id"] = h["ensembl_gene_id"].str.replace(
        r"\.\d+$", "", regex=True
    )
    h = h.loc[h["symbol"].notna() & h["ensembl_gene_id"].notna() &
              h["symbol"].ne("") & h["ensembl_gene_id"].str.fullmatch(r"ENSG\d+").fillna(False)]
    by_symbol = h.groupby("symbol").agg(n_hgnc=("hgnc_id", "nunique"),
                                          n_ensembl=("ensembl_gene_id", "nunique"))
    valid_symbols = by_symbol.index[(by_symbol.n_hgnc == 1) & (by_symbol.n_ensembl == 1)]
    h = h.loc[h.symbol.isin(valid_symbols)].drop_duplicates(["symbol", "ensembl_gene_id"])
    ambiguous_ids = h.groupby("ensembl_gene_id").symbol.nunique()
    h = h.loc[~h.ensembl_gene_id.isin(ambiguous_ids[ambiguous_ids > 1].index)]
    lookup = h.drop_duplicates("symbol").set_index("symbol").ensembl_gene_id
    raw = pd.Index(symbols).astype("string").str.strip()
    mapped = pd.Series(raw).map(lookup)
    return mapped.to_numpy(dtype=object, na_value=None)


def build_burdens(carriers, samples, ref, input_gene_ids=None, hgnc_file=None):
    ref = ref.copy()
    ref["ensembl_gene_id"] = normalize_ensembl(ref.ensembl_gene_id)
    if ref.duplicated(["pathway_id", "ensembl_gene_id"]).any():
        raise ValueError("Duplicate pathway/gene pairs after Ensembl version normalization")
    pathway_ids = pd.Index(sorted(ref.pathway_id.unique()), name="pathway_id")
    gene_ids = pd.Index(sorted(ref.ensembl_gene_id.unique()), name="gene_id")
    gidx = pd.Series(np.arange(len(gene_ids)), index=gene_ids)
    pidx = pd.Series(np.arange(len(pathway_ids)), index=pathway_ids)

    if sparse.issparse(carriers):
        if hgnc_file is None:
            raise ValueError("--hgnc is required for symbol-based NPZ gene columns")
        mapped = map_symbols_to_ensembl(input_gene_ids, hgnc_file)
        input_index = pd.Index(mapped)
        valid = pd.notna(input_index)
        ref_positions = np.full(len(input_index), -1, dtype=np.int64)
        ref_positions[valid] = gene_ids.get_indexer(input_index[valid])
        matched = ref_positions >= 0
        if not matched.any():
            raise ValueError("No HGNC-mapped carrier genes overlap reference Ensembl IDs")
        C_input = carriers[:, np.flatnonzero(matched)].tocoo()
        C = sparse.coo_matrix(
            (np.ones(C_input.nnz, dtype=np.float64),
             (C_input.row, ref_positions[matched][C_input.col])),
            shape=(len(samples), len(gene_ids)),
        ).tocsr()
    else:
        carriers = carriers.copy()
        carriers["gene_id"] = normalize_ensembl(carriers.gene_id)
        known = carriers.loc[carriers.gene_id.isin(gene_ids)]
        sidx = pd.Series(np.arange(len(samples)), index=samples.SAMPLE)
        C = sparse.coo_matrix(
            (np.ones(len(known), dtype=np.float64),
             (sidx.loc[known.SAMPLE].to_numpy(),
              gidx.loc[known.gene_id].to_numpy())),
            shape=(len(samples), len(gene_ids)),
        ).tocsr()
    C.sum_duplicates()
    C.data[:] = 1.0

    r = gidx.loc[ref.ensembl_gene_id].to_numpy()
    c = pidx.loc[ref.pathway_id].to_numpy()

    weighted_membership = sparse.coo_matrix(
        (ref.combined_weight.to_numpy(), (r, c)),
        shape=(len(gene_ids), len(pathway_ids)),
    ).tocsr()

    weighted = (C @ weighted_membership).tocsr()

    if weighted.nnz == 0:
        raise ValueError("All weighted pathway burdens are zero")

    return pathway_ids, weighted, C


def matched_structure(samples):
    groups = samples.groupby(
        "matched_set", sort=False
    ).indices

    sets = [
        np.asarray(v, dtype=np.int64)
        for v in groups.values()
    ]

    y = samples.phenotype.to_numpy(dtype=int)

    if any(
        y[s].sum() != 1 or len(s) < 2
        for s in sets
    ):
        raise ValueError(
            "Each matched set must contain exactly one case "
            "and at least one control"
        )

    return sets, y


def calculate_gene_scores(C, sets, y):
    """
    Calculate unweighted gene-level conditional scores.

    C: sparse sample-by-gene binary carrier matrix
    sets: list of matched-set sample indices
    y: binary phenotype array (1=case, 0=control)

    Returns:
        Array of unweighted gene scores.
    """
    C = C.tocsr()
    gene_scores = np.zeros(C.shape[1], dtype=np.float64)

    for rows in sets:
        case_rows = rows[y[rows] == 1]

        if len(case_rows) != 1:
            raise ValueError(
                "Each matched set must contain exactly one case."
            )

        case_carriers = C[case_rows[0], :].toarray().ravel()
        mean_carriers = np.asarray(
            C[rows, :].mean(axis=0)
        ).ravel()

        gene_scores += case_carriers - mean_carriers

    return gene_scores


def validate_gene_contributions(
    gene_scores, ref, gene_ids, pathway_ids,
    weighted_matrix, sets, y
):
    """
    Validate that weighted gene contributions reconstruct
    the observed conditional pathway score.
    """
    reference = ref.copy()
    reference["ensembl_gene_id"] = normalize_ensembl(
        reference["ensembl_gene_id"]
    )

    gene_lookup = pd.Series(
        gene_scores, index=gene_ids
    )

    reference["gene_score"] = (
        reference["ensembl_gene_id"].map(gene_lookup)
    )

    if reference["gene_score"].isna().any():
        raise ValueError("Unmapped gene scores in reference")

    reference["weighted_contribution"] = (
        reference["combined_weight"]
        * reference["gene_score"]
    )

    reconstructed = (
        reference.groupby("pathway_id")[
            "weighted_contribution"
        ].sum().reindex(pathway_ids, fill_value=0)
    )

# Calculate original unstandardized pathway score.
    original = np.zeros(
        weighted_matrix.shape[1], dtype=np.float64
    )

    for rows in sets:
        case_row = rows[y[rows] == 1][0]

        original += (
            weighted_matrix[case_row, :].toarray().ravel()
            - np.asarray(
                weighted_matrix[rows, :].mean(axis=0)
            ).ravel()
        )

    np.testing.assert_allclose(
        reconstructed.to_numpy(),
        original,
        rtol=1e-8,
        atol=1e-8
    )

    print(
        "PASS: Gene contributions reconstruct "
        "all pathway scores."
    )

    return reference


def score_test(matrix, sets, y, permutations, rng, batch=64, chunk=16):
    k = matrix.shape[1]
    z = np.full(k, np.nan)
    asymptotic = np.full(k, np.nan)
    empirical = np.full(k, np.nan)
    informative = np.zeros(k, dtype=np.int32)
    status = np.full(k, "zero_within_set_variance", dtype=object)
    seed_state = rng.bit_generator.state
    for left in range(0, k, chunk):
        right = min(left + chunk, k)
        X = matrix[:, left:right].toarray().astype(np.float64)
        centered = np.empty_like(X)
        var = np.zeros(right-left)
        case_rows = np.empty(len(sets), dtype=np.int64)
        for si, rows in enumerate(sets):
            block = X[rows]
            deviations = block - block.mean(axis=0)
            centered[rows] = deviations
            var += np.mean(deviations**2, axis=0)
            informative[left:right] += (np.ptp(block, axis=0) > 0)
            case_rows[si] = rows[np.flatnonzero(y[rows] == 1)[0]]
        observed = centered[case_rows].sum(axis=0)
        ok = var > 1e-12
        z_slice = np.full(right-left, np.nan)
        z_slice[ok] = observed[ok] / np.sqrt(var[ok])
        z[left:right] = z_slice
        local_asymptotic = asymptotic[left:right]
        local_asymptotic[ok] = stats.chi2.sf(z_slice[ok]**2, 1)
        asymptotic[left:right] = local_asymptotic
        local_status = status[left:right]
        local_status[ok] = "ok"
        status[left:right] = local_status
        if permutations:
            exceed = np.zeros(right-left, dtype=np.int64)
            rng.bit_generator.state = seed_state
            for start in range(0, permutations, batch):
                b = min(batch, permutations-start)
                picks = np.stack(
                    [rows[rng.integers(len(rows), size=b)] for rows in sets],
                    axis=1,
                )
                perm_u = centered[picks].sum(axis=1)
                exceed += (np.abs(perm_u) >=
                           np.abs(observed)[None, :] - 1e-12).sum(axis=0)
            local = empirical[left:right]
            local[ok] = (exceed[ok]+1)/(permutations+1)
            empirical[left:right] = local
    return pd.DataFrame({"score_z": z, "asymptotic_p": asymptotic,
                         "empirical_p": empirical,
                         "n_informative_sets": informative, "status": status})


def bh(p):

    result = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))

    if len(valid):
        ordered = valid[
            np.argsort(np.asarray(p)[valid])
        ]

        q = (
            np.asarray(p)[ordered]
            * len(ordered)
            / np.arange(1, len(ordered) + 1)
        )

        result[ordered] = np.minimum(
            1,
            np.minimum.accumulate(q[::-1])[::-1],
        )

    return result


def run(
    carrier_file,
    sample_file,
    reference_file,
    output,
    permutations=100000,
    seed=20261125,
    gene_file=None,
    metadata_file=None,
    hgnc_file="raw/hgnc/hgnc_complete_set.txt",
    membership_file="results/reactome_unique_membership.tsv",
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    carriers, samples, ref, input_gene_ids = read_inputs(
        carrier_file, sample_file, reference_file, gene_file, metadata_file
    )

    ids, weighted_matrix, gene_carrier_matrix = build_burdens(
        carriers,
        samples,
        ref,
        input_gene_ids,
        hgnc_file=hgnc_file,
    )

    sets, y = matched_structure(samples)

    gene_ids = pd.Index(
        sorted(normalize_ensembl(ref["ensembl_gene_id"]).unique())
    )

    gene_scores = calculate_gene_scores(
        gene_carrier_matrix, sets, y
    )

    gene_contributions = validate_gene_contributions(
        gene_scores=gene_scores,
        ref=ref,
        gene_ids=gene_ids,
        pathway_ids=ids,
        weighted_matrix=weighted_matrix,
        sets=sets,
        y=y
    )
## Add contribution direction
    gene_contributions["contribution_direction"] = np.select(
        [
            gene_contributions["weighted_contribution"] > 1e-10,
            gene_contributions["weighted_contribution"] < -1e-10
        ],
        ["positive", "negative"],
        default="zero"
    )
## Add pathway names
    if "pathway_name" in ref.columns:
        pathway_names = ref[
            ["pathway_id", "pathway_name"]
        ].drop_duplicates()

        gene_contributions = gene_contributions.drop(columns=["pathway_name"]).merge(
            pathway_names,
            on="pathway_id",
            how="left",
            validate="many_to_one"
        )
## Map Ensembl gene IDs to HGNC-approved gene symbols
    hgnc = pd.read_csv(
        hgnc_file,
        sep="\t",
        dtype=str,
        low_memory=False
    )

    approved = (
        hgnc.loc[
            hgnc["status"] == "Approved",
            "symbol"
        ]
        .dropna()
        .drop_duplicates()
    )

    mapped_ids = map_symbols_to_ensembl(
        approved.to_numpy(),
        hgnc_file
    )

    symbol_lookup = pd.DataFrame({
        "gene_symbol": approved.to_numpy(),
        "ensembl_gene_id": mapped_ids
    }).dropna()

    symbol_lookup = symbol_lookup.drop_duplicates(
        "ensembl_gene_id"
    )

    gene_contributions = gene_contributions.merge(
        symbol_lookup,
        on="ensembl_gene_id",
        how="left",
        validate="many_to_one"
    )

## Retain Ensembl ID if no approved symbol is available
    gene_contributions["gene_symbol"] = (
        gene_contributions["gene_symbol"].fillna(
            gene_contributions["ensembl_gene_id"]
        )
    )

## Export gene-pathway contributions
    gene_contributions.to_csv(
        output / "gene_contributions.tsv",
        sep="\t",
        index=False
    )


## Integrated weighted pathway association testing

    result = score_test(
        weighted_matrix,
        sets,
        y,
        permutations,
        np.random.default_rng(seed),
    )

    result.insert(0, "pathway_id", ids.to_numpy())
    result.insert(1, "test", "integrated_weighted")

    result["case_nonzero"] = np.asarray(
        (weighted_matrix[y == 1] != 0).sum(axis=0)
    ).ravel().astype(int)

    result["control_nonzero"] = np.asarray(
        (weighted_matrix[y == 0] != 0).sum(axis=0)
    ).ravel().astype(int)

    result["asymptotic_fdr_bh_within_test"] = bh(
        result.asymptotic_p.to_numpy()
    )

    result["empirical_fdr_bh_within_test"] = bh(
        result.empirical_p.to_numpy()
    )

    if "pathway_name" in ref:
        names = ref[
            ["pathway_id", "pathway_name"]
        ].drop_duplicates()

        if names.pathway_id.duplicated().any():
            raise ValueError(
                "Conflicting pathway names in reference"
            )

        result = result.merge(
            names,
            on="pathway_id",
            how="left",
            validate="many_to_one",
        )

## Save association results
    result.to_csv(
        output / "association_results.tsv",
        sep="\t",
        index=False,
    )

## Save pathway ordering
    pd.DataFrame({
        "pathway_id": ids
    }).to_csv(
        output / "pathways.tsv",
        sep="\t",
        index=False,
    )

## Save burden matrices
    sparse.save_npz(
        output / "integrated_weighted_burden.npz",
        weighted_matrix,
    )


    annotate_results(result, ref, gene_carrier_matrix, samples, hgnc_file, membership_file, output)


def annotate_results(assoc, ref, C, samples, hgnc_file, membership_file, output):
##Annotate from the normalized gene-carrier matrix used for testing.
    ref = ref.copy()
    ref["ensembl_gene_id"] = normalize_ensembl(ref.ensembl_gene_id)
    gene_ids = pd.Index(sorted(ref.ensembl_gene_id.unique()))
    if C.shape != (len(samples), len(gene_ids)):
        raise ValueError("Internal gene-carrier matrix alignment error")
    y = samples.phenotype.to_numpy(dtype=int)
    C = C.tocsr().astype(bool)
    case_counts = np.asarray(C[y == 1].sum(axis=0)).ravel().astype(int)
    ctrl_counts = np.asarray(C[y == 0].sum(axis=0)).ravel().astype(int)
    gene_counts = pd.DataFrame({
        "ensembl_gene_id": gene_ids,
        "case_carriers": case_counts,
        "control_carriers": ctrl_counts,
    })
    gene_counts["total_carriers"] = gene_counts.case_carriers + gene_counts.control_carriers
    gene_counts = gene_counts.loc[gene_counts.total_carriers > 0]

    h = pd.read_csv(hgnc_file, sep="\t", dtype=str, low_memory=False)
    approved = h.loc[h.status.eq("Approved"), "symbol"].dropna().drop_duplicates()
    mapped = map_symbols_to_ensembl(approved.to_numpy(), hgnc_file)
    symbols = pd.DataFrame({"approved_symbol": approved.to_numpy(),
                            "ensembl_gene_id": mapped}).dropna()
    symbols = symbols.drop_duplicates("ensembl_gene_id")

    if "pathway_name" in ref:
        names = ref[["pathway_id", "pathway_name"]].drop_duplicates()
    elif membership_file and Path(membership_file).is_file():
        membership = pd.read_csv(membership_file, sep="\t", dtype=str)
        names = membership[["pathway_id", "pathway_name"]].drop_duplicates()
    else:
        names = pd.DataFrame({"pathway_id": ref.pathway_id.unique(), "pathway_name": pd.NA})
        print("NOTE: No pathway names available; leaving pathway_name empty")
    if names.pathway_id.duplicated().any():
        raise ValueError("Conflicting pathway names")

    detail = (ref.drop(columns=["pathway_name"], errors="ignore").merge(gene_counts, on="ensembl_gene_id", how="inner", validate="many_to_one")
                .merge(symbols, on="ensembl_gene_id", how="left", validate="many_to_one")
                .merge(names, on="pathway_id", how="left", validate="many_to_one"))
    detail["gene_label"] = detail.approved_symbol.fillna(detail.ensembl_gene_id)
    detail = detail.sort_values(["pathway_id", "ensembl_gene_id"])

    def joined(values):
        return ";".join(sorted(set(values.dropna().astype(str))))

    rows = []
    for pid, g in detail.groupby("pathway_id", sort=False):
        rows.append({
            "pathway_id": pid,
            "n_genes_with_carriers": len(g),
            "n_genes_with_case_carriers": int((g.case_carriers > 0).sum()),
            "n_genes_with_control_carriers": int((g.control_carriers > 0).sum()),
            "carrier_gene_symbols": joined(g.gene_label),
            "case_carrier_gene_symbols": joined(g.loc[g.case_carriers > 0, "gene_label"]),
            "control_carrier_gene_symbols": joined(g.loc[g.control_carriers > 0, "gene_label"]),
            "carrier_ensembl_gene_ids": joined(g.ensembl_gene_id),
        })
    columns = ["pathway_id", "n_genes_with_carriers", "n_genes_with_case_carriers",
               "n_genes_with_control_carriers", "carrier_gene_symbols",
               "case_carrier_gene_symbols", "control_carrier_gene_symbols",
               "carrier_ensembl_gene_ids"]
    summary = pd.DataFrame(rows, columns=columns)
    original = assoc.reset_index(drop=True).copy()
    annotated = assoc.drop(columns=["pathway_name"], errors="ignore").merge(
        names, on="pathway_id", how="left", validate="many_to_one", sort=False
    ).merge(summary, on="pathway_id", how="left", validate="many_to_one", sort=False)
    for col in columns[1:4]:
        annotated[col] = annotated[col].fillna(0).astype(int)
    for col in columns[4:]:
        annotated[col] = annotated[col].fillna("")
    if len(annotated) != len(original):
        raise AssertionError("Annotation changed association row count")
    for col in original.columns:
        if col == "pathway_name":
            continue
        if not original[col].reset_index(drop=True).equals(annotated[col].reset_index(drop=True)):
            raise AssertionError(f"Annotation changed association column {col}")

    annotated.to_csv(output / "association_results_carrier_genes.tsv", sep="\t", index=False)
    detail.to_csv(output / "pathway_carrier_gene_details.tsv.gz", sep="\t",
                  index=False, compression="gzip")

def main():
    ap = argparse.ArgumentParser(
        description="Matched-set Reactome pathway association testing"
    )

    ap.add_argument(
        "--carriers",
        required=True,
        help="Sample-gene carrier table (TSV) or CSR matrix (NPZ)",
    )
    ap.add_argument(
        "--samples",
        required=True,
        help="NPZ row mapping TSV or sample table with phenotype/matched_set",
    )
    ap.add_argument(
        "--genes",
        default=None,
        help="NPZ gene mapping TSV (default: genes.tsv beside NPZ)",
    )
    ap.add_argument(
        "--metadata",
        default=None,
        help="TSV with SAMPLE, KC (0/1), subclass (matched set), or phenotype/matched_set",
    )
    ap.add_argument(
        "--hgnc",
        default="raw/hgnc/hgnc_complete_set.txt",
        help="HGNC complete set TSV for approved symbol-to-Ensembl mapping",
    )
    ap.add_argument("--membership", default="results/reactome_unique_membership.tsv",
                    help="TSV with pathway_id/pathway_name; optional if reference has pathway_name")
    ap.add_argument(
        "--reference",
        default="results/reference.tsv",
        help="Reactome gene-pathway weight reference",
    )
    ap.add_argument(
        "--output",
        default="results/association",
    )
    ap.add_argument(
        "--permutations",
        type=int,
        default=100000,
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=20261125,
    )

    args = ap.parse_args()

    if args.permutations < 0:
        ap.error("--permutations must be nonnegative")

    run(
        carrier_file=args.carriers,
        sample_file=args.samples,
        reference_file=args.reference,
        output=args.output,
        permutations=args.permutations,
        seed=args.seed,
        gene_file=args.genes,
        metadata_file=args.metadata,
        hgnc_file=args.hgnc,
        membership_file=args.membership,
    )


if __name__ == "__main__":
    main()