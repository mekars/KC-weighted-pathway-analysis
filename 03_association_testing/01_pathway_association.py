#!/usr/bin/env python3
##Pathway-based association testing using integrated weighted burden scores in matched sets of cases and controls.

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse, stats


def read_inputs(carrier_file, sample_file, reference_file, gene_file):
    """Load the NPZ carrier matrix, aligned sample/gene identifiers and matched sets."""
    carrier_file = Path(carrier_file)
    if carrier_file.suffix.lower() != ".npz":
        raise ValueError(f"Carrier file must be a sparse .npz matrix: {carrier_file}")
    samples = pd.read_csv(sample_file, sep="\t", dtype={"SAMPLE": str,
                                                         "matched_set": str})

    if samples.SAMPLE.isna().any() or samples.SAMPLE.duplicated().any():
        raise ValueError("Sample IDs must be nonmissing and unique")

##phenotype (1 = KC case, 0 = control).
    missing_cols = {"phenotype", "matched_set"} - set(samples.columns)
    if missing_cols:
        raise ValueError(f"Sample table missing columns: {sorted(missing_cols)}")

    genes = pd.read_csv(gene_file, sep="\t", dtype={"GENE": str})

    C = sparse.load_npz(carrier_file).tocsr()
    if C.shape != (len(samples), len(genes)):
        raise ValueError(f"NPZ shape {C.shape} != sample/gene table dimensions "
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

    if samples[["phenotype", "matched_set"]].isna().any().any():
        raise ValueError("Missing phenotype/matched_set in sample table")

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

##Function to map HGNC-approved gene symbols to unversioned Ensembl IDs, keeping only one-to-one mappings.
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

##Function to build the integrated weighted burden matrix (samples x pathways) and the normalized gene-carrier matrix (samples x reference genes).
def build_burden(carriers, samples, ref, input_gene_ids, hgnc_file):
##Sorted reference pathways and genes define the column order of the burden matrix and the row order of the gene x pathway weight matrix.
    pathway_ids = pd.Index(sorted(ref.pathway_id.unique()), name="pathway_id")
    gene_ids = pd.Index(sorted(ref.ensembl_gene_id.unique()), name="gene_id")
##Lookups from ID to integer position in those orders.
    gidx = pd.Series(np.arange(len(gene_ids)), index=gene_ids)
    pidx = pd.Series(np.arange(len(pathway_ids)), index=pathway_ids)

 ##NPZ gene columns are HGNC symbols, so the HGNC table is used to map them.
    if hgnc_file is None:
        raise ValueError("--hgnc is required for symbol-based NPZ gene columns")
## Map each NPZ column's symbol to an Ensembl ID.
    mapped = map_symbols_to_ensembl(input_gene_ids, hgnc_file)
    input_index = pd.Index(mapped)
    valid = pd.notna(input_index)
##Reference gene position for each NPZ column; -1 = unmapped or not in the reference.
    ref_positions = np.full(len(input_index), -1, dtype=np.int64)
    ref_positions[valid] = gene_ids.get_indexer(input_index[valid])
    matched = ref_positions >= 0
    if not matched.any():
        raise ValueError("No HGNC-mapped carrier genes overlap reference Ensembl IDs")
##Keep only the NPZ columns that land on a reference gene.
    C_input = carriers[:, np.flatnonzero(matched)].tocoo()
##Rebuild the carrier matrix as samples x reference genes
    C = sparse.coo_matrix(
        (np.ones(C_input.nnz, dtype=np.float64),
         (C_input.row, ref_positions[matched][C_input.col])),
        shape=(len(samples), len(gene_ids)),
    ).tocsr()
##Merge any entries that land on the same (sample, gene) cell and set them back to 1 so the matrix stays binary
    C.sum_duplicates()
    C.data[:] = 1.0

##Row (gene) and column (pathway) position of every reference gene-pathway pair.
    r = gidx.loc[ref.ensembl_gene_id].to_numpy()
    c = pidx.loc[ref.pathway_id].to_numpy()

##Gene x pathway matrix holding combined_weight for each member gene, 0 elsewhere.
    weighted_membership = sparse.coo_matrix(
        (ref.combined_weight.to_numpy(), (r, c)),
        shape=(len(gene_ids), len(pathway_ids)),
    ).tocsr()

##Weighted pathway burden (samples x pathways): for each sample, the sum of the weights of the pathway genes it carries.
    weighted = (C @ weighted_membership).tocsr()

    if weighted.nnz == 0:
        raise ValueError("All weighted pathway burdens are zero")

    return pathway_ids, weighted, C

##Function to check that each matched set contains exactly one case and at least one control, and return the matched sets and phenotype array.
def check_matched_structure(samples):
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

##Function to calculate unweighted gene-level conditional scores for each reference gene, summing over matched sets.
def calculate_gene_scores(C, sets, y):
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

##Function to validate that the weighted gene contributions reconstruct the observed conditional pathway score.
def validate_gene_contributions(
    gene_scores, ref, gene_ids, pathway_ids,
    weighted_matrix, sets, y
):
    reference = ref.copy()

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

##Calculate original unstandardized pathway score.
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

##Score test for pathway association with asymptotic and permutation-based empirical p-values
def score_test(burden_matrix, matched_set_rows, phenotype, permutations, rng,
               batch=64, chunk=16):
##Number of pathways (columns of the samples x pathways burden matrix).
    k = burden_matrix.shape[1]
##Per-pathway outputs. NaN / "zero_within_set_variance" stay for pathways whose burden does not vary within any matched set.
    z = np.full(k, np.nan)
    asymptotic = np.full(k, np.nan)
    empirical = np.full(k, np.nan)
    informative = np.zeros(k, dtype=np.int32)
    status = np.full(k, "zero_within_set_variance", dtype=object)
##Save the RNG state so every pathway chunk replays the same permutations.
    seed_state = rng.bit_generator.state

##Process pathways in chunks of columns so only a small dense block is in memory.
    for left in range(0, k, chunk):
        right = min(left + chunk, k)
   ##Dense samples x chunk-pathways burden block.
        X = burden_matrix[:, left:right].toarray().astype(np.float64)
##Within-set centered burdens; every row is filled below because each ample belongs to exactly one matched set.
        centered = np.empty_like(X)
##Null variance of the statistic, summed over matched sets.
        var = np.zeros(right-left)
##Row index of the single case in each matched set.
        case_rows = np.empty(len(matched_set_rows), dtype=np.int64)

        for si, rows in enumerate(matched_set_rows):
##Burdens of this set's samples (case + controls).
            block = X[rows]
##Center on the set mean: matching removes between-set differences.
            deviations = block - block.mean(axis=0)
            centered[rows] = deviations
##Under the null the case is a uniformly random member of the set, so the variance of its centered burden is the mean squared deviation.
            var += np.mean(deviations**2, axis=0)
##A set is informative for a pathway if its burdens are not all equal.
            informative[left:right] += (np.ptp(block, axis=0) > 0)
##Remember which row in this set is the case.
            case_rows[si] = rows[np.flatnonzero(phenotype[rows] == 1)[0]]

##Observed score U: sum over sets of the case's centered burden.Only pathways with non-zero null variance can be tested.
        observed = centered[case_rows].sum(axis=0)
        ok = var > 1e-12
##Standardized score z = U / sqrt(Var(U)).
        z_slice = np.full(right-left, np.nan)
        z_slice[ok] = observed[ok] / np.sqrt(var[ok])
        z[left:right] = z_slice
## Two-sided asymptotic p-value: z^2 ~ chi-square with 1 df.
        local_asymptotic = asymptotic[left:right]
        local_asymptotic[ok] = stats.chi2.sf(z_slice[ok]**2, 1)
        asymptotic[left:right] = local_asymptotic
##Mark testable pathways.
        local_status = status[left:right]
        local_status[ok] = "ok"
        status[left:right] = local_status

##Empirical p-values from permutations (skipped when permutations == 0).
        if permutations:
##Per pathway: how many permuted |U| reach the observed |U|.
            exceed = np.zeros(right-left, dtype=np.int64)
##Rewind the RNG so this chunk uses the same permutations as the others.
            rng.bit_generator.state = seed_state
            for start in range(0, permutations, batch):
                b = min(batch, permutations-start)
##For each permutation, pick one random member of every set as the pseudo-case: picks has shape (b permutations, n sets).
                picks = np.stack(
                    [rows[rng.integers(len(rows), size=b)]
                     for rows in matched_set_rows],
                    axis=1,
                )
##Permuted scores: sum the pseudo-cases' centered burdens over sets, giving shape (b permutations, chunk pathways).
                perm_u = centered[picks].sum(axis=1)
##Two-sided comparison
                exceed += (np.abs(perm_u) >=
                           np.abs(observed)[None, :] - 1e-12).sum(axis=0)
##Empirical p with the +1 correction, so it is never exactly 0.
            local = empirical[left:right]
            local[ok] = (exceed[ok]+1)/(permutations+1)
            empirical[left:right] = local

##One row per pathway, in the same order as the burden matrix columns.
    return pd.DataFrame({"score_z": z, "asymptotic_p": asymptotic,
                         "empirical_p": empirical,
                         "n_informative_sets": informative, "status": status})

##Benjamini-Hochberg correction for multiple testing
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

##Function to calculate gene-level contributions to each pathway score.
def calculate_gene_contributions(
    ref, ids, weighted_matrix, gene_carrier_matrix, sets, y, hgnc_file, output
):
    gene_ids = pd.Index(
        sorted(ref["ensembl_gene_id"].unique())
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
##Add contribution direction
    gene_contributions["contribution_direction"] = np.select(
        [
            gene_contributions["weighted_contribution"] > 1e-10,
            gene_contributions["weighted_contribution"] < -1e-10
        ],
        ["positive", "negative"],
        default="zero"
    )
##Add pathway names

    pathway_names = ref[["pathway_id", "pathway_name"]]
    gene_contributions = gene_contributions.drop(columns=["pathway_name"]).merge(
        pathway_names,
        on="pathway_id",
        how="left",
        validate="many_to_one"
    )
##Map Ensembl gene IDs to HGNC-approved gene symbols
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

##Retain Ensembl ID if no approved symbol is available
    gene_contributions["gene_symbol"] = (
        gene_contributions["gene_symbol"].fillna(
            gene_contributions["ensembl_gene_id"]
        )
    )

##Export gene-pathway contributions
    gene_contributions.to_csv(
        output / "gene_contributions.tsv",
        sep="\t",
        index=False
    )

    return gene_contributions

###Function to run the integrated weighted pathway association testing
def pathway_association_testing(
    ref, ids, weighted_matrix, sets, y, permutations, seed, output
):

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

##Save association results
    result.to_csv(
        output / "association_results.tsv",
        sep="\t",
        index=False,
    )

##Save pathway ordering
    pd.DataFrame({
        "pathway_id": ids
    }).to_csv(
        output / "pathways.tsv",
        sep="\t",
        index=False,
    )

##Save burden matrices
    sparse.save_npz(
        output / "integrated_weighted_burden.npz",
        weighted_matrix,
    )

    return result

##Main function to run the pathway association testing pipeline
def run(
    carrier_file,
    sample_file,
    reference_file,
    output,
    permutations=100000,
    seed=20261125,
    gene_file=None,
    hgnc_file="raw/hgnc/hgnc_complete_set.txt",
    membership_file="results/reactome_unique_membership.tsv",
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    carriers, samples, ref, input_gene_ids = read_inputs(
        carrier_file, sample_file, reference_file, gene_file
    )

    ids, weighted_matrix, gene_carrier_matrix = build_burden(
        carriers,
        samples,
        ref,
        input_gene_ids,
        hgnc_file=hgnc_file,
    )

    sets, y = check_matched_structure(samples)

    calculate_gene_contributions(
        ref, ids, weighted_matrix, gene_carrier_matrix, sets, y, hgnc_file, output
    )

    result = pathway_association_testing(
        ref, ids, weighted_matrix, sets, y, permutations, seed, output
    )

    annotate_results(result, ref, gene_carrier_matrix, samples, hgnc_file, membership_file, output)

##Function to annotate the association results with gene-level carrier counts and symbols, and pathway names.
def annotate_results(assoc, ref, C, samples, hgnc_file, membership_file, output):
##Annotate from the normalized gene-carrier matrix used for testing. Column order of C (same sorted reference genes as in build_burden) and case status.
    gene_ids = pd.Index(sorted(ref.ensembl_gene_id.unique()))
    y = samples.phenotype.to_numpy(dtype=int)
##Per gene: number of case and control carriers (C is binary, so column sums count samples).
    case_counts = np.asarray(C[y == 1].sum(axis=0)).ravel().astype(int)
    ctrl_counts = np.asarray(C[y == 0].sum(axis=0)).ravel().astype(int)
##Gene-level carrier table.
    gene_counts = pd.DataFrame({
        "ensembl_gene_id": gene_ids,
        "case_carriers": case_counts,
        "control_carriers": ctrl_counts,
    })
    gene_counts["total_carriers"] = gene_counts.case_carriers + gene_counts.control_carriers
##Keep only genes carried by at least one sample.
    gene_counts = gene_counts.loc[gene_counts.total_carriers > 0]

##Ensembl -> approved HGNC symbol lookup, using the same one-to-one rules as the NPZ column mapping, so gene labels are consistent with the tested genes.
    h = pd.read_csv(hgnc_file, sep="\t", dtype=str, low_memory=False)
    approved = h.loc[h.status.eq("Approved"), "symbol"].dropna().drop_duplicates()
    mapped = map_symbols_to_ensembl(approved.to_numpy(), hgnc_file)
    symbols = pd.DataFrame({"approved_symbol": approved.to_numpy(),
                            "ensembl_gene_id": mapped}).dropna()
    symbols = symbols.drop_duplicates("ensembl_gene_id")

##Pathway names: from the reference if present, otherwise from the Reactome membership file.
    if "pathway_name" in ref:
        names = ref[["pathway_id", "pathway_name"]].drop_duplicates()
    elif membership_file and Path(membership_file).is_file():
        membership = pd.read_csv(membership_file, sep="\t", dtype=str)
        names = membership[["pathway_id", "pathway_name"]].drop_duplicates()
    else:
        names = pd.DataFrame({"pathway_id": ref.pathway_id.unique(), "pathway_name": pd.NA})
        print("NOTE: No pathway names available; leaving pathway_name empty")
##Each pathway must have exactly one name.
    if names.pathway_id.duplicated().any():
        raise ValueError("Conflicting pathway names")

##Gene x pathway detail table: one row per reference gene-pathway pair whose gene has carriers, with carrier counts, symbol and pathway name.
    detail = (ref.drop(columns=["pathway_name"], errors="ignore").merge(gene_counts, on="ensembl_gene_id", how="inner", validate="many_to_one")
                .merge(symbols, on="ensembl_gene_id", how="left", validate="many_to_one")
                .merge(names, on="pathway_id", how="left", validate="many_to_one"))
 ##Display label: the HGNC symbol, falling back to the Ensembl ID if none.
    detail["gene_label"] = detail.approved_symbol.fillna(detail.ensembl_gene_id)
    detail = detail.sort_values(["pathway_id", "ensembl_gene_id"])

##Join unique non-missing values into a sorted, ';'-separated string.
    def joined(values):
        return ";".join(sorted(set(values.dropna().astype(str))))

##One summary row per pathway: how many of its genes have carriers and which genes they are.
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
##Add pathway names and the carrier summary to the association results.
    annotated = assoc.drop(columns=["pathway_name"], errors="ignore").merge(
        names, on="pathway_id", how="left", validate="many_to_one", sort=False
    ).merge(summary, on="pathway_id", how="left", validate="many_to_one", sort=False)
##Pathways without any carrier gene get NaN from the merge: use 0 for counts and an empty string for the gene lists.
    for col in columns[1:4]:
        annotated[col] = annotated[col].fillna(0).astype(int)
    for col in columns[4:]:
        annotated[col] = annotated[col].fillna("")

##Write the annotated results and the gene-level detail table.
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
        help="Sparse sample x gene carrier matrix (.npz)",
    )
    ap.add_argument(
        "--samples",
        required=True,
        help="Sample table with SAMPLE, phenotype (0/1), matched_set; plus row_index for NPZ input",
    )
    ap.add_argument(
        "--genes",
        required=True,
        help="Gene mapping TSV with GENE (HGNC symbol) and col_index for the NPZ columns",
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
        hgnc_file=args.hgnc,
        membership_file=args.membership,
    )


if __name__ == "__main__":
    main()
