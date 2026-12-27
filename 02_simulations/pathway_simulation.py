#!/usr/bin/env python3
##Pathway simulations across different number of causal genes and odds ratios to assess statistical power and type I error.
##The input gene-carrier matrix was generated from the keratoconus cohort in the All of Us Researcher Workbench and stored in "results/carriers". Therefore, this input data is not included in this repository.

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse, stats

CAUSAL_COUNTS = (5, 10, 20)
ODDS_RATIOS = (1.5, 2.0, 2.5, 3.0)
LAMBDAS = (0.0, 1.0)
ALPHA = 0.5


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--carrier-dir', default='results/carriers')
    p.add_argument('--weights', default='results/reactome_czi_giant_weights.tsv')
    p.add_argument('--matching', default='results/matching/matched_set_assignments.tsv')
    p.add_argument('--output', default='results/simulations/pathway_weighting_factorial')
    p.add_argument('--n-pathways', type=int, default=100)
    p.add_argument('--n-reps', type=int, default=200)
    p.add_argument('--seed', type=int, default=20261101)
    p.add_argument('--min-genes', type=int, default=10)
    p.add_argument('--min-carriers', type=int, default=20)
    p.add_argument('--max-carrier-fraction', type=float, default=0.5)
    p.add_argument('--bootstrap-reps', type=int, default=1000)
    return p.parse_args()


def draw_cases(eta, set_ix, rng):
    eta_set = eta[set_ix]
    ex = np.exp(eta_set - eta_set.max(axis=1, keepdims=True))
    prob = ex / ex.sum(axis=1, keepdims=True)
    u = rng.random(len(set_ix))
    chosen_pos = (np.cumsum(prob, axis=1) < u[:, None]).sum(axis=1)
    return set_ix[np.arange(len(set_ix)), chosen_pos]

def main():
    a = arguments()
    if (a.n_pathways < 1 or a.n_reps < 1 or a.bootstrap_reps < 0 or
        a.min_genes < 1 or a.min_carriers < 0 or
        not 0 < a.max_carrier_fraction <= 1):
        raise ValueError('Invalid simulation parameters')
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    mapped = Path(a.carrier_dir) / 'ensembl_mapping'
    X = sparse.load_npz(mapped / 'carrier_matrix_ensembl.npz').tocsr()
    if X.nnz and (np.any(X.data < 0) or np.any(X.data > 1)):
        raise ValueError('Expected binary gene-carrier matrix')
    genes = pd.read_csv(mapped / 'genes_ensembl.tsv', sep='\t', dtype=str)
    samples = pd.read_csv(mapped / 'samples_aligned.tsv', sep='\t', dtype={'SAMPLE': str})
    if X.shape != (len(samples), len(genes)):
        raise ValueError('Carrier matrix dimensions do not match IDs')
    if (genes.ensembl_gene_id.isna().any() or genes.ensembl_gene_id.duplicated().any() or
        samples.SAMPLE.isna().any() or samples.SAMPLE.duplicated().any()):
        raise ValueError('Missing or duplicate gene/sample identifiers')
    matching = pd.read_csv(a.matching, sep='\t', dtype={'SAMPLE': str, 'subclass': str})
    aligned = samples[['SAMPLE']].merge(matching[['SAMPLE', 'subclass', 'KC']],
                                         on='SAMPLE', how='left', validate='one_to_one')
    if aligned[['subclass', 'KC']].isna().any().any():
        raise ValueError('Missing matched-set metadata')
    if 'GROUP' in samples and not np.array_equal(pd.to_numeric(samples.GROUP).to_numpy(),
                                                  pd.to_numeric(aligned.KC).to_numpy()):
        raise ValueError('GROUP and KC disagree')
    sets = [g.index.to_numpy(dtype=np.int64) for _, g in aligned.groupby('subclass', sort=True)]
    if len(sets) != 797 or any(len(ix) != 11 for ix in sets):
        raise ValueError('Expected 797 matched sets of 11 people')
    if any(int(pd.to_numeric(aligned.iloc[ix].KC).sum()) != 1 for ix in sets):
        raise ValueError('Each matched set must contain exactly one case')
    set_ix = np.stack(sets)
    w = pd.read_csv(a.weights, sep='\t', dtype={'pathway_id': str, 'ensembl_gene_id': str})
    if w.duplicated(['pathway_id', 'ensembl_gene_id']).any():
        raise ValueError('Duplicate gene-pathway memberships')
    for col in ('expression_score', 'network_score'):
        w[col] = pd.to_numeric(w[col], errors='coerce')
        if w[col].dropna().lt(0).any() or w[col].dropna().gt(1).any():
            raise ValueError(f'{col} must be within [0,1]')
    gene_index = {g: i for i, g in enumerate(genes.ensembl_gene_id)}
    w = w[w.ensembl_gene_id.isin(gene_index)].copy()
    w['gene_col'] = w.ensembl_gene_id.map(gene_index).astype(int)
    rng = np.random.default_rng(a.seed)
    candidates = []
    for pid, group in w.groupby('pathway_id', sort=True):
        cols = group.gene_col.to_numpy()
        if len(cols) < max(a.min_genes, max(CAUSAL_COUNTS)):
            continue
        gene_counts = np.asarray(X[:, cols].sum(axis=0)).ravel()
        if np.count_nonzero(gene_counts >= 2) < max(CAUSAL_COUNTS):
            continue
        carrier = np.asarray(X[:, cols].sum(axis=1) > 0).ravel()
        if not a.min_carriers <= carrier.sum() <= a.max_carrier_fraction * X.shape[0]:
            continue
        candidates.append(pid)
    if len(candidates) < a.n_pathways:
        raise ValueError(f'Only {len(candidates)} eligible pathways for up to 20 causal genes; '
                         'reduce --n-pathways or eligibility thresholds')
    selected = rng.choice(np.asarray(candidates), size=a.n_pathways, replace=False)
    records = []
    for pid in selected:
        group = w[w.pathway_id == pid].sort_values('gene_col')
        cols = group.gene_col.to_numpy()
        G = X[:, cols].tocsr()
        gene_carriers = np.asarray(G.sum(axis=0)).ravel()
        usable = np.flatnonzero(gene_carriers >= 2)
        E = group.expression_score.fillna(0).to_numpy()
        N = group.network_score.fillna(0).to_numpy()
        scores, variances = [], []
        for lam in LAMBDAS:
            weights = 1 + lam * (ALPHA * E + (1 - ALPHA) * N)
            burden = np.asarray(G @ weights).ravel()
            byset = burden[set_ix]
            mean = byset.mean(axis=1)
            var = np.sum(np.mean(byset**2, axis=1) - mean**2)
            scores.append(burden)
            variances.append(var)
        scores = np.asarray(scores)
        variances = np.asarray(variances)
        means = scores[:, set_ix].mean(axis=2).sum(axis=1)
        valid = variances > 1e-12

        def evaluate(case_rows, scenario, n_causal, odds_ratio, rep):
            observed = scores[:, case_rows].sum(axis=1)
            z = np.full(len(LAMBDAS), np.nan)
            z[valid] = (observed[valid] - means[valid]) / np.sqrt(variances[valid])
            pvals = stats.chi2.sf(z**2, 1)
            for idx, lam in enumerate(LAMBDAS):
                records.append({'pathway_id': pid, 'scenario': scenario,
                                'n_causal': n_causal, 'odds_ratio': odds_ratio,
                                'replicate': rep, 'lambda': lam, 'alpha': ALPHA,
                                'p_score': pvals[idx],
                                'nominal_hit': bool(np.isfinite(pvals[idx]) and pvals[idx] < .05),
                                'n_pathway_genes_in_carrier_matrix': len(cols)})

        for rep in range(a.n_reps):
            case_rows = draw_cases(np.zeros(X.shape[0]), set_ix, rng)
            for n_causal in CAUSAL_COUNTS:
                for odds_ratio in ODDS_RATIOS:
                    evaluate(case_rows, 'null', n_causal, odds_ratio, rep)
        for n_causal in CAUSAL_COUNTS:
            for odds_ratio in ODDS_RATIOS:
                for scenario in ('random', 'tissue_enriched'):
                    p = None
                    if scenario == 'tissue_enriched':
                        p = .5 * (E[usable] + N[usable]) + .05
                        p = p / p.sum()
                    for rep in range(a.n_reps):
                        chosen = rng.choice(usable, size=n_causal, replace=False, p=p)
                        eta = np.asarray(G[:, chosen].sum(axis=1)).ravel() * np.log(odds_ratio)
                        case_rows = draw_cases(eta, set_ix, rng)
                        evaluate(case_rows, scenario, n_causal, odds_ratio, rep)

    df = pd.DataFrame(records)
    df.to_csv(out / 'simulation_score_tests.tsv.gz', sep='\t', index=False, compression='gzip')
    summary = (df.groupby(['scenario', 'n_causal', 'odds_ratio', 'lambda', 'alpha'], as_index=False)
               .agg(n_tests=('p_score', 'count'), detection_rate=('nominal_hit', 'mean')))
    summary['metric'] = np.where(summary.scenario == 'null', 'type1_error', 'nominal_power')
    summary.to_csv(out / 'simulation_rates.tsv', sep='\t', index=False)

    wide = df.pivot(index=['pathway_id', 'scenario', 'n_causal', 'odds_ratio', 'replicate'],
                    columns='lambda', values='nominal_hit')
    paired = (wide[1.0].astype(float) - wide[0.0].astype(float)).rename('difference').reset_index()
    by_pathway = (paired.groupby(['scenario', 'n_causal', 'odds_ratio', 'pathway_id'], as_index=False)
                  .difference.mean())
    boot_rng = np.random.default_rng(a.seed + 1000003)
    diff_rows = []
    for (scenario, n_causal, odds_ratio), sub in by_pathway.groupby(['scenario', 'n_causal', 'odds_ratio']):
        values = sub.difference.to_numpy()
        estimate = float(values.mean())
        if a.bootstrap_reps:
            draws = boot_rng.integers(0, len(values), size=(a.bootstrap_reps, len(values)))
            low, high = np.quantile(values[draws].mean(axis=1), [.025, .975])
        else:
            low = high = np.nan
        diff_rows.append({'scenario': scenario, 'n_causal': n_causal,
                          'odds_ratio': odds_ratio, 'lambda': 1.0, 'reference_lambda': 0.0,
                          'paired_detection_difference': estimate,
                          'ci_low_pathway_bootstrap': float(low),
                          'ci_high_pathway_bootstrap': float(high),
                          'n_pathways': len(values), 'n_replicates_per_pathway': a.n_reps})
    pd.DataFrame(diff_rows).to_csv(out / 'simulation_paired_differences.tsv', sep='\t', index=False)
    pd.DataFrame({'pathway_id': selected}).to_csv(out / 'simulation_selected_pathways.tsv', sep='\t', index=False)


if __name__ == '__main__':
    main()
