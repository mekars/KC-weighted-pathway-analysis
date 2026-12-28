#!/usr/bin/env python3

##Pathway simulations across different number of causal genes and odds ratios to assess statistical power and type I error.
##The input gene-carrier matrix was generated from the keratoconus cohort in the All of Us Researcher Workbench and stored in "results/carriers". Therefore, this input data is not included in this repository.

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.special import softmax

##Number of causal genes per pathway and odds ratio per causal gene carried.
CAUSAL_COUNTS = (5, 10, 20)
ODDS_RATIOS = (1.5, 2.0, 2.5, 3.0)
##Weighting strength in the test: 0 = unweighted, 1 = integrated weighted approach.
LAMBDAS = np.array([0.0, 1.0])
##Balance between expression (E) and network (N) scores in the weight.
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


def load_inputs(a):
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

##Matched sets, aligned to the matrix rows
    matching = pd.read_csv(a.matching, sep='\t', dtype={'SAMPLE': str, 'subclass': str})
    aligned = samples[['SAMPLE']].merge(matching[['SAMPLE', 'subclass', 'KC']],
                                         on='SAMPLE', how='left', validate='one_to_one')
    if aligned[['subclass', 'KC']].isna().any().any():
        raise ValueError('Missing matched-set metadata')
    kc = pd.to_numeric(aligned.KC).to_numpy()
##If the sample table has its own case status, it must agree with the matching table.
    if 'GROUP' in samples and not np.array_equal(pd.to_numeric(samples.GROUP).to_numpy(), kc):
        raise ValueError('GROUP and KC disagree')
##Row positions of each set's members (aligned has the same row order as X).
    sets = [g.index.to_numpy(dtype=np.int64) for _, g in aligned.groupby('subclass', sort=True)]
##The cohort design is hardcoded for AoU dataset. Change this check to use another cohort.
    if len(sets) != 797 or any(len(ix) != 11 for ix in sets):
        raise ValueError('Expected 797 matched sets of 11 people')
##The observed case status is only used for these checks. Simulations randomly select their own cases.
    if any(int(kc[ix].sum()) != 1 for ix in sets):
        raise ValueError('Each matched set must contain exactly one case')
    set_ix = np.stack(sets)

##Gene-pathway weights: Expression (E) and Network (N) scores
    w = pd.read_csv(a.weights, sep='\t', dtype={'pathway_id': str, 'ensembl_gene_id': str})
    if w.duplicated(['pathway_id', 'ensembl_gene_id']).any():
        raise ValueError('Duplicate gene-pathway memberships')
    for col in ('expression_score', 'network_score'):
        w[col] = pd.to_numeric(w[col], errors='coerce')
        if w[col].dropna().lt(0).any() or w[col].dropna().gt(1).any():
            raise ValueError(f'{col} must be within [0,1]')
##Column of X for each gene; -1 = not in the carrier matrix.
    w['gene_col'] = pd.Index(genes.ensembl_gene_id).get_indexer(w.ensembl_gene_id)
    w = w[w.gene_col >= 0].copy()
##Genes need at least 2 carriers to be chosen as causal.
    gene_carriers = np.asarray(X.sum(axis=0)).ravel()
    w['usable'] = gene_carriers[w.gene_col] >= 2
    return X, set_ix, w

##Simulation and testing of eligible pathways
def select_pathways(X, w, a, rng):
    candidates = []
    for pid, group in w.groupby('pathway_id', sort=True):
        if len(group) < a.min_genes or group.usable.sum() < max(CAUSAL_COUNTS):
            continue
        n_carriers = np.count_nonzero(X[:, group.gene_col.to_numpy()].sum(axis=1))
        if a.min_carriers <= n_carriers <= a.max_carrier_fraction * X.shape[0]:
            candidates.append(pid)
    if len(candidates) < a.n_pathways:
        raise ValueError(f'Only {len(candidates)} eligible pathways for up to '
                         f'{max(CAUSAL_COUNTS)} causal genes; '
                         'reduce --n-pathways or eligibility thresholds')
    return rng.choice(np.asarray(candidates), size=a.n_pathways, replace=False)

##Functions for simulating cases and scoring p-values
def draw_cases(eta, set_ix, rng):
##Draw one simulated case per matched set; returns its position within each set.
##eta: log-odds of each sample. Within a set, P(member is the case) is proportional to exp(eta), the conditional logistic model.
    prob = softmax(eta[set_ix], axis=1)
##Inverse-CDF sampling: one uniform draw per set picks a member by cumulative probability.
    u = rng.random(len(set_ix))
    return (np.cumsum(prob, axis=1) < u[:, None]).sum(axis=1)


def score_pvalues(centered, cases):
##Null variance: each member is equally likely to be the case, so sum the within-set mean squared deviations over the sets.
    variances = (centered**2).mean(axis=2).sum(axis=1)
    valid = variances > 1e-12
##Score: the cases' centered burdens summed over the sets (null expectation 0).
    observed = centered[:, np.arange(centered.shape[1]), cases].sum(axis=2)
    z = np.full(observed.shape, np.nan)
    z[valid] = observed[valid] / np.sqrt(variances[valid])[:, None]
##Two-sided asymptotic p-value: z^2 ~ chi-square with 1 df.
    return stats.chi2.sf(z**2, 1)


def simulate_pathway(pid, group, X, set_ix, n_reps, rng):
    """Simulate and test one pathway; one row per setting x replicate x lambda."""
    group = group.sort_values('gene_col')
##Carrier matrix restricted to this pathway's genes.
    G = X[:, group.gene_col.to_numpy()].tocsr()
    usable = np.flatnonzero(group.usable)
##Missing scores contribute 0 to the weight.
    E = group.expression_score.fillna(0).to_numpy()
    N = group.network_score.fillna(0).to_numpy()
##The centered burdens do not depend on who the case is, so all replicates reuse them.
    weights = 1 + np.outer(LAMBDAS, ALPHA * E + (1 - ALPHA) * N)  # lambdas x genes
    byset = (G @ weights.T).T[:, set_ix]  # lambdas x sets x members
    centered = byset - byset.mean(axis=2, keepdims=True)

    results = []

    def record(cases, scenario, n_causal, odds_ratio):
##Both lambdas are tested on the same simulated cases, so their results are paired.
        pvals = score_pvalues(centered, np.stack(cases))
        results.append(pd.DataFrame({
            'pathway_id': pid, 'scenario': scenario,
            'n_causal': n_causal, 'odds_ratio': odds_ratio,
            'replicate': np.repeat(np.arange(n_reps), len(LAMBDAS)),
            'lambda': np.tile(LAMBDAS, n_reps), 'alpha': ALPHA,
            'p_score': pvals.T.ravel(),
            'n_pathway_genes_in_carrier_matrix': len(group)}))

##Null scenario: eta = 0, so every member is equally likely to be the case.
    no_effect = np.zeros(X.shape[0])
    record([draw_cases(no_effect, set_ix, rng) for _ in range(n_reps)], 'null', 0, 1.0)

##Power scenarios: causal genes raise the odds of being the case.
## random: all usable genes are equally likely to be causal (p = None).
##tissue_enriched: genes with higher E and N are more likely to be causal.
    enriched = .5 * (E[usable] + N[usable]) + .05
    causal_probability = {'random': None, 'tissue_enriched': enriched / enriched.sum()}
    for n_causal in CAUSAL_COUNTS:
        for odds_ratio in ODDS_RATIOS:
            for scenario, p in causal_probability.items():
                cases = []
                for _ in range(n_reps):
                    # New causal genes and new cases in every replicate.
                    chosen = rng.choice(usable, size=n_causal, replace=False, p=p)
                    # Log-odds: log(OR) for each causal gene the sample carries.
                    eta = np.asarray(G[:, chosen].sum(axis=1)).ravel() * np.log(odds_ratio)
                    cases.append(draw_cases(eta, set_ix, rng))
                record(cases, scenario, n_causal, odds_ratio)
    return pd.concat(results, ignore_index=True)

##Summarize the simulation results.Type I error (null) and power (other scenarios) at nominal p < 0.05.
def detection_rates(df):
    summary = (df.groupby(['scenario', 'n_causal', 'odds_ratio', 'lambda', 'alpha'], as_index=False)
               .agg(n_tests=('p_score', 'count'), detection_rate=('nominal_hit', 'mean')))
    summary['metric'] = np.where(summary.scenario == 'null', 'type1_error', 'nominal_power')
    return summary

##Compute the paired differences in detection rates between weighted and unweighted tests, along with bootstrap confidence intervals.
def paired_differences(df, bootstrap_reps, seed):
    setting = ['scenario', 'n_causal', 'odds_ratio']
##Detection rate per pathway, with one column per lambda.
    rates = df.groupby(setting + ['pathway_id', 'lambda']).nominal_hit.mean().unstack('lambda')
    difference = rates[1.0] - rates[0.0]
##Separate random stream, so the bootstrap does not depend on the simulation draws.
    boot_rng = np.random.default_rng(seed + 1000003)
    rows = []
    for (scenario, n_causal, odds_ratio), sub in difference.groupby(level=setting):
        values = sub.to_numpy()
##95% percentile interval, resampling pathways with replacement.
        if bootstrap_reps:
            draws = boot_rng.integers(0, len(values), size=(bootstrap_reps, len(values)))
            low, high = np.quantile(values[draws].mean(axis=1), [.025, .975])
        else:
            low = high = np.nan
        rows.append({'scenario': scenario, 'n_causal': n_causal,
                     'odds_ratio': odds_ratio, 'lambda': 1.0, 'reference_lambda': 0.0,
                     'paired_detection_difference': float(values.mean()),
                     'ci_low_pathway_bootstrap': float(low),
                     'ci_high_pathway_bootstrap': float(high),
                     'n_pathways': len(values),
                     'n_replicates_per_pathway': df.replicate.nunique()})
    return pd.DataFrame(rows)


def main():
    a = arguments()
    if (a.n_pathways < 1 or a.n_reps < 1 or a.bootstrap_reps < 0 or
        a.min_genes < 1 or a.min_carriers < 0 or
        not 0 < a.max_carrier_fraction <= 1):
        raise ValueError('Invalid simulation parameters')
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)

    X, set_ix, w = load_inputs(a)
##One random stream for pathway selection and all simulations: the order of draws matters.
    rng = np.random.default_rng(a.seed)
    selected = select_pathways(X, w, a, rng)
    df = pd.concat([simulate_pathway(pid, w[w.pathway_id == pid], X, set_ix, a.n_reps, rng)
                    for pid in selected], ignore_index=True)
##Undefined tests (NaN p-value) count as not detected.
    df.insert(df.columns.get_loc('p_score') + 1, 'nominal_hit', df.p_score < .05)

    df.to_csv(out / 'simulation_score_tests.tsv.gz', sep='\t', index=False, compression='gzip')
    detection_rates(df).to_csv(out / 'simulation_rates.tsv', sep='\t', index=False)
    paired_differences(df, a.bootstrap_reps, a.seed).to_csv(
        out / 'simulation_paired_differences.tsv', sep='\t', index=False)
    pd.DataFrame({'pathway_id': selected}).to_csv(
        out / 'simulation_selected_pathways.tsv', sep='\t', index=False)


if __name__ == '__main__':
    main()
