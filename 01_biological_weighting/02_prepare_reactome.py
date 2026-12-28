#!/usr/bin/env python3

##Prepare unique human Reactome gene membership, preferring leaf pathways.

from pathlib import Path
from collections import defaultdict
import pandas as pd

RAW = Path("raw/reactome")
OUT = Path("results")
OUT.mkdir(parents=True, exist_ok=True)


## Read Reactome gene-pathway mapping
mapping = pd.read_csv(
    RAW / "Ensembl2Reactome_All_Levels.txt",
    sep="\t",
    header=None,
    names=[
        "gene_id",
        "pathway_id",
        "url",
        "pathway_name",
        "evidence",
        "species",
    ],
    dtype=str,
)

## Restrict to human genes
mapping = mapping[mapping["species"] == "Homo sapiens"].copy()

## Remove Ensembl version suffixes
mapping["gene_id"] = (mapping["gene_id"].str.split(".").str[0])

## Retain Ensembl gene identifiers
mapping = mapping[mapping["gene_id"].str.fullmatch(r"ENSG\d+", na=False)]


## Read Reactome pathway metadata
pathways = pd.read_csv(
    RAW / "ReactomePathways.txt",
    sep="\t",
    header=None,
    names=[
        "pathway_id",
        "pathway_name",
        "species",
    ],
    dtype=str,
)

pathways = pathways[pathways["species"] == "Homo sapiens"][["pathway_id", "pathway_name"]]


## Construct pathway membership
mapping = mapping[["pathway_id", "gene_id"]].drop_duplicates()

mapping = mapping.merge(
    pathways,
    on="pathway_id",
    how="inner",
    validate="many_to_one",
)

mapping = mapping.sort_values(["pathway_id", "gene_id"]).reset_index(drop=True)

## Identify leaf pathways
relations = pd.read_csv(
    RAW / "ReactomePathwaysRelation.txt",
    sep="\t",
    header=None,
    names=["parent", "child"],
    dtype=str,
)

human_ids = set(mapping["pathway_id"])

relations = relations[
    relations["parent"].isin(human_ids)
    & relations["child"].isin(human_ids)
].drop_duplicates()

parents = set(relations["parent"])

is_leaf = {
    pid: pid not in parents
    for pid in human_ids
}


## Identify identical pathway gene sets
gene_sets = {
    pid: frozenset(group["gene_id"])
    for pid, group in mapping.groupby("pathway_id")
}

identical_groups = defaultdict(list)

for pid, genes in gene_sets.items():
    identical_groups[genes].append(pid)

## Retain one representative pathway per unique gene set and prefer leaf pathways and break ties by pathway ID
representatives = set()

for genes, ids in identical_groups.items():
    representative = sorted(
        ids,
        key=lambda pid: (
            not is_leaf.get(pid, False),
            pid,
        ),
    )[0]

    representatives.add(representative)

## Save unique membership
unique_membership = mapping[
    mapping["pathway_id"].isin(representatives)
].copy()

unique_membership.to_csv(
    OUT / "reactome_unique_membership.tsv",
    sep="\t",
    index=False,
)
