#!/usr/bin/env bash
set -euo pipefail

RAW_DIR="raw"
mkdir -p "${RAW_DIR}/reactome"
mkdir -p "${RAW_DIR}/giant"
mkdir -p "${RAW_DIR}/scrna"
mkdir -p "${RAW_DIR}/hgnc"

## 1. Reactome pathways
wget -c \
	-O "${RAW_DIR}/reactome/Ensembl2Reactome_All_Levels.txt" \
	"https://reactome.org/download/current/Ensembl2Reactome_All_Levels.txt"

wget -c \
	-O "${RAW_DIR}/reactome/ReactomePathways.txt" \
	"https://reactome.org/download/current/ReactomePathways.txt"

wget -c \
	 -O "${RAW_DIR}/reactome/ReactomePathwaysRelation.txt" \
	 "https://reactome.org/download/current/ReactomePathwaysRelation.txt"

## 2. GIANT / HumanBase cornea network

wget -c \
	-O "${RAW_DIR}/giant/cornea_top.gz" \
	"https://s3-us-west-2.amazonaws.com/humanbase/networks/cornea_top.gz"

## 3. CZI Single cell atlas of the human ocular surface (scRNA-seq of human ocular surface: cornea, limbus, sclera - all cells)

wget -c \
	-O "${RAW_DIR}/scrna/ocular_surface_all_cells.h5ad" \
	"https://datasets.cellxgene.cziscience.com/2153e987-eff9-4ad1-b7e5-75a48d39afa4.h5ad"

## 4. HGNC gene symbols

wget -c \
	-O "${RAW_DIR}/hgnc/hgnc_complete_set.txt" \
	"https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"