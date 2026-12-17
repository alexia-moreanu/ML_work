"""End-to-end public biomedical data ingestion & strict patient-level alignment.

Ingests and caches five complementary open-access sources for Pan-Glioma (TCGA-LGG + TCGA-GBM):
1. UCSC Xena TCGA.GBMLGG RNA-seq (HiSeqV2) + GISTIC2 Copy-Number Alterations
2. UCSC Xena TCGA PanCanAtlas MC3 gene-level somatic mutations (LGG + GBM)
3. UCSC Xena TCGA-CDR curated survival (PFI & OS) + cBioPortal ``lgggbm_tcga_pub`` WHO CNS5 labels
4. KEGG human glioma/hallmark pathways + STRING v12 high-confidence human PPI network
5. HuggingFace ``IUCompPath/TRACE`` whole-slide pathology embeddings (TITAN + Prov-GigaPath, 20x)

Key anti-leakage hygiene enforced during ingestion:
- Every modality is normalized to 12-character TCGA patient barcodes (``TCGA-XX-XXXX``).
- Primary tumor samples (``-01``) are retained strictly; recurrent/normal samples are excluded.
- Multiple diagnostic slides per patient are aggregated at the patient level *before* any split,
  preventing the slide-level patient leakage discovered during the CATfusion Capstone audit.
- Zero feature scaling happens here: z-scoring and PCA are always fit strictly inside train folds.
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

from config import (
    CBIOPORTAL_BASE,
    CBIOPORTAL_STUDY,
    CORE_GLIOMA_DRIVERS,
    KEGG_PATHWAYS,
    MAX_PATHWAY_GENES,
    PROC_DIR,
    RAW_DIR,
    STRING_API_URL,
    STRING_MIN_SCORE,
    TRACE_URLS,
    XENA_URLS,
)

HEADERS = {"User-Agent": "Minerva-CS156-Pipeline3/1.0"}


# ------------------------------------------------------------------ Download helpers --
def download_file(url: str, dest: Path, force: bool = False) -> Path:
    """Stream-download a URL to ``dest`` atomically, skipping if cached."""
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url} -> {dest.name}")
    with requests.get(url, stream=True, timeout=180, headers=HEADERS) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
    tmp.replace(dest)
    return dest


def fetch_kegg_pathway_genes(force: bool = False) -> Dict[str, List[str]]:
    """Fetch official human HUGO gene symbols from the KEGG REST API for glioma/hallmark pathways."""
    cache = RAW_DIR / "kegg_pathways.json"
    if cache.exists() and not force:
        return json.loads(cache.read_text())

    pathway_genes: Dict[str, List[str]] = {}
    for pid, pname in KEGG_PATHWAYS.items():
        url = f"https://rest.kegg.jp/get/{pid}"
        print(f"[kegg] fetching {pid} ({pname})")
        resp = requests.get(url, timeout=60, headers=HEADERS)
        resp.raise_for_status()
        genes: List[str] = []
        in_gene_block = False
        for line in resp.text.splitlines():
            if line.startswith("GENE"):
                in_gene_block = True
                body = line[12:].strip()
            elif in_gene_block and line.startswith(" " * 12):
                body = line[12:].strip()
            elif in_gene_block:
                break
            else:
                continue
            # Format: "<entrez_id>  <SYMBOL>; description..."
            m = re.match(r"^\d+\s+([A-Za-z0-9\-_]+);", body)
            if m:
                genes.append(m.group(1).upper())
        pathway_genes[pid] = sorted(set(genes))
        print(f"  -> {len(pathway_genes[pid])} genes")

    cache.write_text(json.dumps(pathway_genes, indent=2))
    return pathway_genes


def fetch_string_ppi(genes: List[str], min_score: int = STRING_MIN_SCORE, force: bool = False) -> pd.DataFrame:
    """Query STRING v12 human protein-protein interaction network for a list of HUGO gene symbols."""
    cache = RAW_DIR / f"string_ppi_s{min_score}.tsv"
    if cache.exists() and not force:
        return pd.read_csv(cache, sep="\t")

    print(f"[string] querying STRING v12 human PPI for {len(genes)} candidate genes (score >= {min_score})...")
    payload = {
        "identifiers": "\r".join(genes),
        "species": 9606,
        "required_score": min_score,
        "network_type": "functional",
        "caller_identity": "minerva_cs156_pipeline3",
    }
    resp = requests.post(STRING_API_URL, data=payload, timeout=180, headers=HEADERS)
    resp.raise_for_status()
    cache.write_text(resp.text)
    df = pd.read_csv(cache, sep="\t")
    print(f"  -> received {len(df)} raw STRING edges")
    return df


def fetch_cbioportal_clinical(force: bool = False) -> pd.DataFrame:
    """Fetch WHO CNS5 glioma clinical/molecular annotations from cBioPortal ``lgggbm_tcga_pub``."""
    cache = RAW_DIR / "cbioportal_lgggbm_clinical.csv"
    if cache.exists() and not force:
        return pd.read_csv(cache)

    rows: Dict[str, Dict[str, str]] = {}
    for dtype in ("PATIENT", "SAMPLE"):
        url = f"{CBIOPORTAL_BASE}/studies/{CBIOPORTAL_STUDY}/clinical-data"
        params = {"clinicalDataType": dtype, "pageSize": 100000}
        print(f"[cbioportal] fetching {CBIOPORTAL_STUDY} ({dtype}) clinical metadata...")
        resp = requests.get(url, params=params, timeout=120, headers=HEADERS)
        resp.raise_for_status()
        for item in resp.json():
            pid = str(item["patientId"])[:12]
            attr = item["clinicalAttributeId"]
            val = item["value"]
            rec = rows.setdefault(pid, {"patient_id": pid})
            # Prefer primary sample or non-empty value
            if attr not in rec or not rec[attr]:
                rec[attr] = val

    df = pd.DataFrame(list(rows.values()))
    df.to_csv(cache, index=False)
    print(f"  -> {len(df)} patients, {df.shape[1]} clinical/molecular attributes")
    return df


# ------------------------------------------------------------ Modality parsers --
def _primary_tumor_patient_cols(columns: List[str]) -> Dict[str, str]:
    """Map 12-char TCGA patient barcode -> primary tumor sample column (``-01`` preferred)."""
    selected: Dict[str, str] = {}
    for col in columns:
        parts = str(col).split("-")
        if len(parts) < 4 or parts[0] != "TCGA":
            continue
        sample_type = parts[3][:2]
        if sample_type != "01":  # Keep primary solid tumors only
            continue
        pid = "-".join(parts[:3])
        if pid not in selected:
            selected[pid] = col
    return selected


def load_xena_matrix(path: Path, genes_keep: set[str] | None = None) -> pd.DataFrame:
    """Load a gzipped UCSC Xena genes x samples TSV matrix, returning patients x genes."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        df = pd.read_csv(f, sep="\t", index_col=0)
    df.index = df.index.astype(str).str.upper()
    df = df[~df.index.duplicated(keep="first")]
    if genes_keep is not None:
        df = df.loc[df.index.intersection(genes_keep)]
    col_map = _primary_tumor_patient_cols(list(df.columns))
    # Rename columns to 12-char patient IDs and transpose to patients x genes
    sub = df[list(col_map.values())].copy()
    sub.columns = list(col_map.keys())
    return sub.T.astype(np.float32)


def load_survival_and_who() -> pd.DataFrame:
    """Combine official TCGA-CDR survival (LGG + GBM) with cBioPortal WHO CNS5 molecular labels."""
    surv_frames = []
    for cohort, key in (("TCGA-LGG", "surv_lgg"), ("TCGA-GBM", "surv_gbm")):
        p = download_file(XENA_URLS[key], RAW_DIR / f"{key}.txt")
        s = pd.read_csv(p, sep="\t")
        s["patient_id"] = s["_PATIENT"].astype(str).str[:12]
        s["cohort"] = cohort
        # Keep primary tumor rows where available, deduplicating strictly at patient level
        s["is_primary"] = s["sample"].astype(str).str.endswith("-01").astype(int)
        s = s.sort_values(["patient_id", "is_primary"], ascending=[True, False])
        s = s.drop_duplicates("patient_id", keep="first")
        surv_frames.append(s[["patient_id", "cohort", "OS", "OS.time", "PFI", "PFI.time"]])

    surv = pd.concat(surv_frames, ignore_index=True).drop_duplicates("patient_id", keep="first")
    # Convert days -> float; drop missing/non-positive follow-up times per standard survival hygiene
    for col in ("OS", "OS.time", "PFI", "PFI.time"):
        surv[col] = pd.to_numeric(surv[col], errors="coerce")

    cbio = fetch_cbioportal_clinical()
    keep_cols = [
        c for c in [
            "patient_id", "IDH_STATUS", "IDH_CODEL_SUBTYPE", "IDH_1P19Q_SUBTYPE",
            "MGMT_PROMOTER_STATUS", "ATRX_STATUS", "TERT_PROMOTER_STATUS",
            "CHR_7_GAIN_CHR_10_LOSS", "GRADE", "AGE", "HISTOLOGICAL_DIAGNOSIS",
            "TRANSCRIPTOME_SUBTYPE",
        ]
        if c in cbio.columns
    ]
    merged = surv.merge(cbio[keep_cols], on="patient_id", how="left")

    # Clean binary IDH label (1 = Mutant, 0 = Wildtype, NaN = unknown)
    idh_raw = merged.get("IDH_STATUS", pd.Series(index=merged.index, dtype=object)).astype(str).str.strip().str.lower()
    merged["idh_mutant"] = np.where(
        idh_raw == "mutant", 1.0, np.where(idh_raw == "wt", 0.0, np.nan)
    )
    merged["is_gbm"] = (merged["cohort"] == "TCGA-GBM").astype(int)
    merged["age"] = pd.to_numeric(merged.get("AGE", np.nan), errors="coerce")
    return merged


def load_trace_slide_embeddings() -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], pd.DataFrame]:
    """Download & patient-aggregate TITAN and Prov-GigaPath 20x slide embeddings for LGG + GBM.

    Multiple diagnostic slides per patient are L2-normalized individually, averaged per patient,
    and re-L2-normalized so each patient has exactly one deterministic slide representation.
    """
    slide_meta_rows = []
    out_by_model: Dict[str, Dict[str, np.ndarray]] = {"titan": {}, "gigapath": {}}

    for model_name in ("titan", "gigapath"):
        patient_vecs: Dict[str, List[np.ndarray]] = {}
        for cohort_short in ("LGG", "GBM"):
            key = f"{cohort_short}_{model_name}"
            pq_path = download_file(TRACE_URLS[key], RAW_DIR / f"trace_{key}.parquet")
            tbl = pq.read_table(pq_path, columns=["slide_id", "case_submitter_id", "project_id", "embeddings"])
            df = tbl.to_pandas()
            for row in df.itertuples(index=False):
                pid = str(row.case_submitter_id)[:12]
                emb = np.asarray(row.embeddings[0], dtype=np.float32).reshape(-1)
                norm = np.linalg.norm(emb)
                if norm > 0:
                    emb = emb / norm
                patient_vecs.setdefault(pid, []).append(emb)
                if model_name == "titan":
                    slide_meta_rows.append({
                        "patient_id": pid,
                        "slide_id": row.slide_id,
                        "project_id": row.project_id,
                    })

        for pid, vecs in patient_vecs.items():
            mean_v = np.mean(np.stack(vecs, axis=0), axis=0)
            norm = np.linalg.norm(mean_v)
            if norm > 0:
                mean_v = mean_v / norm
            out_by_model[model_name][pid] = mean_v.astype(np.float32)

    meta_df = pd.DataFrame(slide_meta_rows)
    return out_by_model["titan"], out_by_model["gigapath"], meta_df


# ----------------------------------------------------------- Main build routine --
def build_all_datasets(force: bool = False) -> Dict[str, object]:
    """Download, align, and cache both cohorts (Pathway Graph cohort + Slide Patient Graph cohort)."""
    summary_path = PROC_DIR / "ingest_summary.json"
    if (
        not force
        and summary_path.exists()
        and (PROC_DIR / "pathway_cohort.npz").exists()
        and (PROC_DIR / "patient_slide_cohort.npz").exists()
    ):
        print("[ingest] using cached processed datasets in", PROC_DIR)
        return json.loads(summary_path.read_text())

    # 1. Clinical survival + WHO CNS5 labels (TCGA-LGG + TCGA-GBM)
    clinical = load_survival_and_who()
    print(f"[clinical] total TCGA-LGG + TCGA-GBM patients: {len(clinical)} "
          f"(LGG={(clinical.cohort == 'TCGA-LGG').sum()}, GBM={(clinical.cohort == 'TCGA-GBM').sum()})")

    # 2. Biological gene universe from KEGG pathways + canonical WHO CNS5 glioma drivers
    kegg_map = fetch_kegg_pathway_genes(force=force)
    candidate_genes = sorted(
        set(CORE_GLIOMA_DRIVERS).union(*kegg_map.values())
    )
    print(f"[biology] {len(candidate_genes)} candidate glioma/hallmark genes from KEGG + WHO drivers")

    # 3. Download Xena multi-omics matrices
    rna_path = download_file(XENA_URLS["rna_seq"], RAW_DIR / "gbmlgg_hiseqv2.gz")
    cna_path = download_file(XENA_URLS["cna"], RAW_DIR / "gbmlgg_gistic2.gz")
    mut_lgg_path = download_file(XENA_URLS["mut_lgg"], RAW_DIR / "lgg_mc3_gene.txt.gz")
    mut_gbm_path = download_file(XENA_URLS["mut_gbm"], RAW_DIR / "gbm_mc3_gene.txt.gz")

    gene_set = set(candidate_genes)
    print("[omics] loading RNA-seq, GISTIC2 CNA, and MC3 somatic mutations...")
    rna = load_xena_matrix(rna_path, gene_set)
    cna = load_xena_matrix(cna_path, gene_set)
    mut_lgg = load_xena_matrix(mut_lgg_path, gene_set)
    mut_gbm = load_xena_matrix(mut_gbm_path, gene_set)
    mut = pd.concat([mut_lgg, mut_gbm], axis=0)
    mut = mut[~mut.index.duplicated(keep="first")]

    # Genes present in both RNA-seq and CNA (mutation matrix gets 0 where gene unmutated/absent)
    common_genes = sorted(set(rna.columns) & set(cna.columns))
    print(f"[omics] matched candidate genes in RNA & CNA: {len(common_genes)}")
    print(f"[omics] patients: RNA={len(rna)}, CNA={len(cna)}, MUT={len(mut)}")

    # 4. Query STRING v12 PPI network & extract biological largest connected component
    ppi_df = fetch_string_ppi(common_genes, min_score=STRING_MIN_SCORE, force=force)
    ppi_df["gene_a"] = ppi_df["preferredName_A"].astype(str).str.upper()
    ppi_df["gene_b"] = ppi_df["preferredName_B"].astype(str).str.upper()
    # Filter to our measured gene universe & remove self-loops
    valid_set = set(common_genes)
    ppi_df = ppi_df[
        ppi_df["gene_a"].isin(valid_set)
        & ppi_df["gene_b"].isin(valid_set)
        & (ppi_df["gene_a"] != ppi_df["gene_b"])
    ].copy()

    # Keep high-confidence edges; record biological evidence channels (experimental/database/combined)
    G_full = nx.Graph()
    for row in ppi_df.itertuples(index=False):
        u, v, sc = row.gene_a, row.gene_b, float(row.score)
        if not G_full.has_edge(u, v) or sc > G_full[u][v]["weight"]:
            G_full.add_edge(
                u, v,
                weight=sc,
                escore=float(getattr(row, "escore", 0.0)),
                dscore=float(getattr(row, "dscore", 0.0)),
            )

    lcc_nodes = max(nx.connected_components(G_full), key=len)
    G = G_full.subgraph(lcc_nodes).copy()

    # If LCC exceeds MAX_PATHWAY_GENES, prioritize WHO glioma drivers + highest-degree biological hubs
    if G.number_of_nodes() > MAX_PATHWAY_GENES:
        must_keep = set(CORE_GLIOMA_DRIVERS) & set(G.nodes())
        others = [g for g in G.nodes() if g not in must_keep]
        others.sort(key=lambda g: (G.degree(g), g), reverse=True)
        selected = sorted(must_keep | set(others[: MAX_PATHWAY_GENES - len(must_keep)]))
        G = G.subgraph(selected).copy()
        # Re-take LCC after pruning so graph stays strictly connected
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()

    genes_final = sorted(G.nodes())
    gene_to_idx = {g: i for i, g in enumerate(genes_final)}
    n_genes = len(genes_final)

    # Build unweighted + weighted symmetric adjacency matrices
    A_bin = np.zeros((n_genes, n_genes), dtype=np.float32)
    A_wgt = np.zeros((n_genes, n_genes), dtype=np.float32)
    edges_list = []
    for u, v, data in G.edges(data=True):
        i, j = gene_to_idx[u], gene_to_idx[v]
        A_bin[i, j] = A_bin[j, i] = 1.0
        A_wgt[i, j] = A_wgt[j, i] = float(data["weight"])
        edges_list.append({
            "src": u, "dst": v,
            "score": round(float(data["weight"]), 4),
            "escore": round(float(data["escore"]), 4),
            "dscore": round(float(data["dscore"]), 4),
        })

    # Map each gene to its pathway memberships for biological interpretability
    gene_pathways = {}
    for g in genes_final:
        tags = [KEGG_PATHWAYS[pid] for pid, gs in kegg_map.items() if g in gs]
        if g in CORE_GLIOMA_DRIVERS:
            tags.append("WHO Glioma Driver")
        gene_pathways[g] = tags

    print(f"[graph:pathway] final biological PPI graph: |V|={n_genes} genes, |E|={G.number_of_edges()} undirected edges, "
          f"avg_deg={2*G.number_of_edges()/n_genes:.2f}, density={nx.density(G):.4f}")

    # 5. Align Pan-Glioma Pathway Cohort (patients with RNA + CNA + MUT + valid PFI & OS survival)
    valid_surv = clinical[
        clinical["PFI"].notna() & (clinical["PFI.time"] > 0)
        & clinical["OS"].notna() & (clinical["OS.time"] > 0)
    ].copy()
    omic_patients = sorted(set(rna.index) & set(cna.index) & set(mut.index) & set(valid_surv["patient_id"]))
    pw_clin = valid_surv.set_index("patient_id").loc[omic_patients].reset_index()

    # Build 3-channel biological tensor X: (N, |V|, 3) = [raw_RNA, GISTIC2_CNA, MC3_Mutation]
    # Note: RNA-seq is NOT z-scored here; z-scoring is applied strictly inside each CV train fold!
    rna_arr = rna.loc[omic_patients, genes_final].fillna(0.0).to_numpy(dtype=np.float32)
    cna_arr = cna.loc[omic_patients, genes_final].fillna(0.0).to_numpy(dtype=np.float32)
    mut_aligned = mut.reindex(index=omic_patients, columns=genes_final, fill_value=0.0).fillna(0.0)
    mut_arr = (mut_aligned.to_numpy(dtype=np.float32) > 0).astype(np.float32)
    X_pathway = np.stack([rna_arr, cna_arr, mut_arr], axis=-1)  # (N, |V|, 3)

    np.savez_compressed(
        PROC_DIR / "pathway_cohort.npz",
        X=X_pathway,
        A_bin=A_bin,
        A_wgt=A_wgt,
        genes=np.array(genes_final),
        patient_ids=np.array(omic_patients),
    )
    pw_clin.to_csv(PROC_DIR / "pathway_clinical.csv", index=False)
    (PROC_DIR / "pathway_graph.json").write_text(json.dumps({
        "genes": genes_final,
        "gene_pathways": gene_pathways,
        "edges": edges_list,
        "num_nodes": n_genes,
        "num_edges": len(edges_list),
        "avg_degree": round(2.0 * len(edges_list) / n_genes, 3),
        "density": round(float(nx.density(G)), 5),
        "avg_clustering": round(float(nx.average_clustering(G)), 4),
    }, indent=2))

    # 6. Load TRACE TITAN + Prov-GigaPath whole-slide embeddings for LGG + GBM
    titan_map, gigapath_map, slide_meta = load_trace_slide_embeddings()
    slide_patients = sorted(set(titan_map.keys()) & set(gigapath_map.keys()) & set(valid_surv["patient_id"]))
    sl_clin = valid_surv.set_index("patient_id").loc[slide_patients].reset_index()

    X_titan = np.stack([titan_map[p] for p in slide_patients], axis=0).astype(np.float32)
    X_giga = np.stack([gigapath_map[p] for p in slide_patients], axis=0).astype(np.float32)

    # Also align multi-omic features for the slide cohort (NaN/masked flag where omics unavailable)
    has_omics = np.array([p in set(omic_patients) for p in slide_patients], dtype=bool)
    omic_idx = {p: i for i, p in enumerate(omic_patients)}
    X_omics_for_slides = np.zeros((len(slide_patients), n_genes, 3), dtype=np.float32)
    for i, p in enumerate(slide_patients):
        if p in omic_idx:
            X_omics_for_slides[i] = X_pathway[omic_idx[p]]

    sl_clin["has_omics"] = has_omics.astype(int)
    slides_per_patient = slide_meta.groupby("patient_id")["slide_id"].nunique()
    sl_clin["n_slides"] = sl_clin["patient_id"].map(slides_per_patient).fillna(1).astype(int)

    np.savez_compressed(
        PROC_DIR / "patient_slide_cohort.npz",
        X_titan=X_titan,
        X_gigapath=X_giga,
        X_omics=X_omics_for_slides,
        has_omics=has_omics,
        patient_ids=np.array(slide_patients),
    )
    sl_clin.to_csv(PROC_DIR / "patient_slide_clinical.csv", index=False)

    summary = {
        "pathway_cohort": {
            "n_patients": int(len(pw_clin)),
            "n_lgg": int((pw_clin["cohort"] == "TCGA-LGG").sum()),
            "n_gbm": int((pw_clin["cohort"] == "TCGA-GBM").sum()),
            "pfi_events": int(pw_clin["PFI"].sum()),
            "os_events": int(pw_clin["OS"].sum()),
            "idh_labeled": int(pw_clin["idh_mutant"].notna().sum()),
            "idh_mutant": int((pw_clin["idh_mutant"] == 1.0).sum()),
            "idh_wt": int((pw_clin["idh_mutant"] == 0.0).sum()),
            "n_genes": int(n_genes),
            "n_edges": int(len(edges_list)),
            "avg_degree": round(2.0 * len(edges_list) / n_genes, 3),
            "avg_clustering": round(float(nx.average_clustering(G)), 4),
            "channels": ["mRNA_log2", "GISTIC2_CNA", "MC3_Mutation"],
        },
        "patient_slide_cohort": {
            "n_patients": int(len(sl_clin)),
            "n_lgg": int((sl_clin["cohort"] == "TCGA-LGG").sum()),
            "n_gbm": int((sl_clin["cohort"] == "TCGA-GBM").sum()),
            "total_raw_slides_aggregated": int(sl_clin["n_slides"].sum()),
            "patients_with_multi_slides": int((sl_clin["n_slides"] > 1).sum()),
            "pfi_events": int(sl_clin["PFI"].sum()),
            "os_events": int(sl_clin["OS"].sum()),
            "idh_labeled": int(sl_clin["idh_mutant"].notna().sum()),
            "idh_mutant": int((sl_clin["idh_mutant"] == 1.0).sum()),
            "idh_wt": int((sl_clin["idh_mutant"] == 0.0).sum()),
            "n_with_matched_omics": int(has_omics.sum()),
            "titan_dim": int(X_titan.shape[1]),
            "gigapath_dim": int(X_giga.shape[1]),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print("\n=== INGEST SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    build_all_datasets()
