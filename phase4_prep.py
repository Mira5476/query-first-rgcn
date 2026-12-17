"""PHASE4_PLAN.md, data preparation (runs on the Mac, where the DepMap files are).

Maps each "SYMBOL (EntrezID)" column to the team's proteins through data/protein_index_to_id.csv and writes the mapped
columns as float32 matrices (missing values kept) with the files' SHA-256, shapes and coverage.

    python3 phase4_prep.py      ->  data/depmap/{crispr,expr}_mapped.npz, data/depmap/prep.json
"""
import hashlib, json, os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
# DepMap's downloaded files: data/external/ here, or the folder named by DEPMAP_RAW.
EXT = Path(os.environ.get("DEPMAP_RAW", ROOT / "data" / "external"))
FILES = {"crispr": "CRISPRGeneEffect.csv", "expr": "OmicsExpressionProteinCodingGenesTPMLogp1.csv"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    team = np.loadtxt(ROOT / "data" / "team_protein_index.txt", dtype=np.int64)
    mp = pd.read_csv(ROOT / "data" / "protein_index_to_id.csv", dtype={"id": str})
    mp = mp[mp["index"].isin(team) & (mp.source == "NCBI")]
    assert mp["index"].is_unique and len(mp) == len(team), (len(mp), len(team))
    idx_of = dict(zip(mp.id.astype(int), mp["index"].astype(int)))
    out = ROOT / "data" / "depmap"
    out.mkdir(parents=True, exist_ok=True)
    info, covered = {}, {}
    for name, fname in FILES.items():
        path = EXT / fname
        df = pd.read_csv(path, index_col=0)
        ent = df.columns.str.extract(r"\((\d+)\)\s*$")[0]
        ent = pd.to_numeric(ent, errors="coerce")
        pidx = ent.map(idx_of)
        keep = pidx.notna().to_numpy()
        kept = pidx[keep].astype(int)
        dup_entrez = int(ent[ent.notna()].duplicated().sum())
        dup_protein = int(kept.duplicated().sum())
        assert dup_protein == 0, f"{name}: a protein maps to more than one column"
        X = df.loc[:, keep].to_numpy(np.float32)
        npz = out / f"{name}_mapped.npz"
        np.savez(npz, X=X, protein_index=kept.to_numpy(np.int64), models=df.index.to_numpy(str))
        covered[name] = set(kept.tolist())
        info[name] = {"file": fname, "sha256": sha256(path), "bytes": path.stat().st_size, "release": "26Q3 (as stated by the user)",
                      "models": int(df.shape[0]), "gene_columns": int(df.shape[1]),
                      "columns_without_entrez": int(ent.isna().sum()), "entrez_ids_in_more_than_one_column": dup_entrez,
                      "columns_mapped_to_team_proteins": int(keep.sum()), "team_proteins_covered": len(covered[name]),
                      "missing_value_share": float(np.isnan(X).mean()), "mapped_npz": npz.name, "mapped_npz_sha256": sha256(npz)}
        print(name, {k: v for k, v in info[name].items() if k != "sha256"}, flush=True)
        del df, X
    info["team_proteins"] = int(len(team))
    info["covered_by_both"] = len(covered["crispr"] & covered["expr"])
    info["covered_by_either"] = len(covered["crispr"] | covered["expr"])
    (out / "prep.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: info[k] for k in ("team_proteins", "covered_by_both", "covered_by_either")}))


if __name__ == "__main__":
    main()
