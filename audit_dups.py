"""Duplicate-query audit of every earlier combiner result (AUDIT_DUPLICATES.md).

Every combiner script fits on, and scores, entries of one query table, so a duplicated query shows up as a repeated
(arm, seed, condition, pathway, draw) key in its saved per-query rows. Parity part 1 fits on separately built nested rows,
which are checked directly. The row caches the tables were built from are checked too.

    python3 audit_dups.py   ->  out/audit/audit.json
"""
import json, pickle

import pandas as pd

import qf as Q
import parity1

OUT = Q.OUT.parent / "audit"
KEY = ["seed", "condition", "path", "draw"]
SAVED = {
    "amendment 3 (size-matched screen)": ("out/overlap/rows_size_matched_posthoc.csv", "src"),
    "amendment 3 (combiner arms)": ("out/overlap/rows_combiner_posthoc.csv", "arm"),
    "parity part 1 (gate: rules-only combiner)": ("out/parity/gate_rows.csv", None),
    "parity part 1 (arm A: qf_sum_40 + rules)": ("out/parity/arm_a_rows.csv", "arm"),
    "parity part 2 (system + qf_sum_40)": ("out/overlap/rows_parity2.csv", "arm"),
    "names on the ~115 lists": ("out/overlap/rows_names.csv", "arm"),
    "names on the 256 lists (as recorded)": ("out/names256/rows.csv", "arm"),
    "systematic screen (screen rows)": ("out/systematic/screen_rows.csv", ["score", "version"]),
    "systematic screen (combiner controls)": ("out/systematic/combiner_rows.csv", "arm"),
}


def saved_rows(path, by):
    d = pd.read_csv(path)
    if "condition" not in d:
        d["condition"] = "hard"
    by = [] if by is None else [by] if isinstance(by, str) else by
    c = d.groupby(by + KEY).size()
    per = d.drop_duplicates(by + KEY).groupby(by + ["seed", "condition"]).size()
    return {"rows": int(len(d)), "unique_keys": int(len(c)), "max_copies": int(c.max()),
            "queries_per_seed_and_condition": sorted({int(x) for x in per.values})}


def main():
    res = {"saved_outputs": {name: saved_rows(p, by) for name, (p, by) in SAVED.items()}}
    caches = {}
    for k in range(5):  # the ~115-row caches behind amendment 3, parity part 2, the ~115 names arms and the screens
        rows = Q.load_rows(k)
        for part, rs in rows.items():
            keys = pd.Series([(r["path"], r["draw"]) for r in rs])
            caches[f"fold{k}|{part}"] = {"rows": len(rs), "duplicated": int(keys.duplicated().sum())}
        del rows
    res["row_caches_115"] = caches
    nested = {}
    for outer in range(5):  # parity part 1: the nested training rows each outer fold's combiner was fitted on
        inner = parity1.inner_records(outer)
        tests = parity1.load((outer,))
        keys = pd.Series([(r["path"], r["draw"]) for r in inner])
        nested[f"outer{outer}"] = {"inner_training_rows": len(inner), "inner_duplicated": int(keys.duplicated().sum()),
                                   **{f"test_{c}_duplicated": int(pd.Series([(r["path"], r["draw"]) for r in tests[c]]).duplicated().sum())
                                      for c in tests}}
    res["parity1_nested_rows"] = nested
    with open(Q.OUT.parent / "names256" / "qrows.pkl", "rb") as f:
        q, _ = pickle.load(f)
    c = pd.Series([(r["condition"], r["seed"], r["path"], r["draw"]) for r in q]).value_counts()
    res["names256_cache"] = {"rows": len(q), "unique": int(len(c)), "max_copies": int(c.max())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["saved_outputs"], indent=1))
    print("row caches: duplicated rows in total", sum(v["duplicated"] for v in caches.values()), "of", sum(v["rows"] for v in caches.values()))
    print("parity1 nested:", json.dumps(nested))
    print("names256 cache:", res["names256_cache"])


if __name__ == "__main__":
    main()
