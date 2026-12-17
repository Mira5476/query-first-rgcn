"""Paths used by the query-first experiments.

Each path has a default that works inside the team repository. To use another
location, set the environment variable named beside it.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# TEAM_ROOT: the team's package (pathway_completion), its graph and its recorded results.
# Default: the unchanged copy bundled in team_package/; otherwise the team repository's folder beside this one.
_BUNDLED = HERE / "team_package" / "primekg-pathway-completion"
TEAM_ROOT = Path(os.environ.get("TEAM_ROOT", _BUNDLED if _BUNDLED.exists() else HERE.parent / "primekg-pathway-completion"))
# QF_DATA: small inputs (included) and large inputs (not included; see README, "Large inputs").
DATA = Path(os.environ.get("QF_DATA", HERE / "data"))
# SAPBERT_DIR: SapBERT name embeddings (cls_raw.npy, node_ids.json); only the name arms use them.
SAPBERT_DIR = Path(os.environ.get("SAPBERT_DIR", DATA / "sapbert"))
# HPO_OBO: Human Phenotype Ontology file; only systematic.py uses it.
HPO_OBO = Path(os.environ.get("HPO_OBO", DATA / "hpo" / "hp.obo"))

# The scripts import the team's package as `pathway_completion`.
if str(TEAM_ROOT) not in sys.path:
    sys.path.insert(0, str(TEAM_ROOT))
