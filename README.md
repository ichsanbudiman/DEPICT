# DEPICT
DEPICT: DEsign Pattern Detection from Code Topology

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then edit the paths in .env
```

`.env` holds machine-specific paths (`SGR_ROOT`, `JAVA_PROJECTS`, `GRAPH_DPD_SRC`, `GRAPH_DPD_SSH`) and is not committed.

## Running the pipeline

The pipeline runs as two SLURM batch jobs, executed in order:

| Job script | Step |
|---|---|
| `script/job_extract_sgr.sh` | Extract SGRs for the active gold projects | 
| `script/job_from_sgr.sh` | Convert SGRs into `graph.json` files |

The conversion job uses the following settings (set at the top of `script/job_from_sgr.sh`):

| Parameter | Value | Meaning |
|---|---|---|
| `HOPS` | `1` | Type-hop radius from each gold type (members share their type's hop) |
| `NEIGH` | `v2` | Neighbourhood: `v2` is the collaboration neighbourhood used in the paper. `v1` is the original keep-set |
| `JAVA_TEXT` | `0` | `1` reads snippet text from `JAVA_PROJECTS` when `metadata.yaml` has no sources |

## Classifier

`classifier/` is the reported six-class GINE detector. It reads a v5 graph tree. The leave-project-out split is `folds/lpo_10fold`. Submit with `classifier/run.sh`.
