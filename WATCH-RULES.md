# Model Watch rules (proposed)

Status: proposed. The baseline in data/model_watch_baseline.csv is from Dec 16, 2026 only. No second check has been run,
so nothing here has been exercised yet.

## Tiers
| Tier | What | Proposed check | Trigger | Action |
|---|---|---|---|---|
| 1 | HF revision of each repo | Weekly | Revision differs from baseline | Re-open the commit page; update registry and evidence revisions; re-run reproduce.py (Qwen) and validate.py; log in the issue if a published number changed |
| 1 | File manifest: shard count, repo size, index total_size | Weekly | Any value differs | Update ledger rows and the shard diff; re-run validate.py |
| 2 | config.json headline fields | On any revision change | Any listed field differs | Update E-010, E-011, E-019 or E-022; note the commit |
| 2 | LICENSE file presence | On any revision change | File added, removed or changed | Record it; read the text only if a reader needs a decision from it |
| 3 | Model card and official doc statements (compatibility list, tokenizer requirement, API served-by, GLM-5.4 docs) | Monthly | Wording or list differs | Update the evidence row; check drafts for affected sentences |
| 3 | zai-org/GLM-5.4 on Hugging Face search | Monthly | Any result appears | Record revision and date; change the GLM verdict text before the next issue |
| 3 | Official explanation of DeepSeek 552B vs 763B | Monthly | An official note appears | Update E-018; the arithmetic is already settled by E-029, so record only what the note adds |
| 3 | API prices | Not tracked | n/a | Not verified on Dec 16; verify at the time of any citation |

## Rules
- Every check records date, revision and source in evidence.csv before any draft changes.
- A change that makes a published sentence wrong is a correction: add a row to corrections.md and fix the issue.
- A value the editor could not read stays Unknown. It is never filled from memory.
- Community runtime reports follow the template in the state machine of the newsletter pack and are labeled as community-reported.
