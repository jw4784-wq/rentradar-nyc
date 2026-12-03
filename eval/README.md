# AI report evaluation

Three versions of the report generator, 50 reports each, for the same 50 buildings
(25 with heat-risk percentile >= 0.9, 25 below; `random_state=1`).

| Version | Change | Correct | Partly | Wrong | Unsupported claim |
| --- | --- | --- | --- | --- | --- |
| v1 | qwen2.5:3b, first facts-only prompt | 25 | 21 | 4 | 50% |
| v2 | qwen2.5:7b, stricter rules | 18 | 31 | 1 | 46% |
| v3 | same as v2, reworded input facts | 28 | 22 | 0 | 28% |

Columns in `llm_eval_50_v*_rated.csv`:

- `facts`: the exact facts the model was given; `report`: what it wrote.
- `rating`: correct / partly / wrong, judged against `facts`.
- `invented_info`: 1 if the report contains any number, comparison or claim not in `facts`.
- `error_type`, `notes`: the main error and a short explanation.

How the ratings were produced is described in Section 7 of the project report.
