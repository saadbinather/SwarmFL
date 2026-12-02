# ICCII 2026 camera-ready Adult table

The following values are recovered read-only from the preserved
`research/results/phase4-adult-robustness/full/` artifacts. The exact published
BCE, consultation, and objective values reproduce. The aggregate contains seeds
123 and 2025; the preserved seed-42 pilot uses a different protocol/result set
and is not silently combined here.

| Policy | BCE | Accuracy | Calls/case | $J$ |
|---|---:|---:|---:|---:|
| STOP | 0.4531 | 0.7917 | 0.0000 | 0.4531 |
| Fixed | 0.4221 | 0.8070 | 1.0000 | 0.4421 |
| Random | 0.4181 | 0.8085 | 1.0000 | 0.4381 |
| Confidence | 0.4487 | 0.8023 | 0.0773 | 0.4503 |

Source: `research/results/phase4-adult-robustness/full/report.json`.
No frozen test data were accessed and no experiments were rerun.
