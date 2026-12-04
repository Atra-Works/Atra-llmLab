<p align="center">
  <img src="../../assets/kinet-white-v2.png" alt="Kinet — System 1 Model Family" width="480">
</p>

<p align="center">
  <a href="../../README.md">Atra LLM Lab</a> |
  <a href="https://huggingface.co/Atra-LLMlab">Hugging Face</a> |
  <a href="../../runs/README.md">Research</a> |
  <a href="../../docs/measurement.md">Evaluation</a>
</p>

# Kinet

Kinet is Atra LLM Lab's System 1 model family, a research direction for fast, compute-efficient structured decisions.

The objective is not simply to generate tokens faster, but to reduce the computation needed to make a correct decision while maintaining evidence consistency and controlling consequential errors.

## Research objectives

- Improve Formation and Personal decision quality through model adaptation.
- Reduce end-to-end compute cost and latency under explicit quality constraints.
- Evaluate robustness across input variations and training seeds.
- Preserve abstention when the available evidence is insufficient.

## Related experimental evidence

The following d1-3B experiments are exploratory research relevant to Kinet, not released Kinet checkpoints.

### Decision quality

| Metric | Base d1 | s85 |
|---|---:|---:|
| Formation accuracy | 22.0% | 85.2% |
| False merges (count) | 5 | 1 |
| Personal verdict accuracy | 64.1% | 76.9% |
| False DONE (count) | 2 | 0 |
| Missed REQUIRED (count) | 14 | 2 |

Source: [s85 experiment record](../../runs/d1-3b/s85.md), October 17, 2026. The record reports local verification of the test4 aggregate values against experimental artifacts. Labels are synthetic, not independent human gold. Raw artifacts are not distributed here, and this table does not establish real-world performance or superiority to Jev.

### Inference latency

| test4 p50 per decision | Base d1 | s85 |
|---|---:|---:|
| Formation | 199 ms | 253 ms |
| Personal | 137 ms | 137 ms |

The quality improvement did not reduce Formation latency in this experiment. A reduction in end-to-end cost per correct decision remains to be demonstrated.

### Limitations and negative results

- [s85](../../runs/d1-3b/s85.md): sensitivity to input order and unresolved statistical guarantees.
- [ja](../../runs/d1-3b/ja.md) and [v3](../../runs/d1-3b/v3.md): rejected candidates that failed decision-quality constraints.
- [pseed1](../../runs/d1-3b/pseed1.md): material variation across training seeds.

## Availability

Status: research in progress. No released Kinet checkpoint, supported inference API, or reproducible installation procedure is documented in this repository yet. Model specifications, usage instructions, license and model cards will be added for individually reviewed releases.

## Evaluation and publication

See the [measurement protocol](../../docs/measurement.md), [experiment index](../../runs/index.csv) and [publication policy](../../docs/adoption.md). Model release does not imply production adoption.
