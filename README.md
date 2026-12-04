<p align="center">
  <img src="assets/atra-llm-lab-white-v2.png" alt="Atra LLM Lab" width="480">
</p>

<p align="center">
  <a href="https://huggingface.co/Atra-LLMlab">Hugging Face</a> |
  <a href="models/README.md">Models</a> |
  <a href="runs/README.md">Research</a> |
  <a href="docs/measurement.md">Evaluation</a>
</p>

# Atra LLM Lab

**How much computation does a correct decision require?**

Atra LLM Lab studies language models for reliable, structured decision-making. Our goal is to reduce the end-to-end compute cost of a correct decision without sacrificing decision quality.

We focus on model adaptation and inference for tasks in which an incorrect decision matters more than a fluent response.

## Models

| Model family | Research focus | Status |
|---|---|---|
| [Kinet](models/kinet/README.md) | System 1 models for efficient, evidence-grounded decisions | Research in progress |

Model weights and adapters are not distributed in this repository. See each model family's documentation for its release status.

## Research

- **Formation:** determine whether incoming evidence represents new work, relates to existing work, or changes its state.
- **Personal decisions:** determine whether an action is required, completed, or unresolved.
- **Inference efficiency:** measure total computational cost per correct decision, rather than token throughput alone.

### Selected research

Our exploratory d1-3B adaptation experiments investigate the quality–cost trade-off in structured decisions. The records include both promising and rejected approaches.

| Research record | Finding |
|---|---|
| [s85](runs/d1-3b/s85.md) | Improved decision accuracy on a synthetic evaluation; Formation latency increased. |
| [ja / v3](runs/d1-3b/v3.md) | Language adaptation did not satisfy the decision-quality gates. |
| [pseed1](runs/d1-3b/pseed1.md) | Seed sensitivity limits the strength of single-run comparisons. |

These findings are documented as locally verified in the experiment records. They are not evidence of production performance or superiority over an independently evaluated Jev baseline. See the [experiment index](runs/index.csv) for verification status and the [measurement protocol](docs/measurement.md) for evaluation conditions.

## Resources

| Resource | Purpose |
|---|---|
| [Models](models/README.md) | Model families and release status |
| [Research records](runs/README.md) | Experiments, outcomes and limitations |
| [Evaluation protocol](docs/measurement.md) | Quality, latency and compute-cost measurement |
| [Publication and adoption policy](docs/adoption.md) | Research release and production adoption boundaries |
| [Repository guide](docs/repository.md) | Repository structure and operating conventions |

## Related projects

- [Atra WorkUnit OS](https://github.com/haya10hikawa-hub/Atra-workunitOS) — product and decision contracts.
- [LLM GPU Tuning](https://github.com/haya10hikawa-hub/llm-gpu-tuning) — general GPU and inference optimization.

## License

See [LICENSE](LICENSE) for repository licensing. Third-party models, datasets and derived artifacts retain their applicable terms. Research publication and production adoption are separate decisions; see our [policy](docs/adoption.md).

For questions or feedback about public research, use [GitHub Issues](https://github.com/haya10hikawa-hub/Atra-llmLab/issues).
