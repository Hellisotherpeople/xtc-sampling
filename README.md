# XTC Sampling (`xtc_lab`)

Official evaluation harness, verified summary data, figure-generation scripts, and manuscript source for:

> **XTC: Head-Aware Sampling by Excluding Top Choices**
> Philipp Emanuel Weidmann\*, Allen G. Roush\*, Judah Goldfeder, Sanjay Basu, Ravid Shwartz-Ziv
> arXiv:2608.22758

## Repository Layout

| Path | Description |
| --- | --- |
| `src/xtc_lab/` | Experiment harness (`runner.py`, `custom_sampling.py`, `metrics.py`, `stats.py`, `llm_judge.py`, `llm_judge_agree.py`, `api.py`, `config.py`, `cli.py`). |
| `configs/` | YAML experiment configurations covering creative sweeps, sampler composition, $3\times 3$ factorials, design ablations, long-form repetition, and cross-model runs. |
| `prompt_suites/` | Creative, repetition, quality-retention, code-exactness, and prompt-difficulty YAML prompt suites. |
| `data/summaries/` | Verified JSON summaries from all runs reported in the v2 manuscript (creative cross-model checkpoints, strong baselines, min-$p$ composition, 10-metric expansion, design ablations, 3-judge LLM summaries and agreement, and unquantized Llama 3.1 8B F16 capability benchmarks + step diagnostics). |
| `scripts/generate_v2_figures.py` | Fully data-driven figure generator reading directly from `data/summaries/` to build `fig_judge_27b.pdf`, `fig_judge_70b.pdf`, `fig_capability_benchmarks.pdf`, and `fig_scaling.pdf`. |
| `scripts/verify_v2_numbers.py` | Automated verification suite checking every headline and table number in `paper/main.tex` against `data/summaries/`. |
| `paper/` | Verified v2 LaTeX manuscript (`main.tex`, `refs.bib`, `neurips_2026.sty`, `checklist.tex`, and `figures/`). |

## Reproducing Figures and Verification

```bash
pip install -r requirements.txt

# 1. Regenerate the data-driven v2 figures directly from data/summaries/
python scripts/generate_v2_figures.py

# 2. Verify all manuscript tables and headline numbers against raw JSON summaries
python scripts/verify_v2_numbers.py

# 3. Compile the manuscript (requires tectonic or pdflatex + bibtex)
cd paper && tectonic main.tex
```

## Running New Experiments

Install `xtc_lab` in editable mode and point it at an OpenAI-compatible or `text-generation-webui` endpoint:

```bash
pip install -e .
python -m xtc_lab run --config configs/creative_eval_report.yaml
```

## Citation

```bibtex
@misc{weidmann2026xtc,
  title={XTC: Head-Aware Sampling by Excluding Top Choices},
  author={Philipp Emanuel Weidmann and Allen G. Roush and Judah Goldfeder and Sanjay Basu and Ravid Shwartz-Ziv},
  year={2026},
  eprint={2608.22758},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2608.22758}
}
```

## License

MIT License. See [LICENSE](LICENSE).
