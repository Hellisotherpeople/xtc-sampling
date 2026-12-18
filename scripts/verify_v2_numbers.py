#!/usr/bin/env python3
"""Verify every headline and table number in the XTC V2 paper against raw JSON summaries.

Exits 0 if all checks pass, 1 otherwise.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "summaries"
TEX = ROOT / "paper" / "main.tex"


def load(rel: str) -> dict:
    return json.loads((DATA / rel).read_text())


def main() -> int:
    checks: list[tuple[str, bool, str]] = []

    def expect(name: str, expected: float, actual: float, tol: float = 0.0015) -> None:
        ok = abs(expected - actual) <= tol
        checks.append((name, ok, f"expected={expected}, actual={actual:.4f}"))

    # 1. Cross-model table (4 checkpoints across 3 families)
    cm_specs = [
        ("Gemma3-12B-q6", "creative_eval_12b_q6/condition_summary.json", "xtc_p075_t005", 0.704, 0.784, 11.4, 0.047, 0.025, -47.0),
        ("DeepSeek-14B-q6", "creative_eval_deepseek14b_q6/condition_summary.json", "xtc_p075_t005", 0.672, 0.768, 14.3, 0.027, 0.016, -39.4),
        ("Gemma3-27B-q4", "creative_eval_27b_q4/condition_summary.json", "xtc_strong", 0.609, 0.689, 13.1, 0.082, 0.049, -40.5),
        ("Llama33-70B-q4", "creative_eval_70b_q4/condition_summary.json", "xtc_strong", 0.568, 0.653, 15.1, 0.040, 0.029, -27.3),
    ]
    for lbl, rel, cond, d2b_e, d2x_e, d2p_e, rtb_e, rtx_e, rtp_e in cm_specs:
        s = load(rel)
        d2b = s["baseline"]["distinct_2"]["mean"]
        d2x = s[cond]["distinct_2"]["mean"]
        rtb = s["baseline"]["repeat_trigram_rate"]["mean"]
        rtx = s[cond]["repeat_trigram_rate"]["mean"]
        expect(f"tab:crossmodel {lbl} D2 base", d2b_e, d2b, 0.001)
        expect(f"tab:crossmodel {lbl} D2 xtc", d2x_e, d2x, 0.001)
        expect(f"tab:crossmodel {lbl} D2 %", d2p_e, (d2x - d2b) / d2b * 100.0, 0.15)
        expect(f"tab:crossmodel {lbl} RT base", rtb_e, rtb, 0.001)
        expect(f"tab:crossmodel {lbl} RT xtc", rtx_e, rtx, 0.001)
        expect(f"tab:crossmodel {lbl} RT %", rtp_e, (rtx - rtb) / rtb * 100.0, 0.2)

    # 2. Strong-baseline composition headline (+35.1% D2, -71.5% RT vs T=1.0 baseline)
    sb = load("strong_baselines_27b_q4/condition_summary.json")
    expect("strong_baselines D2 base", 0.623, sb["baseline"]["distinct_2"]["mean"], 0.001)
    expect("strong_baselines D2 T1.3+XTC", 0.841, sb["temp_130_xtc_p075_t005"]["distinct_2"]["mean"], 0.001)
    expect("strong_baselines D2 %", 35.1, (sb["temp_130_xtc_p075_t005"]["distinct_2"]["mean"] / sb["baseline"]["distinct_2"]["mean"] - 1) * 100, 0.15)
    expect("strong_baselines RT %", -71.5, (sb["temp_130_xtc_p075_t005"]["repeat_trigram_rate"]["mean"] / sb["baseline"]["repeat_trigram_rate"]["mean"] - 1) * 100, 0.2)

    # 3. Min-p composition table (20260401_160130)
    mp = load("minp_composition_27b_q4/condition_summary.json")
    for cond, d2e, sb4e, rte, gze in [
        ("baseline", 0.656, 0.225, 0.085, 2.40),
        ("minp_005", 0.594, 0.291, 0.116, 2.58),
        ("minp_005_xtc_strong", 0.668, 0.229, 0.069, 2.39),
        ("minp_010", 0.551, 0.312, 0.144, 2.75),
        ("minp_010_xtc_strong", 0.629, 0.315, 0.066, 2.49),
        ("xtc_medium", 0.700, 0.194, 0.066, 2.29),
    ]:
        expect(f"tab:minp {cond} D2", d2e, mp[cond]["distinct_2"]["mean"], 0.001)
        expect(f"tab:minp {cond} SB4", sb4e, mp[cond]["self_bleu_4"]["mean"], 0.001)
        expect(f"tab:minp {cond} RT", rte, mp[cond]["repeat_trigram_rate"]["mean"], 0.001)
        expect(f"tab:minp {cond} gzip", gze, mp[cond]["compression_gzip"]["mean"], 0.01)

    # 4. Extended 10-metric table (single run: 20260326_202839)
    ex = load("metric_expansion_27b_q4/condition_summary.json")
    expect("tab:extended base D2", 0.625, ex["baseline"]["distinct_2"]["mean"], 0.001)
    expect("tab:extended T1.3+XTC D2", 0.858, ex["temp_130_xtc_p075_t005"]["distinct_2"]["mean"], 0.001)
    expect("tab:extended base gzip", 2.49, ex["baseline"]["compression_gzip"]["mean"], 0.01)
    expect("tab:extended T1.3+XTC gzip", 1.95, ex["temp_130_xtc_p075_t005"]["compression_gzip"]["mean"], 0.01)

    # 5. Exact unaltered Opus 4.7 27B q4 paired deltas & n
    op27 = load("creative_eval_27b_q4/llm_judge_summary_anthropic_claude-opus-4-7_20260418_203521.json")
    pd27 = op27["paired_deltas_vs_baseline"]
    expect("Opus 27B xtc_strong n", 22, pd27["xtc_strong"]["overall"]["n"], 0)
    expect("Opus 27B xtc_medium n", 20, pd27["xtc_medium"]["overall"]["n"], 0)
    expect("Opus 27B top_p_095 n", 19, pd27["top_p_095"]["overall"]["n"], 0)
    expect("Opus 27B xtc_strong repetition", 0.45, pd27["xtc_strong"]["repetition"]["delta"], 0.01)
    expect("Opus 27B xtc_strong coherence", -0.27, pd27["xtc_strong"]["coherence"]["delta"], 0.01)
    expect("Opus 27B xtc_strong fluency", -0.14, pd27["xtc_strong"]["fluency"]["delta"], 0.01)
    expect("Opus 27B xtc_strong overall", -0.09, pd27["xtc_strong"]["overall"]["delta"], 0.01)

    # 6. Opus 4.7 70B q4 paired deltas
    op70 = load("creative_eval_70b_q4/llm_judge_summary_anthropic_claude-opus-4-7_20260419_120942.json")
    pd70 = op70["paired_deltas_vs_baseline"]
    expect("Opus 70B xtc_strong creativity", 0.38, pd70["xtc_strong"]["creativity"]["delta"], 0.01)
    expect("Opus 70B xtc_strong lexical", 0.21, pd70["xtc_strong"]["lexical"]["delta"], 0.01)
    expect("Opus 70B xtc_strong overall", 0.04, pd70["xtc_strong"]["overall"]["delta"], 0.01)

    # 7. Capability benchmarks (Llama 3.1 8B Instruct F16)
    cap_expected = {
        "truthfulqa": {"baseline": 51.7, "xtc_light": 51.5, "xtc_medium": 51.8, "xtc_strong": 47.2, "temp_1.15": 51.4},
        "mmlu": {"baseline": 63.8, "xtc_light": 63.9, "xtc_medium": 63.4, "xtc_strong": 52.1, "temp_1.15": 63.3},
        "trivia": {"baseline": 66.4, "xtc_light": 66.4, "xtc_medium": 66.0, "xtc_strong": 59.4, "temp_1.15": 64.2},
        "gsm8k": {"baseline": 81.5, "xtc_light": 74.3, "xtc_medium": 70.0, "xtc_strong": 36.8, "temp_1.15": 71.5},
        "humaneval": {"baseline": 57.1, "xtc_light": 55.3, "xtc_medium": 49.5, "xtc_strong": 37.2, "temp_1.15": 51.6},
    }
    for task, row in cap_expected.items():
        d = load(f"capability_llama31_8b_f16/{task}_summary.json")
        for cond, val in row.items():
            expect(f"tab:capability {task} {cond}", val, d["conditions"][cond]["acc"] * 100.0, 0.1)

    # 8. LaTeX hygiene checks (zero banned terms, 100% figure reference match)
    tex_text = TEX.read_text()
    banned = [
        r"Mechanical Turk", r"\bAMT\b", r"gpt-4o", r"GPT-4o", r"IFEval",
        r"Sam Peach", r"redacted for anonymity", r"openai20b",
        r"monotone in parameter count", r"monotone increasing",
        r"max\\_tokens\}=8192", r"Eta sampling", r"Min-\$p\$ \+ \\xtc\{\}.*0\.695",
    ]
    for pat in banned:
        found = re.search(pat, tex_text)
        checks.append((f"banned pattern `{pat}` absent", found is None, "FOUND" if found else "absent"))

    referenced = set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex_text))
    on_disk = {p.name for p in (ROOT / "paper" / "figures").glob("*.pdf")}
    checks.append(("all referenced PDFs exist", referenced <= on_disk, f"missing={referenced - on_disk}"))
    checks.append(("zero unreferenced PDFs in figures/", on_disk <= referenced, f"extra={on_disk - referenced}"))

    failed = [c for c in checks if not c[1]]
    print(f"Ran {len(checks)} verification checks: {len(checks) - len(failed)} passed, {len(failed)} failed.")
    for name, ok, msg in failed:
        print(f"  FAIL: {name} ({msg})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
