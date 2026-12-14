"""Insert observed, complete registered results into the English LaTeX report."""
import argparse
import json
from pathlib import Path

import numpy as np

NAMES = {"sft": "SFT", "ppo": "PPO", "calibration": "PPO + Brier",
         "risk": "PPO + risk", "full": "PPO + both"}


def table(headers, rows, caption, label):
    return "\n".join([r"\begin{table}[htbp]\centering\small",
                       r"\begin{adjustbox}{max width=\linewidth}",
                       "\\begin{tabular}{" + "l" + "r" * (len(headers) - 1) + "}",
                       r"\toprule", " & ".join(headers) + r" \\", r"\midrule",
                       *[" & ".join(map(str, row)) + r" \\" for row in rows],
                       r"\bottomrule\end{tabular}\end{adjustbox}", "\\caption{" + caption + "}",
                       "\\label{" + label + "}", r"\end{table}", ""])


def meanstd(mean, std, percent=False):
    scale = 100 if percent else 1
    places = 2 if percent else 4
    return f"${mean * scale:.{places}f} \\pm {std * scale:.{places}f}$"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("--report-dir", default="report")
    parser.add_argument("--data-dir", default="data/extended")
    args = parser.parse_args()
    root, report = Path(args.run_dir), Path(args.report_dir)
    summary = json.loads((root / "analysis/summary.json").read_text())
    rows, seeds = summary["rows"], summary["config"]["experiment_seeds"]
    if len(seeds) < 3:
        raise ValueError("The extended report requires three complete training seeds")
    selected = {(r["split"], r["method"], r["size"]): r for r in rows}
    full, ppo = selected["test", "full", "all"], selected["test", "ppo", "all"]
    effect = summary["paired_effects"]["test"]["full_minus_ppo"]["success_rate"]
    lo, hi = effect["ci95"]
    macros = [
        "\\newcommand{\\MainSummary}{The combined policy reaches " +
        f"{100*full['success_rate_mean']:.2f}\\% ID success, compared with " +
        f"{100*ppo['success_rate_mean']:.2f}\\% for PPO. The paired difference is " +
        f"{100*effect['difference']:+.2f} percentage points (95\\% interval " +
        f"[{100*lo:+.2f}, {100*hi:+.2f}])." + "}",
    ]
    (report / "generated_results.tex").write_text("\n".join(macros) + "\n")
    provenance = json.loads((Path(args.data_dir) / "provenance.json").read_text())
    (report / "generated_data_table.tex").write_text(table(
        ["Official split", "Retained states", "Canonical map groups"],
        [[split, provenance["statistics"][split]["rows"], provenance["statistics"][split]["maps"]]
         for split in ("train", "dev", "calibration", "test", "ood")],
        "Retained original public records before training-only position augmentation.", "tab:data"))
    main_rows = []
    for split in ("test", "ood"):
        for method in NAMES:
            r = selected[split, method, "all"]
            main_rows.append([split.upper(), NAMES[method],
                              meanstd(r["success_rate_mean"], r["success_rate_std"], True),
                              meanstd(r["collision_rate_mean"], r["collision_rate_std"], True),
                              meanstd(r["spl_mean"], r["spl_std"]),
                              meanstd(r["noul_brier_mean"], r["noul_brier_std"])])
    (report / "generated_main_table.tex").write_text(table(
        ["Split", "Method", "Success (\\%)", "Collision (\\%)", "SPL", "Noul Brier"],
        main_rows, "Main results: mean and sample standard deviation across three training seeds. "
        "Percent columns are in percentage units; other metrics are unitless.", "tab:main"))
    effect_rows = []
    for method in ("calibration", "risk", "full"):
        e = summary["paired_effects"]["test"][method + "_minus_ppo"]["success_rate"]
        effect_rows.append([NAMES[method] + " minus PPO", f"{100*e['difference']:+.2f}",
                            f"[{100*e['ci95'][0]:+.2f}, {100*e['ci95'][1]:+.2f}]"])
    interaction = summary["paired_effects"]["test"]["factorial_interaction"]
    effects = table(["Contrast", "Success difference (pp)", "Paired 95\\% interval"],
                    effect_rows, "Paired hierarchical bootstrap effects for ID success.", "tab:effects")
    effects += (f"The success-rate factorial interaction (both minus Brier minus risk plus PPO) is "
                f"{100*interaction['difference']:+.2f} percentage points, with interval "
                f"[{100*interaction['ci95'][0]:+.2f}, {100*interaction['ci95'][1]:+.2f}]. "
                "The interval spans both positive and negative interactions.\n")
    (report / "generated_effects.tex").write_text(effects)
    public_rows = []
    for method in NAMES:
        cells = []
        for size in ("4", "8", "16"):
            values = [json.loads((root / f"seed_{s}/eval_{method}/metrics.json").read_text())
                      ["public_episodes_by_size"][size]["success_rate"] for s in seeds]
            cells.append(meanstd(float(np.mean(values)), float(np.std(values, ddof=1)), True))
        public_rows.append([NAMES[method], *cells])
    (report / "generated_public_table.tex").write_text(table(
        ["Method", "Public 4x4 (\\%)", "Public 8x8 (\\%)", "Public 16x16 (\\%)"],
        public_rows, "Closed-loop success on held-out public starts, kept separate from generated maps.",
        "tab:public"))
    failure_rows = []
    for method in NAMES:
        f = summary["failure_categories"]["test"][method]
        failure_rows.append([NAMES[method], f["success"], f["budget_infeasible"],
                             f["collision_dominated"], f["oscillation"], f["other_timeout"]])
    (report / "generated_failures.tex").write_text(table(
        ["Method", "Success", "Infeasible", "Collision", "Cycle", "Other timeout"],
        failure_rows, "Descriptive ID failure categories summed over three seeds and 192 cases per seed. "
        "Each episode is assigned to one category.", "tab:failures"))
    ablation_rows = []
    for mode in ("default", "no_memory", "no_risk", "no_memory_no_risk"):
        metrics = []
        for seed in seeds:
            path = (root / f"seed_{seed}/eval_full/metrics.json" if mode == "default" else
                    root / f"seed_{seed}/diagnostics/{mode}/metrics.json")
            metrics.append(json.loads(path.read_text())["generated_episodes"])
        ablation_rows.append([mode.replace("_", " "),
                             meanstd(float(np.mean([r["success_rate"] for r in metrics])),
                                     float(np.std([r["success_rate"] for r in metrics], ddof=1)), True),
                             meanstd(float(np.mean([r["collision_rate"] for r in metrics])),
                                     float(np.std([r["collision_rate"] for r in metrics], ddof=1)), True)])
    ablation = table(["Inference mode", "Success (\\%)", "Collision (\\%)"], ablation_rows,
                     "Mechanism removal at inference with fixed full-policy checkpoints.", "tab:memory")
    ablation += ("Removing memory zeros both visit/attempt input tokens and the visit logit penalty. "
                 "Removing risk disables the predicted-risk logit adjustment and mask. The resulting "
                 "scores measure how the trained policy responds to removing each component.\n\n")
    control = json.loads((root / "initialization_control/test/metrics.json").read_text())["generated_episodes"]
    transfer = json.loads((root / "seed_17/eval_sft/metrics.json").read_text())["generated_episodes"]
    ablation += (f"A separate seed-17 initialization control gives {100*control['success_rate']:.2f}\\% "
                 f"SFT success from random initialization versus {100*transfer['success_rate']:.2f}\\% "
                 "with official transfer under the same architecture, dataset, balanced sampler and SFT "
                 "budget. The protocols use different random draws for the structured embeddings, "
                 "so this one-seed comparison measures the initialization procedures as a whole.\n")
    (report / "generated_ablation.tex").write_text(ablation)
    latency_rows = []
    for device in ("cpu", "cuda"):
        item = json.loads((root / "analysis" / f"latency_{device}.json").read_text())
        latency_rows.append([device.upper(), item["batch_size"], f"{item['mean_batch_ms']:.2f}",
                             f"{item['p95_batch_ms']:.2f}", f"{item['amortized_ms_per_decision']:.3f}"])
    latency = table(["Device", "Batch", "Mean batch ms", "95th pct. ms", "Amortized ms/item"],
                    latency_rows, "Resident FP32 forward and behavior-distribution timing for 38 tokens. "
                    "CUDA is a Tesla V100S-PCIE-32GB. Tokenization, environment steps and model loading are excluded.",
                    "tab:latency")
    latency += ("The amortized time per item is the mean batch time divided by 32. "
                "Both devices were measured on the same shared workstation.\n")
    (report / "generated_latency.tex").write_text(latency)
    print(report)


if __name__ == "__main__":
    main()
