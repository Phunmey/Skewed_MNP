"""
Generate the simulation predictive tables reported in the SMNP manuscript.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

g_dists = ("halfnormal", "exponential")
data = ("smnp", "mnp")
sample_sizes = (300, 500, 1000, 1500)

g_order = ["Half-normal", "Exponential"]
data_order = ["SMNP", "MNP"]


def test_col(metric, fit_name):
    return f"test_metrics__{metric}__{fit_name}"


def prediction_fit_names(data_regime):
    if data_regime not in {"smnp", "mnp"}:
        raise ValueError(f"Unknown data regime: {data_regime}")
    return f"smnp_on_{data_regime}", f"mnp_on_{data_regime}"


def resolve_sim_csv(sim_root, g_dist, N, arm="unconstrained", run_name=None):
    sim_root = Path(sim_root)

    candidates = [sim_root / g_dist / f"result_N_{N}_{arm}" / "aggregate" / "all_replicates.csv"]

    if run_name:
        candidates.insert(0, sim_root / run_name / g_dist / f"result_N_{N}_{arm}" / "aggregate" / "all_replicates.csv")

    for p in candidates:
        if p.exists():
            return p

    tried = "\n  ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not find simulation aggregate file for g={g_dist}, N={N}. Tried:\n  {tried}")


def numeric_pair(df, metric, data_regime):
    smnp_fit, mnp_fit = prediction_fit_names(data_regime)

    smnp_col = test_col(metric, smnp_fit)
    mnp_col = test_col(metric, mnp_fit)

    missing = [c for c in (smnp_col, mnp_col) if c not in df.columns]
    if missing:
        raise KeyError(
            f"Missing required prediction column(s): {missing}. Check that the file contains the non-_recov prediction fits.")

    return pd.DataFrame({"smnp": pd.to_numeric(df[smnp_col], errors="coerce"),
                         "mnp": pd.to_numeric(df[mnp_col], errors="coerce")}).dropna()


def summarize_delta(delta):
    d = pd.Series(delta, dtype=float).dropna()
    n = len(d)

    if n == 0:
        return {"n": 0, "mean": np.nan, "q2.5": np.nan, "q97.5": np.nan, "p_plus": np.nan}

    return {"n": n, "mean": float(d.mean()), "q2.5": float(d.quantile(0.025)), "q97.5": float(d.quantile(0.975)),
            "p_plus": float((d > 0).mean())}


def infer_sim_classes(df):
    pat = re.compile(r"^test_metrics__recall_class_(\d+)__smnp_on_(?:smnp|mnp)$")
    classes = set()

    for col in df.columns:
        m = pat.match(col)
        if m:
            classes.add(int(m.group(1)))

    return sorted(classes)


def tex_num(x, nd=4):
    if pd.isna(x):
        return "--"

    x = float(x)

    if abs(x) < 0.5 * 10 ** (-nd):
        x = 0.0

    return f"{x:.{nd}f}"


def build_table4(sim_cells):
    rows = []

    for G, N, df in sim_cells:
        for data_regime in data:
            brier = numeric_pair(df, "brier_score", data_regime)
            logscore = numeric_pair(df, "log_score", data_regime)

            d_brier = brier["mnp"] - brier["smnp"]
            d_log = logscore["mnp"] - logscore["smnp"]

            sb = summarize_delta(d_brier)
            sl = summarize_delta(d_log)

            rows.append({"G": G, "Data": data_regime.upper(), "N": N, "n_replicates": min(sb["n"], sl["n"]),
                         "1000_Delta_Brier": 1000.0 * sb["mean"], "Brier_Win": sb["p_plus"],
                         "1000_Delta_LogLoss": 1000.0 * sl["mean"], "LogLoss_Win": sl["p_plus"]})

    return pd.DataFrame(rows)


def build_table_b5(sim_cells):
    rows = []

    for G, N, df in sim_cells:
        for data_regime in data:
            for metric, label in [("accuracy", "Accuracy"), ("f1_macro", "F1 (Macro)")]:
                pair = numeric_pair(df, metric, data_regime)
                s = summarize_delta(pair["smnp"] - pair["mnp"])

                rows.append({"G": G, "Data": data_regime.upper(), "N": N, "Metric": label, "n_replicates": s["n"],
                             "Mean_Delta": s["mean"], "Q2.5": s["q2.5"], "Q97.5": s["q97.5"]})

    return pd.DataFrame(rows)


def build_table_b6(sim_cells):
    rows = []

    for G, N, df in sim_cells:
        classes = infer_sim_classes(df)

        if not classes:
            raise KeyError(f"No class-specific recall columns found for G={G}, N={N}.")

        for data_regime in data:
            smnp_fit, mnp_fit = prediction_fit_names(data_regime)

            for c in classes:
                metric = f"recall_class_{c}"
                smnp_col = test_col(metric, smnp_fit)
                mnp_col = test_col(metric, mnp_fit)

                if smnp_col not in df.columns or mnp_col not in df.columns:
                    continue

                pair = pd.DataFrame({"smnp": pd.to_numeric(df[smnp_col], errors="coerce"),
                                     "mnp": pd.to_numeric(df[mnp_col], errors="coerce")}).dropna()

                d = pair["smnp"] - pair["mnp"]
                rows.append({"G": G, "Data": data_regime.upper(), "N": N, "Class": c, "n_replicates": len(d),
                             "Mean_Delta_Recall": float(d.mean()) if len(d) else np.nan})

    return pd.DataFrame(rows)


def table4_to_latex(df):
    x = df.copy()
    x["G"] = pd.Categorical(x["G"], g_order, ordered=True)
    x["Data"] = pd.Categorical(x["Data"], data_order, ordered=True)
    x = x.sort_values(["G", "Data", "N"])

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Out-of-sample predictive comparison of SMNP and MNP. Differences are defined as MNP minus SMNP and are multiplied by $10^3$; positive values favor SMNP. Win denotes the proportion of replicates in which SMNP obtains the lower score.}",
        r"\label{tab:predictive_comparison}",
        r"\small",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"$G$ & Data & $N$ & $10^3\Delta$ Brier & Win & $10^3\Delta$ log-loss & Win \\",
        r"\midrule"
    ]

    for gi, g in enumerate(g_order):
        sg = x[x["G"] == g]
        first_g = True

        for d in data_order:
            sd = sg[sg["Data"] == d]
            first_d = True

            for _, r in sd.iterrows():
                lines.append(
                    f"{g if first_g else ''} & "
                    f"{d if first_d else ''} & "
                    f"{int(r['N'])} & "
                    f"{tex_num(r['1000_Delta_Brier'], 3)} & "
                    f"{tex_num(r['Brier_Win'], 2)} & "
                    f"{tex_num(r['1000_Delta_LogLoss'], 3)} & "
                    f"{tex_num(r['LogLoss_Win'], 2)} \\\\"
                )
                first_g = False
                first_d = False

            if d != data_order[-1]:
                lines.append(r"\addlinespace")

        if gi < len(g_order) - 1:
            lines.append(r"\midrule")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    return "\n".join(lines)


def table_b5_to_latex(df):
    x = df.copy()
    x["G"] = pd.Categorical(x["G"], g_order, ordered=True)
    x["Data"] = pd.Categorical(x["Data"], data_order, ordered=True)

    def interval_entry(row):
        return (f"{tex_num(row['Mean_Delta'], 4)} " f"[{tex_num(row['Q2.5'], 4)}, "
                f"{tex_num(row['Q97.5'], 4)}]")

    rows = []

    for (g, d, n), sub in x.groupby(["G", "Data", "N"], observed=True, sort=False):
        rec = {"G": str(g), "Data": str(d), "N": int(n)}
        for _, rr in sub.iterrows():
            rec[rr["Metric"]] = interval_entry(rr)

        rows.append(rec)

    p = pd.DataFrame(rows)
    p["G"] = pd.Categorical(p["G"], g_order, ordered=True)
    p["Data"] = pd.Categorical(p["Data"], data_order, ordered=True)
    p = p.sort_values(["G", "Data", "N"])

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Within-replicate differences in test-set accuracy and macro-F1. Entries report the mean difference across $R=50$ replicates, followed by the empirical 2.5\% and 97.5\% quantiles in brackets. Differences are defined as SMNP minus MNP.}",
        r"\label{tab:predictive_accuracy_f1_differences}",
        r"\small",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{lllcc}",
        r"\toprule",
        r"$G$ & Data & $N$ & Accuracy & Macro-F1 \\",
        r"\midrule"
    ]

    for gi, g in enumerate(g_order):
        sg = p[p["G"] == g]
        first_g = True

        for d in data_order:
            sd = sg[sg["Data"] == d]
            first_d = True

            for _, r in sd.iterrows():
                lines.append(
                    f"{g if first_g else ''} & "
                    f"{d if first_d else ''} & "
                    f"{int(r['N'])} & "
                    f"{r.get('Accuracy', '--')} & "
                    f"{r.get('F1 (Macro)', '--')} \\\\"
                )
                first_g = False
                first_d = False

            if d != data_order[-1]:
                lines.append(r"\addlinespace")

        if gi < len(g_order) - 1:
            lines.append(r"\midrule")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    return "\n".join(lines)


def table_b6_to_latex(df):
    x = df.copy()
    x["G"] = pd.Categorical(x["G"], g_order, ordered=True)
    x["Data"] = pd.Categorical(x["Data"], data_order, ordered=True)

    p = x.pivot_table(index=["G", "Data", "N"], columns="Class", values="Mean_Delta_Recall",
                      observed=True).reset_index()
    p = p.sort_values(["G", "Data", "N"])

    classes = sorted(c for c in p.columns if isinstance(c, (int, np.integer)))

    colspec = "lll" + "r" * len(classes)
    header = " & ".join([r"$G$", "Data", r"$N$"] + [f"Class {c}" for c in classes]) + r" \\"

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Mean within-replicate differences in class-specific recall on the held-out data. Differences are defined as SMNP minus MNP; positive values favor SMNP.}",
        r"\label{tab:class_recall_differences}",
        r"\small",
        rf"\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        header,
        r"\midrule"
    ]

    for gi, g in enumerate(g_order):
        sg = p[p["G"] == g]
        first_g = True

        for d in data_order:
            sd = sg[sg["Data"] == d]
            first_d = True

            for _, r in sd.iterrows():
                vals = " & ".join(tex_num(r[c], 4) for c in classes)

                lines.append(f"{g if first_g else ''} & " f"{d if first_d else ''} & " f"{int(r['N'])} & {vals} \\\\")

                first_g = False
                first_d = False

            if d != data_order[-1]:
                lines.append(r"\addlinespace")

        if gi < len(g_order) - 1:
            lines.append(r"\midrule")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    return "\n".join(lines)


def load_simulation_cells(sim_root, g_dists, sample_sizes, arm, run_name):
    cells = []

    for g in g_dists:
        G = "Half-normal" if g == "halfnormal" else "Exponential"

        for N in sample_sizes:
            csv_file = resolve_sim_csv(sim_root=sim_root, g_dist=g, N=N, arm=arm, run_name=run_name)
            df = pd.read_csv(csv_file)

            print(f"Loaded simulation: {G}, N={N}, R={len(df)}")

            cells.append((G, N, df))

    return cells


def write_outputs(out_dir, table4, table_b5, table_b6, print_latex=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    table4.to_csv(out_dir / "Table_4_predictive_comparison.csv", index=False)
    table_b5.to_csv(out_dir / "Table_B5_accuracy_macroF1_differences.csv", index=False)
    table_b6.to_csv(out_dir / "Table_B6_class_recall_mean_differences.csv", index=False)

    latex_tables = {"Table_4_predictive_comparison.tex": table4_to_latex(table4),
                    "Table_B5_accuracy_macroF1_differences.tex": table_b5_to_latex(table_b5),
                    "Table_B6_class_recall_mean_differences.tex": table_b6_to_latex(table_b6)}

    # individual latex file
    # for filename, text in latex_tables.items():
    #     (out_dir / filename).write_text(text, encoding="utf-8")

    # One combined LaTeX file
    combined = ("\n\n% ============================================================\n\n".join(latex_tables.values()))
    (out_dir / "all_simulation_predictive_tables.tex").write_text(combined, encoding="utf-8")

    if print_latex:
        for filename, text in latex_tables.items():
            print("\n" + "=" * 80)
            print(filename)
            print("=" * 80)
            print(text)

    print("\nCSV and LaTeX tables written to:")
    print(out_dir.resolve())


def main():
    ap = argparse.ArgumentParser(description=("Generate simulation predictive Tables 4, B5, B6"))
    ap.add_argument("--sim-root", type=str, required=True,
                    help=("Root containing the halfnormal/ and exponential/ simulation result folders."))
    ap.add_argument("--run-name", type=str, default='smnp_multinomial', help=("intermediate folder"))
    ap.add_argument("--arm", type=str, default="unconstrained", help="Simulation result-folder suffix.")
    ap.add_argument("--sample-sizes", nargs="+", type=int, default=list(sample_sizes))
    ap.add_argument("--g-dists", nargs="+", choices=["halfnormal", "exponential"], default=list(g_dists))
    ap.add_argument("--out-dir", type=str, default="predictive_tables")

    args = ap.parse_args()
    sim_cells = load_simulation_cells(sim_root=args.sim_root, g_dists=args.g_dists, sample_sizes=args.sample_sizes,
                                      arm=args.arm, run_name=args.run_name)

    table4 = build_table4(sim_cells)
    table_b5 = build_table_b5(sim_cells)
    table_b6 = build_table_b6(sim_cells)

    write_outputs(out_dir=args.out_dir, table4=table4, table_b5=table_b5, table_b6=table_b6)


if __name__ == "__main__":
    main()
