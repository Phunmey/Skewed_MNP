"""
Extract the REAL-DATA manuscript tables from the SMNP result files.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


metric_order = [("accuracy", "Accuracy"), ("auc", "AUC"), ("f1_macro", "Macro-F1"), ("f1_weighted", "Weighted-F1"),
                ("log_score", "Log-loss"), ("brier_score", "Brier"), ("MAE_choices", "MAE"), ("KS_statistic", "KS")]

dispositions = ["Home", "Admitted", "Departure"]
contrasts = {2: "Admission-Home", 3: "Departure-Home"}


def tex_num(x, nd=4):
    if pd.isna(x):
        return "--"
    x = float(x)
    if abs(x) < 0.5 * 10 ** (-nd):
        x = 0.0
    return f"{x:.{nd}f}"


def parse_csv_list(text):
    if text is None:
        return None
    out = [x.strip() for x in text.split(",") if x.strip()]
    return out or None


def read_csv(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _score_name(path):
    return path.name.lower().replace("-", "_")


def _is_hn_name(path):
    s = str(path).lower().replace("-", "_")
    return ("aggregate_hn" in s or "halfnormal" in s or "half_normal" in s or re.search(r"(^|[_/\\])hn([_./\\(]|$)", s) is not None)


def _is_exp_name(path):
    s = str(path).lower().replace("-", "_")
    return ("aggregate_exp" in s or "exponential" in s or re.search(r"(^|[_/\\])exp([_./\\(]|$)", s) is not None)


def find_one(root, predicate, description):
    matches = [p for p in Path(root).rglob("*.csv") if predicate(p)]

    if not matches:
        raise FileNotFoundError(f"Could not find {description} under {root}")

    if len(matches) > 1:
        print(f"\nWARNING: multiple candidates found for {description}:")
        for p in matches:
            print(f"{p}")
        print(f"Using: {matches[0]}\n")

    return matches[0]


def resolve_files(root):
    root = Path(root)
    agg = root / "prediction" / "both" / "aggregate"

    files = {
        "all_splits": agg / "all_splits.csv",
        "hn_test": agg / "smnp_halfnormal_vs_mnp_paired_test.csv",
        "exp_test": agg / "smnp_exponential_vs_mnp_paired_test.csv",
        "hn_recall": agg / "smnp_halfnormal_vs_mnp_recall_by_class.csv",
        "exp_recall": agg / "smnp_exponential_vs_mnp_recall_by_class.csv",

        "hn_asym": root / "inference" / "smnp_halfnormal" / "asymmetry_summary.csv",
        "exp_asym": root / "inference" / "smnp_exponential" / "asymmetry_summary.csv",

        "hn_conv": root / "inference" / "smnp_halfnormal" / "diagnostics" / "convergence_diagnostics.csv",
        "exp_conv": root / "inference" / "smnp_exponential" / "diagnostics" / "convergence_diagnostics.csv"
    }

    # Allow alternate recall filenames used by some earlier runs.
    alt_recall = {
        "hn_recall": agg / "smnp_halfnormal_vs_mnp_paired_recall_by_class.csv",
        "exp_recall": agg / "smnp_exponential_vs_mnp_paired_recall_by_class.csv"
    }
    for key, alt in alt_recall.items():
        if not files[key].exists() and alt.exists():
            files[key] = alt

    # Allow convergence_diagnostics.csv directly in the SMNP inference folder.
    alt_conv = {
        "hn_conv": root / "inference" / "smnp_halfnormal" / "convergence_diagnostics.csv",
        "exp_conv": root / "inference" / "smnp_exponential" / "convergence_diagnostics.csv"
    }
    for key, alt in alt_conv.items():
        if not files[key].exists() and alt.exists():
            files[key] = alt

    # Search within each inference folder if exact filenames differ slightly.
    for gd, prefix in [("halfnormal", "hn"), ("exponential", "exp")]:
        model_dir = root / "inference" / f"smnp_{gd}"

        if not files[f"{prefix}_asym"].exists() and model_dir.exists():
            cand = list(model_dir.rglob("*asymmetry_summary*.csv"))
            if len(cand) == 1:
                files[f"{prefix}_asym"] = cand[0]

        if not files[f"{prefix}_conv"].exists() and model_dir.exists():
            cand = list(model_dir.rglob("*convergence_diagnostics*.csv"))
            if len(cand) == 1:
                files[f"{prefix}_conv"] = cand[0]

    for key, path in files.items():
        if not path.exists():
            raise FileNotFoundError(f"Could not find {key}: {path}")

    return files


def check_paired_file(df, label):
    needed = {"metric", "n", "mean_diff", "q2.5", "q97.5", "P(diff>0)"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"{label} is missing columns: {sorted(missing)}")

    if "contrast" in df.columns:
        higher_better = {"accuracy", "auc", "f1_macro", "f1_weighted"}
        lower_better = {"log_score", "brier_score", "MAE_choices", "KS_statistic"}
        for _, row in df.iterrows():
            metric = row["metric"]
            contrast = str(row["contrast"]).lower().strip()
            if metric in higher_better:
                if not contrast.startswith("smnp_") or " - mnp" not in contrast:
                    raise ValueError(f"{label}: {metric} should use SMNP - MNP, but found '{row['contrast']}'")
            elif metric in lower_better:
                if not contrast.startswith("mnp - smnp_"):
                    raise ValueError(f"{label}: {metric} should use MNP - SMNP, but found '{row['contrast']}'")
    nvals = pd.to_numeric(df["n"], errors="coerce").dropna().unique()
    if len(nvals) and not np.all(nvals == 50):
        print(f"WARNING: {label} does not contain n=50 for every row. Observed n values: {nvals.tolist()}")


def mnp_metric_mean(all_splits, metric):
    col = f"test_metrics__{metric}__mnp_on_real"
    if col not in all_splits.columns:
        raise KeyError(f"Missing MNP test metric column: {col}")
    return float(pd.to_numeric(all_splits[col], errors="coerce").mean())


def build_table_b8(all_splits, hn_test, exp_test):
    check_paired_file(hn_test, "HN paired-test file")
    check_paired_file(exp_test, "EXP paired-test file")
    rows = []
    for metric, label in metric_order:
        h = hn_test[hn_test["metric"] == metric]
        e = exp_test[exp_test["metric"] == metric]
        if len(h) != 1:
            raise ValueError(f"HN paired-test file should contain exactly one row for {metric}; found {len(h)}")
        if len(e) != 1:
            raise ValueError(f"EXP paired-test file should contain exactly one row for {metric}; found {len(e)}")
        h = h.iloc[0]
        e = e.iloc[0]
        mnp = mnp_metric_mean(all_splits, metric)
        rows.append({"Metric": label, "MNP": mnp, "Half_normal_Delta": float(h["mean_diff"]),
                     "Half_normal_Q2.5": float(h["q2.5"]), "Half_normal_Q97.5": float(h["q97.5"]),
                     "Half_normal_P_plus": float(h["P(diff>0)"]), "Exponential_Delta": float(e["mean_diff"]),
                     "Exponential_Q2.5": float(e["q2.5"]), "Exponential_Q97.5": float(e["q97.5"]),
                     "Exponential_P_plus": float(e["P(diff>0)"])})

    return pd.DataFrame(rows)


def table_b8_to_latex(df):
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Detailed out-of-sample predictive comparison over 50 repeated train-test splits. The MNP column reports the mean performance of the standard MNP model. For each SMNP specification, $\Delta$ denotes the paired difference SMNP minus MNP, reported as the mean followed by the empirical 2.5th and 97.5th percentiles. Thus, positive differences favor SMNP for accuracy, AUC, and F1 measures, whereas negative differences favor SMNP for log-loss, Brier score, MAE, and KS. The column $P_+$ denotes $\Pr(\Delta>0)$.}",
        r"\label{tab:real_predictive_detailed}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"& & \multicolumn{2}{c}{Half-normal} & \multicolumn{2}{c}{Exponential} \\",
        r"\cmidrule(lr){3-4} \cmidrule(lr){5-6}",
        r"Metric & MNP & \(\Delta\) & \(P_+\) & \(\Delta\) & \(P_+\) \\",
        r"\midrule"
    ]

    for _, r in df.iterrows():
        hn = (f"{tex_num(r['Half_normal_Delta'], 4)} " f"({tex_num(r['Half_normal_Q2.5'], 4)}, "
              f"{tex_num(r['Half_normal_Q97.5'], 4)})")
        ex = (f"{tex_num(r['Exponential_Delta'], 4)} " f"({tex_num(r['Exponential_Q2.5'], 4)}, "
              f"{tex_num(r['Exponential_Q97.5'], 4)})")
        lines.append(f"{r['Metric']} & {tex_num(r['MNP'], 4)} & " f"{hn} & {tex_num(r['Half_normal_P_plus'], 2)} & "
                     f"{ex} & {tex_num(r['Exponential_P_plus'], 2)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def recall_mnp_mean(all_splits, class_no):
    metric = f"recall_class_{class_no}"
    return mnp_metric_mean(all_splits, metric)


def build_table_b9(all_splits, hn_recall, exp_recall, dispositions):
    check_paired_file(hn_recall, "HN paired-recall file")
    check_paired_file(exp_recall, "EXP paired-recall file")
    if "class" not in hn_recall.columns or "class" not in exp_recall.columns:
        raise ValueError("Paired-recall files must contain a 'class' column.")
    classes = sorted(set(pd.to_numeric(hn_recall["class"], errors="coerce").dropna().astype(int))
                     | set(pd.to_numeric(exp_recall["class"], errors="coerce").dropna().astype(int)))
    if len(dispositions) != len(classes):
        raise ValueError(f"There are {len(classes)} classes {classes}, but {len(dispositions)} disposition labels were supplied.")
    rows = []
    for pos, c in enumerate(classes):
        h = hn_recall[pd.to_numeric(hn_recall["class"], errors="coerce") == c]
        e = exp_recall[pd.to_numeric(exp_recall["class"], errors="coerce") == c]
        if len(h) != 1 or len(e) != 1:
            raise ValueError(f"Expected one HN and one EXP recall row for class {c}; found HN={len(h)}, EXP={len(e)}")
        h = h.iloc[0]
        e = e.iloc[0]
        mnp = recall_mnp_mean(all_splits, c)
        rows.append({"Class": c, "Disposition": dispositions[pos], "MNP": mnp, "Half_normal_Delta": float(h["mean_diff"]),
                     "Half_normal_Q2.5": float(h["q2.5"]), "Half_normal_Q97.5": float(h["q97.5"]),
                     "Half_normal_P_plus": float(h["P(diff>0)"]), "Exponential_Delta": float(e["mean_diff"]),
                     "Exponential_Q2.5": float(e["q2.5"]), "Exponential_Q97.5": float(e["q97.5"]),
                     "Exponential_P_plus": float(e["P(diff>0)"])})

    return pd.DataFrame(rows)


def table_b9_to_latex(df):
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Class-specific recall across 50 repeated train-test splits. The MNP column reports mean recall under the standard MNP model. For each SMNP specification, $\Delta$ denotes the paired difference SMNP minus MNP, reported as the mean followed by the empirical 2.5th and 97.5th percentiles. Positive values therefore indicate greater recall under SMNP. The column $P_+$ denotes $\Pr(\Delta>0)$.}",
        r"\label{tab:real_class_recall}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"& & \multicolumn{2}{c}{Half-normal} & \multicolumn{2}{c}{Exponential} \\",
        r"\cmidrule(lr){3-4} \cmidrule(lr){5-6}",
        r"Disposition & MNP & \(\Delta\) & \(P_+\) & \(\Delta\) & \(P_+\) \\",
        r"\midrule"
    ]

    for _, r in df.iterrows():
        hn = (f"{tex_num(r['Half_normal_Delta'], 4)} " f"({tex_num(r['Half_normal_Q2.5'], 4)}, "
              f"{tex_num(r['Half_normal_Q97.5'], 4)})")
        ex = (f"{tex_num(r['Exponential_Delta'], 4)} " f"({tex_num(r['Exponential_Q2.5'], 4)}, "
              f"{tex_num(r['Exponential_Q97.5'], 4)})")
        lines.append(f"{r['Disposition']} & {tex_num(r['MNP'], 4)} & "
                     f"{hn} & {tex_num(r['Half_normal_P_plus'], 2)} & "
                     f"{ex} & {tex_num(r['Exponential_P_plus'], 2)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def find_alpha_diag(diag, alternative):
    if "parameter" not in diag.columns:
        raise ValueError("Convergence diagnostics file has no 'parameter' column.")

    param = diag["parameter"].astype(str)
    exact = [f"delta_{alternative}", f"alpha_{alternative}"]
    for name in exact:
        q = diag[param == name]
        if len(q):
            r = q.iloc[0]
            return float(r["rhat"]), float(r["ess"])

    q = diag[param.str.match(rf"^(delta|alpha).*{alternative}$", na=False)]
    if len(q):
        r = q.iloc[0]
        return float(r["rhat"]), float(r["ess"])

    raise KeyError(f"Could not find diagnostics for alpha/delta alternative {alternative}.")


def build_table6(hn_asym, exp_asym, hn_conv, exp_conv, contrasts):
    required_asym = {"alternative", "lambda_sq_mean", "lambda_sq_q025", "lambda_sq_q975", "gamma1_mean", "gamma1_q025",
                     "gamma1_q975"}
    rows = []
    for md, asym, conv in [("Half-normal", hn_asym, hn_conv), ("Exponential", exp_asym, exp_conv)]:
        missing = required_asym - set(asym.columns)
        if missing:
            raise ValueError(f"{md} asymmetry file is missing: {sorted(missing)}")
        alts = sorted(pd.to_numeric(asym["alternative"], errors="coerce").dropna().astype(int).unique())
        for alt in alts:
            a = asym[pd.to_numeric(asym["alternative"], errors="coerce") == alt].iloc[0]
            rhat, ess = find_alpha_diag(conv, alt)
            rows.append({"MD": md, "Alternative": alt, "Contrast": contrasts.get(alt, f"Alternative {alt}-Home"),
                         "lambda_sq_mean": float(a["lambda_sq_mean"]), "lambda_sq_q025": float(a["lambda_sq_q025"]),
                         "lambda_sq_q975": float(a["lambda_sq_q975"]), "gamma1_mean": float(a["gamma1_mean"]),
                         "gamma1_q025": float(a["gamma1_q025"]), "gamma1_q975": float(a["gamma1_q975"]), "Rhat": rhat,
                         "ESS": ess})

    return pd.DataFrame(rows)


def table6_to_latex(df):
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Posterior summaries of latent asymmetry in the complete-data SMNP fits. Posterior means are reported with 95\% credible intervals (CI). The $\widehat{R}$ and effective sample size (ESS) columns refer to the corresponding skewness loading $\alpha_j$. MD here means mixing distribution.}",
        r"\label{tab:real_latent_asymmetry}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"MD & Contrast & \(\lambda_j^2\) (CI) & \(\gamma_{1j}\) (CI) & \(\widehat{R}\) & ESS \\",
        r"\midrule"
    ]

    for _, r in df.iterrows():
        lam = (f"{tex_num(r['lambda_sq_mean'], 3)} " f"({tex_num(r['lambda_sq_q025'], 3)}, "
               f"{tex_num(r['lambda_sq_q975'], 3)})")
        gam = (f"{tex_num(r['gamma1_mean'], 3)} " f"({tex_num(r['gamma1_q025'], 3)}, "
               f"{tex_num(r['gamma1_q975'], 3)})")
        lines.append(f"{r['MD']} & {r['Contrast']} & " f"{lam} & {gam} & "
                     f"{tex_num(r['Rhat'], 3)} & {r['ESS']:.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def write_pair(df, tex, out_dir, stem):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / f"{stem}.csv"
    tex_path = out_dir / f"{stem}.tex"

    df.to_csv(csv_path, index=False)
    tex_path.write_text(tex, encoding="utf-8")

    print(f"wrote: {csv_path}")
    print(f"wrote: {tex_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Root directory containing the real-data result files.")
    ap.add_argument("--out-dir", default=None, help="Output.")
    ap.add_argument("--dispositions", default="Home,Admitted,Departure", help="Comma-separated labels.")
    args = ap.parse_args()

    root = Path(args.root)
    out_dir = (Path(args.out_dir) if args.out_dir is not None else root / "manuscript_tables")

    dispositions = parse_csv_list(args.dispositions)
    if dispositions is None:
        dispositions = dispositions

    files = resolve_files(root)

    print("\nResolved input files:")
    for k, v in files.items():
        print(f"{k:12s}: {v}")

    all_splits = read_csv(files["all_splits"])
    hn_test = read_csv(files["hn_test"])
    exp_test = read_csv(files["exp_test"])
    hn_recall = read_csv(files["hn_recall"])
    exp_recall = read_csv(files["exp_recall"])
    hn_asym = read_csv(files["hn_asym"])
    exp_asym = read_csv(files["exp_asym"])
    hn_conv = read_csv(files["hn_conv"])
    exp_conv = read_csv(files["exp_conv"])

    t6 = build_table6(hn_asym, exp_asym, hn_conv, exp_conv, contrasts)
    b8 = build_table_b8(all_splits, hn_test, exp_test)
    b9 = build_table_b9(all_splits, hn_recall, exp_recall, dispositions)
    write_pair(t6, table6_to_latex(t6), out_dir, "Table_6_latent_asymmetry")
    write_pair(b8, table_b8_to_latex(b8), out_dir, "Table_B8_predictive_comparison")
    write_pair(b9, table_b9_to_latex(b9), out_dir, "Table_B9_class_recall")

    combined = "\n\n% ============================================================\n\n".join(
        [table6_to_latex(t6), table_b8_to_latex(b8), table_b9_to_latex(b9)])
    combined_path = out_dir / "all_real_data_tables.tex"
    combined_path.write_text(combined, encoding="utf-8")
    print(f"wrote: {combined_path}")


if __name__ == "__main__":
    main()
