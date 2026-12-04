import argparse
import os
import re
import numpy as np
import pandas as pd


parser = argparse.ArgumentParser(description="Generate parameter-recovery tables.")
parser.add_argument("--component-path", type=str, required=True, help="Path to recovery_component_summary_all.csv")
parser.add_argument("--component-name", type=str, default="recovery_component_summary_all.csv", help="Name of the recovery component summary CSV.")
parser.add_argument("--out-dir", type=str, default="recovery_tables", help="Extracted tables directory.")

args = parser.parse_args()

component_file = os.path.join(args.component_path, args.component_name)
output_dir = args.out_dir

os.makedirs(output_dir, exist_ok=True)

component = pd.read_csv(component_file)
required = {"g_dist", "fit", "N", "block", "parameter", "n_replicates", "truth", "mean_estimate", "mc_bias", "mc_rmse",
            "coverage_95", "mean_ci_width", "max_rhat", "min_ess_bulk"}
missing = required.difference(component.columns)
if missing:
    raise ValueError("The component summary is missing required columns: " + ", ".join(sorted(missing)))

# calculate the empirical standard error

R = component["n_replicates"].astype(float)
variance_term = (R / (R - 1.0) * (component["mc_rmse"] ** 2 - component["mc_bias"] ** 2))
component["empirical_se"] = np.sqrt(np.maximum(variance_term, 0.0))

group_cols = ["g_dist", "fit", "N", "block"]
block_summary = (component.groupby(group_cols, as_index=False).agg(n_replicates=("n_replicates", "max"),
                                                                   n_components=("parameter", "nunique"),
                                                                   mean_bias=("mc_bias", "mean"),
                                                                   mean_empirical_se=("empirical_se", "mean"),
                                                                   mean_coverage_95=("coverage_95", "mean"),
                                                                   mean_ci_width=("mean_ci_width", "mean"),
                                                                   pooled_rmse=("mc_rmse", lambda x: np.sqrt(np.mean(np.square(x))))))

def require_R50(df, table_name):
    if df.empty:
        raise ValueError(f"{table_name}: no matching rows were found.")
    bad = df[pd.to_numeric(df["n_replicates"], errors="coerce") != 50]
    if not bad.empty:
        cols = [c for c in ["g_dist", "N", "block", "parameter", "n_replicates"] if c in bad.columns]
        print(f"WARNING: {table_name} contains cells not based on R=50 replicates:")
        print(bad[cols].drop_duplicates().to_string(index=False))


def pretty_g(x):
    s = str(x).strip().lower()
    if s == "halfnormal":
        return "Half-normal"
    if s == "exponential":
        return "Exponential"
    return str(x)


def g_order(x):
    return {"halfnormal": 0, "exponential": 1}.get(str(x).strip().lower(), 99)


def alt_number(parameter):
    m = re.search(r"(\d+)$", str(parameter))
    return int(m.group(1)) if m else 999


def fmt3(x):
    return f"{float(x):.3f}"


def fmt1(x):
    return f"{float(x):.1f}"


def latex_escape_text(s):
    # Only used for ordinary text cells, not mathematical labels.
    return str(s).replace("&", r"\&").replace("%", r"\%")


def write_tex(filename, content):
    path = os.path.join(output_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content.rstrip() + "\n")
    print(f"[saved] {path}")


def table_environment(caption, label, column_spec, header_lines, body_lines, small=False):
    lines = [r"\begin{table}[!htbp]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}"]
    if small:
        lines.append(r"\small")
    lines.extend([rf"\begin{{tabular}}{{{column_spec}}}", r"\toprule"])
    lines.extend(header_lines)
    lines.append(r"\midrule")
    lines.extend(body_lines)
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)

# Parameter recovery for SMNP fitted to SMNP-generated data.
t1 = block_summary[(block_summary["fit"] == "smnp_on_smnp_recov") & block_summary["block"].isin(["beta", "delta", "Psi"])].copy()
require_R50(t1, "Table 1")

block_order = {"beta": 0, "delta": 1, "Psi": 2}
t1["g_order"] = t1["g_dist"].map(g_order)
t1["b_order"] = t1["block"].map(block_order)
t1 = t1.sort_values(["g_order", "N", "b_order"])

rows = []
for (g, n), d in t1.groupby(["g_dist", "N"], sort=False):
    vals = {r["block"]: r for _, r in d.iterrows()}
    rows.append(
        f"{pretty_g(g)} & {int(n)} "
        f"& {fmt3(vals['beta']['pooled_rmse'])} & {fmt3(vals['beta']['mean_coverage_95'])} "
        f"& {fmt3(vals['delta']['pooled_rmse'])} & {fmt3(vals['delta']['mean_coverage_95'])} "
        f"& {fmt3(vals['Psi']['pooled_rmse'])} & {fmt3(vals['Psi']['mean_coverage_95'])} \\\\"
    )

caption = (r"Parameter recovery for SMNP fitted to SMNP-generated data over $R=50$ simulation replicates. "
           r"Cov. is the mean empirical coverage of the 95\% posterior credible intervals.")
tex = table_environment(caption, "tab:smnp_on_smnp_recovery", "llrrrrrr", [
        r"& & \multicolumn{2}{c}{$\boldsymbol{\beta}$} & \multicolumn{2}{c}{$\boldsymbol{\alpha}$} & \multicolumn{2}{c}{$\boldsymbol{\Sigma}$} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}", r"$G$ & $N$ & RMSE & Cov. & RMSE & Cov. & RMSE & Cov. \\"], rows)
write_tex("Table1_parameter_recovery_SMNP_on_SMNP.tex", tex)

# Regression-coefficient recovery: MNP fitted to SMNP data.
t2 = block_summary[(block_summary["fit"] == "mnp_on_smnp_recov") & (block_summary["block"] == "beta")].copy()
require_R50(t2, "Table 2")
t2["g_order"] = t2["g_dist"].map(g_order)
t2 = t2.sort_values(["g_order", "N"])

rows = [f"{pretty_g(r.g_dist)} & {int(r.N)} & {fmt3(r.pooled_rmse)} & {fmt3(r.mean_bias)} "
        f"& {fmt3(r.mean_empirical_se)} & {fmt3(r.mean_coverage_95)} & {fmt3(r.mean_ci_width)} \\\\"
        for r in t2.itertuples(index=False)]

caption = (r"Regression-coefficient recovery when MNP is fitted to SMNP-generated data. "
           r"Mean bias is the average bias, and SE is the mean empirical standard error across the regression coefficients. "
           r"Cov. represents mean empirical 95\% credible-interval coverage, and Width denotes mean credible-interval width.")
tex = table_environment(caption, "tab:mnp_on_smnp_beta_recovery", "llrrrrr",
                        [r"$G$ & $N$ & RMSE & Mean bias & SE & Cov. & Width \\"], rows)
write_tex("Table2_MNP_on_SMNP_beta.tex", tex)

# Estimated alpha loadings: SMNP fitted to MNP-generated data.
t3 = component[(component["fit"] == "smnp_on_mnp_recov") & (component["block"] == "delta")].copy()
require_R50(t3, "Table 3")
t3["alt"] = t3["parameter"].map(alt_number)
t3["g_order"] = t3["g_dist"].map(g_order)
t3 = t3.sort_values(["g_order", "N", "alt"])

rows = []
for (g, n), d in t3.groupby(["g_dist", "N"], sort=False):
    d = d.sort_values("alt")
    if len(d) != 3:
        raise ValueError(f"Table 3 expected three alpha loadings for {g}, N={n}; found {len(d)}.")
    entries = [f"{fmt3(r.mean_estimate)} ({fmt3(r.empirical_se)})" for r in d.itertuples(index=False)]
    width = d["mean_ci_width"].mean()
    rmse = np.sqrt(np.mean(np.square(d["mc_rmse"])))
    rows.append(f"{pretty_g(g)} & {int(n)} & {entries[0]} & {entries[1]} & {entries[2]} & {fmt3(rmse)} & {fmt3(width)} \\\\")

caption = (r"Estimated skewness loadings when SMNP is fitted to MNP-generated data. "
           r"Entries for $\bar{\alpha}_j$ are the mean posterior estimates (standard error) across $R=50$ replicates, "
           r"and Width is the mean 95\% credible-interval width.")
tex = table_environment(caption, "tab:smnp_on_mnp_alpha", "llrrrrr",
                        [r"$G$ & $N$ & $\bar{\alpha}_2$ & $\bar{\alpha}_3$ & $\bar{\alpha}_4$ & RMSE & Width \\"],
                        rows)
write_tex("Table3_SMNP_on_MNP_alpha.tex", tex)

# Componentwise alpha recovery under correctly specified SMNP.
b1 = component[(component["fit"] == "smnp_on_smnp_recov") & (component["block"] == "delta")].copy()
require_R50(b1, "Table B1")
b1["alt"] = b1["parameter"].map(alt_number)
b1["g_order"] = b1["g_dist"].map(g_order)
b1 = b1.sort_values(["g_order", "N", "alt"])

rows = []
for r in b1.itertuples(index=False):
    rows.append(f"{pretty_g(r.g_dist)} & {int(r.N)} & $\\alpha_{int(r.alt)}$ "
                f"& {fmt3(r.mean_estimate)} & {fmt3(r.mc_bias)} & {fmt3(r.mc_rmse)} "
                f"& {fmt3(r.coverage_95)} & {fmt3(r.mean_ci_width)} \\\\")

caption = (r"Componentwise recovery of the skewness loadings when SMNP is fitted to SMNP-generated data. "
           r"Mean denotes the average posterior mean across $R=50$ replicates, Cov. denotes empirical 95\% credible-interval coverage, "
           r"and Width denotes mean credible-interval width.")
tex = table_environment(caption, "tab:componentwise_alpha_recovery", "lllrrrrr",
                        [r"$G$ & $N$ & Parameter & Mean & Bias & RMSE & Cov. & Width \\"], rows, small=True)
write_tex("Table_B1_componentwise_alpha_recovery.tex", tex)

# Derived measures of asymmetry under correctly specified SMNP.
b2src = component[(component["fit"] == "smnp_on_smnp_recov") & component["block"].isin(["lambda_sq", "marginal_skewness"])].copy()
require_R50(b2src, "Table B2")

b2 = (b2src.groupby(["g_dist", "N", "block"], as_index=False).agg(n_components=("parameter", "nunique"),
                                                                  RMSE=("mc_rmse", lambda x: np.sqrt(np.mean(np.square(x)))),
                                                                  coverage=("coverage_95", "mean"),
                                                                  Width=("mean_ci_width", "mean")))
if (b2["n_components"] != 3).any():
    bad = b2[b2["n_components"] != 3]
    raise ValueError("Table B2 expected three non-reference alternatives in every cell:\n" + bad.to_string(index=False))

b2["g_order"] = b2["g_dist"].map(g_order)
b2 = b2.sort_values(["g_order", "N", "block"])
rows = []
for (g, n), d in b2.groupby(["g_dist", "N"], sort=False):
    vals = {r["block"]: r for _, r in d.iterrows()}
    lam = vals["lambda_sq"]
    gam = vals["marginal_skewness"]
    rows.append(f"{pretty_g(g)} & {int(n)} & {fmt3(lam['RMSE'])} & {fmt3(lam['coverage'])} & {fmt3(lam['Width'])} "
                f"& {fmt3(gam['RMSE'])} & {fmt3(gam['coverage'])} & {fmt3(gam['Width'])} \\\\")

caption = (r"Recovery of derived measures of asymmetry under correctly specified SMNP fits. "
           r"Cov. denotes mean empirical 95\% credible-interval coverage across the three non-reference alternatives.")
tex = table_environment(caption, "tab:derived_asymmetry_recovery", "llrrrrrr",
                        [r"& & \multicolumn{3}{c}{$\lambda_j^2$} & \multicolumn{3}{c}{$\gamma_{1j}$} \\",
                         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",r"$G$ & $N$ & RMSE & Cov. & Width & RMSE & Cov. & Width \\"],
                        rows)
write_tex("Table_B2_derived_asymmetry_recovery.tex", tex)

# beta and Sigma recovery when MNP is fitted to MNP data.
b3 = block_summary[(block_summary["fit"] == "mnp_on_mnp_recov") & block_summary["block"].isin(["beta", "Psi"])].copy()
require_R50(b3, "Table B3")
b3["g_order"] = b3["g_dist"].map(g_order)
b3 = b3.sort_values(["g_order", "N", "block"])

rows = []
for (g, n), d in b3.groupby(["g_dist", "N"], sort=False):
    vals = {r["block"]: r for _, r in d.iterrows()}
    beta = vals["beta"]
    sigma = vals["Psi"]
    rows.append(f"{pretty_g(g)} & {int(n)} & {fmt3(beta['pooled_rmse'])} & {fmt3(beta['mean_coverage_95'])} & {fmt3(beta['mean_ci_width'])} "
                f"& {fmt3(sigma['pooled_rmse'])} & {fmt3(sigma['mean_coverage_95'])} & {fmt3(sigma['mean_ci_width'])} \\\\")

caption = (r"Parameter recovery ($\boldsymbol{\beta}$ and $\boldsymbol{\Sigma}$) when MNP is fitted to MNP-generated data. "
           r"Cov. is the mean empirical 95\% credible-interval coverage, and Width denotes the mean credible-interval width.")
tex = table_environment(caption, "tab:mnp_on_mnp_recovery", "llrrrrrr",
                        [r"& & \multicolumn{3}{c}{$\boldsymbol{\beta}$} & \multicolumn{3}{c}{$\boldsymbol{\Sigma}$} \\",
                         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}", r"$G$ & $N$ & RMSE & Cov. & Width & RMSE & Cov. & Width \\"],
                        rows)
write_tex("Table_B3_MNP_on_MNP_beta_Sigma.tex", tex)

# Free covariance elements: MNP fitted to SMNP data.
b4 = block_summary[(block_summary["fit"] == "mnp_on_smnp_recov") & (block_summary["block"] == "Psi")].copy()
require_R50(b4, "Table B4")
if (b4["n_components"] != 5).any():
    bad = b4[b4["n_components"] != 5]
    raise ValueError("Table B4 expected five free covariance elements in every cell:\n" + bad.to_string(index=False))
b4["g_order"] = b4["g_dist"].map(g_order)
b4 = b4.sort_values(["g_order", "N"])

rows = [f"{pretty_g(r.g_dist)} & {int(r.N)} & {fmt3(r.pooled_rmse)} & {fmt3(r.mean_bias)} "
        f"& {fmt3(r.mean_empirical_se)} & {fmt3(r.mean_coverage_95)} & {fmt3(r.mean_ci_width)} \\\\"
        for r in b4.itertuples(index=False)]

caption = (r"Recovery of the free covariance elements when MNP is fitted to SMNP-generated data. "
           r"Mean bias is the average bias across the five free unique elements of $\boldsymbol{\Sigma}$," 
           r"and SE is the mean empirical standard error across the corresponding covariance-parameter estimates. "
           r"Cov. denotes mean empirical 95\% credible-interval coverage, and Width denotes mean credible-interval width.")
tex = table_environment(caption, "tab:mnp_on_smnp_sigma_recovery", "llrrrrr",
                        [r"$G$ & $N$ & RMSE & Mean bias & SE & Cov. & Width \\"], rows)
write_tex("Table_B4_MNP_on_SMNP_Sigma.tex", tex)


# MCMC diagnostics for SMNP fitted to SMNP-generated data.
b7src = component[(component["fit"] == "smnp_on_smnp_recov") & component["block"].isin(["beta", "delta", "Psi"])].copy()
require_R50(b7src, "Table B7")

b7 = (b7src.groupby(["g_dist", "N", "block"], as_index=False).agg(max_rhat=("max_rhat", "max"), min_ess=("min_ess_bulk", "min")))
b7["g_order"] = b7["g_dist"].map(g_order)
b7 = b7.sort_values(["g_order", "N", "block"])

rows = []
for (g, n), d in b7.groupby(["g_dist", "N"], sort=False):
    vals = {r["block"]: r for _, r in d.iterrows()}
    beta = vals["beta"]
    alpha = vals["delta"]
    sigma = vals["Psi"]
    rows.append(f"{pretty_g(g)} & {int(n)} & {fmt3(beta['max_rhat'])} & {fmt1(beta['min_ess'])} "
                f"& {fmt3(alpha['max_rhat'])} & {fmt1(alpha['min_ess'])} "
                f"& {fmt3(sigma['max_rhat'])} & {fmt1(sigma['min_ess'])} \\\\")

caption = (r"MCMC diagnostics for SMNP fitted to SMNP-generated data. "
           r"Entries report the maximum $\widehat{R}$ and minimum bulk effective sample size among the components of"
           r" $\boldsymbol{\beta}$, $\boldsymbol{\alpha}$, and the free elements of $\boldsymbol{\Sigma}$.")
tex = table_environment(caption, "tab:smnp_on_smnp_mcmc", "llrrrrrr",
                        [r"& & \multicolumn{2}{c}{$\boldsymbol{\beta}$} & \multicolumn{2}{c}{$\boldsymbol{\alpha}$} & \multicolumn{2}{c}{$\boldsymbol{\Sigma}$} \\",
                         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
                         r"$G$ & $N$ & max $\widehat{R}$ & min ESS & max $\widehat{R}$ & min ESS & max $\widehat{R}$ & min ESS \\"],
                        rows, small=True)
write_tex("Table_B7_MCMC_SMNP_on_SMNP.tex", tex)
