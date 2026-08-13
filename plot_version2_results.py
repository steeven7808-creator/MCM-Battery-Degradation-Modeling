# plot_version2_results.py
# ============================================================
# 专门用于绘制 version2_results_all_files.csv 的诊断/验证/稳定性图
# 生成：
# 1) 各温度下 t* data/model/paired 的有效样本数柱状图
# 2) t* vs Temperature（paired median 修复版 + IQR）
# 3) t* 误差（model-data）箱线图
# 4) SOC RMSE 箱线图
# 5) eta0 / phi / k_heat / k_cool 随温度趋势（median + IQR；k_cool 支持 log10）
# 6) 代表性 cycle 的 SOC 对比图（data vs model）
# 7) 代表性 cycle 的 T 对比图（data vs model）
# ============================================================

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -----------------------------
# 配置区：你只需要改这里
# -----------------------------
RESULTS_CSV = "version2_results_all_files.csv"
SUMMARY_CSV = "version2_summary_by_temp.csv"   # 可选：不一定用得上
OUT_DIR = "figs_version2"

# 代表性 cycle：每个温度挑 1 个文件名（你可以改成你想看的）
# 如果留空，脚本会自动挑 paired 样本里 t*误差最小的那条作为代表
REP_FILES = {
     "JY_SOC_5deg":  "9_US06_5deg.csv",
    "JY_SOC_15deg": "5_FTP-72_15deg.csv",
    "JY_SOC_25deg": "7_HWFET_25deg.csv",
    "JY_SOC_45deg": "7_HWFET_45deg.csv",
}

# 如果你也想画 5deg 的代表图（但你目前 5deg data t* 大量缺失）
# 可以在 REP_FILES 里手动指定一个文件名。

SOC_MIN_DEFAULT = 0.10


# ============================================================
# 工具函数
# ============================================================

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def parse_temp_from_folder(folder_name: str):
    """
    从 'JY_SOC_25deg' 提取 25
    """
    m = re.search(r"(\d+)\s*deg", folder_name)
    if not m:
        return np.nan
    return float(m.group(1))

def savefig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()

def robust_iqr(x):
    x = pd.Series(x).dropna()
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    q1 = x.quantile(0.25)
    q2 = x.quantile(0.50)
    q3 = x.quantile(0.75)
    return (q1, q2, q3)

def boxplot_by_group(df, xcol, ycol, title, ylabel, outpath):
    g = df[[xcol, ycol]].dropna().groupby(xcol)[ycol]
    labels = []
    data = []
    for k, v in g:
        labels.append(k)
        data.append(v.to_numpy())
    if len(data) == 0:
        print(f"[WARN] No data for boxplot: {ycol}")
        return
    plt.figure(figsize=(9, 4.8))
    plt.boxplot(data, labels=labels, showfliers=True)
    plt.xticks(rotation=25, ha="right")
    plt.title(title)
    plt.ylabel(ylabel)
    savefig(outpath)

def trend_iqr_plot(df, x_order, x_vals, y_median, y_q1, y_q3, title, ylabel, outpath):
    plt.figure(figsize=(8.8, 4.8))
    plt.plot(x_order, y_median, marker="o", label="median")
    # IQR band
    plt.fill_between(x_order, y_q1, y_q3, alpha=0.2, label="IQR (25%-75%)")
    plt.xticks(rotation=25, ha="right")
    plt.title(title)
    plt.ylabel(ylabel)
    plt.legend()
    savefig(outpath)

def safe_log10(series):
    s = pd.Series(series).astype(float)
    s = s.replace([np.inf, -np.inf], np.nan)
    s = s.where(s > 0, np.nan)
    return np.log10(s)


# ============================================================
# 主绘图逻辑
# ============================================================

def main():
    ensure_dir(OUT_DIR)

    if not os.path.exists(RESULTS_CSV):
        raise FileNotFoundError(f"Cannot find {RESULTS_CSV}. Put this script next to it or set RESULTS_CSV path.")

    df = pd.read_csv(RESULTS_CSV)

    # 基本列检查
    need_cols = [
        "temp_folder", "file",
        "soc_rmse", "eta0", "phi", "k_heat", "k_cool",
        "t_star_soc_data_s", "t_star_soc_model_s", "t_star_soc_err_s",
        "Tamb_est", "soc_min"
    ]
    for c in need_cols:
        if c not in df.columns:
            print(f"[WARN] Missing column: {c}")

    # 温度数值列（用于排序）
    df["temp_C"] = df["temp_folder"].astype(str).apply(parse_temp_from_folder)

    # paired mask：同时有 data & model 的 t*
    df["paired_tstar"] = df["t_star_soc_data_s"].notna() & df["t_star_soc_model_s"].notna()

    # --------------------------------------------------------
    # 图 1：有效样本数柱状图（data/model/paired）
    # --------------------------------------------------------
    counts = df.groupby("temp_folder").agg(
        n_total=("file", "count"),
        n_data=("t_star_soc_data_s", lambda x: x.notna().sum()),
        n_model=("t_star_soc_model_s", lambda x: x.notna().sum()),
        n_paired=("paired_tstar", "sum")
    ).reset_index()

    # 排序
    counts["temp_C"] = counts["temp_folder"].apply(parse_temp_from_folder)
    counts = counts.sort_values("temp_C")

    plt.figure(figsize=(9.5, 4.8))
    x = np.arange(len(counts))
    w = 0.25
    plt.bar(x - w, counts["n_data"], width=w, label="data t* count")
    plt.bar(x,     counts["n_model"], width=w, label="model t* count")
    plt.bar(x + w, counts["n_paired"], width=w, label="paired count")
    plt.xticks(x, counts["temp_folder"], rotation=25, ha="right")
    plt.title("Valid sample counts for SOC-based t* (data / model / paired)")
    plt.ylabel("count")
    plt.legend()
    savefig(os.path.join(OUT_DIR, "fig01_tstar_valid_counts.png"))

    # --------------------------------------------------------
    # 图 2：t* vs 温度（paired median 修复版 + IQR）
    # --------------------------------------------------------
    df_p = df[df["paired_tstar"]].copy()
    if len(df_p) == 0:
        print("[WARN] No paired rows found. Fig02 cannot be drawn.")
    else:
        grp = df_p.groupby("temp_folder")

        rows = []
        for k, sub in grp:
            q1_d, med_d, q3_d = robust_iqr(sub["t_star_soc_data_s"])
            q1_m, med_m, q3_m = robust_iqr(sub["t_star_soc_model_s"])
            rows.append({
                "temp_folder": k,
                "temp_C": parse_temp_from_folder(k),
                "d_q1": q1_d, "d_med": med_d, "d_q3": q3_d,
                "m_q1": q1_m, "m_med": med_m, "m_q3": q3_m,
                "n": len(sub)
            })

        tt = pd.DataFrame(rows).sort_values("temp_C")

        plt.figure(figsize=(9.5, 4.8))
        xlabels = tt["temp_folder"].tolist()

        plt.plot(xlabels, tt["d_med"], marker="o", label="Data median (paired)")
        plt.fill_between(xlabels, tt["d_q1"], tt["d_q3"], alpha=0.2)

        plt.plot(xlabels, tt["m_med"], marker="o", label="Model median (paired)")
        plt.fill_between(xlabels, tt["m_q1"], tt["m_q3"], alpha=0.2)

        plt.xticks(rotation=25, ha="right")
        plt.title("Time-to-Empty (SOC-based t*) vs Temperature (paired median + IQR)")
        plt.ylabel("t* (s) to SOC <= s_min")
        plt.legend()
        savefig(os.path.join(OUT_DIR, "fig02_tstar_vs_temp_paired_median_iqr.png"))

    # --------------------------------------------------------
    # 图 3：t* 误差箱线图（paired）
    # --------------------------------------------------------
    if len(df_p) > 0 and df_p["t_star_soc_err_s"].notna().sum() > 0:
        boxplot_by_group(
            df_p, "temp_folder", "t_star_soc_err_s",
            "t* Error Distribution by Temperature (paired rows)",
            "t*_model - t*_data (s)",
            os.path.join(OUT_DIR, "fig03_tstar_error_boxplot.png")
        )
    else:
        print("[WARN] No valid t_star_soc_err_s for boxplot.")

    # --------------------------------------------------------
    # 图 4：SOC RMSE 箱线图
    # --------------------------------------------------------
    boxplot_by_group(
        df, "temp_folder", "soc_rmse",
        "SOC Fit RMSE Distribution by Temperature",
        "RMSE(SOC)",
        os.path.join(OUT_DIR, "fig04_soc_rmse_boxplot.png")
    )

    # --------------------------------------------------------
    # 图 5：参数趋势（median + IQR）
    # --------------------------------------------------------
    def param_trend(param, title, ylabel, outname, use_log10=False):
        g = df.groupby("temp_folder")[param]
        rows = []
        for k, series in g:
            s = series.dropna()
            if use_log10:
                s = safe_log10(s)
            q1, med, q3 = robust_iqr(s)
            rows.append({"temp_folder": k, "temp_C": parse_temp_from_folder(k),
                         "q1": q1, "med": med, "q3": q3})
        tdf = pd.DataFrame(rows).sort_values("temp_C")
        if len(tdf) == 0:
            print(f"[WARN] No data for {param} trend plot.")
            return
        xlabels = tdf["temp_folder"].tolist()
        trend_iqr_plot(
            df, xlabels, tdf["temp_C"].to_numpy(),
            tdf["med"].to_numpy(), tdf["q1"].to_numpy(), tdf["q3"].to_numpy(),
            title, ylabel, os.path.join(OUT_DIR, outname)
        )

    param_trend("eta0",   "Estimated η0 by Temperature (median + IQR)", "eta0",
                "fig05_eta0_trend.png")
    param_trend("phi",    "Estimated φ by Temperature (median + IQR)", "phi",
                "fig06_phi_trend.png")
    param_trend("k_heat", "Estimated k_heat by Temperature (median + IQR)", "k_heat",
                "fig07_k_heat_trend.png")

    # k_cool 因为很多接近 0：给两张图
    param_trend("k_cool", "Estimated k_cool by Temperature (median + IQR)", "k_cool",
                "fig08_k_cool_trend.png")
    param_trend("k_cool", "Estimated log10(k_cool) by Temperature (median + IQR)", "log10(k_cool)",
                "fig09_log10_k_cool_trend.png", use_log10=True)

    # --------------------------------------------------------
    # 图 6-7：代表性文件的 SOC/T 曲线对比
    # 注意：results csv 里没有整条 time series 的 s_hat, T_hat
    # 你原脚本只在 run_one_file(plot=True) 时 show()，并没有保存曲线数据。
    # 因此这里提供两种方案：
    # A) 如果你已经把每个文件的 s_hat/T_hat 存成 npy/csv（不在当前结果里），这里可直接读；
    # B) 否则：这个脚本只负责“挑代表文件”，并输出列表，提示你用原脚本 plot=True 生成对比图。
    # --------------------------------------------------------

    # 自动挑代表：每个温度从 paired 里选 |err| 最小的那条
    reps_auto = {}
    if len(df_p) > 0:
        for temp, sub in df_p.groupby("temp_folder"):
            sub2 = sub.dropna(subset=["t_star_soc_err_s"])
            if len(sub2) == 0:
                continue
            best_row = sub2.loc[(sub2["t_star_soc_err_s"].abs()).idxmin()]
            reps_auto[temp] = best_row["file"]

    # 合并手动指定优先
    reps = dict(reps_auto)
    reps.update(REP_FILES)

    rep_table = []
    for temp, fname in reps.items():
        sub = df[(df["temp_folder"] == temp) & (df["file"] == fname)]
        if len(sub) == 0:
            rep_table.append([temp, fname, "NOT FOUND in results csv"])
            continue
        r = sub.iloc[0]
        rep_table.append([
            temp, fname,
            f"soc_rmse={r.get('soc_rmse', np.nan):.6g}",
            f"t*_data={r.get('t_star_soc_data_s', np.nan)}",
            f"t*_model={r.get('t_star_soc_model_s', np.nan)}",
            f"err={r.get('t_star_soc_err_s', np.nan)}"
        ])

    rep_df = pd.DataFrame(rep_table, columns=["temp_folder", "file", "soc_rmse", "t*_data", "t*_model", "err"])
    rep_df.to_csv(os.path.join(OUT_DIR, "representative_files_to_plot.csv"), index=False)

    # 输出提示
    print("\n[INFO] Saved all figures into:", OUT_DIR)
    print("[INFO] Saved representative file list:", os.path.join(OUT_DIR, "representative_files_to_plot.csv"))
    print("\n[NOTE] This results CSV does NOT contain full SOC/T time series (s_hat/T_hat).")
    print("       If you want overlay plots (SOC data vs SOC model; T data vs T model),")
    print("       you have two options:")
    print("       (1) Re-run your original solver script with plot_one=True for those files; or")
    print("       (2) Modify the solver to save s_hat/T_hat arrays per file, then this plot script can load and draw them.")


if __name__ == "__main__":
    main()
