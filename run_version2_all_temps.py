import os
import glob
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import lsq_linear
import matplotlib.pyplot as plt

# ============================================================
# Global calibrated / literature-supported constants
# ============================================================

# Battery nominal capacity (Ah)
# Literature: typical 3–4 Ah (3000–4000 mAh), high-capacity designs up to ~6 Ah
Q_NOM_AH_DEFAULT = 4.93

# Reference temperature for Voc temperature coefficient (°C)
# Literature baseline: 25°C is a standard room-temperature reference
T_REF_C = 25.0

# Power threshold (W) for "rest/near-idle" detection when estimating Tamb
# Literature: 0.3–0.5 W
P_TH_W = 0.4

# Voltage cut-off (V) for optional t* definition (not the main metric)
V_CUT_V = 2.5


# ============================================================
# 0) 读取与预处理
# ============================================================

def load_cycle(csv_path: str):
    df = pd.read_csv(csv_path)

    # 兼容两种列名：你截图(大写) vs 你之前代码(小写)
    if set(["Time", "Voltage", "Current", "Temperature", "SOC"]).issubset(df.columns):
        df = df.rename(columns={
            "Time": "t", "Voltage": "V", "Current": "I", "Temperature": "T", "SOC": "soc"
        })
    elif set(["time", "V", "current", "T", "soc"]).issubset(df.columns):
        # 你自己的格式
        pass
    else:
        raise ValueError(f"Unknown columns in {csv_path}: {list(df.columns)}")

    for c in ["t", "V", "I", "T", "soc"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["t", "V", "I", "T", "soc"]).reset_index(drop=True)

    # SOC 若是 0-100 归一化
    if df["soc"].max() > 1.5:
        df["soc"] = df["soc"] / 100.0

    # dt
    dt = float(np.median(np.diff(df["t"].to_numpy())))
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(f"Bad dt in {csv_path}")

    # 关键：放电时很多数据电流为负，确保放电功率 P>0
    # 统一规则：P = - V * I
    df["P"] = -df["V"] * df["I"]

    return df, dt


def sanity_report(df, name=""):
    print("\n===", name, "===")
    print("t range:", float(df["t"].iloc[0]), "->", float(df["t"].iloc[-1]))
    print("T head:", df["T"].head(3).to_list())
    print("T min/mean/max:", float(df["T"].min()), float(df["T"].mean()), float(df["T"].max()))
    print("V min/mean/max:", float(df["V"].min()), float(df["V"].mean()), float(df["V"].max()))
    print("I min/mean/max:", float(df["I"].min()), float(df["I"].mean()), float(df["I"].max()))
    print("SOC start/end:", float(df["soc"].iloc[0]), float(df["soc"].iloc[-1]))


# ============================================================
# 1) Tamb 估计：前一段 + 功率近0
# ============================================================

def estimate_Tamb_by_power(df, P_th=0.5, first_seconds=600):
    sub = df[df["t"] <= df["t"].iloc[0] + first_seconds].copy()
    rest = sub[np.abs(sub["P"]) < P_th]
    if len(rest) < 50:
        return float(sub["T"].median())
    return float(rest["T"].median())


# ============================================================
# 2) Voc 拟合：低电流点 V≈Voc(s,T)
# Voc(s,T)=V0+v1*s+v2*s^2+chi*(T-Tref)
# ============================================================

def fit_voc(df, I_th=0.05, Tref=25.0):
    sub = df[np.abs(df["I"]) < I_th].copy()
    if len(sub) < 200:
        raise ValueError(f"Too few low-current points: {len(sub)}. Increase I_th.")

    s = sub["soc"].to_numpy()
    T = sub["T"].to_numpy()
    V = sub["V"].to_numpy()

    X = np.column_stack([np.ones_like(s), s, s**2, (T - Tref)])
    coef, *_ = np.linalg.lstsq(X, V, rcond=None)
    V0, v1, v2, chi = coef

    def Voc(s_val, T_val):
        return V0 + v1*s_val + v2*(s_val**2) + chi*(T_val - Tref)

    return (V0, v1, v2, chi, Tref), Voc


# ============================================================
# 3) phi(T) 估计：Q_eff / Q_nom
# Q_eff = ∫(-I) dt over discharge (P>0)
# ============================================================

def estimate_phi(df, dt, Q_nom_Ah=Q_NOM_AH_DEFAULT):
    Q_nom = Q_nom_Ah * 3600.0
    dis = df[df["P"] > 0].copy()
    if len(dis) < 10:
        raise ValueError("No discharge points (P>0).")

    Q_eff = float(np.sum((-dis["I"].to_numpy()) * dt))
    phi = Q_eff / Q_nom
    return phi, Q_eff, Q_nom


# ============================================================
# 4) 热参数 NNLS：dT/dt = k_heat*P - k_cool*(T-Tamb)
# ============================================================

def fit_thermal_nnls(df, dt, T_amb):
    T = df["T"].to_numpy()
    P = df["P"].to_numpy()

    # 不要筛太狠：只去掉极小功率噪声
    mask = P > np.percentile(P, 5)
    Tm = T[mask]
    Pm = P[mask]

    dTdt = (Tm[1:] - Tm[:-1]) / dt
    X = np.column_stack([Pm[:-1], -(Tm[:-1] - T_amb)])

    # k_heat>=0, k_cool>=0
    res = lsq_linear(X, dTdt, bounds=(0, np.inf))
    k_heat = float(res.x[0])
    k_cool = float(res.x[1])
    return k_heat, k_cool, float(res.cost)


# ============================================================
# 5) 版本2 ODE：ds/dt 与 dT/dt
# ds/dt = - P / (Voc * (Q_nom*phi)) * 1/eta0
# ============================================================

def run_version2(df, dt, Voc_func, phi, k_heat, k_cool, T_amb,
                 eta0=0.95, Q_nom_Ah=Q_NOM_AH_DEFAULT):
    t = df["t"].to_numpy()
    P = df["P"].to_numpy()

    Q_nom = Q_nom_Ah * 3600.0
    C_eff = Q_nom * phi

    def P_of_t(tt):
        return float(np.interp(tt, t, P))

    def rhs(tt, y):
        s, Temp = y
        s = float(np.clip(s, 0.0, 1.0))
        Temp = float(Temp)

        Ptt = P_of_t(tt)
        Voc = float(Voc_func(s, Temp))
        Voc = max(Voc, 1e-3)

        dsdt = -(Ptt / (Voc * C_eff)) * (1.0 / eta0)
        dTdt = k_heat * Ptt - k_cool * (Temp - T_amb)
        return [dsdt, dTdt]

    s0 = float(df["soc"].iloc[0])
    T0 = float(df["T"].iloc[0])

    sol = solve_ivp(rhs, (t[0], t[-1]), [s0, T0], t_eval=t, max_step=dt)
    return sol.t, sol.y[0], sol.y[1]


def calibrate_eta0(df, dt, Voc_func, phi, k_heat, k_cool, T_amb, eta_grid=None):
    if eta_grid is None:
        eta_grid = np.linspace(0.85, 1.00, 31)

    soc_true = df["soc"].to_numpy()
    best = {"eta0": None, "rmse": np.inf, "s_hat": None, "T_hat": None}

    for eta0 in eta_grid:
        t, s_hat, T_hat = run_version2(df, dt, Voc_func, phi, k_heat, k_cool, T_amb, eta0=float(eta0))
        rmse = float(np.sqrt(np.mean((s_hat - soc_true) ** 2)))
        if rmse < best["rmse"]:
            best.update({"eta0": float(eta0), "rmse": rmse, "s_hat": s_hat, "T_hat": T_hat})

    return best


# ============================================================
# 6) t*：用 V<=2.5V（插值）
# ============================================================

def t_star_by_voltage_interp(df, V_cut=2.5):
    t = df["t"].to_numpy()
    V = df["V"].to_numpy()
    idx = np.where(V <= V_cut)[0]
    if len(idx) == 0:
        return np.nan
    i = int(idx[0])
    if i == 0:
        return float(t[0])
    t0, t1 = t[i-1], t[i]
    V0, V1 = V[i-1], V[i]
    if V1 == V0:
        return float(t1)
    return float(t0 + (V_cut - V0) * (t1 - t0) / (V1 - V0))


# ============================================================
# 7) 单文件跑通：返回一行结果
# ============================================================

def run_one_file(csv_path, plot=False):
    df, dt = load_cycle(csv_path)

    # sanity（推荐保留）
    sanity_report(df, name=os.path.basename(csv_path))

    # Tamb
    T_amb = estimate_Tamb_by_power(df, P_th=P_TH_W, first_seconds=600)


    # Voc
    voc_params, Voc = fit_voc(df, I_th=0.05, Tref=T_REF_C)

    # phi
    phi, Q_eff, Q_nom = estimate_phi(df, dt, Q_nom_Ah=Q_NOM_AH_DEFAULT)

    # 热参数
    k_heat, k_cool, thermal_cost = fit_thermal_nnls(df, dt, T_amb)

    # eta0 校准
    best = calibrate_eta0(df, dt, Voc, phi, k_heat, k_cool, T_amb)

    # t*：SOC-based（推荐）
    s_min = 0.10  # 你可以改成 0.05 / 0.1，建议先用 0.10
    t_star_soc_data_val = t_star_soc_data(df, s_min=s_min)
    t_star_soc_model_val = t_star_by_soc_interp_from_arrays(df["t"].to_numpy(), best["s_hat"], s_min=s_min)

    # 旧的电压阈值 t*（可留作参考，不用于主验证）
    t_star_v = t_star_by_voltage_interp(df, V_cut=2.5)

    if plot:
        t = df["t"].to_numpy()
        plt.figure()
        plt.plot(t, df["soc"].to_numpy(), label="SOC data")
        plt.plot(t, best["s_hat"], label="SOC model")
        plt.legend(); plt.xlabel("t(s)"); plt.ylabel("SOC"); plt.title(os.path.basename(csv_path)+" SOC")
        plt.show()

        plt.figure()
        plt.plot(t, df["T"].to_numpy(), label="T data")
        plt.plot(t, best["T_hat"], label="T model")
        plt.legend(); plt.xlabel("t(s)"); plt.ylabel("T(C)"); plt.title(os.path.basename(csv_path)+" T")
        plt.show()

    return {
        "file": os.path.basename(csv_path),
        "dt": dt,
        "Tamb_est": T_amb,
        "phi": phi,
        "Qeff_C": Q_eff,
        "k_heat": k_heat,
        "k_cool": k_cool,
        "eta0": best["eta0"],
        "soc_rmse": best["rmse"],

        # 新增：SOC-based t*
        "soc_min": s_min,
        "t_star_soc_data_s": t_star_soc_data_val,
        "t_star_soc_model_s": t_star_soc_model_val,
        "t_star_soc_err_s": (t_star_soc_model_val - t_star_soc_data_val)
                            if (np.isfinite(t_star_soc_model_val) and np.isfinite(t_star_soc_data_val)) else np.nan,

        # 可选保留：电压阈值 t*
        "t_star_vcut_s": t_star_v,

        "Voc_params": voc_params,
        "thermal_cost": thermal_cost
    }



# ============================================================
# 8) 批量跑一个温度文件夹：输出汇总
# ============================================================

def run_folder(folder_path, plot_one=False):
    files = sorted(glob.glob(os.path.join(folder_path, "*.csv")))
    if not files:
        raise ValueError(f"No csv files in {folder_path}")

    rows = []
    for i, f in enumerate(files):
        row = run_one_file(f, plot=(plot_one and i == 0))
        rows.append(row)

    out = pd.DataFrame(rows)
    return out


def summarize_by_temp(df_results: pd.DataFrame, temp_name: str):
    # 核心统计：以 SOC-based t* 为主（数据与模型都留）
    core_cols = [
        "Tamb_est", "phi", "k_heat", "k_cool", "eta0", "soc_rmse",
        "t_star_soc_data_s", "t_star_soc_model_s", "t_star_soc_err_s"
    ]
    summary = df_results[core_cols].describe().T
    summary.insert(0, "temp", temp_name)
    return summary.reset_index().rename(columns={"index": "metric"})    

def t_star_by_soc_interp_from_arrays(t, soc, s_min=0.10):
    """
    给定数组 t, soc（同长度），返回 soc 首次降到 s_min 的时间（线性插值）
    若从未到达，返回 np.nan
    """
    t = np.asarray(t, dtype=float)
    soc = np.asarray(soc, dtype=float)

    idx = np.where(soc <= s_min)[0]
    if len(idx) == 0:
        return np.nan

    i = int(idx[0])
    if i == 0:
        return float(t[0])

    t0, t1 = float(t[i-1]), float(t[i])
    s0, s1 = float(soc[i-1]), float(soc[i])

    # 如果刚好相等或数值异常，直接返回 t1
    if s1 == s0:
        return float(t1)

    # 线性插值：求 soc(t*) = s_min
    # soc(t) = s0 + (s1-s0)*(t-t0)/(t1-t0)
    # => t = t0 + (s_min - s0)*(t1-t0)/(s1-s0)
    return float(t0 + (s_min - s0) * (t1 - t0) / (s1 - s0))


def t_star_soc_data(df, s_min=0.10):
    """数据 SOC 的 t*（插值）"""
    return t_star_by_soc_interp_from_arrays(df["t"].to_numpy(), df["soc"].to_numpy(), s_min=s_min)


# ============================================================
# 9) 主程序：跑所有温度
# ============================================================

def main():
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    BASE_DIR = os.path.join(SCRIPT_DIR, "data")

    # 你改这里：温度文件夹名（按你数据的实际文件夹名）
    TEMP_FOLDERS = [
        "JY_SOC_5deg",
        "JY_SOC_15deg",
        "JY_SOC_25deg",
        "JY_SOC_35deg",
        "JY_SOC_45deg",
    ]

    all_summaries = []
    all_results = []

    for temp_folder in TEMP_FOLDERS:
        folder_path = os.path.join(BASE_DIR, temp_folder)
        print("\n\n==============================")
        print("Running folder:", folder_path)
        print("==============================")

        df_res = run_folder(folder_path, plot_one=False)
        df_res.insert(0, "temp_folder", temp_folder)

        all_results.append(df_res)

        summ = summarize_by_temp(df_res, temp_folder)
        all_summaries.append(summ)

    results = pd.concat(all_results, ignore_index=True)
    summaries = pd.concat(all_summaries, ignore_index=True)

    # 保存
    results.to_csv("version2_results_all_files.csv", index=False)
    summaries.to_csv("version2_summary_by_temp.csv", index=False)

    print("\nSaved: version2_results_all_files.csv")
    print("Saved: version2_summary_by_temp.csv")

    # 画一张：t* vs temp（用 Tamb_est 的中位数近似温度）
    # 注：temp_folder 名字里有度数也行，你可以解析出来
    med_data = results.groupby("temp_folder")["t_star_soc_data_s"].median().reset_index()
    med_model = results.groupby("temp_folder")["t_star_soc_model_s"].median().reset_index()

    plt.figure()
    plt.plot(med_data["temp_folder"], med_data["t_star_soc_data_s"].to_numpy(), marker="o", label="Data (SOC-based t*)")
    plt.plot(med_model["temp_folder"], med_model["t_star_soc_model_s"].to_numpy(), marker="o", label="Model (SOC-based t*)")
    plt.xticks(rotation=30)
    plt.ylabel("t* (s) to SOC <= s_min")
    plt.title("Time-to-Empty (SOC-based) vs Temperature Folder")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
