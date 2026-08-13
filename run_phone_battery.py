import os
import glob
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import lsq_linear


# ============================================================
# Utils
# ============================================================

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def robust_dt_seconds(t_seconds: np.ndarray) -> float:
    dt = np.median(np.diff(t_seconds))
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Bad dt computed from timestamps.")
    return float(dt)

def rolling_smooth(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1:
        return x.copy()
    return (
        pd.Series(x)
        .rolling(win, center=True, min_periods=max(3, win // 2))
        .median()
        .to_numpy()
    )

def normalize_freq(freq: str) -> str:
    """
    Pandas is deprecating uppercase 'S'. Normalize to lowercase.
    Examples: '30S' -> '30s', '1Min' -> '1min' (still ok), '10T' -> '10t'
    """
    if isinstance(freq, str):
        return freq.strip().lower()
    return freq


# ============================================================
# 1) Load & preprocess phone_battery CSV
# Expected columns (case-insensitive):
# Datetime, Status, Health, Level, Scale, Plugged, Voltage, Temperature
#
# Special case: JY_SOC dataset (Time, Voltage, Current, Temperature, SOC)
# ============================================================

def load_phone_battery_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # normalize column names
    df.columns = [c.strip() for c in df.columns]
    colmap = {c.lower(): c for c in df.columns}

    # ---------- special case: JY_SOC dataset ----------
    jy_required = {"time", "voltage", "current", "temperature", "soc"}
    if jy_required.issubset(set(colmap.keys())):
        t = pd.to_numeric(df[colmap["time"]], errors="coerce")
        df = df.loc[t.notna()].copy()
        t = t.loc[t.notna()].to_numpy()

        # synthetic Datetime from seconds
        df["Datetime"] = pd.Timestamp("1970-01-01") + pd.to_timedelta(t, unit="s")

        df["Voltage"] = pd.to_numeric(df[colmap["voltage"]], errors="coerce")
        df["Current"] = pd.to_numeric(df[colmap["current"]], errors="coerce")
        df["Temperature"] = pd.to_numeric(df[colmap["temperature"]], errors="coerce")
        df["SOC"] = pd.to_numeric(df[colmap["soc"]], errors="coerce")

        df = df.dropna(subset=["Datetime", "Voltage", "Current", "Temperature", "SOC"]).copy()

        # SOC maybe 0-100
        if df["SOC"].max() > 1.5:
            df["SOC"] = df["SOC"] / 100.0

        # unify
        df["soc"] = df["SOC"].clip(0.0, 1.0)
        df["V"] = df["Voltage"]
        df["T"] = df["Temperature"]
        df["I"] = df["Current"]

        df = df.sort_values("Datetime").drop_duplicates(subset=["Datetime"]).reset_index(drop=True)
        return df
    # ---------- end JY_SOC special case ----------

    required = ["datetime", "status", "level", "scale", "plugged", "voltage", "temperature"]
    for r in required:
        if r not in colmap:
            raise ValueError(f"Missing column '{r}' in {path}. Found: {list(df.columns)}")

    # parse datetime
    df["Datetime"] = pd.to_datetime(df[colmap["datetime"]], errors="coerce")
    df = df.dropna(subset=["Datetime"]).copy()

    # normalize Status/Plugged
    df["Status"] = df[colmap["status"]].astype(str).str.strip().str.lower()

    plug = df[colmap["plugged"]]
    # IMPORTANT: in your dataset unplugged appears as NaN
    df["Plugged"] = plug.fillna("none").astype(str).str.strip().str.lower()

    # Keep "discharging" segments; keep unplugged if possible
    # (We keep unplugged only. If you later want discharging regardless of plug, loosen this.)
    df = df[
        (df["Status"].isin(["discharging", "discharge"])) &
        (df["Plugged"].isin(["none", "unplugged", "0", "false", "not_plugged", "not plugged"]))
    ].copy()

    # numeric
    df["Level"] = pd.to_numeric(df[colmap["level"]], errors="coerce")
    df["Scale"] = pd.to_numeric(df[colmap["scale"]], errors="coerce")
    df["Voltage_mV"] = pd.to_numeric(df[colmap["voltage"]], errors="coerce")
    df["Temperature_C"] = pd.to_numeric(df[colmap["temperature"]], errors="coerce")
    df = df.dropna(subset=["Level", "Scale", "Voltage_mV", "Temperature_C"]).copy()

    # SOC in [0,1]
    df["soc"] = (df["Level"] / df["Scale"]).clip(0.0, 1.0)

    # V in volts
    df["V"] = df["Voltage_mV"] / 1000.0

    # T in C
    df["T"] = df["Temperature_C"]

    # sort & drop duplicate timestamps
    df = df.sort_values("Datetime").drop_duplicates(subset=["Datetime"]).reset_index(drop=True)
    return df


def split_by_day(df: pd.DataFrame):
    df = df.copy()
    df["date"] = df["Datetime"].dt.date
    days = []
    for d, g in df.groupby("date"):
        g = g.sort_values("Datetime").reset_index(drop=True)
        days.append((str(d), g))
    return days


def resample_regular(g: pd.DataFrame, freq="30s") -> pd.DataFrame:
    """
    Resample to regular interval to stabilize numerical derivatives.
    """
    freq = normalize_freq(freq)
    g = g.set_index("Datetime").sort_index()
    g2 = g[["soc", "V", "T"]].resample(freq).mean()
    g2 = g2.interpolate(limit_direction="both")
    g2 = g2.reset_index()
    return g2


# ============================================================
# 2) Build P_proxy from SOC derivative
# P_proxy = -(ds/dt) * Q_nom_C * V
# where Q_nom_C = Q_nom_Ah * 3600
# ============================================================

def compute_time_axis(df_day: pd.DataFrame) -> np.ndarray:
    t0 = df_day["Datetime"].iloc[0]
    t_sec = (df_day["Datetime"] - t0).dt.total_seconds().to_numpy()
    return t_sec

def compute_derivatives(t_sec, soc, T, smooth_win=11):
    # smooth raw signals
    soc_s = rolling_smooth(soc, smooth_win)
    T_s   = rolling_smooth(T, smooth_win)

    # enforce monotone non-increasing SOC during discharge
    # (phone battery Level has bounce noise)
    soc_mono = np.minimum.accumulate(soc_s)

    dt = robust_dt_seconds(t_sec)

    # derivatives
    dsdt = np.gradient(soc_mono, dt)
    dTdt = np.gradient(T_s, dt)

    return soc_s, soc_mono, T_s, dsdt, dTdt, dt



# ============================================================
# 3) Estimate Tamb (more robust than "early low-power")
# Use low-quantile of smoothed temperature as ambient proxy
# ============================================================

def estimate_Tamb(df_day: pd.DataFrame, q: float = 0.05) -> float:
    T = df_day["T_s"].to_numpy()
    if len(T) == 0:
        return np.nan
    return float(np.quantile(T, q))


# ============================================================
# 4) Fit Voc(s,T) using quasi-rest points (|ds/dt| small)
# Voc = V0 + v1*s + v2*s^2 + chi*(T-Tref)
# ============================================================

def fit_voc_quasi_rest(soc_s, T_s, V, dsdt, Tref=25.0, rest_quantile=0.25):
    thr = np.quantile(np.abs(dsdt), rest_quantile)
    mask = np.abs(dsdt) <= thr

    if mask.sum() < 50:
        idx = np.argsort(np.abs(dsdt))[:min(200, len(dsdt))]
        mask = np.zeros_like(dsdt, dtype=bool)
        mask[idx] = True

    s = soc_s[mask]
    T = T_s[mask]
    y = V[mask]

    X = np.column_stack([np.ones_like(s), s, s**2, (T - Tref)])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    V0, v1, v2, chi = map(float, coef)

    def Voc_func(sv, Tv):
        return V0 + v1 * sv + v2 * (sv ** 2) + chi * (Tv - Tref)

    y_hat = X @ coef
    rmse = float(np.sqrt(np.mean((y_hat - y) ** 2)))

    return (V0, v1, v2, chi, float(Tref)), Voc_func, rmse, int(mask.sum())


# ============================================================
# 5) Fit thermal model via NNLS:
# dT/dt = k_heat*P - k_cool*(T - Tamb)
#
# IMPORTANT:
# - For phone logs, SOC can "bounce" -> ds/dt can be >0 -> P_proxy < 0.
# - Use only discharge-consistent points (P_proxy > 0) to fit thermal model.
# ============================================================

def fit_thermal_nnls(P_proxy, T_s, t_sec, Tamb):
    dt = robust_dt_seconds(t_sec)
    dTdt = np.gradient(T_s, dt)

    # Keep discharge-consistent segments only
    mask = (P_proxy > 0)

    # remove tiny-power noisy region among remaining
    if mask.sum() > 50:
        thr = np.quantile(P_proxy[mask], 0.05)
        mask = mask & (P_proxy >= thr)

    if mask.sum() < 50:
        # fallback: still try with whatever positive-P points we have
        mask = (P_proxy > 0)

    if mask.sum() < 10:
        # not enough signal -> return near-zero parameters with diagnostic
        return 0.0, 0.0, float("nan"), float("nan")

    Y = dTdt[mask]
    X = np.column_stack([P_proxy[mask], -(T_s[mask] - Tamb)])

    res = lsq_linear(X, Y, bounds=(0, np.inf))
    k_heat = float(res.x[0])
    k_cool = float(res.x[1])

    Y_hat = X @ res.x
    rmse = float(np.sqrt(np.mean((Y_hat - Y) ** 2)))

    return k_heat, k_cool, rmse, float(res.cost)


# ============================================================
# 6) TTE by SOC threshold
# t* = inf{ t: s(t) <= s_min }
# ============================================================

def t_star_by_soc(t_sec, soc_series, s_min=0.05, start_margin=1e-6):
    """
    Return the first time when SOC crosses below s_min.
    If SOC at start is already <= s_min (within margin), return NaN (not observable).
    """
    soc0 = float(soc_series[0])
    if soc0 <= s_min + start_margin:
        return np.nan

    idx = np.where(soc_series <= s_min)[0]
    if len(idx) == 0:
        return np.nan

    i = int(idx[0])
    if i == 0:
        return np.nan  # already handled, but keep safe

    # linear interpolation
    t0, t1 = t_sec[i-1], t_sec[i]
    s0, s1 = soc_series[i-1], soc_series[i]
    if s1 == s0:
        return float(t1)
    return float(t0 + (s_min - s0) * (t1 - t0) / (s1 - s0))



# ============================================================
# 7) Per-day pipeline
# ============================================================

def process_one_day(day_name, df_raw_day, out_dir,
                    Q_nom_Ah=5.0, freq="30s",
                    smooth_win=11, Tref=25.0,
                    rest_quantile=0.25,
                    s_min=0.05,
                    make_plots=True):

    df = resample_regular(df_raw_day, freq=freq)
    t_sec = compute_time_axis(df)
    soc = df["soc"].to_numpy()
    V = df["V"].to_numpy()
    T = df["T"].to_numpy()

    soc_s, soc_mono, T_s, dsdt, dTdt, dt = compute_derivatives(
        t_sec, soc, T, smooth_win=smooth_win
    )


    # P_proxy from SOC derivative
    Q_nom_C = Q_nom_Ah * 3600.0  # Coulomb
    P_proxy = -(dsdt) * Q_nom_C * V  # Watts (approx)
    P_proxy = np.clip(P_proxy, -200.0, 200.0)

    df_out = df.copy()
    df_out["t_sec"] = t_sec
    df_out["soc_s"] = soc_s
    df_out["T_s"] = T_s
    df_out["dsdt"] = dsdt
    df_out["P_proxy_W"] = P_proxy
    df_out["soc_mono"] = soc_mono

    # Tamb (robust)
    Tamb = estimate_Tamb(df_out, q=0.05)

    # Voc fit (quasi-rest)
    voc_params, Voc_func, voc_rmse, voc_n = fit_voc_quasi_rest(
        soc_s=soc_s, T_s=T_s, V=V, dsdt=dsdt,
        Tref=Tref, rest_quantile=rest_quantile
    )

    # thermal fit (positive-P only)
    k_heat, k_cool, thermal_rmse, thermal_cost = fit_thermal_nnls(
        P_proxy=P_proxy, T_s=T_s, t_sec=t_sec, Tamb=Tamb
    )

    # TTE (may be NaN if data doesn't reach s_min)
    t_star = t_star_by_soc(t_sec, soc_s, s_min=s_min)

    # Save cleaned day
    day_csv = os.path.join(out_dir, f"{day_name}_processed.csv")
    df_out.to_csv(day_csv, index=False)

    # Plots
    if make_plots:
        # SOC
        plt.figure()
        plt.plot(t_sec / 3600.0, soc, label="SOC raw")
        plt.plot(t_sec / 3600.0, soc_s, label="SOC smooth")
        if np.isfinite(t_star):
            plt.axvline(t_star / 3600.0, linestyle="--", label=f"t* (s_min={s_min})")
        plt.xlabel("Time (h)")
        plt.ylabel("SOC")
        plt.title(f"{day_name} SOC")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{day_name}_soc.png"), dpi=200)
        plt.close()

        # Temperature
        plt.figure()
        plt.plot(t_sec / 3600.0, T, label="T raw")
        plt.plot(t_sec / 3600.0, T_s, label="T smooth")
        if np.isfinite(Tamb):
            plt.axhline(Tamb, linestyle="--", label="Tamb est (q=0.05)")
        plt.xlabel("Time (h)")
        plt.ylabel("Temperature (°C)")
        plt.title(f"{day_name} Temperature")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{day_name}_temp.png"), dpi=200)
        plt.close()

        # P_proxy
        plt.figure()
        plt.plot(t_sec / 3600.0, P_proxy, label="P_proxy (W)")
        plt.xlabel("Time (h)")
        plt.ylabel("Power proxy (W)")
        plt.title(f"{day_name} Power proxy from SOC derivative")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{day_name}_p_proxy.png"), dpi=200)
        plt.close()

        # Voc diagnostics
        V_pred = np.array([Voc_func(soc_s[i], T_s[i]) for i in range(len(soc_s))])
        plt.figure()
        plt.scatter(soc_s, V, s=6, alpha=0.4, label="V data")
        plt.scatter(soc_s, V_pred, s=6, alpha=0.4, label="Voc fit")
        plt.xlabel("SOC (smoothed)")
        plt.ylabel("Voltage (V)")
        plt.title(f"{day_name} Voc(s,T) fit (n={voc_n}, rmse={voc_rmse:.4f}V)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{day_name}_voc_fit.png"), dpi=200)
        plt.close()

        # Thermal residuals
        if np.isfinite(k_heat) and np.isfinite(k_cool) and (k_heat > 0 or k_cool > 0):
            dt_local = robust_dt_seconds(t_sec)
            dTdt_s = np.gradient(T_s, dt_local)
            dTdt_hat = k_heat * np.maximum(P_proxy, 0) - k_cool * (T_s - Tamb)
            resid = dTdt_s - dTdt_hat
            plt.figure()
            plt.plot(t_sec / 3600.0, resid, label="thermal residual (dT/dt)")
            plt.axhline(0.0, linestyle="--")
            plt.xlabel("Time (h)")
            plt.ylabel("Residual (°C/s)")
            plt.title(f"{day_name} Thermal residual (rmse={thermal_rmse})")
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, f"{day_name}_thermal_resid.png"), dpi=200)
            plt.close()

    # Summary stats: use positive P only for interpretability
    P_pos = P_proxy[P_proxy > 0]
    P_mean_pos = float(np.mean(P_pos)) if len(P_pos) else float(np.mean(P_proxy))
    P_p95_pos = float(np.quantile(P_pos, 0.95)) if len(P_pos) >= 10 else float(np.quantile(P_proxy, 0.95))

    result = {
        "day": day_name,
        "n_points": int(len(df_out)),
        "dt_seconds": float(dt),
        "Q_nom_Ah": float(Q_nom_Ah),
        "Tamb_est_C": float(Tamb) if np.isfinite(Tamb) else np.nan,
        "Voc_V0": voc_params[0],
        "Voc_v1": voc_params[1],
        "Voc_v2": voc_params[2],
        "Voc_chi": voc_params[3],
        "Voc_Tref": voc_params[4],
        "Voc_rmse_V": float(voc_rmse),
        "Voc_quasi_rest_n": int(voc_n),
        "k_heat": float(k_heat),
        "k_cool": float(k_cool),
        "thermal_rmse": float(thermal_rmse) if np.isfinite(thermal_rmse) else np.nan,
        "thermal_cost": float(thermal_cost) if np.isfinite(thermal_cost) else np.nan,
        "t_star_soc_s": float(t_star) if np.isfinite(t_star) else np.nan,
        "soc_start": float(soc_s[0]) if len(soc_s) else np.nan,
        "soc_end": float(soc_s[-1]) if len(soc_s) else np.nan,
        "T_start": float(T_s[0]) if len(T_s) else np.nan,
        "T_end": float(T_s[-1]) if len(T_s) else np.nan,
        "P_proxy_mean_W": P_mean_pos,
        "P_proxy_p95_W": P_p95_pos,
        "P_proxy_pos_frac": float(np.mean(P_proxy > 0)),
    }
    return result


# ============================================================
# 8) Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True,
                    help="Path to a phone_battery csv OR a folder containing csvs.")
    ap.add_argument("--out", default="outputs_phone_battery", help="Output directory.")
    ap.add_argument("--Q_nom_Ah", type=float, default=5.0, help="Nominal capacity in Ah (used for P_proxy).")
    ap.add_argument("--freq", default="30s", help="Resample frequency, e.g. 10s, 30s, 60s.")
    ap.add_argument("--smooth_win", type=int, default=11, help="Rolling median window for smoothing.")
    ap.add_argument("--Tref", type=float, default=25.0, help="Reference temperature for Voc.")
    ap.add_argument("--rest_quantile", type=float, default=0.25,
                    help="Fraction of smallest |ds/dt| points used for Voc fit (0.1~0.3).")
    ap.add_argument("--s_min", type=float, default=0.05, help="SOC threshold for TTE definition.")
    ap.add_argument("--no_plots", action="store_true", help="Disable plot output.")
    args = ap.parse_args()

    ensure_dir(args.out)

    # collect CSVs
    if os.path.isdir(args.input):
        csvs = sorted(glob.glob(os.path.join(args.input, "*.csv")))
        if not csvs:
            raise ValueError(f"No csv files found in folder: {args.input}")
    else:
        csvs = [args.input]

    all_results = []

    for path in csvs:
        df_all = load_phone_battery_csv(path)
        if df_all.empty:
            print(f"[WARN] After filtering, no usable rows in: {path}")
            continue

        days = split_by_day(df_all)
        if not days:
            print(f"[WARN] No day groups formed in: {path}")
            continue

        base = os.path.splitext(os.path.basename(path))[0]
        for day_name, df_day in days:
            tag = f"{base}_{day_name}"
            out_dir = os.path.join(args.out, tag)
            ensure_dir(out_dir)

            res = process_one_day(
                day_name=tag,
                df_raw_day=df_day,
                out_dir=out_dir,
                Q_nom_Ah=args.Q_nom_Ah,
                freq=args.freq,
                smooth_win=args.smooth_win,
                Tref=args.Tref,
                rest_quantile=args.rest_quantile,
                s_min=args.s_min,
                make_plots=(not args.no_plots),
            )
            all_results.append(res)

    df_res = pd.DataFrame(all_results)
    out_csv = os.path.join(args.out, "phone_battery_results_by_day.csv")
    df_res.to_csv(out_csv, index=False)

    print(f"\nSaved results: {out_csv}")

    if df_res.empty:
        print("No results produced. Check filters and input data.")
        return

    cols = ["day", "n_points", "Tamb_est_C", "k_heat", "k_cool", "t_star_soc_s", "P_proxy_mean_W", "P_proxy_pos_frac"]
    show_cols = [c for c in cols if c in df_res.columns]
    print(df_res.sort_values("day")[show_cols].to_string(index=False))


if __name__ == "__main__":
    main()
