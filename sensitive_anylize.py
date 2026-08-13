import numpy as np
import pandas as pd

def stability_dxomark(csv_path, V_nom=3.85, s_min=0.05, B=2000, seed=0):
    df = pd.read_csv(csv_path)

    # require these columns from your dxomark output
    # device, E_Wh_est, P_light_W, P_moderate_W, P_intense_W
    scenarios = ["light", "moderate", "intense"]
    Pcols = {"light":"P_light_W", "moderate":"P_moderate_W", "intense":"P_intense_W"}

    # ---- CV per scenario
    stats = []
    for sc in scenarios:
        x = pd.to_numeric(df[Pcols[sc]], errors="coerce").dropna().to_numpy()
        mu, sd = np.mean(x), np.std(x, ddof=1)
        cv = sd / mu if mu > 0 else np.nan
        stats.append([sc, mu, sd, cv, np.quantile(x,0.25), np.quantile(x,0.5), np.quantile(x,0.75)])
    df_stats = pd.DataFrame(stats, columns=["scenario","mean_W","std_W","CV","Q1","median","Q3"])

    # ---- Spearman rank correlation across scenarios
    def spearman(a, b):
        # simple spearman via rank
        ra = pd.Series(a).rank().to_numpy()
        rb = pd.Series(b).rank().to_numpy()
        return np.corrcoef(ra, rb)[0,1]

    corr = {}
    for a, b in [("light","moderate"), ("moderate","intense"), ("light","intense")]:
        x = pd.to_numeric(df[Pcols[a]], errors="coerce")
        y = pd.to_numeric(df[Pcols[b]], errors="coerce")
        m = x.notna() & y.notna()
        corr[f"{a}_vs_{b}"] = spearman(x[m].to_numpy(), y[m].to_numpy())

    # ---- bootstrap CI for t* median per scenario
    rng = np.random.default_rng(seed)
    E = pd.to_numeric(df["E_Wh_est"], errors="coerce").to_numpy()

    ci = {}
    for sc in scenarios:
        P = pd.to_numeric(df[Pcols[sc]], errors="coerce").to_numpy()
        mask = np.isfinite(E) & np.isfinite(P) & (P>0)
        E2, P2 = E[mask], P[mask]
        n = len(E2)
        if n < 10:
            ci[sc] = (np.nan, np.nan, np.nan)
            continue

        tstar = (E2*(1-s_min)/P2) * 3600.0  # seconds
        boots = []
        for _ in range(B):
            idx = rng.integers(0, n, size=n)
            boots.append(np.nanmedian(tstar[idx]))
        boots = np.array(boots)
        ci[sc] = (float(np.nanmedian(tstar)),
                  float(np.quantile(boots, 0.025)),
                  float(np.quantile(boots, 0.975)))

    df_ci = pd.DataFrame([(k,)+v for k,v in ci.items()],
                         columns=["scenario","tstar_median_s","CI2.5_s","CI97.5_s"])

    return df_stats, corr, df_ci


import numpy as np
import pandas as pd

def rolling_window_fit(df_day, window_minutes=120, step_minutes=30,
                       freq="30s", smooth_win=21,
                       Q_nom_Ah=5.0, rest_quantile=0.25, first_minutes_amb=30, s_min=0.05):
    """
    df_day: already loaded + filtered + has Datetime, soc, V, T
    Requires your existing functions:
      - resample_regular, compute_time_axis, compute_derivatives,
      - estimate_Tamb, fit_voc_quasi_rest, fit_thermal_nnls, t_star_by_soc
    """
    df_day = df_day.sort_values("Datetime").reset_index(drop=True)
    t0 = df_day["Datetime"].iloc[0]
    t1 = df_day["Datetime"].iloc[-1]

    win = pd.Timedelta(minutes=window_minutes)
    step = pd.Timedelta(minutes=step_minutes)

    rows = []
    cur = t0
    while cur + win <= t1:
        seg = df_day[(df_day["Datetime"] >= cur) & (df_day["Datetime"] < cur + win)].copy()
        if len(seg) < 200:
            cur += step
            continue

        # reuse your existing per-day pipeline but without saving plots
        df = resample_regular(seg, freq=freq)
        t_sec = compute_time_axis(df)
        soc = df["soc"].to_numpy()
        V = df["V"].to_numpy()
        T = df["T"].to_numpy()

        soc_s, T_s, dsdt, dTdt, dt = compute_derivatives(t_sec, soc, T, smooth_win=smooth_win)
        Q_nom_C = Q_nom_Ah * 3600.0
        P_proxy = np.clip(-(dsdt) * Q_nom_C * V, -200.0, 200.0)

        df_tmp = df.copy()
        df_tmp["t_sec"] = t_sec
        df_tmp["T_s"] = T_s
        Tamb = estimate_Tamb(df_tmp, P_proxy, first_minutes=first_minutes_amb, low_quantile=0.1)

        voc_params, _, voc_rmse, voc_n = fit_voc_quasi_rest(soc_s, T_s, V, dsdt,
                                                            Tref=25.0, rest_quantile=rest_quantile)

        k_heat, k_cool, thermal_rmse, _ = fit_thermal_nnls(P_proxy, T_s, t_sec, Tamb)
        t_star = t_star_by_soc(t_sec, soc_s, s_min=s_min)

        rows.append({
            "window_start": cur,
            "window_end": cur + win,
            "n_points": len(df),
            "Tamb": Tamb,
            "k_heat": k_heat,
            "k_cool": k_cool,
            "thermal_rmse": thermal_rmse,
            "Voc_rmse": voc_rmse,
            "Voc_n": voc_n,
            "t_star_soc_s": t_star
        })

        cur += step

    return pd.DataFrame(rows)

