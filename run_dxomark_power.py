import re
import os
import argparse
import numpy as np
import pandas as pd

# ---------------------------
# Helpers: column matching
# ---------------------------
def _norm(s: str) -> str:
    # remove ALL non-alphanum (also removes newlines, quotes)
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())

def pick_col(df, candidates):
    """
    candidates: list of substrings (not necessarily normalized)
    Return matched original column name or None.
    """
    cols_norm = {_norm(c): c for c in df.columns}
    for want in candidates:
        want_n = _norm(want)
        # exact
        if want_n in cols_norm:
            return cols_norm[want_n]
        # contains
        for k, orig in cols_norm.items():
            if want_n in k:
                return orig
    return None

# ---------------------------
# Parsers
# ---------------------------
def parse_numeric(x):
    """Parse numeric possibly like '6.77-inch'."""
    if pd.isna(x):
        return np.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    s = str(x).strip().lower()
    s = s.replace("inch", "").replace("-", "").strip()
    m = re.search(r"(\d+(\.\d+)?)", s)
    return float(m.group(1)) if m else np.nan

def parse_duration_to_hours(x):
    """
    Parse durations like:
    - 158 (already hours)
    - '1h10' (1 hour 10 min)
    - '0h60' (0 hour 60 min -> 1 hour)
    - '2d3h'
    Return hours as float.
    """
    if pd.isna(x):
        return np.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)

    s = str(x).strip().lower().replace(" ", "")
    if s == "":
        return np.nan

    # try raw float
    try:
        return float(s)
    except:
        pass

    # days
    days = 0.0
    md = re.search(r"(\d+(\.\d+)?)d", s)
    if md:
        days = float(md.group(1))

    # hours
    mh = re.search(r"(\d+(\.\d+)?)h", s)
    hours = float(mh.group(1)) if mh else 0.0

    # minutes
    minutes = 0.0
    mm = re.search(r"(\d+(\.\d+)?)m", s)
    if mm:
        minutes = float(mm.group(1))
    else:
        mt = re.search(r"h(\d+)$", s)
        if mt:
            minutes = float(mt.group(1))

    if days > 0 or hours > 0 or minutes > 0:
        return days * 24.0 + hours + minutes / 60.0

    # fallback: first number
    m = re.search(r"(\d+(\.\d+)?)", s)
    return float(m.group(1)) if m else np.nan

def parse_resolution_to_pixels(x):
    """Accept '720 x 1610' or '720×1610' -> return w*h"""
    if pd.isna(x):
        return np.nan
    s = str(x).lower().replace("×", "x")
    m = re.search(r"(\d+)\s*x\s*(\d+)", s)
    if not m:
        return np.nan
    w = float(m.group(1))
    h = float(m.group(2))
    return w * h

def parse_refresh_hz(x):
    if pd.isna(x):
        return np.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    s = str(x).lower()
    m = re.search(r"(\d+(\.\d+)?)", s)
    return float(m.group(1)) if m else np.nan

# ---------------------------
# Core math
# ---------------------------
def capacity_to_energy_wh(cap_mAh, V_nom=3.85):
    return (cap_mAh / 1000.0) * V_nom

def autonomy_to_avg_power_w(E_Wh, t_hours):
    if not np.isfinite(E_Wh) or not np.isfinite(t_hours) or t_hours <= 0:
        return np.nan
    return E_Wh / t_hours

def power_to_tstar_seconds(E_Wh, P_W, s_min=0.05):
    if not np.isfinite(E_Wh) or not np.isfinite(P_W) or P_W <= 0:
        return np.nan
    t_hours = (E_Wh * (1.0 - s_min)) / P_W
    return t_hours * 3600.0

# ---------------------------
# Plot
# ---------------------------
def plot_dxomark_power(df_out: pd.DataFrame, out_dir: str):
    """
    df_out must contain: P_light_W, P_moderate_W, P_intense_W
    """
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)

    scenarios = ["light", "moderate", "intense"]
    col_map = {"light": "P_light_W", "moderate": "P_moderate_W", "intense": "P_intense_W"}

    x = np.arange(len(scenarios))
    powers = {sc: df_out[col_map[sc]].to_numpy(dtype=float) for sc in scenarios}

    # Figure 1: scatter + median
    plt.figure()
    rng = np.random.default_rng(0)
    for i, sc in enumerate(scenarios):
        y = powers[sc]
        jitter = rng.normal(loc=0.0, scale=0.04, size=len(y))
        plt.scatter(np.full_like(y, x[i], dtype=float) + jitter, y, s=18, alpha=0.6)

    med = np.array([np.nanmedian(powers[sc]) for sc in scenarios], dtype=float)
    plt.plot(x, med, marker="o", linewidth=2, label="Median across devices")

    plt.xticks(x, ["Light", "Moderate", "Intense"])
    plt.ylabel("Scenario-averaged power (W)")
    plt.title("DXOMARK scenario-averaged power across devices")
    plt.legend()
    plt.tight_layout()

    fig1 = os.path.join(out_dir, "dxomark_power_by_scenario.png")
    plt.savefig(fig1, dpi=300)
    plt.close()

    # Figure 2: boxplot
    plt.figure()
    data = [powers["light"], powers["moderate"], powers["intense"]]
    plt.boxplot(data, labels=["Light", "Moderate", "Intense"], showfliers=False)
    plt.ylabel("Scenario-averaged power (W)")
    plt.title("Distribution of scenario-averaged power (DXOMARK)")
    plt.tight_layout()

    fig2 = os.path.join(out_dir, "dxomark_power_boxplot.png")
    plt.savefig(fig2, dpi=300)
    plt.close()

    print(f"Saved figures:\n  {fig1}\n  {fig2}")

# ---------------------------
# Main
# ---------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="DXOMARK csv path, e.g. data/dxomark/dxomark.csv")
    ap.add_argument("--out", default="outputs_dxomark", help="Output folder")
    ap.add_argument("--V_nom", type=float, default=3.85, help="Nominal voltage for Wh conversion")
    ap.add_argument("--s_min", type=float, default=0.05, help="SOC threshold for t*")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    df = pd.read_csv(args.input)
    df.columns = [c.strip() for c in df.columns]

    # ---- required columns
    col_device = pick_col(df, ["device"])
    col_cap = pick_col(df, ["battery_capacity-mah", "battery_capacity_mah", "batterycapacitymah"])

    col_light = pick_col(df, ["light usage", "active-h: 2h30/day", "light"])
    col_mod   = pick_col(df, ["moderate usage", "active-h: 4h/day", "moderate"])
    col_int   = pick_col(df, ["intense usage", "active-h: 7h/day", "intense"])

    if col_cap is None:
        raise ValueError("Cannot find capacity column like 'battery_capacity-mAh'.")
    if col_light is None or col_mod is None or col_int is None:
        raise ValueError("Cannot find autonomy columns for Light/Moderate/Intense. Check your column names.")

    # ---- optional feature cols
    col_size = pick_col(df, ["screen size-inch", "screen size"])
    col_res  = pick_col(df, ["resolution"])
    col_hz   = pick_col(df, ["rate-hz", "hz", "refresh"])
    col_cpu  = pick_col(df, ["processor (cpu)", "cpu", "processor"])
    col_disp = pick_col(df, ["display", "screen type"])

    # ---- parse essentials
    cap_mAh = pd.to_numeric(df[col_cap], errors="coerce")
    E_Wh = capacity_to_energy_wh(cap_mAh, V_nom=args.V_nom)

    t_light_h = df[col_light].apply(parse_duration_to_hours)
    t_mod_h   = df[col_mod].apply(parse_duration_to_hours)
    t_int_h   = df[col_int].apply(parse_duration_to_hours)

    P_light = [autonomy_to_avg_power_w(E, t) for E, t in zip(E_Wh, t_light_h)]
    P_mod   = [autonomy_to_avg_power_w(E, t) for E, t in zip(E_Wh, t_mod_h)]
    P_int   = [autonomy_to_avg_power_w(E, t) for E, t in zip(E_Wh, t_int_h)]

    out = pd.DataFrame({
        "device": df[col_device] if col_device else np.arange(len(df)),
        "capacity_mAh": cap_mAh,
        "E_Wh_est": E_Wh,
        "autonomy_light_h": t_light_h,
        "autonomy_moderate_h": t_mod_h,
        "autonomy_intense_h": t_int_h,
        "P_light_W": P_light,
        "P_moderate_W": P_mod,
        "P_intense_W": P_int,
        "tstar_light_s": [power_to_tstar_seconds(E, P, s_min=args.s_min) for E, P in zip(E_Wh, P_light)],
        "tstar_moderate_s": [power_to_tstar_seconds(E, P, s_min=args.s_min) for E, P in zip(E_Wh, P_mod)],
        "tstar_intense_s": [power_to_tstar_seconds(E, P, s_min=args.s_min) for E, P in zip(E_Wh, P_int)],
    })

    # ---- optional features (cleaned)
    if col_size:
        out["screen_size_in"] = df[col_size].apply(parse_numeric)
    if col_res:
        out["resolution_pixels"] = df[col_res].apply(parse_resolution_to_pixels)
    if col_hz:
        out["refresh_hz"] = df[col_hz].apply(parse_refresh_hz)
    if col_cpu:
        out["cpu"] = df[col_cpu].astype(str)
    if col_disp:
        out["display"] = df[col_disp].astype(str)

    out_path = os.path.join(args.out, "dxomark_power_tstar.csv")
    out.to_csv(out_path, index=False)

    print(f"\nSaved: {out_path}")
    print(out[[
        "device","capacity_mAh","autonomy_light_h","P_light_W",
        "autonomy_moderate_h","P_moderate_W","autonomy_intense_h","P_intense_W"
    ]].head(10).to_string(index=False))

    # ✅ call plotting here (where out + args.out are in scope)
    plot_dxomark_power(out, args.out)

if __name__ == "__main__":
    main()
