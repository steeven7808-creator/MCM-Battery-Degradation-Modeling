import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------
# utilities
# ---------------------------
def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def _finite(a):
    a = np.asarray(a, dtype=float)
    return a[np.isfinite(a)]

def simple_linear_fit(x, y):
    """Return slope, intercept for y = a + b x (OLS), ignoring NaNs."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 2:
        return np.nan, np.nan
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    a, b = float(coef[0]), float(coef[1])
    return a, b

def bootstrap_ci_of_mean(x, B=800, alpha=0.05, seed=0):
    """Bootstrap CI for mean."""
    x = _finite(x)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = []
    n = len(x)
    for _ in range(B):
        samp = rng.choice(x, size=n, replace=True)
        means.append(float(np.mean(samp)))
    means = np.array(means)
    lo = float(np.quantile(means, alpha/2))
    hi = float(np.quantile(means, 1 - alpha/2))
    return float(np.mean(x)), lo, hi

# ---------------------------
# core plotting
# ---------------------------
def plot_power_by_scenario(df, out_dir):
    """
    Figure A: scatter per scenario + median/CI line
    (This upgrades your current plot by adding uncertainty band.)
    """
    ensure_dir(out_dir)

    scenarios = ["Light", "Moderate", "Intense"]
    col_map = {
        "Light": "P_light_W",
        "Moderate": "P_moderate_W",
        "Intense": "P_intense_W",
    }

    x = np.arange(len(scenarios), dtype=float)

    # collect data
    powers = {sc: pd.to_numeric(df[col_map[sc]], errors="coerce").to_numpy(dtype=float) for sc in scenarios}

    # scatter + median
    plt.figure()
    rng = np.random.default_rng(0)

    for i, sc in enumerate(scenarios):
        y = powers[sc]
        jitter = rng.normal(loc=0.0, scale=0.04, size=len(y))
        plt.scatter(np.full_like(y, x[i]) + jitter, y, s=18, alpha=0.55)

    med = np.array([np.nanmedian(powers[sc]) for sc in scenarios], dtype=float)
    plt.plot(x, med, marker="o", linewidth=2, label="Median across devices")

    # bootstrap CI for mean (optional, but looks professional)
    mean_ci = [bootstrap_ci_of_mean(powers[sc], B=800, seed=123+i) for i, sc in enumerate(scenarios)]
    mean_vals = [mc[0] for mc in mean_ci]
    ci_lo = [mc[1] for mc in mean_ci]
    ci_hi = [mc[2] for mc in mean_ci]
    plt.plot(x, mean_vals, marker="s", linewidth=2, label="Mean across devices")
    plt.fill_between(x, ci_lo, ci_hi, alpha=0.18, label="95% CI (mean, bootstrap)")

    plt.xticks(x, scenarios)
    plt.ylabel("Scenario-averaged power (W)")
    plt.title("DXOMARK: scenario-averaged power across devices")
    plt.legend()
    plt.tight_layout()
    fig = os.path.join(out_dir, "figA_power_by_scenario_scatter_ci.png")
    plt.savefig(fig, dpi=300)
    plt.close()
    return fig


def plot_intensity_regression(df, out_dir):
    """
    Figure B: treat scenario as an ordered intensity index I∈{1,2,3}
    and show P vs I with fitted line (macroscopic monotonic validation).
    """
    ensure_dir(out_dir)

    # build long format
    long = pd.DataFrame({
        "device": df.get("device", np.arange(len(df))),
        "P_light_W": pd.to_numeric(df["P_light_W"], errors="coerce"),
        "P_moderate_W": pd.to_numeric(df["P_moderate_W"], errors="coerce"),
        "P_intense_W": pd.to_numeric(df["P_intense_W"], errors="coerce"),
    })

    rows = []
    for _, r in long.iterrows():
        rows.append((r["device"], 1.0, r["P_light_W"]))
        rows.append((r["device"], 2.0, r["P_moderate_W"]))
        rows.append((r["device"], 3.0, r["P_intense_W"]))
    L = pd.DataFrame(rows, columns=["device", "I", "P"])

    a, b = simple_linear_fit(L["I"], L["P"])
    xs = np.array([1.0, 2.0, 3.0])
    ys = a + b * xs if np.isfinite(a) and np.isfinite(b) else np.array([np.nan, np.nan, np.nan])

    plt.figure()
    # jitter x so points don’t overlap
    rng = np.random.default_rng(1)
    xj = L["I"].to_numpy(dtype=float) + rng.normal(0.0, 0.05, size=len(L))
    plt.scatter(xj, L["P"].to_numpy(dtype=float), s=18, alpha=0.55, label="Device points")
    plt.plot(xs, ys, marker="o", linewidth=2, label=f"OLS fit: P ≈ {a:.3f} + {b:.3f}·I")

    plt.xticks([1, 2, 3], ["Light (I=1)", "Moderate (I=2)", "Intense (I=3)"])
    plt.xlabel("Usage intensity index I")
    plt.ylabel("Scenario-averaged power (W)")
    plt.title("Macroscopic validation: power increases with usage intensity")
    plt.legend()
    plt.tight_layout()
    fig = os.path.join(out_dir, "figB_intensity_index_regression.png")
    plt.savefig(fig, dpi=300)
    plt.close()
    return fig


def plot_normalized_multipliers(df, out_dir):
    """
    Figure C: normalized multipliers (P_mod/P_light, P_int/P_light)
    This supports the 'base + intensity-driven scaling' viewpoint.
    """
    ensure_dir(out_dir)

    P_L = pd.to_numeric(df["P_light_W"], errors="coerce")
    P_M = pd.to_numeric(df["P_moderate_W"], errors="coerce")
    P_I = pd.to_numeric(df["P_intense_W"], errors="coerce")

    ratio_M = (P_M / P_L).replace([np.inf, -np.inf], np.nan)
    ratio_I = (P_I / P_L).replace([np.inf, -np.inf], np.nan)

    plt.figure()
    data = [ratio_M.to_numpy(dtype=float), ratio_I.to_numpy(dtype=float)]
    plt.boxplot(data, labels=["Moderate / Light", "Intense / Light"], showfliers=False)
    plt.axhline(1.0, linestyle="--")

    plt.ylabel("Power multiplier (relative to Light)")
    plt.title("Cross-device normalized power multipliers")
    plt.tight_layout()
    fig = os.path.join(out_dir, "figC_normalized_power_multipliers.png")
    plt.savefig(fig, dpi=300)
    plt.close()
    return fig


def plot_screen_proxy_relation(df, out_dir):
    """
    Figure D (optional but good): correlation-style plot
    P_light vs (pixels * Hz * screen_size_in) as a crude screen proxy.
    This helps justify why we aggregate rather than fully attribute.
    """
    ensure_dir(out_dir)

    # need these cols if available
    if "resolution_pixels" not in df.columns or "refresh_hz" not in df.columns:
        return None

    pixels = pd.to_numeric(df["resolution_pixels"], errors="coerce")
    hz = pd.to_numeric(df["refresh_hz"], errors="coerce")
    size = pd.to_numeric(df["screen_size_in"], errors="coerce") if "screen_size_in" in df.columns else np.nan

    # build proxy: pixels*hz*(size or 1)
    proxy = pixels * hz * (size.fillna(1.0) if isinstance(size, pd.Series) else 1.0)
    P_L = pd.to_numeric(df["P_light_W"], errors="coerce")

    # log scale proxy (more stable visually)
    x = np.log10(proxy.replace([np.inf, -np.inf], np.nan))
    y = P_L

    a, b = simple_linear_fit(x, y)

    plt.figure()
    plt.scatter(x, y, s=20, alpha=0.6)
    if np.isfinite(a) and np.isfinite(b):
        xs = np.linspace(np.nanmin(x), np.nanmax(x), 100)
        ys = a + b * xs
        plt.plot(xs, ys, linewidth=2, label=f"OLS: P_light ≈ {a:.3f} + {b:.3f}·log10(proxy)")
        plt.legend()

    plt.xlabel("log10(screen proxy) = log10(pixels·Hz·size)")
    plt.ylabel("Light-scenario average power (W)")
    plt.title("Exploratory: screen proxy vs light-scenario power")
    plt.tight_layout()
    fig = os.path.join(out_dir, "figD_screen_proxy_vs_power_light.png")
    plt.savefig(fig, dpi=300)
    plt.close()
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to outputs_dxomark/dxomark_power_tstar.csv")
    ap.add_argument("--out", default="outputs_dxomark", help="Folder to save figures")
    args = ap.parse_args()

    ensure_dir(args.out)
    df = pd.read_csv(args.input)

    figs = []
    figs.append(plot_power_by_scenario(df, args.out))
    figs.append(plot_intensity_regression(df, args.out))
    figs.append(plot_normalized_multipliers(df, args.out))
    figD = plot_screen_proxy_relation(df, args.out)
    if figD:
        figs.append(figD)

    print("Saved figures:")
    for f in figs:
        print("  -", f)

if __name__ == "__main__":
    main()
