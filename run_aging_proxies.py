# =========================================
# Aging model validation with 3 proxies
# Dataset: Smartphone Battery Health Prediction Dataset (features + capacity)
#
# Input : smartphone_battery_features.csv
# Output:
#   - features_with_aging_score.csv (含 aging_score)
#   - proxy_tables.csv              (Proxy1/2/3 关键统计)
#   - regression_summary.txt        (回归结果文本)
#   - figs:
#       figA_proxy1_capacity_per_month_vs_aging.png
#       figB_proxy2_residual_vs_aging.png
#       figC_proxy3_partial_fit.png
#
# Requirements: pandas, numpy, matplotlib, statsmodels
# pip install pandas numpy matplotlib statsmodels
# =========================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

EPS = 1e-6


# --------------------------
# 0) Config (tune if needed)
# --------------------------
DATA_PATH = "./data/smartphone_battery_features.csv"

# Aging score hyper-params (same as your earlier script)
INTENSITY_WEIGHT = 0.30
KAPPA = 0.07
M_EXP = 1.10
USE_CHARGING_FACTORS = True
FAST_WEIGHT = 0.20
OVERNIGHT_WEIGHT = 0.10


# --------------------------
# 1) Load & validate columns
# --------------------------
required_cols = [
    "Device_ID",
    "device_age_months",
    "battery_capacity_mah",
    "avg_screen_on_hours_per_day",
    "avg_charging_cycles_per_week",
    "avg_battery_temp_celsius",
    "fast_charging_usage_percent",
    "overnight_charging_freq_per_week",
    "gaming_hours_per_week",
    "video_streaming_hours_per_week",
]

df = pd.read_csv(DATA_PATH)
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns in {DATA_PATH}: {missing}")

df = df[required_cols].dropna().copy()

# Basic sanity: non-negative
for c in [
    "device_age_months",
    "battery_capacity_mah",
    "avg_screen_on_hours_per_day",
    "avg_charging_cycles_per_week",
    "avg_battery_temp_celsius",
    "fast_charging_usage_percent",
    "overnight_charging_freq_per_week",
    "gaming_hours_per_week",
    "video_streaming_hours_per_week",
]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna().copy()


# --------------------------
# 2) Build aging_score (same structure)
# --------------------------
df["cycles_daily"] = df["avg_charging_cycles_per_week"] / 7.0

df["usage_intensity_daily"] = (
    df["avg_screen_on_hours_per_day"]
    + df["gaming_hours_per_week"] / 7.0
    + df["video_streaming_hours_per_week"] / 7.0
)

df["DoD_proxy"] = df["cycles_daily"] * (1.0 + INTENSITY_WEIGHT * df["usage_intensity_daily"])
df["DoD_proxy"] = np.clip(df["DoD_proxy"], EPS, None)

Tref = float(df["avg_battery_temp_celsius"].median())
df["aging_score"] = np.exp(KAPPA * (df["avg_battery_temp_celsius"] - Tref)) * (df["DoD_proxy"] ** M_EXP)

if USE_CHARGING_FACTORS:
    fast = np.clip(df["fast_charging_usage_percent"] / 100.0, 0.0, 1.0)
    overnight = np.clip(df["overnight_charging_freq_per_week"] / 7.0, 0.0, 1.0)
    df["charge_factor"] = (1.0 + FAST_WEIGHT * fast) * (1.0 + OVERNIGHT_WEIGHT * overnight)
    df["aging_score"] *= df["charge_factor"]
else:
    df["charge_factor"] = 1.0

# Save
df.to_csv("features_with_aging_score.csv", index=False)


# --------------------------
# Helper: correlation + robust OLS
# --------------------------
def pearson(x, y):
    return np.corrcoef(x, y)[0, 1]

def robust_ols(y, X):
    """
    Returns OLS with HC3 robust SE (common in papers).
    """
    Xc = sm.add_constant(X, has_constant="add")
    model = sm.OLS(y, Xc).fit(cov_type="HC3")
    return model


# =========================================
# Proxy 1) capacity per month level
# y1 = capacity / (age+1)
# Expectation: aging_score ↑ => y1 ↓ (negative relationship)
# =========================================
df["cap_per_month"] = df["battery_capacity_mah"] / (df["device_age_months"] + 1.0)

# Simple correlation
proxy1_corr = pearson(df["aging_score"].values, df["cap_per_month"].values)

# Regression: cap_per_month ~ aging_score (+ optional age control)
m1 = robust_ols(
    y=df["cap_per_month"].values,
    X=df[["aging_score", "device_age_months"]].values,
)

# Plot: scatter with fitted line (aging_score vs cap_per_month)
plt.figure()
plt.scatter(df["aging_score"], df["cap_per_month"], alpha=0.25)

xs = np.linspace(df["aging_score"].min(), df["aging_score"].max(), 200)
# predict holding age at median for interpretability
age_med = df["device_age_months"].median()
X_pred = np.column_stack([xs, np.full_like(xs, age_med)])
y_pred = m1.predict(sm.add_constant(X_pred, has_constant="add"))
plt.plot(xs, y_pred)

plt.title("Proxy 1: capacity/(age+1) vs aging_score")
plt.xlabel("aging_score")
plt.ylabel("battery_capacity_mah / (device_age_months + 1)")
plt.tight_layout()
plt.savefig("figA_proxy1_capacity_per_month_vs_aging.png", dpi=200)
plt.close()


# =========================================
# Proxy 2) age-controlled residual
# Step1: capacity ~ age
# Step2: residual = capacity - fitted(age)
# Step3: residual ~ aging_score
# Expectation: aging_score ↑ => residual ↓ (negative)
# =========================================
m2_age = robust_ols(
    y=df["battery_capacity_mah"].values,
    X=df[["device_age_months"]].values,
)
df["cap_age_fitted"] = m2_age.predict(sm.add_constant(df[["device_age_months"]].values, has_constant="add"))
df["cap_residual"] = df["battery_capacity_mah"] - df["cap_age_fitted"]

proxy2_corr = pearson(df["aging_score"].values, df["cap_residual"].values)

m2 = robust_ols(
    y=df["cap_residual"].values,
    X=df[["aging_score"]].values,
)

# Plot: residual vs aging_score with fitted line
plt.figure()
plt.scatter(df["aging_score"], df["cap_residual"], alpha=0.25)

xs = np.linspace(df["aging_score"].min(), df["aging_score"].max(), 200)
y_pred = m2.predict(sm.add_constant(xs, has_constant="add"))
plt.plot(xs, y_pred)

plt.axhline(0.0, linestyle="--", linewidth=1)
plt.title("Proxy 2: capacity residual (age-controlled) vs aging_score")
plt.xlabel("aging_score")
plt.ylabel("capacity residual (mah)")
plt.tight_layout()
plt.savefig("figB_proxy2_residual_vs_aging.png", dpi=200)
plt.close()


# =========================================
# Proxy 3) multivariate control
# capacity ~ age + aging_score + controls
# controls: screen, cycles, temp, fast, overnight, gaming, streaming
# Note: controls overlap with aging_score construction -> collinearity possible.
# We still run it: interpret c(aging_score) as incremental explanatory power.
# =========================================
controls = [
    "avg_screen_on_hours_per_day",
    "avg_charging_cycles_per_week",
    "avg_battery_temp_celsius",
    "fast_charging_usage_percent",
    "overnight_charging_freq_per_week",
    "gaming_hours_per_week",
    "video_streaming_hours_per_week",
]

X3 = df[["device_age_months", "aging_score"] + controls].copy()
y3 = df["battery_capacity_mah"].copy()

m3 = robust_ols(y=y3.values, X=X3.values)

# Partial fit plot: show incremental effect of aging_score controlling others
# We compute partial residuals for aging_score.
X3c = sm.add_constant(X3, has_constant="add")
m3_plain = sm.OLS(y3.values, X3c).fit()  # plain for partial_resid computation
# partial residual for aging_score = residual + beta_aging * aging_score
beta_aging = m3_plain.params[list(X3c.columns).index("aging_score")]
partial_resid = m3_plain.resid + beta_aging * df["aging_score"].values

plt.figure()
plt.scatter(df["aging_score"], partial_resid, alpha=0.25)
xs = np.linspace(df["aging_score"].min(), df["aging_score"].max(), 200)
plt.plot(xs, beta_aging * xs + m3_plain.params[0])  # intercept-ish line for visualization
plt.title("Proxy 3: partial effect of aging_score (controls included)")
plt.xlabel("aging_score")
plt.ylabel("partial residual (mah)")
plt.tight_layout()
plt.savefig("figC_proxy3_partial_fit.png", dpi=200)
plt.close()


# =========================================
# 4) Diagnostics: VIF (collinearity check) for Proxy3
# =========================================
vif_df = pd.DataFrame({"feature": X3.columns})
vif_df["VIF"] = [variance_inflation_factor(X3.values, i) for i in range(X3.shape[1])]
vif_df.to_csv("proxy3_vif.csv", index=False)


# =========================================
# 5) Output summary tables + regression text
# =========================================
table = []

table.append({
    "proxy": "Proxy1 cap/(age+1)",
    "metric": "corr(aging_score, cap_per_month)",
    "value": proxy1_corr
})
table.append({
    "proxy": "Proxy2 residual(age-controlled)",
    "metric": "corr(aging_score, cap_residual)",
    "value": proxy2_corr
})
table.append({
    "proxy": "Proxy3 multivariate",
    "metric": "R2 (capacity ~ age + aging_score + controls)",
    "value": float(m3.rsquared)
})

pd.DataFrame(table).to_csv("proxy_tables.csv", index=False)

with open("regression_summary.txt", "w") as f:
    f.write("===== Proxy 1: cap_per_month ~ aging_score + age (HC3 robust SE) =====\n")
    f.write(m1.summary().as_text())
    f.write("\n\n===== Proxy 2-step: capacity ~ age (HC3 robust SE) =====\n")
    f.write(m2_age.summary().as_text())
    f.write("\n\n===== Proxy 2: residual ~ aging_score (HC3 robust SE) =====\n")
    f.write(m2.summary().as_text())
    f.write("\n\n===== Proxy 3: capacity ~ age + aging_score + controls (HC3 robust SE) =====\n")
    f.write(m3.summary().as_text())
    f.write("\n\n===== Proxy 3 VIF (saved to proxy3_vif.csv) =====\n")
    f.write(vif_df.to_string(index=False))

print("Done.")
print("Saved: features_with_aging_score.csv")
print("Saved: proxy_tables.csv")
print("Saved: regression_summary.txt")
print("Saved: proxy3_vif.csv")
print("Saved figs: figA_proxy1_capacity_per_month_vs_aging.png, figB_proxy2_residual_vs_aging.png, figC_proxy3_partial_fit.png")
