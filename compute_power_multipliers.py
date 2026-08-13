import pandas as pd

# 读取 DXOMARK 结果
df = pd.read_csv("outputs_dxomark/dxomark_power_tstar.csv")

# 计算倍率
df["gamma_M"] = df["P_moderate_W"] / df["P_light_W"]
df["gamma_I"] = df["P_intense_W"] / df["P_light_W"]

# 统计量
summary = {
    "gamma_M_median": df["gamma_M"].median(),
    "gamma_M_q25": df["gamma_M"].quantile(0.25),
    "gamma_M_q75": df["gamma_M"].quantile(0.75),
    "gamma_I_median": df["gamma_I"].median(),
    "gamma_I_q25": df["gamma_I"].quantile(0.25),
    "gamma_I_q75": df["gamma_I"].quantile(0.75),
}

print("=== Power multipliers (DXOMARK) ===")
for k, v in summary.items():
    print(f"{k}: {v:.3f}")
