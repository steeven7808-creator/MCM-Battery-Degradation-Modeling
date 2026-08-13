import pandas as pd

# 1) 读入逐实验拟合参数表（你改成你实际的文件）
df = pd.read_csv("outputs_fit/fit_summary.csv")

# 2) 统一温度场景列名（两种情况都兼容）
if "T_amb" in df.columns:
    key = "T_amb"
elif "temp_folder" in df.columns:
    key = "temp_folder"
else:
    raise ValueError("Need a temperature scenario column: 'T_amb' or 'temp_folder'")

# 3) 按温度场景汇总 median / q25 / q75
def q25(x): return x.quantile(0.25)
def q75(x): return x.quantile(0.75)

agg = df.groupby(key).agg(
    k_heat_median=("k_heat", "median"),
    k_heat_q25=("k_heat", q25),
    k_heat_q75=("k_heat", q75),
    k_cool_median=("k_cool", "median"),
    k_cool_q25=("k_cool", q25),
    k_cool_q75=("k_cool", q75),
    n=("k_heat", "count"),
).reset_index()

# 4) 保存 csv
agg.to_csv("thermal_param_summary.csv", index=False)

# 5) 导出 LaTeX（可直接粘进论文）
latex = agg.to_latex(index=False, float_format="%.3e")
with open("thermal_param_summary.tex", "w") as f:
    f.write(latex)

print("Saved: thermal_param_summary.csv")
print("Saved: thermal_param_summary.tex")
print(agg)
