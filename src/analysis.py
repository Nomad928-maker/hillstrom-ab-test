# -*- coding: utf-8 -*-
"""
Hillstrom 邮件营销 A/B 实验 —— 修订版分析脚本

修订点（对应 code review）：
1. 删除重复 cell，逻辑集中；去掉"表演性清洗"
2. 质量检查改成真正的业务逻辑校验（conversion/spend 一致性）
3. 变量名修正：mens/womens -> g_mens/g_womens；Avg_Spend -> revenue_per_customer
4. 新增 SRM 卡方检验、协变量平衡 SMD
5. 补齐 Mens vs Control 的转化率 CI；visit 也纳入检验
6. MDE 基线改为控制组（原来的 p_control 用的是全样本均值），相对 MDE 分母同步修正
7. 硬编码集中到 CONFIG；残差自检 check 列

运行方式：
  - VS Code / PyCharm 可直接按 "# %%" 分段运行
  - Jupyter 里按 "# %%" 手动拆成 cell 粘贴
"""
# %% [markdown]
# ## 0. 配置

# %%
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm, chisquare
from statsmodels.stats.proportion import (
    proportions_ztest,
    confint_proportions_2indep,
)

DATA_PATH = Path("data/raw/hillstrom.csv")   # 按实际路径改
N_BOOT = 10_000
SEED = 36
ALPHA = 0.05
K_PAIRWISE = 3                  # 三组两两比较
ALPHA_ADJ = ALPHA / K_PAIRWISE  # Bonferroni 校正后 0.0167
COST_PER_EMAIL = 0.05           # 假设值，需在报告中标注

# 三个两两比较，供 §5 §6 共用（放这里避免跳节运行时 NameError）
PAIRS = [
    ("Mens E-Mail", "No E-Mail"),
    ("Womens E-Mail", "No E-Mail"),
    ("Mens E-Mail", "Womens E-Mail"),
]

# %% [markdown]
# ## 1. 载入与质量检查

# %%
df = pd.read_csv(DATA_PATH)
df["segment"] = df["segment"].str.strip()

print("shape:", df.shape)
print("缺失:", int(df.isna().sum().sum()), "| 重复行:", int(df.duplicated().sum()))

# 真正的逻辑一致性校验（不是 spend < 0 这种恒真检查）
checks = {
    "visit=0 但 conversion=1": int(((df.visit == 0) & (df.conversion == 1)).sum()),
    "conversion=0 但 spend>0": int(((df.conversion == 0) & (df.spend > 0)).sum()),
    "conversion=1 但 spend=0": int(((df.conversion == 1) & (df.spend == 0)).sum()),
    "spend<0": int((df.spend < 0).sum()),
}
print(checks)

# %% [markdown]
# ## 2. 分流检查（SRM）

# %%
counts = df["segment"].value_counts()
chi2, p_srm = chisquare(counts.values)
print(counts.to_string())
print(f"SRM chi2={chi2:.4f}, p={p_srm:.4f} ->",
      "通过" if p_srm > 0.001 else "异常，需查分流")

# %% [markdown]
# ## 3. 协变量平衡（SMD，判定阈值 0.1）

# %%
ctrl = df[df["segment"] == "No E-Mail"]


def smd(a, b):
    return (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)


rows = []
for col in ["recency", "history", "mens", "womens", "newbie"]:
    for name in ["Mens E-Mail", "Womens E-Mail"]:
        t = df.loc[df["segment"] == name, col]
        rows.append({
            "covariate": col,
            "group": name,
            "mean_treat": round(t.mean(), 3),
            "mean_ctrl": round(ctrl[col].mean(), 3),
            "SMD": round(smd(t, ctrl[col]), 4),
        })
balance = pd.DataFrame(rows)
print(balance.to_string(index=False))
print("max |SMD| =", round(balance["SMD"].abs().max(), 4), "（<0.1 即平衡）")

# %% [markdown]
# ## 4. 描述统计

# %%
desc = df.groupby("segment").agg(
    n=("visit", "size"),
    visitors=("visit", "sum"),
    buyers=("conversion", "sum"),
    revenue=("spend", "sum"),
)
desc["visit_rate"] = desc["visitors"] / desc["n"]
desc["conversion_rate"] = desc["buyers"] / desc["n"]
desc["revenue_per_customer"] = desc["revenue"] / desc["n"]
desc["aov"] = desc["revenue"] / desc["buyers"]
print(desc.round(4).to_string())

# %% [markdown]
# ## 5. 比例指标检验（visit / conversion，三个两两比较，含全部 CI）

# %%
prop_rows = []
for metric in ["visit", "conversion"]:
    for g1, g2 in PAIRS:
        a = df.loc[df["segment"] == g1, metric]
        b = df.loc[df["segment"] == g2, metric]
        x = [a.sum(), b.sum()]
        n = [len(a), len(b)]
        z, p = proportions_ztest(x, n)
        lo, hi = confint_proportions_2indep(
            x[0], n[0], x[1], n[1],
            method="newcomb", compare="diff", alpha=ALPHA_ADJ,
        )
        prop_rows.append({
            "metric": metric,
            "comparison": f"{g1} vs {g2}",
            "diff_pp": round((x[0] / n[0] - x[1] / n[1]) * 100, 3),
            "ci_lo_pp": round(lo * 100, 3),
            "ci_hi_pp": round(hi * 100, 3),
            "p": p,
            "sig": p < ALPHA_ADJ,
        })
prop_res = pd.DataFrame(prop_rows)
print(prop_res.to_string(index=False,
                         formatters={"p": lambda v: f"{v:.3e}"}))

# %% [markdown]
# ## 6. 人均收入检验（Welch t + bootstrap 交叉验证）

# %%
rng = np.random.default_rng(SEED)
groups = {k: df.loc[df["segment"] == k, "spend"].to_numpy()
          for k in df["segment"].unique()}

rev_rows = []
for g1, g2 in PAIRS:
    a, b = groups[g1], groups[g2]
    _, p_t = stats.ttest_ind(a, b, equal_var=False)
    diffs = np.array([
        rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean()
        for _ in range(N_BOOT)
    ])
    lo, hi = np.percentile(diffs, [ALPHA_ADJ / 2 * 100,
                                   (1 - ALPHA_ADJ / 2) * 100])
    rev_rows.append({
        "comparison": f"{g1} vs {g2}",
        "diff": round(a.mean() - b.mean(), 4),
        "boot_lo": round(lo, 4),
        "boot_hi": round(hi, 4),
        "p_welch": p_t,
        "sig": (p_t < ALPHA_ADJ) and (lo > 0 or hi < 0),
    })
rev_res = pd.DataFrame(rev_rows)
print(rev_res.to_string(index=False,
                        formatters={"p_welch": lambda v: f"{v:.3e}"}))

# %% [markdown]
# ## 7. 功效分析（基线 = 控制组，不是全样本）

# %%
def mde_prop(p0, n, alpha=ALPHA, power=0.8):
    """Cohen's h 反解，用于比例指标"""
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    h0 = 2 * np.arcsin(np.sqrt(p0))
    return np.sin((h0 + z * np.sqrt(2 / n)) / 2) ** 2 - p0


def mde_mean(sd, n, alpha=ALPHA, power=0.8):
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return z * np.sqrt(2) * sd / np.sqrt(n)


n_ctrl = len(ctrl)
mde_rows = []
for name in ["visit", "conversion", "spend"]:
    base = ctrl[name].mean()
    sd = ctrl[name].std(ddof=1)
    for a in (ALPHA, ALPHA_ADJ):
        m = (mde_mean(sd, n_ctrl, a) if name == "spend"
             else mde_prop(base, n_ctrl, a))
        mde_rows.append({
            "metric": name,
            "baseline": round(base, 4),
            "alpha": round(a, 4),
            "MDE": round(m, 4),
            "rel_%": round(m / base * 100, 1),
        })
print(pd.DataFrame(mde_rows).to_string(index=False))

# %% [markdown]
# ## 8. 增量归因：人数效应 vs 客单效应（对称分解）

# %%
g = desc.copy()
b = g.loc["No E-Mail"]
g["delta_rpc"] = g["revenue_per_customer"] - b["revenue_per_customer"]
g["conv_effect"] = (g["conversion_rate"] - b["conversion_rate"]) * (g["aov"] + b["aov"]) / 2
g["aov_effect"] = (g["aov"] - b["aov"]) * (g["conversion_rate"] + b["conversion_rate"]) / 2
g["check"] = g["conv_effect"] + g["aov_effect"] - g["delta_rpc"]
print(g[["delta_rpc", "conv_effect", "aov_effect", "check"]].round(4).to_string())

# %% [markdown]
# ## 9. 决策：ROI 与盈亏平衡成本

# %%
for name in ["Mens E-Mail", "Womens E-Mail"]:
    inc = g.loc[name, "delta_rpc"]
    print(f"{name}: 人均增量 ${inc:.4f} | "
          f"ROI {inc / COST_PER_EMAIL:.1f}x | "
          f"盈亏平衡成本 ${inc:.4f}/封")
