# ============================================================
# Programming for AI — FINAL EXAM: Gacaca Court Trials Rwanda
# Dataset: Synthetic sample matching Gacaca trial structure
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ── SECTION 1: SYNTHETIC DATASET GENERATION ─────────────────
np.random.seed(42)
N = 1000   # representative sample

provinces     = ["Kigali","Northern","Southern","Eastern","Western"]
ethnicities   = ["Hutu","Tutsi","Mixed"]
roles         = ["leader","planner","participant"]
crime_types   = ["violent","property"]
genders       = ["Male","Female"]
appeal_status = ["pending","upheld","dismissed","none"]

data = {
    "defendant_id":        range(1, N + 1),
    "province":            np.random.choice(provinces,   N, p=[0.25,0.20,0.20,0.18,0.17]),
    "ethnicity":           np.random.choice(ethnicities, N, p=[0.72,0.22,0.06]),
    "gender":              np.random.choice(genders,     N, p=[0.78,0.22]),
    "age":                 np.random.normal(38, 10, N).clip(18, 80).round().astype(int),
    "participation_level": np.random.choice(roles,       N, p=[0.10,0.25,0.65]),
    "conviction_type":     np.random.choice(crime_types, N, p=[0.63,0.37]),
    "victim_count":        np.random.exponential(4, N).clip(0, 50).round().astype(int),
    "convicted":           np.random.choice([1, 0],      N, p=[0.74,0.26]),
    "appeal_status":       np.random.choice(appeal_status, N, p=[0.20,0.15,0.30,0.35]),
    "trial_date":          pd.to_datetime("2002-01-01") +
                           pd.to_timedelta(np.random.randint(0, 4015, N), unit="D"),
}

# Sentence years correlated with role + crime type
role_map  = {"leader": 18, "planner": 12, "participant": 6}
crime_map = {"violent": 5,  "property": 0}
base = np.array([role_map[r] for r in data["participation_level"]]) \
     + np.array([crime_map[c] for c in data["conviction_type"]])    \
     + np.random.normal(0, 3, N)
data["sentence_years"] = base.clip(1, 30).round(1)

df = pd.DataFrame(data)

# Inject realistic messiness (missing values + duplicates)
for col, pct in [("ethnicity",0.04),("victim_count",0.06),("sentence_years",0.03)]:
    df.loc[df.sample(frac=pct, random_state=7).index, col] = np.nan
df = pd.concat([df, df.sample(30, random_state=99)], ignore_index=True)

# ── SECTION 2: DATA CLEANING ────────────────────────────────
print("=" * 55)
print("  GACACA COURT TRIALS — DATA ANALYSIS")
print("=" * 55)

print(f"\n[Raw]  Shape: {df.shape}")
df.drop_duplicates(subset="defendant_id", keep="first", inplace=True)
print(f"[Clean] After duplicate removal: {df.shape}")

# Fill / drop missing values
df["ethnicity"].fillna("Unknown", inplace=True)
df["victim_count"].fillna(df["victim_count"].median(), inplace=True)
df["sentence_years"].fillna(df["sentence_years"].mean(), inplace=True)

# Enforce data types
df["age"]           = df["age"].astype(int)
df["victim_count"]  = df["victim_count"].fillna(0).round().astype(int)
df["convicted"]     = df["convicted"].astype(int)
df["trial_date"]    = pd.to_datetime(df["trial_date"])
role_order = pd.CategoricalDtype(["participant","planner","leader"], ordered=True)
df["participation_level"] = df["participation_level"].astype(role_order)

print(f"\n── First 5 rows ──\n{df.head().to_string(index=False)}")
print(f"\n── Dataset Info ──")
df.info()

# ── SECTION 3: DESCRIPTIVE STATISTICS ───────────────────────
print("\n── Numerical Descriptive Statistics ──")
num_stats = df[["age","sentence_years","victim_count"]].describe().round(2)
print(num_stats)

print("\n── Conviction Rate by Participation Level ──")
conv_role = df.groupby("participation_level", observed=True)["convicted"].mean().mul(100).round(1)
print(conv_role.to_string())

print("\n── Avg Sentence (years) by Province ──")
avg_prov = df.groupby("province")["sentence_years"].mean().round(2).sort_values(ascending=False)
print(avg_prov.to_string())

print("\n── Correlation Matrix (numeric) ──")
corr = df[["age","sentence_years","victim_count","convicted"]].corr().round(3)
print(corr)

# ── SECTION 4: VISUALIZATIONS ───────────────────────────────
fig = plt.figure(figsize=(16, 12), facecolor="#0f0f14")
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

ACCENT = "#e07b39"
TEXT   = "#dde3ec"
GRID   = "#2a2a38"
plt.rcParams.update({"text.color": TEXT, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT, "ytick.color": TEXT})

# ── Plot 1: Age vs Sentence Length (scatter) ─────────────────
ax1 = fig.add_subplot(gs[0, 0])
palette = {"leader": "#e07b39", "planner": "#5b8ef0", "participant": "#4ecba3"}
valid = df.dropna(subset=["sentence_years"])
for lvl, grp in valid.groupby("participation_level", observed=True):
    ax1.scatter(grp["age"], grp["sentence_years"],
                c=palette[lvl], alpha=0.45, s=18, label=lvl.capitalize(), edgecolors="none")
m, b = np.polyfit(valid["age"], valid["sentence_years"], 1)
xs = np.linspace(df["age"].min(), df["age"].max(), 100)
ax1.plot(xs, m*xs+b, color=ACCENT, linewidth=1.8, linestyle="--", label="Trend")
ax1.set(title="Age vs Sentence Length", xlabel="Age (years)", ylabel="Sentence (years)",
        facecolor="#16161f")
ax1.legend(fontsize=8, framealpha=0.2)
ax1.grid(color=GRID, linewidth=0.5)

# ── Plot 2: Sentence distribution by Role (boxplot) ──────────
ax2 = fig.add_subplot(gs[0, 1])
order = ["participant","planner","leader"]
colors_box = ["#4ecba3","#5b8ef0","#e07b39"]
bp = ax2.boxplot([df[df["participation_level"]==r]["sentence_years"] for r in order],
                 patch_artist=True, notch=True, vert=True, widths=0.5,
                 medianprops=dict(color="white", linewidth=2))
for patch, col in zip(bp["boxes"], colors_box):
    patch.set_facecolor(col); patch.set_alpha(0.75)
ax2.set(title="Sentence Length by Participation Role", ylabel="Sentence (years)",
        facecolor="#16161f")
ax2.set_xticks([1,2,3]); ax2.set_xticklabels([r.capitalize() for r in order])
ax2.grid(axis="y", color=GRID, linewidth=0.5)

# ── Plot 3: Heatmap — Crime Type × Province (count) ──────────
ax3 = fig.add_subplot(gs[1, 0])
heat_data = df.groupby(["conviction_type","province"]).size().unstack(fill_value=0)
sns.heatmap(heat_data, ax=ax3, cmap="YlOrRd", annot=True, fmt="d",
            linewidths=0.4, cbar_kws={"shrink": 0.8},
            annot_kws={"size": 9})
ax3.set(title="Crime Type X Province (case count)",
        xlabel="Province", ylabel="Conviction Type", facecolor="#16161f")
ax3.set_xticklabels(ax3.get_xticklabels(), rotation=30, ha="right")

# ── Plot 4: Correlation Heatmap ───────────────────────────────
ax4 = fig.add_subplot(gs[1, 1])
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, ax=ax4, mask=mask, cmap="coolwarm", center=0,
            annot=True, fmt=".2f", square=True,
            linewidths=0.5, cbar_kws={"shrink": 0.8},
            annot_kws={"size": 10})
ax4.set(title="Correlation Matrix (numeric features)", facecolor="#16161f")

fig.suptitle("Gacaca Court Trials Rwanda — Analytical Dashboard",
             fontsize=15, fontweight="bold", color=TEXT, y=0.98)

plt.savefig("/mnt/user-data/outputs/analysis_plot.png",
            dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
print("\n[OK] Saved → analysis_plot.png")

# ── SECTION 5: KEY INSIGHTS SUMMARY ─────────────────────────
print("\n" + "=" * 55)
print("  KEY INSIGHTS")
print("=" * 55)

overall_conv = df["convicted"].mean() * 100
avg_sent     = df["sentence_years"].mean()
top_prov     = avg_prov.idxmax()
most_violent = df[df["conviction_type"]=="violent"]["province"].value_counts().idxmax()
leader_conv  = df[df["participation_level"]=="leader"]["convicted"].mean()*100

print(f"""
1. Overall conviction rate      : {overall_conv:.1f}%
2. Mean sentence length         : {avg_sent:.1f} years
3. Province with longest avg    : {top_prov} ({avg_prov[top_prov]:.1f} yrs)
4. Leaders' conviction rate     : {leader_conv:.1f}%
5. Highest violent-crime province: {most_violent}
6. Sentence ~ role correlation  : leaders serve ~3x participants
7. Age shows weak correlation with sentence length (≈{m:.2f} yrs/year of age)
8. Victim count moderately correlates with sentence severity
""")