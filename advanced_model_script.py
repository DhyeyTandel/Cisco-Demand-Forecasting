# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 📊 FY26 Q2 Demand Forecasting — Full Prediction Model
# ### Cisco External Data Pack Phase 1
#
# **Objective:** Predict FY26 Q2 booking units for 30 Cisco products using all available data sources.
#
# **Data sources used:**
# | Sheet | What it adds |
# |---|---|
# | `Data Pack - Actual Bookings` | 12 quarters of actuals + 3 team forecasts (DP, Marketing, DS) |
# | `Big Deal` | Big deal vs average deal split per quarter — deal-size signal |
# | `SCMS` | Demand by sales segment (Commercial, Enterprise, SMB, etc.) |
# | `VMS` | Demand by vertical (Government, Finance, Health Care, etc.) |
# | `Data Pack - Actual Bookings` (lower section) | Historical accuracy & bias for all 3 teams across 3 prior quarters |
#
# **Model pipeline:**
# 1. Data extraction & cleaning
# 2. EDA — trends, CV, seasonality, segment & vertical patterns
# 3. Feature engineering — lags, rolling stats, big-deal ratio, segment HHI, team accuracy weights
# 4. Model training — Ridge, Random Forest, XGBoost
# 5. Evaluation — MAPE, Bias, Accuracy vs all 3 teams
# 6. Ensemble prediction + forecastability ranking
#
# ---

# %% [markdown]
# ## 0. Setup

# %%
import pandas as pd
from IPython.display import display
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_percentage_error
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.holtwinters import ExponentialSmoothing

plt.rcParams.update({
    'figure.facecolor':'#0d1117','axes.facecolor':'#161b22',
    'axes.edgecolor':'#30363d','axes.labelcolor':'#c9d1d9',
    'axes.titlecolor':'#f0f6fc','xtick.color':'#8b949e',
    'ytick.color':'#8b949e','text.color':'#c9d1d9',
    'grid.color':'#21262d','grid.linestyle':'--','grid.alpha':0.5,
    'legend.facecolor':'#161b22','legend.edgecolor':'#30363d',
    'font.family':'monospace','font.size':10,
})
ACCENT='#58a6ff'; GOLD='#d29922'; GREEN='#3fb950'
RED='#f85149'; PURPLE='#bc8cff'; PINK='#ff7b72'
LC_COL = {'Sustaining':ACCENT,'Decline':RED,'NPI-Ramp':PURPLE}
FC_COL = {'Easy':GREEN,'Moderate':GOLD,'Hard':PINK,'Very Hard':RED}

FILE = 'CFL_External_Data_Pack_Phase1.xlsx'
print("✅ Setup complete")

# %% [markdown]
# ## 1. Data Extraction & Cleaning
# ### 1.1 — Actuals, team forecasts, historical accuracy

# %%
xl  = pd.read_excel(FILE, sheet_name=None)
raw = xl['Data Pack - Actual Bookings']

QTRS = ['FY23 Q2','FY23 Q3','FY23 Q4',
        'FY24 Q1','FY24 Q2','FY24 Q3','FY24 Q4',
        'FY25 Q1','FY25 Q2','FY25 Q3','FY25 Q4','FY26 Q1']

# ── 30 products: actuals + FY26 Q2 team forecasts ──
records = []
for i in range(2, 32):
    row  = raw.iloc[i]
    acts = [float(row.iloc[3+j]) if pd.notna(row.iloc[3+j]) else np.nan for j in range(12)]
    records.append({
        'rank'      : int(row.iloc[0]),
        'product'   : str(row.iloc[1]).strip(),
        'lifecycle' : str(row.iloc[2]).strip(),
        'actuals'   : acts,
        'dp_fc'     : float(row.iloc[16]) if pd.notna(row.iloc[16]) else np.nan,
        'mkt_fc'    : float(row.iloc[17]) if pd.notna(row.iloc[17]) else np.nan,
        'ds_fc'     : float(row.iloc[18]) if pd.notna(row.iloc[18]) else np.nan,
    })

# ── Historical team accuracy (3 quarters: FY26Q1, FY25Q4, FY25Q3) ──
# Cols: DP→[2,3,4,5,6,7]  Mkt→[9,10,11,12,13,14]  DS→[16,17,18,19,20,21]
# Layout per team: Q1_acc, Q1_bias, Q4_acc, Q4_bias, Q3_acc, Q3_bias
hist_acc = {}
for i in range(37, 67):
    row  = raw.iloc[i]
    prod = str(row.iloc[1]).strip()
    hist_acc[prod] = {
        'dp_acc_q1' : float(row.iloc[2])  if pd.notna(row.iloc[2])  else np.nan,
        'dp_acc_q4' : float(row.iloc[4])  if pd.notna(row.iloc[4])  else np.nan,
        'dp_acc_q3' : float(row.iloc[6])  if pd.notna(row.iloc[6])  else np.nan,
        'mkt_acc_q1': float(row.iloc[9])  if pd.notna(row.iloc[9])  else np.nan,
        'mkt_acc_q4': float(row.iloc[11]) if pd.notna(row.iloc[11]) else np.nan,
        'mkt_acc_q3': float(row.iloc[13]) if pd.notna(row.iloc[13]) else np.nan,
        'ds_acc_q1' : float(row.iloc[16]) if pd.notna(row.iloc[16]) else np.nan,
        'ds_acc_q4' : float(row.iloc[18]) if pd.notna(row.iloc[18]) else np.nan,
        'ds_acc_q3' : float(row.iloc[20]) if pd.notna(row.iloc[20]) else np.nan,
    }

# Attach historical accuracy to records
for r in records:
    ha = hist_acc.get(r['product'], {})
    r.update(ha)
    # Weighted recent accuracy per team (Q1=50%, Q4=30%, Q3=20%)
    r['dp_wavg_acc']  = np.nansum([r.get('dp_acc_q1',0)*0.5,  r.get('dp_acc_q4',0)*0.3,  r.get('dp_acc_q3',0)*0.2])
    r['mkt_wavg_acc'] = np.nansum([r.get('mkt_acc_q1',0)*0.5, r.get('mkt_acc_q4',0)*0.3, r.get('mkt_acc_q3',0)*0.2])
    r['ds_wavg_acc']  = np.nansum([r.get('ds_acc_q1',0)*0.5,  r.get('ds_acc_q4',0)*0.3,  r.get('ds_acc_q3',0)*0.2])

print(f"✅ {len(records)} products loaded")
print(f"   Historical accuracy data for {len(hist_acc)} products")

# Preview
df_preview = pd.DataFrame([{
    'Product': r['product'][:40], 'LC': r['lifecycle'],
    'n_qtrs': sum(1 for v in r['actuals'] if not np.isnan(v)),
    'DP_fc': int(r['dp_fc']) if not np.isnan(r['dp_fc']) else 'N/A',
    'Mkt_fc': int(r['mkt_fc']) if not np.isnan(r['mkt_fc']) else 'N/A',
    'DS_fc': int(r['ds_fc']) if not np.isnan(r['ds_fc']) else 'N/A',
    'DP_wAcc': f"{r['dp_wavg_acc']:.1%}",
    'Mkt_wAcc': f"{r['mkt_wavg_acc']:.1%}",
    'DS_wAcc': f"{r['ds_wavg_acc']:.1%}",
} for r in records])
display(df_preview)

# %% [markdown]
# ### 1.2 — Big Deal signal extraction

# %%
# Big Deal sheet: MFG total, Big Deals, Avg Deals per quarter (2024Q2 → 2026Q1 = 8 quarters)
bd_raw = xl['Big Deal']
BD_QTRS = ['2024Q2','2024Q3','2024Q4','2025Q1','2025Q2','2025Q3','2025Q4','2026Q1']

big_deal_data = {}
for i in range(1, 31):
    row  = bd_raw.iloc[i]
    prod = str(row.iloc[1]).strip()
    total     = [float(row.iloc[2+j])  if pd.notna(row.iloc[2+j])  else 0 for j in range(8)]
    big_deals = [float(row.iloc[10+j]) if pd.notna(row.iloc[10+j]) else 0 for j in range(8)]
    avg_deals = [float(row.iloc[18+j]) if pd.notna(row.iloc[18+j]) else 0 for j in range(8)]
    # Big deal ratio per quarter
    bd_ratio  = [b/t if t > 0 else 0 for b, t in zip(big_deals, total)]
    big_deal_data[prod] = {
        'total': total, 'big_deals': big_deals,
        'avg_deals': avg_deals, 'bd_ratio': bd_ratio,
        # Last 4 quarters as features
        'bd_ratio_lag1': bd_ratio[-1],  # 2026Q1
        'bd_ratio_lag2': bd_ratio[-2],  # 2025Q4
        'bd_ratio_mean': np.mean(bd_ratio[-4:]),
        'bd_ratio_trend': bd_ratio[-1] - bd_ratio[-4],
    }

# Attach to records
for r in records:
    bd = big_deal_data.get(r['product'], {})
    r['bd_ratio_lag1']  = bd.get('bd_ratio_lag1', 0)
    r['bd_ratio_lag2']  = bd.get('bd_ratio_lag2', 0)
    r['bd_ratio_mean']  = bd.get('bd_ratio_mean', 0)
    r['bd_ratio_trend'] = bd.get('bd_ratio_trend', 0)

print("✅ Big Deal features extracted")
bd_df = pd.DataFrame([{'Product': k[:40],
    'BD_ratio_Q1_26': f"{v['bd_ratio_lag1']:.1%}",
    'BD_ratio_mean_4q': f"{v['bd_ratio_mean']:.1%}",
    'BD_trend': f"{v['bd_ratio_trend']:+.1%}"}
    for k, v in big_deal_data.items()])
display(bd_df.head(10))

# %% [markdown]
# ### 1.3 — SCMS segment concentration (Herfindahl Index)

# %%
# SCMS: demand split across 6 segments per product per quarter
# We use the last quarter (2026Q1) segment shares as features
# HHI (Herfindahl-Hirschman Index) = sum of squared shares → concentration measure
scms_raw = xl['SCMS']
SEGMENTS = ['COMMERCIAL','ENTERPRISE','OTHER','PUBLIC SECTOR','SERVICE PROVIDER','SMB']

scms_features = {}
for prod_rank in range(1, 31):
    prod_rows = scms_raw[scms_raw['Cost Rank'] == float(prod_rank)]
    if prod_rows.empty:
        continue
    prod_name = prod_rows['PLID (Masked)'].iloc[0]
    seg_shares = {}
    total_q1 = 0
    for _, seg_row in prod_rows.iterrows():
        seg  = seg_row['Sales Coverage Code']
        val  = float(seg_row.iloc[15]) if pd.notna(seg_row.iloc[15]) else 0  # 2026Q1
        seg_shares[seg] = max(0, val)
        total_q1 += max(0, val)
    # Compute shares
    shares = [seg_shares.get(s, 0) / total_q1 if total_q1 > 0 else 0 for s in SEGMENTS]
    hhi = sum(s**2 for s in shares)  # 0=diversified, 1=fully concentrated
    enterprise_share = seg_shares.get('ENTERPRISE', 0) / total_q1 if total_q1 > 0 else 0
    public_share     = (seg_shares.get('PUBLIC SECTOR', 0)) / total_q1 if total_q1 > 0 else 0
    scms_features[str(prod_name).strip()] = {
        'hhi': round(hhi, 4),
        'enterprise_share': round(enterprise_share, 4),
        'public_share': round(public_share, 4),
        'total_scms_q1': total_q1,
    }

for r in records:
    sf = scms_features.get(r['product'], {})
    r['hhi']              = sf.get('hhi', 0.3)
    r['enterprise_share'] = sf.get('enterprise_share', 0)
    r['public_share']     = sf.get('public_share', 0)

print("✅ SCMS segment features extracted")
scms_df = pd.DataFrame([{'Product': k[:40], 'HHI': v['hhi'],
    'Enterprise%': f"{v['enterprise_share']:.1%}",
    'PublicSector%': f"{v['public_share']:.1%}"}
    for k,v in scms_features.items()])
display(scms_df.head(10))

# %% [markdown]
# ### 1.4 — VMS vertical momentum

# %%
# VMS: demand by vertical. We compute growth momentum of top verticals
vms_raw = xl['VMS']

vms_features = {}
for prod_rank in range(1, 31):
    prod_rows = vms_raw[vms_raw['Cost Rank'] == float(prod_rank)]
    if prod_rows.empty:
        continue
    prod_name = prod_rows['PLID (Masked)'].iloc[0]
    # Sum all verticals for Q4 2025 (col 14) and Q1 2026 (col 15)
    q4_total = prod_rows.iloc[:, 14].apply(pd.to_numeric, errors='coerce').sum()
    q1_total = prod_rows.iloc[:, 15].apply(pd.to_numeric, errors='coerce').sum()
    q3_total = prod_rows.iloc[:, 13].apply(pd.to_numeric, errors='coerce').sum()
    qoq_growth = (q1_total - q4_total) / q4_total if q4_total > 0 else 0
    yoy_proxy  = (q1_total - q3_total) / q3_total if q3_total > 0 else 0
    vms_features[str(prod_name).strip()] = {
        'vms_q1': q1_total, 'vms_q4': q4_total,
        'vms_qoq': round(qoq_growth, 4),
        'vms_yoy': round(yoy_proxy, 4),
    }

for r in records:
    vf = vms_features.get(r['product'], {})
    r['vms_qoq'] = vf.get('vms_qoq', 0)
    r['vms_yoy'] = vf.get('vms_yoy', 0)

print("✅ VMS vertical momentum extracted")
vms_df = pd.DataFrame([{'Product': k[:40],
    'VMS_Q1_total': int(v['vms_q1']),
    'QoQ_growth': f"{v['vms_qoq']:+.1%}",
    'YoY_proxy': f"{v['vms_yoy']:+.1%}"}
    for k,v in vms_features.items()])
display(vms_df.head(10))

# %% [markdown]
# ## 2. Exploratory Data Analysis
# ### 2.1 — Demand trends by lifecycle

# %%
df_long = []
for r in records:
    for i, q in enumerate(QTRS):
        if not np.isnan(r['actuals'][i]):
            df_long.append({'product':r['product'],'lifecycle':r['lifecycle'],
                            'q':q,'qi':i,'units':r['actuals'][i]})
df_long = pd.DataFrame(df_long)

fig, axes = plt.subplots(1, 3, figsize=(16,4))
for ax, lc in zip(axes, ['Sustaining','Decline','NPI-Ramp']):
    sub = df_long[df_long['lifecycle']==lc]
    for _, grp in sub.groupby('product'):
        ax.plot(grp['qi'], grp['units'], alpha=0.3, linewidth=1.2, color=LC_COL[lc])
    mean_line = sub.groupby('qi')['units'].mean()
    ax.plot(mean_line.index, mean_line.values, linewidth=2.5, color='white',
            linestyle='--', label='Portfolio mean')
    ax.set_title(lc, fontsize=11, fontweight='bold')
    ax.set_xticks(range(12))
    ax.set_xticklabels(QTRS, rotation=45, ha='right', fontsize=7)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x,_: f'{x/1000:.0f}k' if x>=1000 else str(int(x))))
    ax.legend(fontsize=8); ax.grid(True)
plt.suptitle('Demand Trends by Lifecycle  |  FY23Q2 → FY26Q1', fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 2.2 — Coefficient of Variation (CV) — forecastability signal

# %%
cv_rows = []
for r in records:
    vals = [v for v in r['actuals'] if not np.isnan(v)]
    if len(vals) >= 3:
        cv = np.std(vals)/np.mean(vals)
        cv_rows.append({'product':r['product'],'lifecycle':r['lifecycle'],
                        'cv':round(cv,4),'n':len(vals),'rank':r['rank']})
cv_df = pd.DataFrame(cv_rows).sort_values('cv')

fig, ax = plt.subplots(figsize=(13,9))
colors = [LC_COL[r] for r in cv_df['lifecycle']]
ax.barh(range(len(cv_df)), cv_df['cv'], color=colors, alpha=0.85, height=0.7)
for thresh, col, lbl in [(0.18,GREEN,'Easy'),(0.32,GOLD,'Moderate'),(0.55,PINK,'Hard')]:
    ax.axvline(thresh, color=col, linestyle='--', linewidth=1.2, alpha=0.7, label=f'{lbl} < {thresh}')
for i,(_, row) in enumerate(cv_df.iterrows()):
    ax.text(row['cv']+0.005, i, f"{row['cv']:.3f} (n={row['n']})",
            va='center', fontsize=7.5, color='#8b949e')
ax.set_yticks(range(len(cv_df)))
ax.set_yticklabels([p[:55] for p in cv_df['product']], fontsize=8)
ax.set_xlabel('Coefficient of Variation  (σ / μ)')
ax.set_title('Product Forecastability  |  CV ranked lowest → highest', fontweight='bold')
ax.legend(loc='lower right', fontsize=9)
ax.set_xlim(0, cv_df['cv'].max()*1.3)
# Lifecycle legend
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=GREEN,label='Easy'),Patch(color=GOLD,label='Moderate'),
                   Patch(color=PINK,label='Hard'),Patch(color=RED,label='Very Hard'),
                   Patch(color=ACCENT,label='Sustaining'),Patch(color=RED,alpha=0.5,label='Decline'),
                   Patch(color=PURPLE,label='NPI-Ramp')], loc='lower right', fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 2.3 — Historical team forecast accuracy heatmap

# %%
teams = ['DP','Mkt','DS']
qtrs_acc = ['FY26 Q1','FY25 Q4','FY25 Q3']
acc_keys = [
    ['dp_acc_q1','dp_acc_q4','dp_acc_q3'],
    ['mkt_acc_q1','mkt_acc_q4','mkt_acc_q3'],
    ['ds_acc_q1','ds_acc_q4','ds_acc_q3'],
]

fig, axes = plt.subplots(1,3,figsize=(18,8))
for ax, team, keys in zip(axes, teams, acc_keys):
    matrix = np.array([[r.get(k, np.nan) for k in keys] for r in records])
    im = ax.imshow(matrix, aspect='auto', cmap='RdYlGn', vmin=0.3, vmax=1.0, interpolation='nearest')
    ax.set_xticks(range(3))
    ax.set_xticklabels(qtrs_acc, fontsize=9)
    ax.set_yticks(range(len(records)))
    ax.set_yticklabels([r['product'][:38] for r in records], fontsize=7)
    ax.set_title(f'{team} Forecast Accuracy', fontweight='bold', fontsize=11)
    for i in range(len(records)):
        for j in range(3):
            v = matrix[i,j]
            if not np.isnan(v):
                ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                        fontsize=6, color='black' if v>0.6 else 'white')
    plt.colorbar(im, ax=ax, shrink=0.4, label='Accuracy')
plt.suptitle('Historical Forecast Accuracy by Team & Quarter', fontsize=13, fontweight='bold')
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 2.4 — Big deal ratio by product

# %%
bd_plot = [(r['product'][:38], r['bd_ratio_lag1'], r['bd_ratio_mean'], r['lifecycle'])
           for r in records]
bd_plot.sort(key=lambda x: x[1], reverse=True)
prods, lag1s, means, lcs = zip(*bd_plot)

fig, ax = plt.subplots(figsize=(13,7))
x = np.arange(len(prods))
ax.bar(x-0.2, [l*100 for l in lag1s], 0.4, label='FY26 Q1 (latest)', color=ACCENT, alpha=0.85)
ax.bar(x+0.2, [m*100 for m in means], 0.4, label='4-quarter mean',  color=GOLD,  alpha=0.7)
ax.set_xticks(x)
ax.set_xticklabels(prods, rotation=55, ha='right', fontsize=7)
ax.set_ylabel('Big Deal as % of Total Bookings')
ax.set_title('Big Deal Concentration by Product  |  High = revenue dependent on few large deals', fontweight='bold')
ax.legend(); ax.grid(True, axis='y')
plt.tight_layout(); plt.show()
print("Products with high big-deal ratio are harder to forecast — one deal can swing the quarter.")

# %% [markdown]
# ### 2.5 — SCMS segment concentration (HHI) vs CV

# %%
hhi_vals = [r['hhi'] for r in records]
cv_vals  = [np.std([v for v in r['actuals'] if not np.isnan(v)]) /
             np.mean([v for v in r['actuals'] if not np.isnan(v)])
             if sum(1 for v in r['actuals'] if not np.isnan(v)) > 2 else 0
             for r in records]
names    = [r['product'][:30] for r in records]
lc_list  = [r['lifecycle'] for r in records]

fig, ax = plt.subplots(figsize=(9,6))
for lc, col in LC_COL.items():
    mask = [l==lc for l in lc_list]
    ax.scatter([hhi_vals[i] for i,m in enumerate(mask) if m],
               [cv_vals[i]  for i,m in enumerate(mask) if m],
               color=col, s=80, alpha=0.8, label=lc, zorder=3)

# Annotate outliers
for i, (h, c, n) in enumerate(zip(hhi_vals, cv_vals, names)):
    if c > 0.45 or h > 0.55:
        ax.annotate(n, (h, c), fontsize=7, color='#8b949e',
                    xytext=(5,5), textcoords='offset points')

ax.set_xlabel('Segment HHI  (0=diversified, 1=concentrated)')
ax.set_ylabel('CV (demand volatility)')
ax.set_title('Segment Concentration vs Demand Volatility', fontweight='bold')
ax.legend(); ax.grid(True)
plt.tight_layout(); plt.show()
print("High HHI + high CV = concentrated customer base AND volatile demand → hardest to forecast")

# %% [markdown]
# ## 3. Feature Engineering
#
# All features assembled into one matrix per product for FY26 Q2 prediction.
#
# | Group | Features |
# |---|---|
# | **Time series** | lag_1, lag_2, lag_4, roll_mean_4, roll_std_4, trend_slope, quarter_idx |
# | **Big Deal** | bd_ratio_lag1, bd_ratio_lag2, bd_ratio_mean, bd_ratio_trend |
# | **Segment** | hhi, enterprise_share, public_share |
# | **Vertical** | vms_qoq, vms_yoy |
# | **Team forecasts** | dp_fc, mkt_fc, ds_fc (and weighted accuracy scores) |
# | **Lifecycle** | one-hot: is_sustaining, is_decline, is_npi |
#

# %%
FEATURE_NAMES = [
    'lag_1','lag_2','lag_4','lag_8','roll_mean_4','roll_std_4','trend_slope','quarter_idx',
    'bd_ratio_lag1','bd_ratio_lag2','bd_ratio_mean','bd_ratio_trend',
    'hhi','enterprise_share','public_share',
    'vms_qoq','vms_yoy',
    'dp_wavg_acc','mkt_wavg_acc','ds_wavg_acc',
    'is_sustaining','is_decline','is_npi',
]

def build_features(actuals):
    """Sliding-window supervised pairs (X, y) from actuals list."""
    arr = np.array([v for v in actuals if not np.isnan(v)], dtype=float)
    X, y = [], []
    for i in range(4, len(arr)):
        w = arr[:i]
        lag1 = w[-1]
        lag2 = w[-2] if len(w)>=2 else w[-1]
        lag4 = w[-4] if len(w)>=4 else w[-1]
        lag8 = w[-8] if len(w)>=8 else lag4
        slope = np.polyfit(range(min(4, len(w))), w[-min(4, len(w)):], 1)[0]
        X.append([lag1, lag2, lag4, lag8, w[-min(4, len(w)):].mean(), w[-min(4, len(w)):].std(), slope, float(i)])
        y.append(arr[i])
    return np.array(X), np.array(y)

def static_features(r):
    """Non-time-series features for product r."""
    return [
        r.get('bd_ratio_lag1',0), r.get('bd_ratio_lag2',0),
        r.get('bd_ratio_mean',0), r.get('bd_ratio_trend',0),
        r.get('hhi',0.3), r.get('enterprise_share',0), r.get('public_share',0),
        r.get('vms_qoq',0), r.get('vms_yoy',0),
        r.get('dp_wavg_acc',0.85), r.get('mkt_wavg_acc',0.85), r.get('ds_wavg_acc',0.85),
        1.0 if r['lifecycle']=='Sustaining' else 0.0,
        1.0 if r['lifecycle']=='Decline'    else 0.0,
        1.0 if r['lifecycle']=='NPI-Ramp'   else 0.0,
    ]

# Verify on product 1
r0 = records[0]
X0, y0 = build_features(r0['actuals'])
sf0 = static_features(r0)
print(f"Product: {r0['product']}")
print(f"Time-series windows (X shape): {X0.shape}")
print(f"Static features ({len(sf0)}): {[round(v,3) for v in sf0]}")
print(f"\nFeature names ({len(FEATURE_NAMES)}): {FEATURE_NAMES}")

# %% [markdown]
# ### 3.1 — Global feature → target correlations

# %%
# Pool ts features only across all products
all_X, all_y = [], []
for r in records:
    X, y = build_features(r['actuals'])
    if len(X) > 0:
        all_X.append(X); all_y.extend(y)

all_X = np.vstack(all_X); all_y = np.array(all_y)
ts_names = FEATURE_NAMES[:7]
corrs = [np.corrcoef(all_X[:,i], all_y)[0,1] for i in range(7)]
corr_df = pd.DataFrame({'feature':ts_names,'corr':corrs}).sort_values('corr', ascending=True)

fig, ax = plt.subplots(figsize=(8,4))
ax.barh(corr_df['feature'], corr_df['corr'],
        color=[GREEN if c>0 else RED for c in corr_df['corr']], alpha=0.85)
ax.axvline(0, color='white', linewidth=0.8)
for i,(_, row) in enumerate(corr_df.iterrows()):
    off = 0.01 if row['corr']>=0 else -0.01
    ax.text(row['corr']+off, i, f"{row['corr']:.3f}", va='center', fontsize=9,
            ha='left' if row['corr']>=0 else 'right', color='#c9d1d9')
ax.set_xlabel('Pearson Correlation with Next-Quarter Target')
ax.set_title('Time-Series Feature → Target Correlation  (pooled)', fontweight='bold')
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 4. Model Training
#
# Three models trained per product, each receiving **full features** (time-series + external):
#
# | Model | Strength |
# |---|---|
# | **Ridge** | Linear baseline, very interpretable |
# | **Random Forest** | Handles non-linearity, robust to outliers |
# | **XGBoost** | Best single model for tabular time series; captures interactions |
#
# **Validation:** Leave-last-3-out — train on all windows except last 3, measure MAPE on those 3.
#
# **Final ensemble:** Accuracy-weighted blend of XGBoost + 3 team forecasts, where each team's weight = their recent weighted accuracy.
#

# %%
MODELS = {
    'Ridge': lambda: Ridge(alpha=1.0),
    'RF'   : lambda: GridSearchCV(RandomForestRegressor(random_state=42), 
                                  {'n_estimators': [100, 300], 'max_depth': [3, 5]}, cv=2),
    'XGB'  : lambda: GridSearchCV(XGBRegressor(random_state=42, verbosity=0), 
                                  {'n_estimators': [100, 300], 'learning_rate': [0.05, 0.1], 'max_depth': [3]}, cv=2),
}

def train_predict(r, model_fn):
    """Train model on product r, predict FY26 Q2, return (pred, cv_accuracy, oos_preds)."""
    arr  = np.array([v for v in r['actuals'] if not np.isnan(v)], dtype=float)
    if len(arr) < 5:
        return round(float(np.nanmean(arr))), np.nan, []

    X_ts, y = build_features(r['actuals'])
    sf = static_features(r)
    X_sf = np.tile(sf, (len(X_ts), 1))
    X    = np.hstack([X_ts, X_sf])

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    model = model_fn()
    if len(Xs) < 4 and hasattr(model, 'estimator'):
        model = model.estimator
    model.fit(Xs, y)

    last4 = arr[-4:]
    slope = np.polyfit(range(4), last4, 1)[0]
    lag8 = arr[-8] if len(arr)>=8 else last4[0]
    ts_feat = [last4[-1], last4[-2], last4[0], lag8, last4.mean(), last4.std(), slope, float(len(arr))]
    feat = ts_feat + sf
    pred = max(0, model.predict(scaler.transform([feat]))[0])

    errs = []
    oos_preds = []
    for i in range(max(1, len(X)-3), len(X)):
        sc2 = StandardScaler()
        m2  = model_fn()
        if i < 4 and hasattr(m2, 'estimator'): m2 = m2.estimator
        m2.fit(sc2.fit_transform(X[:i]), y[:i])
        p = max(0, m2.predict(sc2.transform([X[i]]))[0])
        errs.append(abs(p - y[i]) / y[i] if y[i] > 0 else 1.0)
        oos_preds.append((i, p, y[i]))

    acc = round(1 - np.mean(errs), 4) if errs else np.nan
    return round(pred), acc, oos_preds

def train_predict_ets(r):
    arr  = np.array([v for v in r['actuals'] if not np.isnan(v)], dtype=float)
    if len(arr) < 5: return round(float(np.nanmean(arr))), np.nan, []
    
    try:
        model = ExponentialSmoothing(arr, trend='add', seasonal=None, initialization_method="estimated").fit()
        pred = max(0, model.forecast(1)[0])
    except:
        pred = arr[-1]
        
    errs, oos_preds = [], []
    for i in range(max(4, len(arr)-3), len(arr)):
        try:
            m2 = ExponentialSmoothing(arr[:i], trend='add', seasonal=None, initialization_method="estimated").fit()
            p = max(0, m2.forecast(1)[0])
        except:
            p = arr[i-1]
        errs.append(abs(p - arr[i]) / arr[i] if arr[i] > 0 else 1.0)
        oos_preds.append((i-4, p, arr[i])) # Align index with X
    acc = round(1 - np.mean(errs), 4) if errs else np.nan
    return round(pred), acc, oos_preds

print("Training models on all 30 products (may take ~45 seconds)...")
model_results = []

for r in records:
    vals = [v for v in r['actuals'] if not np.isnan(v)]
    row  = {
        'rank': r['rank'], 'product': r['product'], 'lifecycle': r['lifecycle'],
        'n_qtrs': len(vals),
        'cv': round(np.std(vals)/np.mean(vals), 4) if len(vals) >= 2 else np.nan,
        'dp_fc': r['dp_fc'], 'mkt_fc': r['mkt_fc'], 'ds_fc': r['ds_fc'],
        'dp_wavg_acc': r['dp_wavg_acc'], 'mkt_wavg_acc': r['mkt_wavg_acc'],
        'ds_wavg_acc': r['ds_wavg_acc'],
        'bd_ratio_q1': r['bd_ratio_lag1'],
    }

    all_oos = {}
    targets = {}
    for name, fn in MODELS.items():
        pred, acc, oos = train_predict(r, fn)
        row[f'{name}_pred'] = pred
        row[f'{name}_acc']  = acc
        for idx, p, t in oos:
            if idx not in all_oos: all_oos[idx] = {}
            all_oos[idx][name] = p
            targets[idx] = t
            
    # Train ETS
    ets_p, ets_a, ets_oos = train_predict_ets(r)
    row['ETS_pred'] = ets_p; row['ETS_acc'] = ets_a
    for idx, p, t in ets_oos:
        if idx not in all_oos: all_oos[idx] = {}
        all_oos[idx]['ETS'] = p
        
    # Meta-Learner Stacking
    stack_X, stack_y = [], []
    for idx in sorted(all_oos.keys()):
        feats = [all_oos[idx].get(k, 0) for k in ['Ridge','RF','XGB','ETS']]
        if len(feats) == 4 and idx in targets:
            stack_X.append(feats)
            stack_y.append(targets[idx])
            
    ml_stack_pred = row['XGB_pred'] # fallback
    if len(stack_X) >= 2:
        meta_m = LinearRegression()
        meta_m.fit(stack_X, stack_y)
        ml_stack_pred = meta_m.predict([[row['Ridge_pred'], row['RF_pred'], row['XGB_pred'], row['ETS_pred']]])[0]
        ml_stack_pred = max(0, ml_stack_pred)
    row['Stack_pred'] = ml_stack_pred

    # ── Final Ensemble (Stacking + Human Weighted Average) ──
    tp, tw = [], []
    for fc_key, acc_key in [('dp_fc','dp_wavg_acc'),('mkt_fc','mkt_wavg_acc'),('ds_fc','ds_wavg_acc')]:
        fc_val  = r[fc_key]; acc_val = r[acc_key]
        if not np.isnan(fc_val) and acc_val > 0:
            tp.append(fc_val); tw.append(acc_val)

    xgb_acc_weight = row['XGB_acc'] if not (isinstance(row['XGB_acc'],float) and np.isnan(row['XGB_acc'])) else 0.8
    tw_total = sum(tw) + xgb_acc_weight
    if tw_total > 0:
        ensemble = (row['Stack_pred'] * xgb_acc_weight +
                    sum(p*w for p,w in zip(tp,tw))) / tw_total
    else:
        ensemble = row['Stack_pred']
    row['ensemble_pred'] = round(ensemble)

    # Forecastability
    cv = row['cv'] or 9999; n = row['n_qtrs']
    bd = r['bd_ratio_lag1']
    if   cv < 0.18 and n >= 9 and bd < 0.25: row['forecastability'] = 'Easy'
    elif cv < 0.32 and n >= 6:                row['forecastability'] = 'Moderate'
    elif cv < 0.55 and n >= 4:                row['forecastability'] = 'Hard'
    else:                                      row['forecastability'] = 'Very Hard'

    model_results.append(row)

res_df = pd.DataFrame(model_results)
print(f"✅ Done. Results for {len(res_df)} products.")
res_df[['product','lifecycle','cv','n_qtrs','Ridge_pred','RF_pred','XGB_pred',
        'ensemble_pred','forecastability']].head(10)

# %% [markdown]
# ### 4.1 — Cross-validated accuracy across models

# %%
fig, ax = plt.subplots(figsize=(14,5))
x = np.arange(len(res_df)); w = 0.25

for j,(col,color,lbl) in enumerate([
        ('Ridge_acc',PINK,'Ridge'),('RF_acc',GOLD,'Random Forest'),('XGB_acc',GREEN,'XGBoost')]):
    vals = res_df[col].fillna(0).values
    ax.bar(x+j*w, vals*100, w, label=lbl, color=color, alpha=0.85)

ax.axhline(85, color='white', linewidth=1, linestyle='--', alpha=0.6, label='85% target')
ax.set_xticks(x+w); ax.set_xticklabels([p[:22] for p in res_df['product']],
                                         rotation=52, ha='right', fontsize=7)
ax.set_ylabel('CV Accuracy %'); ax.set_ylim(0,110)
ax.set_title('Leave-Last-3-Out CV Accuracy by Model', fontweight='bold')
ax.legend(); ax.grid(True, axis='y')
plt.tight_layout(); plt.show()

# Summary stats
for model in ['Ridge','RF','XGB']:
    vals = res_df[f'{model}_acc'].dropna()
    print(f"{model:6s}  mean={vals.mean():.1%}  median={vals.median():.1%}  >85%: {(vals>0.85).sum()}/{len(vals)}")

# %% [markdown]
# ### 4.2 — XGBoost feature importance (average across products)

# %%
from xgboost import XGBRegressor
import warnings
warnings.filterwarnings('ignore')

importances = []
for r in records:
    arr = np.array([v for v in r['actuals'] if not np.isnan(v)], dtype=float)
    if len(arr) < 6: continue
    X_ts, y = build_features(r['actuals'])
    if len(X_ts) < 3: continue
    sf   = static_features(r)
    X_sf = np.tile(sf, (len(X_ts), 1))
    X    = np.hstack([X_ts, X_sf])
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    m  = GridSearchCV(XGBRegressor(random_state=42, verbosity=0), {'n_estimators':[100]}, cv=2) if len(Xs)>3 else XGBRegressor(random_state=42)
    m.fit(Xs, y)
    if hasattr(m, 'best_estimator_'):
        importances.append(m.best_estimator_.feature_importances_)
    else:
        importances.append(m.feature_importances_)

mean_imp = np.mean(importances, axis=0)
imp_df   = pd.DataFrame({'feature': FEATURE_NAMES, 'importance': mean_imp}
                       ).sort_values('importance', ascending=True)

fig, ax = plt.subplots(figsize=(9,7))
colors  = [GREEN if v > imp_df['importance'].median() else ACCENT for v in imp_df['importance']]
ax.barh(imp_df['feature'], imp_df['importance'], color=colors, alpha=0.85)
ax.set_xlabel('Mean Feature Importance (XGBoost gain)')
ax.set_title('XGBoost Feature Importance  |  Averaged across all products', fontweight='bold')
ax.axvline(imp_df['importance'].median(), color='white', linestyle='--', linewidth=1, alpha=0.5)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 5. Forecast Accuracy Evaluation
# ### 5.1 — Team forecasts vs FY26 Q1 actuals

# %%
eval_rows = []
for r in records:
    actual = r['actuals'][11]   # FY26 Q1 actual
    if np.isnan(actual): continue
    for team, fc in [('Demand Planner',r['dp_fc']),
                     ('Marketing',      r['mkt_fc']),
                     ('Data Science',   r['ds_fc'])]:
        if np.isnan(fc): continue
        bias = (fc - actual) / actual
        eval_rows.append({'product':r['product'],'lifecycle':r['lifecycle'],
                          'team':team,'actual':actual,'forecast':fc,
                          'bias':round(bias,4),'accuracy':round(max(0,1-abs(bias)),4)})

eval_df = pd.DataFrame(eval_rows)
summary = eval_df.groupby('team').agg(
    mean_acc=('accuracy','mean'), median_acc=('accuracy','median'),
    mean_bias=('bias','mean'),
    pct_over=('bias', lambda x:(x>0).mean()),
    mape=('accuracy', lambda x: (1-x).mean())
).round(4)
summary['Mean Acc %']   = (summary['mean_acc']*100).round(1)
summary['Mean Bias %']  = (summary['mean_bias']*100).round(1)
summary['MAPE %']       = (summary['mape']*100).round(1)
summary['% Over-fc']    = (summary['pct_over']*100).round(1)
print("── Team Performance vs FY26 Q1 Actuals ──")
display(summary[['Mean Acc %','median_acc','Mean Bias %','MAPE %','% Over-fc']])

# %% [markdown]
# ### 5.2 — Accuracy per team per product

# %%
fig, axes = plt.subplots(1,3,figsize=(16,6), sharey=True)
team_cols = {'Demand Planner':GOLD,'Marketing':PINK,'Data Science':GREEN}

for ax, team in zip(axes, ['Demand Planner','Marketing','Data Science']):
    sub = eval_df[eval_df['team']==team].sort_values('accuracy')
    bar_colors = [GREEN if a>=0.85 else GOLD if a>=0.65 else RED for a in sub['accuracy']]
    ax.barh(range(len(sub)), sub['accuracy']*100, color=bar_colors, alpha=0.85)
    ax.axvline(85, color='white', linewidth=1, linestyle='--', alpha=0.7)
    ax.set_yticks(range(len(sub)))
    ax.set_yticklabels([p[:32] for p in sub['product']], fontsize=7)
    ax.set_xlabel('Accuracy %')
    ax.set_title(team, fontweight='bold', color=team_cols[team])
    ax.set_xlim(0,115); ax.grid(True, axis='x')

plt.suptitle('Per-Product Accuracy by Team  (vs FY26 Q1 actuals)', fontweight='bold')
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 5.3 — Bias direction & magnitude

# %%
fig, ax = plt.subplots(figsize=(14,5))
x = np.arange(len(records)); w = 0.28

for j,(team,col) in enumerate([('Demand Planner',GOLD),('Marketing',PINK),('Data Science',GREEN)]):
    sub  = eval_df[eval_df['team']==team].set_index('product')
    bias = [sub.loc[r['product'],'bias']*100 if r['product'] in sub.index else 0 for r in records]
    ax.bar(x+j*w, bias, w, label=team, color=col, alpha=0.8)

ax.axhline(0, color='white', linewidth=1)
ax.set_xticks(x+w)
ax.set_xticklabels([r['product'][:20] for r in records], rotation=52, ha='right', fontsize=6.5)
ax.set_ylabel('Bias %  (+ve = over-forecast)')
ax.set_title('Forecast Bias by Team and Product', fontweight='bold')
ax.legend(); ax.grid(True, axis='y')
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 5.4 — Accuracy-weighted team ranking for ensemble

# %%
# Show the per-product weights used in the final ensemble
weight_rows = []
for r in records:
    total_w = r['dp_wavg_acc'] + r['mkt_wavg_acc'] + r['ds_wavg_acc']
    if total_w == 0: total_w = 1
    weight_rows.append({
        'Product': r['product'][:40],
        'DP weight':  f"{r['dp_wavg_acc']/total_w:.1%}",
        'Mkt weight': f"{r['mkt_wavg_acc']/total_w:.1%}",
        'DS weight':  f"{r['ds_wavg_acc']/total_w:.1%}",
        'Best team':  max([('DP',r['dp_wavg_acc']),('Mkt',r['mkt_wavg_acc']),
                           ('DS',r['ds_wavg_acc'])], key=lambda x:x[1])[0],
    })

w_df = pd.DataFrame(weight_rows)
display(w_df)
print("\nBest team distribution:")
print(w_df['Best team'].value_counts().to_string())

# %% [markdown]
# ## 6. Final Ranked Output — Best → Worst Forecastability

# %%
FC_ORDER = {'Easy':1,'Moderate':2,'Hard':3,'Very Hard':4}
res_df['_order'] = res_df['forecastability'].map(FC_ORDER)
final = res_df.sort_values(['_order','cv']).drop(columns='_order').reset_index(drop=True)
final.index += 1

def fi(x): return f"{int(x):,}" if not (isinstance(x,float) and np.isnan(x)) else 'N/A'
def fp(x): return f"{x*100:.1f}%" if not (isinstance(x,float) and np.isnan(x)) else 'N/A'

out = final[['product','lifecycle','n_qtrs','cv','XGB_acc',
             'ensemble_pred','dp_fc','mkt_fc','ds_fc',
             'bd_ratio_q1','forecastability']].copy()
out.columns = ['Product','LC','Qtrs','CV','XGB Acc','FY26Q2 Pred',
               'DP Forecast','Mkt Forecast','DS Forecast','Big Deal %','Difficulty']
out['FY26Q2 Pred']  = out['FY26Q2 Pred'].apply(fi)
out['DP Forecast']  = out['DP Forecast'].apply(fi)
out['Mkt Forecast'] = out['Mkt Forecast'].apply(fi)
out['DS Forecast']  = out['DS Forecast'].apply(fi)
out['XGB Acc']      = out['XGB Acc'].apply(fp)
out['Big Deal %']   = out['Big Deal %'].apply(lambda x: f"{x:.1%}")
out['CV']           = out['CV'].apply(lambda x: f"{x:.3f}")

FC_STYLE = {
    'Easy'     :'background-color:#0d2818;color:#3fb950',
    'Moderate' :'background-color:#1e1a08;color:#d29922',
    'Hard'     :'background-color:#1e0f08;color:#f0883e',
    'Very Hard':'background-color:#1e0808;color:#f85149',
}
def style_row(row):
    s = FC_STYLE.get(row['Difficulty'],'')
    return [s]*len(row)

display(out.style.apply(style_row, axis=1).set_properties(**{'font-size':'11px'}))

# %% [markdown]
# ### 6.1 — Prediction comparison chart — top 15 products

# %%
top15 = final.head(15)
fig, axes = plt.subplots(3, 5, figsize=(20, 11))

for ax, (_, row) in zip(axes.flat, top15.iterrows()):
    r = next(x for x in records if x['product']==row['product'])
    vx = [i for i,v in enumerate(r['actuals']) if not np.isnan(v)]
    vy = [v for v in r['actuals'] if not np.isnan(v)]
    n  = len(vy)

    ax.fill_between(vx, vy, alpha=0.12, color=ACCENT)
    ax.plot(vx, vy, color=ACCENT, linewidth=2, marker='o', markersize=4, label='Actual')

    mr = model_results[r['rank']-1]
    for label, val, col, mk in [
            ('Ensemble', mr['ensemble_pred'], GREEN, 'D'),
            ('XGB',      mr['XGB_pred'],      PURPLE, 'x'),
            ('DP',       r['dp_fc'],           GOLD,   '^'),
            ('Mkt',      r['mkt_fc'],          PINK,   's'),
            ('DS',       r['ds_fc'],           '#06b6d4','v')]:
        if not (isinstance(val,float) and np.isnan(val)):
            ax.scatter(n, val, color=col, marker=mk, s=64, zorder=5, label=label)

    fc = row['forecastability'] if isinstance(row['forecastability'],str) else 'Unknown'
    ax.set_title(r['product'][:36], fontsize=7, fontweight='bold')
    ax.set_xlabel(f"{fc}  |  CV={row['cv']}", fontsize=6.5, color=FC_COL.get(fc,ACCENT))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x,_: f'{x/1000:.0f}k' if x>=1000 else str(int(x))))
    ax.set_xticks([]); ax.grid(True)
    if ax == axes.flat[0]: ax.legend(fontsize=6, loc='upper left')

plt.suptitle('Top 15 Products — History + FY26 Q2 Predictions', fontsize=13, fontweight='bold')
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 6.2 — Forecastability summary

# %%
fc_counts = final['forecastability'].value_counts().reindex(
    ['Easy','Moderate','Hard','Very Hard'])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

bars = ax1.bar(fc_counts.index, fc_counts.values,
               color=[GREEN,GOLD,PINK,RED], alpha=0.9, width=0.6)
for bar, val in zip(bars, fc_counts.values):
    ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1,
             str(val), ha='center', fontweight='bold', fontsize=13)
ax1.set_ylabel('# Products'); ax1.set_title('Products by Forecastability Tier', fontweight='bold')
ax1.grid(True, axis='y')

for tier, col in zip(['Easy','Moderate','Hard','Very Hard'],[GREEN,GOLD,PINK,RED]):
    sub = final[final['forecastability']==tier]['cv'].astype(float)
    if len(sub): ax2.scatter(sub,[tier]*len(sub),color=col,alpha=0.75,s=90,zorder=3)
for t,c in [(0.18,GREEN),(0.32,GOLD),(0.55,PINK)]:
    ax2.axvline(t,color=c,linestyle='--',alpha=0.5,linewidth=1)
ax2.set_xlabel('CV'); ax2.set_title('CV Distribution per Tier', fontweight='bold')
ax2.grid(True, axis='x')
plt.tight_layout(); plt.show()

print("\n── Summary ──")
for tier in ['Easy','Moderate','Hard','Very Hard']:
    sub = res_df[res_df['forecastability']==tier]
    xgb_acc = sub['XGB_acc'].dropna()
    print(f"  {tier:<12}: {len(sub):2d} products  |  Avg XGB accuracy = "
          f"{xgb_acc.mean()*100:.1f}%  |  Avg CV = {sub['cv'].mean():.3f}")

# %%
# ── Export ──
export = final[['product','lifecycle','n_qtrs','cv','XGB_acc',
                'Ridge_pred','RF_pred','XGB_pred','ensemble_pred',
                'dp_fc','mkt_fc','ds_fc','bd_ratio_q1','forecastability']].copy()
export.to_csv('fy26_q2_predictions.csv', index_label='rank')
print("✅ Predictions saved to fy26_q2_predictions.csv")

# %% [markdown]
# ---
# ## Summary
#
# | Step | What was done |
# |---|---|
# | **Data** | Actuals (12 qtrs), 3 team forecasts, Big Deal split, SCMS segments, VMS verticals, historical team accuracy across 3 prior quarters |
# | **Features** | lag_1/2/4, roll_mean/std, trend slope, big deal ratio, HHI, segment shares, vertical momentum, team accuracy weights, lifecycle dummies |
# | **Models** | Ridge, Random Forest, XGBoost — leave-last-3-out CV per product |
# | **Ensemble** | Accuracy-weighted blend: XGBoost + Demand Planner + Marketing + Data Science, weights proportional to each team's recent 3-quarter accuracy |
# | **Evaluation** | MAPE, Bias %, Accuracy — all 3 teams vs FY26 Q1 actuals |
# | **Output** | 30 products ranked Easy → Very Hard with FY26 Q2 unit predictions |
#
