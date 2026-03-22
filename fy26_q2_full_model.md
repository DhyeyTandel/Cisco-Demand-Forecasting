# 📊 FY26 Q2 Demand Forecasting — Full Prediction Model
### Cisco External Data Pack Phase 1

**Objective:** Predict FY26 Q2 booking units for 30 Cisco products using all available data sources.

**Data sources used:**
| Sheet | What it adds |
|---|---|
| `Data Pack - Actual Bookings` | 12 quarters of actuals + 3 team forecasts (DP, Marketing, DS) |
| `Big Deal` | Big deal vs average deal split per quarter — deal-size signal |
| `SCMS` | Demand by sales segment (Commercial, Enterprise, SMB, etc.) |
| `VMS` | Demand by vertical (Government, Finance, Health Care, etc.) |
| `Data Pack - Actual Bookings` (lower section) | Historical accuracy & bias for all 3 teams across 3 prior quarters |

**Model pipeline:**
1. Data extraction & cleaning
2. EDA — trends, CV, seasonality, segment & vertical patterns
3. Feature engineering — lags, rolling stats, big-deal ratio, segment HHI, team accuracy weights
4. Model training — Ridge, Random Forest, XGBoost
5. Evaluation — MAPE, Bias, Accuracy vs all 3 teams
6. Ensemble prediction + forecastability ranking

---

## 0. Setup


```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_percentage_error
from xgboost import XGBRegressor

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
```

    ✅ Setup complete


## 1. Data Extraction & Cleaning
### 1.1 — Actuals, team forecasts, historical accuracy


```python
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
```

    ✅ 30 products loaded
       Historical accuracy data for 30 products



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Product</th>
      <th>LC</th>
      <th>n_qtrs</th>
      <th>DP_fc</th>
      <th>Mkt_fc</th>
      <th>DS_fc</th>
      <th>DP_wAcc</th>
      <th>Mkt_wAcc</th>
      <th>DS_wAcc</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>SWITCH Enterprise 48-Port UPOE</td>
      <td>Sustaining</td>
      <td>12</td>
      <td>15052</td>
      <td>14795</td>
      <td>17011</td>
      <td>85.6%</td>
      <td>95.8%</td>
      <td>89.0%</td>
    </tr>
    <tr>
      <th>1</th>
      <td>WIRELESS ACCESS POINT WiFi6E (Internal A</td>
      <td>Sustaining</td>
      <td>12</td>
      <td>79000</td>
      <td>66274</td>
      <td>79114</td>
      <td>84.4%</td>
      <td>71.8%</td>
      <td>87.4%</td>
    </tr>
    <tr>
      <th>2</th>
      <td>SWITCH Core 25G/100G Fiber</td>
      <td>Sustaining</td>
      <td>12</td>
      <td>6620</td>
      <td>6739</td>
      <td>7861</td>
      <td>92.9%</td>
      <td>87.5%</td>
      <td>84.9%</td>
    </tr>
    <tr>
      <th>3</th>
      <td>SWITCH Enterprise 24-Port PoE+</td>
      <td>Sustaining</td>
      <td>12</td>
      <td>9200</td>
      <td>10383</td>
      <td>9788</td>
      <td>95.0%</td>
      <td>80.3%</td>
      <td>88.2%</td>
    </tr>
    <tr>
      <th>4</th>
      <td>WIRELESS ACCESS POINT WiFi6 (Internal An</td>
      <td>Sustaining</td>
      <td>12</td>
      <td>35587</td>
      <td>44460</td>
      <td>49531</td>
      <td>87.4%</td>
      <td>80.0%</td>
      <td>76.9%</td>
    </tr>
    <tr>
      <th>5</th>
      <td>ROUTER Core Modular Chassis</td>
      <td>NPI-Ramp</td>
      <td>6</td>
      <td>1040</td>
      <td>624</td>
      <td>461</td>
      <td>69.4%</td>
      <td>56.2%</td>
      <td>37.8%</td>
    </tr>
    <tr>
      <th>6</th>
      <td>SWITCH Enterprise 48-Port Fiber (Non-PoE</td>
      <td>Sustaining</td>
      <td>12</td>
      <td>2007</td>
      <td>2329</td>
      <td>1968</td>
      <td>89.9%</td>
      <td>89.2%</td>
      <td>89.4%</td>
    </tr>
    <tr>
      <th>7</th>
      <td>SWITCH Enterprise 25G Fiber</td>
      <td>Sustaining</td>
      <td>12</td>
      <td>3035</td>
      <td>3362</td>
      <td>2868</td>
      <td>95.1%</td>
      <td>89.6%</td>
      <td>88.6%</td>
    </tr>
    <tr>
      <th>8</th>
      <td>SWITCH Enterprise 24-Port UPOE</td>
      <td>Sustaining</td>
      <td>12</td>
      <td>2754</td>
      <td>2894</td>
      <td>2463</td>
      <td>87.8%</td>
      <td>76.2%</td>
      <td>72.3%</td>
    </tr>
    <tr>
      <th>9</th>
      <td>ROUTER Enterprise Edge 10G/40G</td>
      <td>Decline</td>
      <td>12</td>
      <td>430</td>
      <td>349</td>
      <td>732</td>
      <td>86.0%</td>
      <td>83.6%</td>
      <td>58.9%</td>
    </tr>
    <tr>
      <th>10</th>
      <td>SECURITY FIREWALL Next-Generation_2</td>
      <td>Sustaining</td>
      <td>12</td>
      <td>309</td>
      <td>321</td>
      <td>252</td>
      <td>90.0%</td>
      <td>67.7%</td>
      <td>87.3%</td>
    </tr>
    <tr>
      <th>11</th>
      <td>WIRELESS ACCESS POINT WiFi6 (External An</td>
      <td>Sustaining</td>
      <td>12</td>
      <td>4717</td>
      <td>4934</td>
      <td>4940</td>
      <td>97.3%</td>
      <td>84.0%</td>
      <td>87.0%</td>
    </tr>
    <tr>
      <th>12</th>
      <td>SWITCH Core 100G Fiber</td>
      <td>Sustaining</td>
      <td>12</td>
      <td>699</td>
      <td>1215</td>
      <td>562</td>
      <td>80.8%</td>
      <td>15.9%</td>
      <td>70.5%</td>
    </tr>
    <tr>
      <th>13</th>
      <td>WIRELESS ACCESS POINT WiFi6E (External A</td>
      <td>Sustaining</td>
      <td>8</td>
      <td>6389</td>
      <td>5927</td>
      <td>9905</td>
      <td>71.1%</td>
      <td>83.0%</td>
      <td>47.6%</td>
    </tr>
    <tr>
      <th>14</th>
      <td>SECURITY FIREWALL Next-Generation_1</td>
      <td>Sustaining</td>
      <td>12</td>
      <td>319</td>
      <td>323</td>
      <td>265</td>
      <td>83.5%</td>
      <td>72.4%</td>
      <td>87.6%</td>
    </tr>
    <tr>
      <th>15</th>
      <td>SWITCH Enterprise 48-Port PoE+ with 10G</td>
      <td>Sustaining</td>
      <td>12</td>
      <td>1935</td>
      <td>2357</td>
      <td>2945</td>
      <td>78.7%</td>
      <td>79.6%</td>
      <td>76.3%</td>
    </tr>
    <tr>
      <th>16</th>
      <td>SWITCH Enterprise 24-Port PoE+ Compact</td>
      <td>Sustaining</td>
      <td>12</td>
      <td>1564</td>
      <td>843</td>
      <td>1714</td>
      <td>70.3%</td>
      <td>49.2%</td>
      <td>56.5%</td>
    </tr>
    <tr>
      <th>17</th>
      <td>SWITCH Data Center 25G/100G Leaf</td>
      <td>Sustaining</td>
      <td>10</td>
      <td>815</td>
      <td>758</td>
      <td>1014</td>
      <td>82.1%</td>
      <td>83.6%</td>
      <td>72.5%</td>
    </tr>
    <tr>
      <th>18</th>
      <td>WIRELESS ACCESS POINT WiFi6 (External An</td>
      <td>Sustaining</td>
      <td>12</td>
      <td>7008</td>
      <td>3399</td>
      <td>9958</td>
      <td>93.4%</td>
      <td>87.0%</td>
      <td>97.6%</td>
    </tr>
    <tr>
      <th>19</th>
      <td>SWITCH Data Center 100G Spine</td>
      <td>Decline</td>
      <td>12</td>
      <td>400</td>
      <td>303</td>
      <td>494</td>
      <td>84.8%</td>
      <td>73.3%</td>
      <td>86.7%</td>
    </tr>
    <tr>
      <th>20</th>
      <td>SWITCH Core 100G/400G Fiber</td>
      <td>Sustaining</td>
      <td>12</td>
      <td>219</td>
      <td>151</td>
      <td>306</td>
      <td>79.3%</td>
      <td>73.0%</td>
      <td>75.2%</td>
    </tr>
    <tr>
      <th>21</th>
      <td>IP PHONE Enterprise Desk</td>
      <td>Decline</td>
      <td>12</td>
      <td>9259</td>
      <td>8703</td>
      <td>20294</td>
      <td>89.2%</td>
      <td>71.2%</td>
      <td>81.1%</td>
    </tr>
    <tr>
      <th>22</th>
      <td>ROUTER Branch 4-Port PoE</td>
      <td>Decline</td>
      <td>12</td>
      <td>6410</td>
      <td>4200</td>
      <td>6766</td>
      <td>89.2%</td>
      <td>68.3%</td>
      <td>84.2%</td>
    </tr>
    <tr>
      <th>23</th>
      <td>SWITCH Industrial 8-Port PoE</td>
      <td>Sustaining</td>
      <td>12</td>
      <td>3123</td>
      <td>2499</td>
      <td>2323</td>
      <td>57.3%</td>
      <td>68.7%</td>
      <td>95.0%</td>
    </tr>
    <tr>
      <th>24</th>
      <td>IP CONFERENCE PHONE</td>
      <td>Decline</td>
      <td>12</td>
      <td>3871</td>
      <td>4243</td>
      <td>4009</td>
      <td>95.9%</td>
      <td>49.3%</td>
      <td>87.5%</td>
    </tr>
    <tr>
      <th>25</th>
      <td>SWITCH Industrial 8-Port PoE Compact</td>
      <td>Sustaining</td>
      <td>12</td>
      <td>1575</td>
      <td>1574</td>
      <td>1495</td>
      <td>85.5%</td>
      <td>76.2%</td>
      <td>79.1%</td>
    </tr>
    <tr>
      <th>26</th>
      <td>SWITCH Industrial Managed</td>
      <td>Sustaining</td>
      <td>10</td>
      <td>2221</td>
      <td>2244</td>
      <td>1782</td>
      <td>88.7%</td>
      <td>73.3%</td>
      <td>76.2%</td>
    </tr>
    <tr>
      <th>27</th>
      <td>ROUTER Edge Aggregation Fiber</td>
      <td>Decline</td>
      <td>12</td>
      <td>700</td>
      <td>199</td>
      <td>456</td>
      <td>67.1%</td>
      <td>67.7%</td>
      <td>65.6%</td>
    </tr>
    <tr>
      <th>28</th>
      <td>SWITCH Industrial 24-Port PoE</td>
      <td>Sustaining</td>
      <td>10</td>
      <td>422</td>
      <td>366</td>
      <td>474</td>
      <td>57.1%</td>
      <td>71.5%</td>
      <td>50.3%</td>
    </tr>
    <tr>
      <th>29</th>
      <td>ROUTER Branch 8-Port PoE</td>
      <td>Sustaining</td>
      <td>12</td>
      <td>1273</td>
      <td>3699</td>
      <td>1722</td>
      <td>73.8%</td>
      <td>24.1%</td>
      <td>68.9%</td>
    </tr>
  </tbody>
</table>
</div>


### 1.2 — Big Deal signal extraction


```python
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
```

    ✅ Big Deal features extracted



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Product</th>
      <th>BD_ratio_Q1_26</th>
      <th>BD_ratio_mean_4q</th>
      <th>BD_trend</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>SWITCH Enterprise 48-Port UPOE</td>
      <td>4.9%</td>
      <td>6.8%</td>
      <td>-7.1%</td>
    </tr>
    <tr>
      <th>1</th>
      <td>WIRELESS ACCESS POINT WiFi6E (Internal A</td>
      <td>17.0%</td>
      <td>19.0%</td>
      <td>+6.3%</td>
    </tr>
    <tr>
      <th>2</th>
      <td>SWITCH Core 25G/100G Fiber</td>
      <td>0.0%</td>
      <td>0.9%</td>
      <td>+0.0%</td>
    </tr>
    <tr>
      <th>3</th>
      <td>SWITCH Enterprise 24-Port PoE+</td>
      <td>4.0%</td>
      <td>7.6%</td>
      <td>-6.8%</td>
    </tr>
    <tr>
      <th>4</th>
      <td>WIRELESS ACCESS POINT WiFi6 (Internal An</td>
      <td>17.4%</td>
      <td>15.1%</td>
      <td>+8.2%</td>
    </tr>
    <tr>
      <th>5</th>
      <td>ROUTER Core Modular Chassis</td>
      <td>63.5%</td>
      <td>53.8%</td>
      <td>+0.1%</td>
    </tr>
    <tr>
      <th>6</th>
      <td>SWITCH Enterprise 48-Port Fiber (Non-PoE</td>
      <td>0.0%</td>
      <td>8.1%</td>
      <td>-22.3%</td>
    </tr>
    <tr>
      <th>7</th>
      <td>SWITCH Enterprise 25G Fiber</td>
      <td>0.0%</td>
      <td>1.1%</td>
      <td>-4.3%</td>
    </tr>
    <tr>
      <th>8</th>
      <td>SWITCH Enterprise 24-Port UPOE</td>
      <td>12.2%</td>
      <td>3.1%</td>
      <td>+12.2%</td>
    </tr>
    <tr>
      <th>9</th>
      <td>ROUTER Enterprise Edge 10G/40G</td>
      <td>8.3%</td>
      <td>13.1%</td>
      <td>+8.3%</td>
    </tr>
  </tbody>
</table>
</div>


### 1.3 — SCMS segment concentration (Herfindahl Index)


```python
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
```

    ✅ SCMS segment features extracted



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Product</th>
      <th>HHI</th>
      <th>Enterprise%</th>
      <th>PublicSector%</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>SWITCH Enterprise 48-Port UPOE</td>
      <td>0.2370</td>
      <td>22.7%</td>
      <td>26.2%</td>
    </tr>
    <tr>
      <th>1</th>
      <td>WIRELESS ACCESS POINT WiFi6E (Internal A</td>
      <td>0.3150</td>
      <td>13.6%</td>
      <td>38.4%</td>
    </tr>
    <tr>
      <th>2</th>
      <td>SWITCH Core 25G/100G Fiber</td>
      <td>0.2894</td>
      <td>20.5%</td>
      <td>23.7%</td>
    </tr>
    <tr>
      <th>3</th>
      <td>SWITCH Enterprise 24-Port PoE+</td>
      <td>0.3218</td>
      <td>13.1%</td>
      <td>29.2%</td>
    </tr>
    <tr>
      <th>4</th>
      <td>WIRELESS ACCESS POINT WiFi6 (Internal An</td>
      <td>0.4523</td>
      <td>8.4%</td>
      <td>22.7%</td>
    </tr>
    <tr>
      <th>5</th>
      <td>SWITCH Enterprise 48-Port Fiber (Non-PoE</td>
      <td>0.4673</td>
      <td>5.2%</td>
      <td>60.6%</td>
    </tr>
    <tr>
      <th>6</th>
      <td>SWITCH Enterprise 25G Fiber</td>
      <td>0.2768</td>
      <td>16.5%</td>
      <td>24.7%</td>
    </tr>
    <tr>
      <th>7</th>
      <td>SWITCH Enterprise 24-Port UPOE</td>
      <td>0.3763</td>
      <td>9.7%</td>
      <td>38.7%</td>
    </tr>
    <tr>
      <th>8</th>
      <td>ROUTER Enterprise Edge 10G/40G</td>
      <td>0.2713</td>
      <td>38.3%</td>
      <td>17.0%</td>
    </tr>
    <tr>
      <th>9</th>
      <td>SECURITY FIREWALL Next-Generation_2</td>
      <td>0.2861</td>
      <td>17.5%</td>
      <td>18.2%</td>
    </tr>
  </tbody>
</table>
</div>


### 1.4 — VMS vertical momentum


```python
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
```

    ✅ VMS vertical momentum extracted



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Product</th>
      <th>VMS_Q1_total</th>
      <th>QoQ_growth</th>
      <th>YoY_proxy</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>SWITCH Enterprise 48-Port UPOE</td>
      <td>13145</td>
      <td>-29.6%</td>
      <td>-8.7%</td>
    </tr>
    <tr>
      <th>1</th>
      <td>WIRELESS ACCESS POINT WiFi6E (Internal A</td>
      <td>58318</td>
      <td>-18.4%</td>
      <td>-33.6%</td>
    </tr>
    <tr>
      <th>2</th>
      <td>SWITCH Core 25G/100G Fiber</td>
      <td>6346</td>
      <td>-6.5%</td>
      <td>+11.3%</td>
    </tr>
    <tr>
      <th>3</th>
      <td>SWITCH Enterprise 24-Port PoE+</td>
      <td>8433</td>
      <td>-18.4%</td>
      <td>-10.6%</td>
    </tr>
    <tr>
      <th>4</th>
      <td>WIRELESS ACCESS POINT WiFi6 (Internal An</td>
      <td>43188</td>
      <td>+4.0%</td>
      <td>-19.6%</td>
    </tr>
    <tr>
      <th>5</th>
      <td>SWITCH Enterprise 48-Port Fiber (Non-PoE</td>
      <td>3035</td>
      <td>+20.8%</td>
      <td>+45.0%</td>
    </tr>
    <tr>
      <th>6</th>
      <td>SWITCH Enterprise 25G Fiber</td>
      <td>3136</td>
      <td>-18.2%</td>
      <td>+9.5%</td>
    </tr>
    <tr>
      <th>7</th>
      <td>SWITCH Enterprise 24-Port UPOE</td>
      <td>3302</td>
      <td>+11.4%</td>
      <td>+52.8%</td>
    </tr>
    <tr>
      <th>8</th>
      <td>ROUTER Enterprise Edge 10G/40G</td>
      <td>530</td>
      <td>-0.4%</td>
      <td>-38.2%</td>
    </tr>
    <tr>
      <th>9</th>
      <td>SECURITY FIREWALL Next-Generation_2</td>
      <td>252</td>
      <td>-24.1%</td>
      <td>-17.9%</td>
    </tr>
  </tbody>
</table>
</div>


## 2. Exploratory Data Analysis
### 2.1 — Demand trends by lifecycle


```python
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
```


    
![png](fy26_q2_full_model_files/fy26_q2_full_model_12_0.png)
    


### 2.2 — Coefficient of Variation (CV) — forecastability signal


```python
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
```


    
![png](fy26_q2_full_model_files/fy26_q2_full_model_14_0.png)
    


### 2.3 — Historical team forecast accuracy heatmap


```python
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
```


    
![png](fy26_q2_full_model_files/fy26_q2_full_model_16_0.png)
    


### 2.4 — Big deal ratio by product


```python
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
```


    
![png](fy26_q2_full_model_files/fy26_q2_full_model_18_0.png)
    


    Products with high big-deal ratio are harder to forecast — one deal can swing the quarter.


### 2.5 — SCMS segment concentration (HHI) vs CV


```python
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
```


    
![png](fy26_q2_full_model_files/fy26_q2_full_model_20_0.png)
    


    High HHI + high CV = concentrated customer base AND volatile demand → hardest to forecast


## 3. Feature Engineering

All features assembled into one matrix per product for FY26 Q2 prediction.

| Group | Features |
|---|---|
| **Time series** | lag_1, lag_2, lag_4, roll_mean_4, roll_std_4, trend_slope, quarter_idx |
| **Big Deal** | bd_ratio_lag1, bd_ratio_lag2, bd_ratio_mean, bd_ratio_trend |
| **Segment** | hhi, enterprise_share, public_share |
| **Vertical** | vms_qoq, vms_yoy |
| **Team forecasts** | dp_fc, mkt_fc, ds_fc (and weighted accuracy scores) |
| **Lifecycle** | one-hot: is_sustaining, is_decline, is_npi |



```python
FEATURE_NAMES = [
    'lag_1','lag_2','lag_4','roll_mean_4','roll_std_4','trend_slope','quarter_idx',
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
        w = arr[i-4:i]
        slope = np.polyfit(range(4), w, 1)[0]
        X.append([w[-1], w[-2], w[-4], w.mean(), w.std(), slope, float(i)])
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
```

    Product: SWITCH Enterprise 48-Port UPOE
    Time-series windows (X shape): (8, 7)
    Static features (15): [0.049, 0.04, np.float64(0.068), -0.071, 0.237, 0.227, 0.262, np.float64(-0.296), np.float64(-0.087), np.float64(0.856), np.float64(0.958), np.float64(0.89), 1.0, 0.0, 0.0]
    
    Feature names (22): ['lag_1', 'lag_2', 'lag_4', 'roll_mean_4', 'roll_std_4', 'trend_slope', 'quarter_idx', 'bd_ratio_lag1', 'bd_ratio_lag2', 'bd_ratio_mean', 'bd_ratio_trend', 'hhi', 'enterprise_share', 'public_share', 'vms_qoq', 'vms_yoy', 'dp_wavg_acc', 'mkt_wavg_acc', 'ds_wavg_acc', 'is_sustaining', 'is_decline', 'is_npi']


### 3.1 — Global feature → target correlations


```python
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
```


    
![png](fy26_q2_full_model_files/fy26_q2_full_model_24_0.png)
    


## 4. Model Training

Three models trained per product, each receiving **full features** (time-series + external):

| Model | Strength |
|---|---|
| **Ridge** | Linear baseline, very interpretable |
| **Random Forest** | Handles non-linearity, robust to outliers |
| **XGBoost** | Best single model for tabular time series; captures interactions |

**Validation:** Leave-last-3-out — train on all windows except last 3, measure MAPE on those 3.

**Final ensemble:** Accuracy-weighted blend of XGBoost + 3 team forecasts, where each team's weight = their recent weighted accuracy.



```python
MODELS = {
    'Ridge': lambda: Ridge(alpha=1.0),
    'RF'   : lambda: RandomForestRegressor(n_estimators=300, max_depth=5, random_state=42),
    'XGB'  : lambda: XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.08,
                                   subsample=0.8, colsample_bytree=0.8,
                                   random_state=42, verbosity=0),
}

def train_predict(r, model_fn):
    """Train model on product r, predict FY26 Q2, return (pred, cv_accuracy)."""
    arr  = np.array([v for v in r['actuals'] if not np.isnan(v)], dtype=float)
    if len(arr) < 5:
        return round(float(np.nanmean(arr))), np.nan

    X_ts, y = build_features(r['actuals'])
    sf = static_features(r)
    # Tile static features to match each row
    X_sf = np.tile(sf, (len(X_ts), 1))
    X    = np.hstack([X_ts, X_sf])

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    model = model_fn()
    model.fit(Xs, y)

    # Predict FY26 Q2 — use last 4 quarters for ts part
    last4 = arr[-4:]
    slope = np.polyfit(range(4), last4, 1)[0]
    ts_feat = [last4[-1], last4[-2], last4[-4], last4.mean(), last4.std(), slope, float(len(arr))]
    feat = ts_feat + sf
    pred = max(0, model.predict(scaler.transform([feat]))[0])

    # LOO-CV on last 3 points
    errs = []
    for i in range(max(1, len(X)-3), len(X)):
        sc2 = StandardScaler()
        m2  = model_fn()
        m2.fit(sc2.fit_transform(X[:i]), y[:i])
        p = max(0, m2.predict(sc2.transform([X[i]]))[0])
        errs.append(abs(p - y[i]) / y[i] if y[i] > 0 else 1.0)

    acc = round(1 - np.mean(errs), 4) if errs else np.nan
    return round(pred), acc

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

    for name, fn in MODELS.items():
        pred, acc = train_predict(r, fn)
        row[f'{name}_pred'] = pred
        row[f'{name}_acc']  = acc

    # ── Accuracy-weighted ensemble ──
    # Team weights = their recent weighted accuracy
    tp, tw = [], []
    for fc_key, acc_key in [('dp_fc','dp_wavg_acc'),('mkt_fc','mkt_wavg_acc'),('ds_fc','ds_wavg_acc')]:
        fc_val  = r[fc_key]; acc_val = r[acc_key]
        if not np.isnan(fc_val) and acc_val > 0:
            tp.append(fc_val); tw.append(acc_val)

    # XGB weight = mean of its cv_acc and average team acc
    xgb_acc_weight = row['XGB_acc'] if not (isinstance(row['XGB_acc'],float) and np.isnan(row['XGB_acc'])) else 0.8
    tw_total = sum(tw) + xgb_acc_weight
    if tw_total > 0:
        ensemble = (row['XGB_pred'] * xgb_acc_weight +
                    sum(p*w for p,w in zip(tp,tw))) / tw_total
    else:
        ensemble = row['XGB_pred']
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
```

    Training models on all 30 products (may take ~45 seconds)...


    ✅ Done. Results for 30 products.





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>product</th>
      <th>lifecycle</th>
      <th>cv</th>
      <th>n_qtrs</th>
      <th>Ridge_pred</th>
      <th>RF_pred</th>
      <th>XGB_pred</th>
      <th>ensemble_pred</th>
      <th>forecastability</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>SWITCH Enterprise 48-Port UPOE</td>
      <td>Sustaining</td>
      <td>0.2184</td>
      <td>12</td>
      <td>16058</td>
      <td>16448</td>
      <td>17820</td>
      <td>16096</td>
      <td>Moderate</td>
    </tr>
    <tr>
      <th>1</th>
      <td>WIRELESS ACCESS POINT WiFi6E (Internal Antenna...</td>
      <td>Sustaining</td>
      <td>0.2601</td>
      <td>12</td>
      <td>73808</td>
      <td>72241</td>
      <td>70726</td>
      <td>74187</td>
      <td>Moderate</td>
    </tr>
    <tr>
      <th>2</th>
      <td>SWITCH Core 25G/100G Fiber</td>
      <td>Sustaining</td>
      <td>0.1474</td>
      <td>12</td>
      <td>6621</td>
      <td>6327</td>
      <td>6354</td>
      <td>6877</td>
      <td>Easy</td>
    </tr>
    <tr>
      <th>3</th>
      <td>SWITCH Enterprise 24-Port PoE+</td>
      <td>Sustaining</td>
      <td>0.1167</td>
      <td>12</td>
      <td>7683</td>
      <td>9106</td>
      <td>9663</td>
      <td>9735</td>
      <td>Easy</td>
    </tr>
    <tr>
      <th>4</th>
      <td>WIRELESS ACCESS POINT WiFi6 (Internal Antenna)...</td>
      <td>Sustaining</td>
      <td>0.1905</td>
      <td>12</td>
      <td>37109</td>
      <td>47156</td>
      <td>43308</td>
      <td>42985</td>
      <td>Moderate</td>
    </tr>
    <tr>
      <th>5</th>
      <td>ROUTER Core Modular Chassis</td>
      <td>NPI-Ramp</td>
      <td>0.5802</td>
      <td>6</td>
      <td>817</td>
      <td>995</td>
      <td>1177</td>
      <td>820</td>
      <td>Very Hard</td>
    </tr>
    <tr>
      <th>6</th>
      <td>SWITCH Enterprise 48-Port Fiber (Non-PoE)</td>
      <td>Sustaining</td>
      <td>0.2665</td>
      <td>12</td>
      <td>2371</td>
      <td>2282</td>
      <td>2145</td>
      <td>2112</td>
      <td>Moderate</td>
    </tr>
    <tr>
      <th>7</th>
      <td>SWITCH Enterprise 25G Fiber</td>
      <td>Sustaining</td>
      <td>0.2089</td>
      <td>12</td>
      <td>4138</td>
      <td>3315</td>
      <td>3486</td>
      <td>3183</td>
      <td>Moderate</td>
    </tr>
    <tr>
      <th>8</th>
      <td>SWITCH Enterprise 24-Port UPOE</td>
      <td>Sustaining</td>
      <td>0.2893</td>
      <td>12</td>
      <td>2744</td>
      <td>2616</td>
      <td>2458</td>
      <td>2644</td>
      <td>Moderate</td>
    </tr>
    <tr>
      <th>9</th>
      <td>ROUTER Enterprise Edge 10G/40G</td>
      <td>Decline</td>
      <td>0.2514</td>
      <td>12</td>
      <td>630</td>
      <td>557</td>
      <td>518</td>
      <td>487</td>
      <td>Moderate</td>
    </tr>
  </tbody>
</table>
</div>



### 4.1 — Cross-validated accuracy across models


```python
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
```


    
![png](fy26_q2_full_model_files/fy26_q2_full_model_28_0.png)
    


    Ridge   mean=67.3%  median=73.4%  >85%: 8/30
    RF      mean=74.2%  median=79.7%  >85%: 9/30
    XGB     mean=70.9%  median=77.6%  >85%: 5/30


### 4.2 — XGBoost feature importance (average across products)


```python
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
    m  = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.1,
                      random_state=42, verbosity=0)
    m.fit(Xs, y)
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
```


    
![png](fy26_q2_full_model_files/fy26_q2_full_model_30_0.png)
    


## 5. Forecast Accuracy Evaluation
### 5.1 — Team forecasts vs FY26 Q1 actuals


```python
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
```

    ── Team Performance vs FY26 Q1 Actuals ──



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Mean Acc %</th>
      <th>median_acc</th>
      <th>Mean Bias %</th>
      <th>MAPE %</th>
      <th>% Over-fc</th>
    </tr>
    <tr>
      <th>team</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Data Science</th>
      <td>71.8</td>
      <td>0.7367</td>
      <td>13.6</td>
      <td>28.2</td>
      <td>63.3</td>
    </tr>
    <tr>
      <th>Demand Planner</th>
      <td>82.5</td>
      <td>0.8446</td>
      <td>3.9</td>
      <td>17.5</td>
      <td>53.3</td>
    </tr>
    <tr>
      <th>Marketing</th>
      <td>72.0</td>
      <td>0.7764</td>
      <td>4.1</td>
      <td>28.0</td>
      <td>56.7</td>
    </tr>
  </tbody>
</table>
</div>


### 5.2 — Accuracy per team per product


```python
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
```


    
![png](fy26_q2_full_model_files/fy26_q2_full_model_34_0.png)
    


### 5.3 — Bias direction & magnitude


```python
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
```


    
![png](fy26_q2_full_model_files/fy26_q2_full_model_36_0.png)
    


### 5.4 — Accuracy-weighted team ranking for ensemble


```python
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
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Product</th>
      <th>DP weight</th>
      <th>Mkt weight</th>
      <th>DS weight</th>
      <th>Best team</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>SWITCH Enterprise 48-Port UPOE</td>
      <td>31.7%</td>
      <td>35.4%</td>
      <td>32.9%</td>
      <td>Mkt</td>
    </tr>
    <tr>
      <th>1</th>
      <td>WIRELESS ACCESS POINT WiFi6E (Internal A</td>
      <td>34.6%</td>
      <td>29.5%</td>
      <td>35.9%</td>
      <td>DS</td>
    </tr>
    <tr>
      <th>2</th>
      <td>SWITCH Core 25G/100G Fiber</td>
      <td>35.0%</td>
      <td>33.0%</td>
      <td>32.0%</td>
      <td>DP</td>
    </tr>
    <tr>
      <th>3</th>
      <td>SWITCH Enterprise 24-Port PoE+</td>
      <td>36.1%</td>
      <td>30.5%</td>
      <td>33.5%</td>
      <td>DP</td>
    </tr>
    <tr>
      <th>4</th>
      <td>WIRELESS ACCESS POINT WiFi6 (Internal An</td>
      <td>35.8%</td>
      <td>32.7%</td>
      <td>31.5%</td>
      <td>DP</td>
    </tr>
    <tr>
      <th>5</th>
      <td>ROUTER Core Modular Chassis</td>
      <td>42.5%</td>
      <td>34.4%</td>
      <td>23.1%</td>
      <td>DP</td>
    </tr>
    <tr>
      <th>6</th>
      <td>SWITCH Enterprise 48-Port Fiber (Non-PoE</td>
      <td>33.5%</td>
      <td>33.2%</td>
      <td>33.3%</td>
      <td>DP</td>
    </tr>
    <tr>
      <th>7</th>
      <td>SWITCH Enterprise 25G Fiber</td>
      <td>34.8%</td>
      <td>32.8%</td>
      <td>32.4%</td>
      <td>DP</td>
    </tr>
    <tr>
      <th>8</th>
      <td>SWITCH Enterprise 24-Port UPOE</td>
      <td>37.1%</td>
      <td>32.3%</td>
      <td>30.6%</td>
      <td>DP</td>
    </tr>
    <tr>
      <th>9</th>
      <td>ROUTER Enterprise Edge 10G/40G</td>
      <td>37.6%</td>
      <td>36.6%</td>
      <td>25.8%</td>
      <td>DP</td>
    </tr>
    <tr>
      <th>10</th>
      <td>SECURITY FIREWALL Next-Generation_2</td>
      <td>36.7%</td>
      <td>27.6%</td>
      <td>35.6%</td>
      <td>DP</td>
    </tr>
    <tr>
      <th>11</th>
      <td>WIRELESS ACCESS POINT WiFi6 (External An</td>
      <td>36.3%</td>
      <td>31.3%</td>
      <td>32.4%</td>
      <td>DP</td>
    </tr>
    <tr>
      <th>12</th>
      <td>SWITCH Core 100G Fiber</td>
      <td>48.3%</td>
      <td>9.5%</td>
      <td>42.2%</td>
      <td>DP</td>
    </tr>
    <tr>
      <th>13</th>
      <td>WIRELESS ACCESS POINT WiFi6E (External A</td>
      <td>35.2%</td>
      <td>41.2%</td>
      <td>23.6%</td>
      <td>Mkt</td>
    </tr>
    <tr>
      <th>14</th>
      <td>SECURITY FIREWALL Next-Generation_1</td>
      <td>34.3%</td>
      <td>29.7%</td>
      <td>36.0%</td>
      <td>DS</td>
    </tr>
    <tr>
      <th>15</th>
      <td>SWITCH Enterprise 48-Port PoE+ with 10G</td>
      <td>33.6%</td>
      <td>33.9%</td>
      <td>32.5%</td>
      <td>Mkt</td>
    </tr>
    <tr>
      <th>16</th>
      <td>SWITCH Enterprise 24-Port PoE+ Compact</td>
      <td>40.0%</td>
      <td>28.0%</td>
      <td>32.1%</td>
      <td>DP</td>
    </tr>
    <tr>
      <th>17</th>
      <td>SWITCH Data Center 25G/100G Leaf</td>
      <td>34.5%</td>
      <td>35.1%</td>
      <td>30.4%</td>
      <td>Mkt</td>
    </tr>
    <tr>
      <th>18</th>
      <td>WIRELESS ACCESS POINT WiFi6 (External An</td>
      <td>33.6%</td>
      <td>31.3%</td>
      <td>35.1%</td>
      <td>DS</td>
    </tr>
    <tr>
      <th>19</th>
      <td>SWITCH Data Center 100G Spine</td>
      <td>34.6%</td>
      <td>29.9%</td>
      <td>35.4%</td>
      <td>DS</td>
    </tr>
    <tr>
      <th>20</th>
      <td>SWITCH Core 100G/400G Fiber</td>
      <td>34.9%</td>
      <td>32.1%</td>
      <td>33.0%</td>
      <td>DP</td>
    </tr>
    <tr>
      <th>21</th>
      <td>IP PHONE Enterprise Desk</td>
      <td>36.9%</td>
      <td>29.5%</td>
      <td>33.6%</td>
      <td>DP</td>
    </tr>
    <tr>
      <th>22</th>
      <td>ROUTER Branch 4-Port PoE</td>
      <td>36.9%</td>
      <td>28.3%</td>
      <td>34.8%</td>
      <td>DP</td>
    </tr>
    <tr>
      <th>23</th>
      <td>SWITCH Industrial 8-Port PoE</td>
      <td>25.9%</td>
      <td>31.1%</td>
      <td>43.0%</td>
      <td>DS</td>
    </tr>
    <tr>
      <th>24</th>
      <td>IP CONFERENCE PHONE</td>
      <td>41.2%</td>
      <td>21.2%</td>
      <td>37.6%</td>
      <td>DP</td>
    </tr>
    <tr>
      <th>25</th>
      <td>SWITCH Industrial 8-Port PoE Compact</td>
      <td>35.5%</td>
      <td>31.6%</td>
      <td>32.9%</td>
      <td>DP</td>
    </tr>
    <tr>
      <th>26</th>
      <td>SWITCH Industrial Managed</td>
      <td>37.2%</td>
      <td>30.8%</td>
      <td>32.0%</td>
      <td>DP</td>
    </tr>
    <tr>
      <th>27</th>
      <td>ROUTER Edge Aggregation Fiber</td>
      <td>33.5%</td>
      <td>33.8%</td>
      <td>32.7%</td>
      <td>Mkt</td>
    </tr>
    <tr>
      <th>28</th>
      <td>SWITCH Industrial 24-Port PoE</td>
      <td>31.9%</td>
      <td>40.0%</td>
      <td>28.1%</td>
      <td>Mkt</td>
    </tr>
    <tr>
      <th>29</th>
      <td>ROUTER Branch 8-Port PoE</td>
      <td>44.2%</td>
      <td>14.5%</td>
      <td>41.3%</td>
      <td>DP</td>
    </tr>
  </tbody>
</table>
</div>


    
    Best team distribution:
    Best team
    DP     19
    Mkt     6
    DS      5


## 6. Final Ranked Output — Best → Worst Forecastability


```python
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
```


<style type="text/css">
#T_f8483_row0_col0, #T_f8483_row0_col1, #T_f8483_row0_col2, #T_f8483_row0_col3, #T_f8483_row0_col4, #T_f8483_row0_col5, #T_f8483_row0_col6, #T_f8483_row0_col7, #T_f8483_row0_col8, #T_f8483_row0_col9, #T_f8483_row0_col10, #T_f8483_row1_col0, #T_f8483_row1_col1, #T_f8483_row1_col2, #T_f8483_row1_col3, #T_f8483_row1_col4, #T_f8483_row1_col5, #T_f8483_row1_col6, #T_f8483_row1_col7, #T_f8483_row1_col8, #T_f8483_row1_col9, #T_f8483_row1_col10, #T_f8483_row2_col0, #T_f8483_row2_col1, #T_f8483_row2_col2, #T_f8483_row2_col3, #T_f8483_row2_col4, #T_f8483_row2_col5, #T_f8483_row2_col6, #T_f8483_row2_col7, #T_f8483_row2_col8, #T_f8483_row2_col9, #T_f8483_row2_col10 {
  background-color: #0d2818;
  color: #3fb950;
  font-size: 11px;
}
#T_f8483_row3_col0, #T_f8483_row3_col1, #T_f8483_row3_col2, #T_f8483_row3_col3, #T_f8483_row3_col4, #T_f8483_row3_col5, #T_f8483_row3_col6, #T_f8483_row3_col7, #T_f8483_row3_col8, #T_f8483_row3_col9, #T_f8483_row3_col10, #T_f8483_row4_col0, #T_f8483_row4_col1, #T_f8483_row4_col2, #T_f8483_row4_col3, #T_f8483_row4_col4, #T_f8483_row4_col5, #T_f8483_row4_col6, #T_f8483_row4_col7, #T_f8483_row4_col8, #T_f8483_row4_col9, #T_f8483_row4_col10, #T_f8483_row5_col0, #T_f8483_row5_col1, #T_f8483_row5_col2, #T_f8483_row5_col3, #T_f8483_row5_col4, #T_f8483_row5_col5, #T_f8483_row5_col6, #T_f8483_row5_col7, #T_f8483_row5_col8, #T_f8483_row5_col9, #T_f8483_row5_col10, #T_f8483_row6_col0, #T_f8483_row6_col1, #T_f8483_row6_col2, #T_f8483_row6_col3, #T_f8483_row6_col4, #T_f8483_row6_col5, #T_f8483_row6_col6, #T_f8483_row6_col7, #T_f8483_row6_col8, #T_f8483_row6_col9, #T_f8483_row6_col10, #T_f8483_row7_col0, #T_f8483_row7_col1, #T_f8483_row7_col2, #T_f8483_row7_col3, #T_f8483_row7_col4, #T_f8483_row7_col5, #T_f8483_row7_col6, #T_f8483_row7_col7, #T_f8483_row7_col8, #T_f8483_row7_col9, #T_f8483_row7_col10, #T_f8483_row8_col0, #T_f8483_row8_col1, #T_f8483_row8_col2, #T_f8483_row8_col3, #T_f8483_row8_col4, #T_f8483_row8_col5, #T_f8483_row8_col6, #T_f8483_row8_col7, #T_f8483_row8_col8, #T_f8483_row8_col9, #T_f8483_row8_col10, #T_f8483_row9_col0, #T_f8483_row9_col1, #T_f8483_row9_col2, #T_f8483_row9_col3, #T_f8483_row9_col4, #T_f8483_row9_col5, #T_f8483_row9_col6, #T_f8483_row9_col7, #T_f8483_row9_col8, #T_f8483_row9_col9, #T_f8483_row9_col10, #T_f8483_row10_col0, #T_f8483_row10_col1, #T_f8483_row10_col2, #T_f8483_row10_col3, #T_f8483_row10_col4, #T_f8483_row10_col5, #T_f8483_row10_col6, #T_f8483_row10_col7, #T_f8483_row10_col8, #T_f8483_row10_col9, #T_f8483_row10_col10, #T_f8483_row11_col0, #T_f8483_row11_col1, #T_f8483_row11_col2, #T_f8483_row11_col3, #T_f8483_row11_col4, #T_f8483_row11_col5, #T_f8483_row11_col6, #T_f8483_row11_col7, #T_f8483_row11_col8, #T_f8483_row11_col9, #T_f8483_row11_col10, #T_f8483_row12_col0, #T_f8483_row12_col1, #T_f8483_row12_col2, #T_f8483_row12_col3, #T_f8483_row12_col4, #T_f8483_row12_col5, #T_f8483_row12_col6, #T_f8483_row12_col7, #T_f8483_row12_col8, #T_f8483_row12_col9, #T_f8483_row12_col10, #T_f8483_row13_col0, #T_f8483_row13_col1, #T_f8483_row13_col2, #T_f8483_row13_col3, #T_f8483_row13_col4, #T_f8483_row13_col5, #T_f8483_row13_col6, #T_f8483_row13_col7, #T_f8483_row13_col8, #T_f8483_row13_col9, #T_f8483_row13_col10, #T_f8483_row14_col0, #T_f8483_row14_col1, #T_f8483_row14_col2, #T_f8483_row14_col3, #T_f8483_row14_col4, #T_f8483_row14_col5, #T_f8483_row14_col6, #T_f8483_row14_col7, #T_f8483_row14_col8, #T_f8483_row14_col9, #T_f8483_row14_col10, #T_f8483_row15_col0, #T_f8483_row15_col1, #T_f8483_row15_col2, #T_f8483_row15_col3, #T_f8483_row15_col4, #T_f8483_row15_col5, #T_f8483_row15_col6, #T_f8483_row15_col7, #T_f8483_row15_col8, #T_f8483_row15_col9, #T_f8483_row15_col10, #T_f8483_row16_col0, #T_f8483_row16_col1, #T_f8483_row16_col2, #T_f8483_row16_col3, #T_f8483_row16_col4, #T_f8483_row16_col5, #T_f8483_row16_col6, #T_f8483_row16_col7, #T_f8483_row16_col8, #T_f8483_row16_col9, #T_f8483_row16_col10, #T_f8483_row17_col0, #T_f8483_row17_col1, #T_f8483_row17_col2, #T_f8483_row17_col3, #T_f8483_row17_col4, #T_f8483_row17_col5, #T_f8483_row17_col6, #T_f8483_row17_col7, #T_f8483_row17_col8, #T_f8483_row17_col9, #T_f8483_row17_col10, #T_f8483_row18_col0, #T_f8483_row18_col1, #T_f8483_row18_col2, #T_f8483_row18_col3, #T_f8483_row18_col4, #T_f8483_row18_col5, #T_f8483_row18_col6, #T_f8483_row18_col7, #T_f8483_row18_col8, #T_f8483_row18_col9, #T_f8483_row18_col10, #T_f8483_row19_col0, #T_f8483_row19_col1, #T_f8483_row19_col2, #T_f8483_row19_col3, #T_f8483_row19_col4, #T_f8483_row19_col5, #T_f8483_row19_col6, #T_f8483_row19_col7, #T_f8483_row19_col8, #T_f8483_row19_col9, #T_f8483_row19_col10 {
  background-color: #1e1a08;
  color: #d29922;
  font-size: 11px;
}
#T_f8483_row20_col0, #T_f8483_row20_col1, #T_f8483_row20_col2, #T_f8483_row20_col3, #T_f8483_row20_col4, #T_f8483_row20_col5, #T_f8483_row20_col6, #T_f8483_row20_col7, #T_f8483_row20_col8, #T_f8483_row20_col9, #T_f8483_row20_col10, #T_f8483_row21_col0, #T_f8483_row21_col1, #T_f8483_row21_col2, #T_f8483_row21_col3, #T_f8483_row21_col4, #T_f8483_row21_col5, #T_f8483_row21_col6, #T_f8483_row21_col7, #T_f8483_row21_col8, #T_f8483_row21_col9, #T_f8483_row21_col10, #T_f8483_row22_col0, #T_f8483_row22_col1, #T_f8483_row22_col2, #T_f8483_row22_col3, #T_f8483_row22_col4, #T_f8483_row22_col5, #T_f8483_row22_col6, #T_f8483_row22_col7, #T_f8483_row22_col8, #T_f8483_row22_col9, #T_f8483_row22_col10, #T_f8483_row23_col0, #T_f8483_row23_col1, #T_f8483_row23_col2, #T_f8483_row23_col3, #T_f8483_row23_col4, #T_f8483_row23_col5, #T_f8483_row23_col6, #T_f8483_row23_col7, #T_f8483_row23_col8, #T_f8483_row23_col9, #T_f8483_row23_col10, #T_f8483_row24_col0, #T_f8483_row24_col1, #T_f8483_row24_col2, #T_f8483_row24_col3, #T_f8483_row24_col4, #T_f8483_row24_col5, #T_f8483_row24_col6, #T_f8483_row24_col7, #T_f8483_row24_col8, #T_f8483_row24_col9, #T_f8483_row24_col10, #T_f8483_row25_col0, #T_f8483_row25_col1, #T_f8483_row25_col2, #T_f8483_row25_col3, #T_f8483_row25_col4, #T_f8483_row25_col5, #T_f8483_row25_col6, #T_f8483_row25_col7, #T_f8483_row25_col8, #T_f8483_row25_col9, #T_f8483_row25_col10, #T_f8483_row26_col0, #T_f8483_row26_col1, #T_f8483_row26_col2, #T_f8483_row26_col3, #T_f8483_row26_col4, #T_f8483_row26_col5, #T_f8483_row26_col6, #T_f8483_row26_col7, #T_f8483_row26_col8, #T_f8483_row26_col9, #T_f8483_row26_col10 {
  background-color: #1e0f08;
  color: #f0883e;
  font-size: 11px;
}
#T_f8483_row27_col0, #T_f8483_row27_col1, #T_f8483_row27_col2, #T_f8483_row27_col3, #T_f8483_row27_col4, #T_f8483_row27_col5, #T_f8483_row27_col6, #T_f8483_row27_col7, #T_f8483_row27_col8, #T_f8483_row27_col9, #T_f8483_row27_col10, #T_f8483_row28_col0, #T_f8483_row28_col1, #T_f8483_row28_col2, #T_f8483_row28_col3, #T_f8483_row28_col4, #T_f8483_row28_col5, #T_f8483_row28_col6, #T_f8483_row28_col7, #T_f8483_row28_col8, #T_f8483_row28_col9, #T_f8483_row28_col10, #T_f8483_row29_col0, #T_f8483_row29_col1, #T_f8483_row29_col2, #T_f8483_row29_col3, #T_f8483_row29_col4, #T_f8483_row29_col5, #T_f8483_row29_col6, #T_f8483_row29_col7, #T_f8483_row29_col8, #T_f8483_row29_col9, #T_f8483_row29_col10 {
  background-color: #1e0808;
  color: #f85149;
  font-size: 11px;
}
</style>
<table id="T_f8483">
  <thead>
    <tr>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_f8483_level0_col0" class="col_heading level0 col0" >Product</th>
      <th id="T_f8483_level0_col1" class="col_heading level0 col1" >LC</th>
      <th id="T_f8483_level0_col2" class="col_heading level0 col2" >Qtrs</th>
      <th id="T_f8483_level0_col3" class="col_heading level0 col3" >CV</th>
      <th id="T_f8483_level0_col4" class="col_heading level0 col4" >XGB Acc</th>
      <th id="T_f8483_level0_col5" class="col_heading level0 col5" >FY26Q2 Pred</th>
      <th id="T_f8483_level0_col6" class="col_heading level0 col6" >DP Forecast</th>
      <th id="T_f8483_level0_col7" class="col_heading level0 col7" >Mkt Forecast</th>
      <th id="T_f8483_level0_col8" class="col_heading level0 col8" >DS Forecast</th>
      <th id="T_f8483_level0_col9" class="col_heading level0 col9" >Big Deal %</th>
      <th id="T_f8483_level0_col10" class="col_heading level0 col10" >Difficulty</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_f8483_level0_row0" class="row_heading level0 row0" >1</th>
      <td id="T_f8483_row0_col0" class="data row0 col0" >WIRELESS ACCESS POINT WiFi6 (External Antenna) Outdoor</td>
      <td id="T_f8483_row0_col1" class="data row0 col1" >Sustaining</td>
      <td id="T_f8483_row0_col2" class="data row0 col2" >12</td>
      <td id="T_f8483_row0_col3" class="data row0 col3" >0.101</td>
      <td id="T_f8483_row0_col4" class="data row0 col4" >78.1%</td>
      <td id="T_f8483_row0_col5" class="data row0 col5" >4,840</td>
      <td id="T_f8483_row0_col6" class="data row0 col6" >4,717</td>
      <td id="T_f8483_row0_col7" class="data row0 col7" >4,934</td>
      <td id="T_f8483_row0_col8" class="data row0 col8" >4,940</td>
      <td id="T_f8483_row0_col9" class="data row0 col9" >5.2%</td>
      <td id="T_f8483_row0_col10" class="data row0 col10" >Easy</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row1" class="row_heading level0 row1" >2</th>
      <td id="T_f8483_row1_col0" class="data row1 col0" >SWITCH Enterprise 24-Port PoE+</td>
      <td id="T_f8483_row1_col1" class="data row1 col1" >Sustaining</td>
      <td id="T_f8483_row1_col2" class="data row1 col2" >12</td>
      <td id="T_f8483_row1_col3" class="data row1 col3" >0.117</td>
      <td id="T_f8483_row1_col4" class="data row1 col4" >83.8%</td>
      <td id="T_f8483_row1_col5" class="data row1 col5" >9,735</td>
      <td id="T_f8483_row1_col6" class="data row1 col6" >9,200</td>
      <td id="T_f8483_row1_col7" class="data row1 col7" >10,383</td>
      <td id="T_f8483_row1_col8" class="data row1 col8" >9,788</td>
      <td id="T_f8483_row1_col9" class="data row1 col9" >4.0%</td>
      <td id="T_f8483_row1_col10" class="data row1 col10" >Easy</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row2" class="row_heading level0 row2" >3</th>
      <td id="T_f8483_row2_col0" class="data row2 col0" >SWITCH Core 25G/100G Fiber</td>
      <td id="T_f8483_row2_col1" class="data row2 col1" >Sustaining</td>
      <td id="T_f8483_row2_col2" class="data row2 col2" >12</td>
      <td id="T_f8483_row2_col3" class="data row2 col3" >0.147</td>
      <td id="T_f8483_row2_col4" class="data row2 col4" >91.1%</td>
      <td id="T_f8483_row2_col5" class="data row2 col5" >6,877</td>
      <td id="T_f8483_row2_col6" class="data row2 col6" >6,620</td>
      <td id="T_f8483_row2_col7" class="data row2 col7" >6,739</td>
      <td id="T_f8483_row2_col8" class="data row2 col8" >7,861</td>
      <td id="T_f8483_row2_col9" class="data row2 col9" >0.0%</td>
      <td id="T_f8483_row2_col10" class="data row2 col10" >Easy</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row3" class="row_heading level0 row3" >4</th>
      <td id="T_f8483_row3_col0" class="data row3 col0" >WIRELESS ACCESS POINT WiFi6 (Internal Antenna) Indoor</td>
      <td id="T_f8483_row3_col1" class="data row3 col1" >Sustaining</td>
      <td id="T_f8483_row3_col2" class="data row3 col2" >12</td>
      <td id="T_f8483_row3_col3" class="data row3 col3" >0.191</td>
      <td id="T_f8483_row3_col4" class="data row3 col4" >77.4%</td>
      <td id="T_f8483_row3_col5" class="data row3 col5" >42,985</td>
      <td id="T_f8483_row3_col6" class="data row3 col6" >35,587</td>
      <td id="T_f8483_row3_col7" class="data row3 col7" >44,460</td>
      <td id="T_f8483_row3_col8" class="data row3 col8" >49,531</td>
      <td id="T_f8483_row3_col9" class="data row3 col9" >17.4%</td>
      <td id="T_f8483_row3_col10" class="data row3 col10" >Moderate</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row4" class="row_heading level0 row4" >5</th>
      <td id="T_f8483_row4_col0" class="data row4 col0" >SWITCH Industrial 8-Port PoE</td>
      <td id="T_f8483_row4_col1" class="data row4 col1" >Sustaining</td>
      <td id="T_f8483_row4_col2" class="data row4 col2" >12</td>
      <td id="T_f8483_row4_col3" class="data row4 col3" >0.199</td>
      <td id="T_f8483_row4_col4" class="data row4 col4" >84.6%</td>
      <td id="T_f8483_row4_col5" class="data row4 col5" >2,574</td>
      <td id="T_f8483_row4_col6" class="data row4 col6" >3,123</td>
      <td id="T_f8483_row4_col7" class="data row4 col7" >2,499</td>
      <td id="T_f8483_row4_col8" class="data row4 col8" >2,323</td>
      <td id="T_f8483_row4_col9" class="data row4 col9" >10.3%</td>
      <td id="T_f8483_row4_col10" class="data row4 col10" >Moderate</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row5" class="row_heading level0 row5" >6</th>
      <td id="T_f8483_row5_col0" class="data row5 col0" >SWITCH Enterprise 25G Fiber</td>
      <td id="T_f8483_row5_col1" class="data row5 col1" >Sustaining</td>
      <td id="T_f8483_row5_col2" class="data row5 col2" >12</td>
      <td id="T_f8483_row5_col3" class="data row5 col3" >0.209</td>
      <td id="T_f8483_row5_col4" class="data row5 col4" >85.9%</td>
      <td id="T_f8483_row5_col5" class="data row5 col5" >3,183</td>
      <td id="T_f8483_row5_col6" class="data row5 col6" >3,035</td>
      <td id="T_f8483_row5_col7" class="data row5 col7" >3,362</td>
      <td id="T_f8483_row5_col8" class="data row5 col8" >2,868</td>
      <td id="T_f8483_row5_col9" class="data row5 col9" >0.0%</td>
      <td id="T_f8483_row5_col10" class="data row5 col10" >Moderate</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row6" class="row_heading level0 row6" >7</th>
      <td id="T_f8483_row6_col0" class="data row6 col0" >SWITCH Enterprise 48-Port UPOE</td>
      <td id="T_f8483_row6_col1" class="data row6 col1" >Sustaining</td>
      <td id="T_f8483_row6_col2" class="data row6 col2" >12</td>
      <td id="T_f8483_row6_col3" class="data row6 col3" >0.218</td>
      <td id="T_f8483_row6_col4" class="data row6 col4" >76.9%</td>
      <td id="T_f8483_row6_col5" class="data row6 col5" >16,096</td>
      <td id="T_f8483_row6_col6" class="data row6 col6" >15,052</td>
      <td id="T_f8483_row6_col7" class="data row6 col7" >14,795</td>
      <td id="T_f8483_row6_col8" class="data row6 col8" >17,011</td>
      <td id="T_f8483_row6_col9" class="data row6 col9" >4.9%</td>
      <td id="T_f8483_row6_col10" class="data row6 col10" >Moderate</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row7" class="row_heading level0 row7" >8</th>
      <td id="T_f8483_row7_col0" class="data row7 col0" >SWITCH Core 100G Fiber</td>
      <td id="T_f8483_row7_col1" class="data row7 col1" >Sustaining</td>
      <td id="T_f8483_row7_col2" class="data row7 col2" >12</td>
      <td id="T_f8483_row7_col3" class="data row7 col3" >0.234</td>
      <td id="T_f8483_row7_col4" class="data row7 col4" >64.8%</td>
      <td id="T_f8483_row7_col5" class="data row7 col5" >674</td>
      <td id="T_f8483_row7_col6" class="data row7 col6" >699</td>
      <td id="T_f8483_row7_col7" class="data row7 col7" >1,215</td>
      <td id="T_f8483_row7_col8" class="data row7 col8" >562</td>
      <td id="T_f8483_row7_col9" class="data row7 col9" >6.8%</td>
      <td id="T_f8483_row7_col10" class="data row7 col10" >Moderate</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row8" class="row_heading level0 row8" >9</th>
      <td id="T_f8483_row8_col0" class="data row8 col0" >WIRELESS ACCESS POINT WiFi6 (External Antenna) Indoor</td>
      <td id="T_f8483_row8_col1" class="data row8 col1" >Sustaining</td>
      <td id="T_f8483_row8_col2" class="data row8 col2" >12</td>
      <td id="T_f8483_row8_col3" class="data row8 col3" >0.241</td>
      <td id="T_f8483_row8_col4" class="data row8 col4" >87.6%</td>
      <td id="T_f8483_row8_col5" class="data row8 col5" >7,138</td>
      <td id="T_f8483_row8_col6" class="data row8 col6" >7,008</td>
      <td id="T_f8483_row8_col7" class="data row8 col7" >3,399</td>
      <td id="T_f8483_row8_col8" class="data row8 col8" >9,958</td>
      <td id="T_f8483_row8_col9" class="data row8 col9" >9.1%</td>
      <td id="T_f8483_row8_col10" class="data row8 col10" >Moderate</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row9" class="row_heading level0 row9" >10</th>
      <td id="T_f8483_row9_col0" class="data row9 col0" >SECURITY FIREWALL Next-Generation_1</td>
      <td id="T_f8483_row9_col1" class="data row9 col1" >Sustaining</td>
      <td id="T_f8483_row9_col2" class="data row9 col2" >12</td>
      <td id="T_f8483_row9_col3" class="data row9 col3" >0.246</td>
      <td id="T_f8483_row9_col4" class="data row9 col4" >70.0%</td>
      <td id="T_f8483_row9_col5" class="data row9 col5" >290</td>
      <td id="T_f8483_row9_col6" class="data row9 col6" >319</td>
      <td id="T_f8483_row9_col7" class="data row9 col7" >323</td>
      <td id="T_f8483_row9_col8" class="data row9 col8" >265</td>
      <td id="T_f8483_row9_col9" class="data row9 col9" >0.0%</td>
      <td id="T_f8483_row9_col10" class="data row9 col10" >Moderate</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row10" class="row_heading level0 row10" >11</th>
      <td id="T_f8483_row10_col0" class="data row10 col0" >ROUTER Enterprise Edge 10G/40G</td>
      <td id="T_f8483_row10_col1" class="data row10 col1" >Decline</td>
      <td id="T_f8483_row10_col2" class="data row10 col2" >12</td>
      <td id="T_f8483_row10_col3" class="data row10 col3" >0.251</td>
      <td id="T_f8483_row10_col4" class="data row10 col4" >63.8%</td>
      <td id="T_f8483_row10_col5" class="data row10 col5" >487</td>
      <td id="T_f8483_row10_col6" class="data row10 col6" >430</td>
      <td id="T_f8483_row10_col7" class="data row10 col7" >349</td>
      <td id="T_f8483_row10_col8" class="data row10 col8" >732</td>
      <td id="T_f8483_row10_col9" class="data row10 col9" >8.3%</td>
      <td id="T_f8483_row10_col10" class="data row10 col10" >Moderate</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row11" class="row_heading level0 row11" >12</th>
      <td id="T_f8483_row11_col0" class="data row11 col0" >IP CONFERENCE PHONE</td>
      <td id="T_f8483_row11_col1" class="data row11 col1" >Decline</td>
      <td id="T_f8483_row11_col2" class="data row11 col2" >12</td>
      <td id="T_f8483_row11_col3" class="data row11 col3" >0.253</td>
      <td id="T_f8483_row11_col4" class="data row11 col4" >70.1%</td>
      <td id="T_f8483_row11_col5" class="data row11 col5" >4,812</td>
      <td id="T_f8483_row11_col6" class="data row11 col6" >3,871</td>
      <td id="T_f8483_row11_col7" class="data row11 col7" >4,243</td>
      <td id="T_f8483_row11_col8" class="data row11 col8" >4,009</td>
      <td id="T_f8483_row11_col9" class="data row11 col9" >39.7%</td>
      <td id="T_f8483_row11_col10" class="data row11 col10" >Moderate</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row12" class="row_heading level0 row12" >13</th>
      <td id="T_f8483_row12_col0" class="data row12 col0" >WIRELESS ACCESS POINT WiFi6E (Internal Antenna) Indoor</td>
      <td id="T_f8483_row12_col1" class="data row12 col1" >Sustaining</td>
      <td id="T_f8483_row12_col2" class="data row12 col2" >12</td>
      <td id="T_f8483_row12_col3" class="data row12 col3" >0.260</td>
      <td id="T_f8483_row12_col4" class="data row12 col4" >77.8%</td>
      <td id="T_f8483_row12_col5" class="data row12 col5" >74,187</td>
      <td id="T_f8483_row12_col6" class="data row12 col6" >79,000</td>
      <td id="T_f8483_row12_col7" class="data row12 col7" >66,274</td>
      <td id="T_f8483_row12_col8" class="data row12 col8" >79,114</td>
      <td id="T_f8483_row12_col9" class="data row12 col9" >17.0%</td>
      <td id="T_f8483_row12_col10" class="data row12 col10" >Moderate</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row13" class="row_heading level0 row13" >14</th>
      <td id="T_f8483_row13_col0" class="data row13 col0" >SWITCH Enterprise 48-Port Fiber (Non-PoE)</td>
      <td id="T_f8483_row13_col1" class="data row13 col1" >Sustaining</td>
      <td id="T_f8483_row13_col2" class="data row13 col2" >12</td>
      <td id="T_f8483_row13_col3" class="data row13 col3" >0.267</td>
      <td id="T_f8483_row13_col4" class="data row13 col4" >90.3%</td>
      <td id="T_f8483_row13_col5" class="data row13 col5" >2,112</td>
      <td id="T_f8483_row13_col6" class="data row13 col6" >2,007</td>
      <td id="T_f8483_row13_col7" class="data row13 col7" >2,329</td>
      <td id="T_f8483_row13_col8" class="data row13 col8" >1,968</td>
      <td id="T_f8483_row13_col9" class="data row13 col9" >0.0%</td>
      <td id="T_f8483_row13_col10" class="data row13 col10" >Moderate</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row14" class="row_heading level0 row14" >15</th>
      <td id="T_f8483_row14_col0" class="data row14 col0" >SWITCH Industrial 8-Port PoE Compact</td>
      <td id="T_f8483_row14_col1" class="data row14 col1" >Sustaining</td>
      <td id="T_f8483_row14_col2" class="data row14 col2" >12</td>
      <td id="T_f8483_row14_col3" class="data row14 col3" >0.281</td>
      <td id="T_f8483_row14_col4" class="data row14 col4" >83.8%</td>
      <td id="T_f8483_row14_col5" class="data row14 col5" >1,651</td>
      <td id="T_f8483_row14_col6" class="data row14 col6" >1,575</td>
      <td id="T_f8483_row14_col7" class="data row14 col7" >1,574</td>
      <td id="T_f8483_row14_col8" class="data row14 col8" >1,495</td>
      <td id="T_f8483_row14_col9" class="data row14 col9" >55.9%</td>
      <td id="T_f8483_row14_col10" class="data row14 col10" >Moderate</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row15" class="row_heading level0 row15" >16</th>
      <td id="T_f8483_row15_col0" class="data row15 col0" >SWITCH Enterprise 24-Port UPOE</td>
      <td id="T_f8483_row15_col1" class="data row15 col1" >Sustaining</td>
      <td id="T_f8483_row15_col2" class="data row15 col2" >12</td>
      <td id="T_f8483_row15_col3" class="data row15 col3" >0.289</td>
      <td id="T_f8483_row15_col4" class="data row15 col4" >83.8%</td>
      <td id="T_f8483_row15_col5" class="data row15 col5" >2,644</td>
      <td id="T_f8483_row15_col6" class="data row15 col6" >2,754</td>
      <td id="T_f8483_row15_col7" class="data row15 col7" >2,894</td>
      <td id="T_f8483_row15_col8" class="data row15 col8" >2,463</td>
      <td id="T_f8483_row15_col9" class="data row15 col9" >12.2%</td>
      <td id="T_f8483_row15_col10" class="data row15 col10" >Moderate</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row16" class="row_heading level0 row16" >17</th>
      <td id="T_f8483_row16_col0" class="data row16 col0" >ROUTER Branch 4-Port PoE</td>
      <td id="T_f8483_row16_col1" class="data row16 col1" >Decline</td>
      <td id="T_f8483_row16_col2" class="data row16 col2" >12</td>
      <td id="T_f8483_row16_col3" class="data row16 col3" >0.300</td>
      <td id="T_f8483_row16_col4" class="data row16 col4" >81.3%</td>
      <td id="T_f8483_row16_col5" class="data row16 col5" >6,213</td>
      <td id="T_f8483_row16_col6" class="data row16 col6" >6,410</td>
      <td id="T_f8483_row16_col7" class="data row16 col7" >4,200</td>
      <td id="T_f8483_row16_col8" class="data row16 col8" >6,766</td>
      <td id="T_f8483_row16_col9" class="data row16 col9" >38.7%</td>
      <td id="T_f8483_row16_col10" class="data row16 col10" >Moderate</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row17" class="row_heading level0 row17" >18</th>
      <td id="T_f8483_row17_col0" class="data row17 col0" >SWITCH Enterprise 48-Port PoE+ with 10G Uplink</td>
      <td id="T_f8483_row17_col1" class="data row17 col1" >Sustaining</td>
      <td id="T_f8483_row17_col2" class="data row17 col2" >12</td>
      <td id="T_f8483_row17_col3" class="data row17 col3" >0.301</td>
      <td id="T_f8483_row17_col4" class="data row17 col4" >62.9%</td>
      <td id="T_f8483_row17_col5" class="data row17 col5" >2,312</td>
      <td id="T_f8483_row17_col6" class="data row17 col6" >1,935</td>
      <td id="T_f8483_row17_col7" class="data row17 col7" >2,357</td>
      <td id="T_f8483_row17_col8" class="data row17 col8" >2,945</td>
      <td id="T_f8483_row17_col9" class="data row17 col9" >11.6%</td>
      <td id="T_f8483_row17_col10" class="data row17 col10" >Moderate</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row18" class="row_heading level0 row18" >19</th>
      <td id="T_f8483_row18_col0" class="data row18 col0" >SECURITY FIREWALL Next-Generation_2</td>
      <td id="T_f8483_row18_col1" class="data row18 col1" >Sustaining</td>
      <td id="T_f8483_row18_col2" class="data row18 col2" >12</td>
      <td id="T_f8483_row18_col3" class="data row18 col3" >0.302</td>
      <td id="T_f8483_row18_col4" class="data row18 col4" >67.0%</td>
      <td id="T_f8483_row18_col5" class="data row18 col5" >290</td>
      <td id="T_f8483_row18_col6" class="data row18 col6" >309</td>
      <td id="T_f8483_row18_col7" class="data row18 col7" >321</td>
      <td id="T_f8483_row18_col8" class="data row18 col8" >252</td>
      <td id="T_f8483_row18_col9" class="data row18 col9" >0.0%</td>
      <td id="T_f8483_row18_col10" class="data row18 col10" >Moderate</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row19" class="row_heading level0 row19" >20</th>
      <td id="T_f8483_row19_col0" class="data row19 col0" >IP PHONE Enterprise Desk</td>
      <td id="T_f8483_row19_col1" class="data row19 col1" >Decline</td>
      <td id="T_f8483_row19_col2" class="data row19 col2" >12</td>
      <td id="T_f8483_row19_col3" class="data row19 col3" >0.304</td>
      <td id="T_f8483_row19_col4" class="data row19 col4" >67.9%</td>
      <td id="T_f8483_row19_col5" class="data row19 col5" >12,971</td>
      <td id="T_f8483_row19_col6" class="data row19 col6" >9,259</td>
      <td id="T_f8483_row19_col7" class="data row19 col7" >8,703</td>
      <td id="T_f8483_row19_col8" class="data row19 col8" >20,294</td>
      <td id="T_f8483_row19_col9" class="data row19 col9" >33.4%</td>
      <td id="T_f8483_row19_col10" class="data row19 col10" >Moderate</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row20" class="row_heading level0 row20" >21</th>
      <td id="T_f8483_row20_col0" class="data row20 col0" >SWITCH Core 100G/400G Fiber</td>
      <td id="T_f8483_row20_col1" class="data row20 col1" >Sustaining</td>
      <td id="T_f8483_row20_col2" class="data row20 col2" >12</td>
      <td id="T_f8483_row20_col3" class="data row20 col3" >0.387</td>
      <td id="T_f8483_row20_col4" class="data row20 col4" >84.7%</td>
      <td id="T_f8483_row20_col5" class="data row20 col5" >226</td>
      <td id="T_f8483_row20_col6" class="data row20 col6" >219</td>
      <td id="T_f8483_row20_col7" class="data row20 col7" >151</td>
      <td id="T_f8483_row20_col8" class="data row20 col8" >306</td>
      <td id="T_f8483_row20_col9" class="data row20 col9" >0.0%</td>
      <td id="T_f8483_row20_col10" class="data row20 col10" >Hard</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row21" class="row_heading level0 row21" >22</th>
      <td id="T_f8483_row21_col0" class="data row21 col0" >ROUTER Branch 8-Port PoE</td>
      <td id="T_f8483_row21_col1" class="data row21 col1" >Sustaining</td>
      <td id="T_f8483_row21_col2" class="data row21 col2" >12</td>
      <td id="T_f8483_row21_col3" class="data row21 col3" >0.402</td>
      <td id="T_f8483_row21_col4" class="data row21 col4" >61.8%</td>
      <td id="T_f8483_row21_col5" class="data row21 col5" >1,683</td>
      <td id="T_f8483_row21_col6" class="data row21 col6" >1,273</td>
      <td id="T_f8483_row21_col7" class="data row21 col7" >3,699</td>
      <td id="T_f8483_row21_col8" class="data row21 col8" >1,722</td>
      <td id="T_f8483_row21_col9" class="data row21 col9" >34.8%</td>
      <td id="T_f8483_row21_col10" class="data row21 col10" >Hard</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row22" class="row_heading level0 row22" >23</th>
      <td id="T_f8483_row22_col0" class="data row22 col0" >SWITCH Data Center 25G/100G Leaf</td>
      <td id="T_f8483_row22_col1" class="data row22 col1" >Sustaining</td>
      <td id="T_f8483_row22_col2" class="data row22 col2" >10</td>
      <td id="T_f8483_row22_col3" class="data row22 col3" >0.432</td>
      <td id="T_f8483_row22_col4" class="data row22 col4" >79.0%</td>
      <td id="T_f8483_row22_col5" class="data row22 col5" >890</td>
      <td id="T_f8483_row22_col6" class="data row22 col6" >815</td>
      <td id="T_f8483_row22_col7" class="data row22 col7" >758</td>
      <td id="T_f8483_row22_col8" class="data row22 col8" >1,014</td>
      <td id="T_f8483_row22_col9" class="data row22 col9" >0.0%</td>
      <td id="T_f8483_row22_col10" class="data row22 col10" >Hard</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row23" class="row_heading level0 row23" >24</th>
      <td id="T_f8483_row23_col0" class="data row23 col0" >SWITCH Data Center 100G Spine</td>
      <td id="T_f8483_row23_col1" class="data row23 col1" >Decline</td>
      <td id="T_f8483_row23_col2" class="data row23 col2" >12</td>
      <td id="T_f8483_row23_col3" class="data row23 col3" >0.458</td>
      <td id="T_f8483_row23_col4" class="data row23 col4" >86.0%</td>
      <td id="T_f8483_row23_col5" class="data row23 col5" >424</td>
      <td id="T_f8483_row23_col6" class="data row23 col6" >400</td>
      <td id="T_f8483_row23_col7" class="data row23 col7" >303</td>
      <td id="T_f8483_row23_col8" class="data row23 col8" >494</td>
      <td id="T_f8483_row23_col9" class="data row23 col9" >23.7%</td>
      <td id="T_f8483_row23_col10" class="data row23 col10" >Hard</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row24" class="row_heading level0 row24" >25</th>
      <td id="T_f8483_row24_col0" class="data row24 col0" >SWITCH Enterprise 24-Port PoE+ Compact</td>
      <td id="T_f8483_row24_col1" class="data row24 col1" >Sustaining</td>
      <td id="T_f8483_row24_col2" class="data row24 col2" >12</td>
      <td id="T_f8483_row24_col3" class="data row24 col3" >0.460</td>
      <td id="T_f8483_row24_col4" class="data row24 col4" >72.9%</td>
      <td id="T_f8483_row24_col5" class="data row24 col5" >1,470</td>
      <td id="T_f8483_row24_col6" class="data row24 col6" >1,564</td>
      <td id="T_f8483_row24_col7" class="data row24 col7" >843</td>
      <td id="T_f8483_row24_col8" class="data row24 col8" >1,714</td>
      <td id="T_f8483_row24_col9" class="data row24 col9" >24.4%</td>
      <td id="T_f8483_row24_col10" class="data row24 col10" >Hard</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row25" class="row_heading level0 row25" >26</th>
      <td id="T_f8483_row25_col0" class="data row25 col0" >ROUTER Edge Aggregation Fiber</td>
      <td id="T_f8483_row25_col1" class="data row25 col1" >Decline</td>
      <td id="T_f8483_row25_col2" class="data row25 col2" >12</td>
      <td id="T_f8483_row25_col3" class="data row25 col3" >0.489</td>
      <td id="T_f8483_row25_col4" class="data row25 col4" >-20.2%</td>
      <td id="T_f8483_row25_col5" class="data row25 col5" >382</td>
      <td id="T_f8483_row25_col6" class="data row25 col6" >700</td>
      <td id="T_f8483_row25_col7" class="data row25 col7" >199</td>
      <td id="T_f8483_row25_col8" class="data row25 col8" >456</td>
      <td id="T_f8483_row25_col9" class="data row25 col9" >0.0%</td>
      <td id="T_f8483_row25_col10" class="data row25 col10" >Hard</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row26" class="row_heading level0 row26" >27</th>
      <td id="T_f8483_row26_col0" class="data row26 col0" >SWITCH Industrial Managed</td>
      <td id="T_f8483_row26_col1" class="data row26 col1" >Sustaining</td>
      <td id="T_f8483_row26_col2" class="data row26 col2" >10</td>
      <td id="T_f8483_row26_col3" class="data row26 col3" >0.547</td>
      <td id="T_f8483_row26_col4" class="data row26 col4" >78.5%</td>
      <td id="T_f8483_row26_col5" class="data row26 col5" >2,154</td>
      <td id="T_f8483_row26_col6" class="data row26 col6" >2,221</td>
      <td id="T_f8483_row26_col7" class="data row26 col7" >2,244</td>
      <td id="T_f8483_row26_col8" class="data row26 col8" >1,782</td>
      <td id="T_f8483_row26_col9" class="data row26 col9" >29.6%</td>
      <td id="T_f8483_row26_col10" class="data row26 col10" >Hard</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row27" class="row_heading level0 row27" >28</th>
      <td id="T_f8483_row27_col0" class="data row27 col0" >ROUTER Core Modular Chassis</td>
      <td id="T_f8483_row27_col1" class="data row27 col1" >NPI-Ramp</td>
      <td id="T_f8483_row27_col2" class="data row27 col2" >6</td>
      <td id="T_f8483_row27_col3" class="data row27 col3" >0.580</td>
      <td id="T_f8483_row27_col4" class="data row27 col4" >26.1%</td>
      <td id="T_f8483_row27_col5" class="data row27 col5" >820</td>
      <td id="T_f8483_row27_col6" class="data row27 col6" >1,040</td>
      <td id="T_f8483_row27_col7" class="data row27 col7" >624</td>
      <td id="T_f8483_row27_col8" class="data row27 col8" >461</td>
      <td id="T_f8483_row27_col9" class="data row27 col9" >63.5%</td>
      <td id="T_f8483_row27_col10" class="data row27 col10" >Very Hard</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row28" class="row_heading level0 row28" >29</th>
      <td id="T_f8483_row28_col0" class="data row28 col0" >WIRELESS ACCESS POINT WiFi6E (External Antenna) Outdoor</td>
      <td id="T_f8483_row28_col1" class="data row28 col1" >Sustaining</td>
      <td id="T_f8483_row28_col2" class="data row28 col2" >8</td>
      <td id="T_f8483_row28_col3" class="data row28 col3" >0.661</td>
      <td id="T_f8483_row28_col4" class="data row28 col4" >69.4%</td>
      <td id="T_f8483_row28_col5" class="data row28 col5" >7,124</td>
      <td id="T_f8483_row28_col6" class="data row28 col6" >6,389</td>
      <td id="T_f8483_row28_col7" class="data row28 col7" >5,927</td>
      <td id="T_f8483_row28_col8" class="data row28 col8" >9,905</td>
      <td id="T_f8483_row28_col9" class="data row28 col9" >30.2%</td>
      <td id="T_f8483_row28_col10" class="data row28 col10" >Very Hard</td>
    </tr>
    <tr>
      <th id="T_f8483_level0_row29" class="row_heading level0 row29" >30</th>
      <td id="T_f8483_row29_col0" class="data row29 col0" >SWITCH Industrial 24-Port PoE</td>
      <td id="T_f8483_row29_col1" class="data row29 col1" >Sustaining</td>
      <td id="T_f8483_row29_col2" class="data row29 col2" >10</td>
      <td id="T_f8483_row29_col3" class="data row29 col3" >0.816</td>
      <td id="T_f8483_row29_col4" class="data row29 col4" >40.9%</td>
      <td id="T_f8483_row29_col5" class="data row29 col5" >393</td>
      <td id="T_f8483_row29_col6" class="data row29 col6" >422</td>
      <td id="T_f8483_row29_col7" class="data row29 col7" >366</td>
      <td id="T_f8483_row29_col8" class="data row29 col8" >474</td>
      <td id="T_f8483_row29_col9" class="data row29 col9" >0.0%</td>
      <td id="T_f8483_row29_col10" class="data row29 col10" >Very Hard</td>
    </tr>
  </tbody>
</table>



### 6.1 — Prediction comparison chart — top 15 products


```python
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
```


    
![png](fy26_q2_full_model_files/fy26_q2_full_model_42_0.png)
    


### 6.2 — Forecastability summary


```python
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
```


    
![png](fy26_q2_full_model_files/fy26_q2_full_model_44_0.png)
    


    
    ── Summary ──
      Easy        :  3 products  |  Avg XGB accuracy = 84.3%  |  Avg CV = 0.122
      Moderate    : 17 products  |  Avg XGB accuracy = 76.2%  |  Avg CV = 0.256
      Hard        :  7 products  |  Avg XGB accuracy = 63.2%  |  Avg CV = 0.454
      Very Hard   :  3 products  |  Avg XGB accuracy = 45.5%  |  Avg CV = 0.686



```python
# ── Export ──
export = final[['product','lifecycle','n_qtrs','cv','XGB_acc',
                'Ridge_pred','RF_pred','XGB_pred','ensemble_pred',
                'dp_fc','mkt_fc','ds_fc','bd_ratio_q1','forecastability']].copy()
export.to_csv('fy26_q2_predictions.csv', index_label='rank')
print("✅ Predictions saved to fy26_q2_predictions.csv")
```

    ✅ Predictions saved to fy26_q2_predictions.csv


---
## Summary

| Step | What was done |
|---|---|
| **Data** | Actuals (12 qtrs), 3 team forecasts, Big Deal split, SCMS segments, VMS verticals, historical team accuracy across 3 prior quarters |
| **Features** | lag_1/2/4, roll_mean/std, trend slope, big deal ratio, HHI, segment shares, vertical momentum, team accuracy weights, lifecycle dummies |
| **Models** | Ridge, Random Forest, XGBoost — leave-last-3-out CV per product |
| **Ensemble** | Accuracy-weighted blend: XGBoost + Demand Planner + Marketing + Data Science, weights proportional to each team's recent 3-quarter accuracy |
| **Evaluation** | MAPE, Bias %, Accuracy — all 3 teams vs FY26 Q1 actuals |
| **Output** | 30 products ranked Easy → Very Hard with FY26 Q2 unit predictions |

