with open('advanced_model_script.py', 'r') as f:
    code = f.read()

# 1. Imports
imp_old = '''from xgboost import XGBRegressor

plt.rcParams.update({'''
imp_new = '''from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.holtwinters import ExponentialSmoothing

plt.rcParams.update({'''
code = code.replace(imp_old, imp_new)

# 2. Features
feat_old = '''FEATURE_NAMES = [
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
    return np.array(X), np.array(y)'''

feat_new = '''FEATURE_NAMES = [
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
    return np.array(X), np.array(y)'''
code = code.replace(feat_old, feat_new)

if 'lag_8' not in code:
    print("Failed to replace features")

# 3. Models
mod_old = '''MODELS = {
    'Ridge': lambda: Ridge(alpha=1.0),
    'RF'   : lambda: RandomForestRegressor(n_estimators=300, max_depth=5, random_state=42),
    'XGB'  : lambda: XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.08,
                                   subsample=0.8, colsample_bytree=0.8,
                                   random_state=42, verbosity=0),
}'''
mod_new = '''MODELS = {
    'Ridge': lambda: Ridge(alpha=1.0),
    'RF'   : lambda: GridSearchCV(RandomForestRegressor(random_state=42), 
                                  {'n_estimators': [100, 300], 'max_depth': [3, 5]}, cv=2),
    'XGB'  : lambda: GridSearchCV(XGBRegressor(random_state=42, verbosity=0), 
                                  {'n_estimators': [100, 300], 'learning_rate': [0.05, 0.1], 'max_depth': [3]}, cv=2),
}'''
code = code.replace(mod_old, mod_new)

# 4. Predict loop
loop_old = '''def train_predict(r, model_fn):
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
    return round(pred), acc'''
loop_new = '''def train_predict(r, model_fn):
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
    return round(pred), acc, oos_preds'''
code = code.replace(loop_old, loop_new)

# 5. Ensemble Logic
ens_old = '''    for name, fn in MODELS.items():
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
    row['ensemble_pred'] = round(ensemble)'''
ens_new = '''    all_oos = {}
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
        if len(feats) == 4:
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
    row['ensemble_pred'] = round(ensemble)'''
code = code.replace(ens_old, ens_new)

# 6. Feature importance fallback (XGB model tuning break if not careful)
xgb_imp_old = '''    m  = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.1,
                      random_state=42, verbosity=0)'''
xgb_imp_new = '''    m  = GridSearchCV(XGBRegressor(random_state=42, verbosity=0), {'n_estimators':[100]}, cv=2) if len(Xs)>3 else XGBRegressor(random_state=42)'''
code = code.replace(xgb_imp_old, xgb_imp_new)

xgb_imp_old2 = '''importances.append(m.feature_importances_)'''
xgb_imp_new2 = '''if hasattr(m, 'best_estimator_'):
        importances.append(m.best_estimator_.feature_importances_)
    else:
        importances.append(m.feature_importances_)'''
code = code.replace(xgb_imp_old2, xgb_imp_new2)

with open('advanced_model_script.py', 'w') as f:
    f.write(code)
print("Patch applied successfully.")
