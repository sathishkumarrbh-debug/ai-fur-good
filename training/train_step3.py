# %% [markdown]
# # AI Fur Good - Step 3 text model
# Adds what the shelter writes in the description to the adoption-wait model, checks cats separately, and keeps the app cheap.
# Same untouched test rescuers as Day 3 (outer StratifiedGroupKFold seed 7, fold 0); every choice is made on the development part only, with rescuer-grouped inner folds (seed 42).
# No competition data files are written out; only the model, its settings and charts.

# %% Cell 1: data, the same split as Day 3, and the text features the app can compute
import glob, json, os, re, time, joblib, numpy as np, pandas as pd, matplotlib.pyplot as plt, lightgbm as lgb, sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, make_union
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss, precision_score, recall_score

files = glob.glob('/kaggle/input/*/petfinder-adoption-prediction/train/train.csv') + glob.glob('/kaggle/input/*/*/petfinder-adoption-prediction/train/train.csv') + glob.glob(os.environ.get('AFG_TRAIN_CSV', '/nonexistent'))
df = pd.read_csv(files[0])
FLAG_WORDS = r'urgent|injur|sick|pregnan|blind|lame|disab|paraly|abandon|stray'
MAX_TEXT = 3000  # the app keeps the first 3,000 characters of a description, so training does the same
text_of = lambda d: d['Description'].fillna('').astype(str).str.slice(0, MAX_TEXT)
def featurize(d):
    t = text_of(d)
    return d.assign(
        mixed_breed=((d['Breed2'] > 0) | (d['Breed1'] == 307)).astype(int),
        is_free=(d['Fee'] == 0).astype(int),
        has_name=(d['Name'].fillna('').astype(str).str.len() > 2).astype(int),
        desc_words=t.str.split().str.len(),
        desc_chars=t.str.len(),
        nonlatin_share=t.map(lambda s: (sum(ord(ch) > 0x24F for ch in s) / len(s)) if s else 0.0),
        need_flag=t.str.lower().str.contains(FLAG_WORDS, regex=True).astype(int))
df = featurize(df)
df['slow'] = (df['AdoptionSpeed'] >= 3).astype(int)
CAT = ['Type', 'Breed1_grp', 'Gender', 'Color1', 'MaturitySize', 'FurLength', 'Vaccinated', 'Dewormed', 'Sterilized', 'Health', 'State']
NUM_BASE = ['Age', 'Quantity', 'Fee', 'is_free', 'PhotoAmt', 'VideoAmt', 'has_name', 'desc_words', 'mixed_breed']
outer = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=7).split(df, df['AdoptionSpeed'], df['RescuerID']))
dev = df.iloc[outer[0][0]].reset_index(drop=True); hold = df.iloc[outer[0][1]].reset_index(drop=True)
breed_counts = dev['Breed1'].value_counts(); common_breeds = sorted(int(b) for b in breed_counts[breed_counts >= 20].index)
add_grp = lambda d: d.assign(Breed1_grp=d['Breed1'].where(d['Breed1'].isin(common_breeds), -1))
dev, hold = add_grp(dev), add_grp(hold)
# Offline only: how many pets each rescuer listed (counted inside its own part, never across dev and test)
dev['rescuer_count'] = dev.groupby('RescuerID')['PetID'].transform('size'); hold['rescuer_count'] = hold.groupby('RescuerID')['PetID'].transform('size')
cat_types = {c: pd.CategoricalDtype(sorted(int(v) for v in dev[c].unique())) for c in CAT}
ybd, ybh, y5d = dev['slow'].values, hold['slow'].values, dev['AdoptionSpeed'].values
is_cat_d, is_cat_h = (dev['Type'] == 2).values, (hold['Type'] == 2).values
inner = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(dev, y5d, dev['RescuerID']))
print('development pets:', len(dev), '| test pets:', len(hold), '| shared rescuers:', len(set(dev['RescuerID']) & set(hold['RescuerID'])))
print('slow share dev/test: %.3f / %.3f | cats in dev: %d (slow %.3f) | dogs: %d (slow %.3f)' % (ybd.mean(), ybh.mean(), is_cat_d.sum(), ybd[is_cat_d].mean(), (~is_cat_d).sum(), ybd[~is_cat_d].mean()))

# %% Cell 2: the text score. TF-IDF (words + character pieces, so Malay, English and Chinese all work) -> logistic regression.
# For every row it is made only from OTHER rows: inside a training part, a grouped 5-fold out-of-fold score; for rows outside it, a model fitted on the whole part.
make_text = lambda C: make_pipeline(make_union(
    TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20000, sublinear_tf=True, strip_accents='unicode'),
    TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4), min_df=5, max_features=20000, sublinear_tf=True)),
    LogisticRegression(C=C, max_iter=2000))
def text_scores(part, C, other=None, seed=11):
    """Out-of-fold text score for every row of `part`, plus scores for `other` from a model fitted on all of `part`."""
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(part, part['slow'], part['RescuerID'])
    oof_s = np.zeros(len(part))
    for tr, va in folds:
        oof_s[va] = make_text(C).fit(text_of(part.iloc[tr]), part['slow'].iloc[tr]).predict_proba(text_of(part.iloc[va]))[:, 1]
    if other is None:
        return oof_s
    full = make_text(C).fit(text_of(part), part['slow'])
    return oof_s, full.predict_proba(text_of(other))[:, 1], full
# Pick C on the development part (text alone, inner grouped folds)
C_GRID = [0.3, 1.0, 3.0]
c_auc = {}
for C in C_GRID:
    p = np.zeros(len(dev))
    for tr, va in inner:
        p[va] = make_text(C).fit(text_of(dev.iloc[tr]), ybd[tr]).predict_proba(text_of(dev.iloc[va]))[:, 1]
    c_auc[C] = roc_auc_score(ybd, p)
TEXT_C = max(c_auc, key=c_auc.get)
print('text alone, ROC-AUC by C (dev, grouped folds):', {k: round(v, 4) for k, v in c_auc.items()}, '-> C =', TEXT_C)

# %% Cell 3: ablation. Each feature set is scored the same way: for each inner fold, the text score and SVD are built from the training part only.
make_lgb = lambda: lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1)
make_rf = lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=42)
SETS = {
    'A. Day 3 model (no text)': NUM_BASE,
    'B. + text score': NUM_BASE + ['text_score'],
    'C. + text score, length, script': NUM_BASE + ['text_score', 'desc_chars', 'nonlatin_share'],
    'D. C + need words flag': NUM_BASE + ['text_score', 'desc_chars', 'nonlatin_share', 'need_flag'],
    'E. C + 32 SVD text numbers': NUM_BASE + ['text_score', 'desc_chars', 'nonlatin_share'] + ['svd%d' % i for i in range(32)],
    'F. C + rescuer pet count (offline only)': NUM_BASE + ['text_score', 'desc_chars', 'nonlatin_share', 'rescuer_count'],
}
def tables(d, num, cols_oh=None):
    X = d[CAT + num].astype({**cat_types})
    oh = pd.get_dummies(X, columns=CAT, dtype=float)
    if cols_oh is not None:
        oh = oh.reindex(columns=cols_oh, fill_value=0.0)
    return X, oh
def add_svd(tr_d, va_d):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20000, sublinear_tf=True, strip_accents='unicode')
    svd = TruncatedSVD(32, random_state=42)
    a = svd.fit_transform(vec.fit_transform(text_of(tr_d))); b = svd.transform(vec.transform(text_of(va_d)))
    return tr_d.assign(**{'svd%d' % i: a[:, i] for i in range(32)}), va_d.assign(**{'svd%d' % i: b[:, i] for i in range(32)})
def fit_blend(tr_d, num):
    X, oh = tables(tr_d, num)
    return {'lgb': make_lgb().fit(X, tr_d['slow']), 'rf': make_rf().fit(oh, tr_d['slow']), 'oh_cols': list(oh.columns), 'num': num}
def blend_predict(m, d):
    X, oh = tables(d, m['num'], m['oh_cols'])
    return (m['lgb'].predict_proba(X)[:, 1] + m['rf'].predict_proba(oh)[:, 1]) / 2
oof_by_set = {k: np.zeros(len(dev)) for k in SETS}
t0 = time.time()
for f, (tr, va) in enumerate(inner):
    tr_d, va_d = dev.iloc[tr].copy(), dev.iloc[va].copy()
    s_tr, s_va, _ = text_scores(tr_d, TEXT_C, other=va_d)
    tr_d['text_score'], va_d['text_score'] = s_tr, s_va
    tr_svd, va_svd = add_svd(tr_d, va_d)
    for k, num in SETS.items():
        a, b = (tr_svd, va_svd) if k.startswith('E.') else (tr_d, va_d)
        oof_by_set[k][va] = blend_predict(fit_blend(a, num), b)
    print('inner fold', f + 1, 'done, %.0f s' % (time.time() - t0))
score = lambda y, p: {'ROC-AUC': roc_auc_score(y, p), 'PR-AUC': average_precision_score(y, p), 'Brier': brier_score_loss(y, p), 'log loss': log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))}
spread = lambda p: np.std([roc_auc_score(ybd[va], p[va]) for tr, va in inner])
ablation = pd.DataFrame({k: {**score(ybd, p), 'AUC fold spread': spread(p), 'cats ROC-AUC': roc_auc_score(ybd[is_cat_d], p[is_cat_d]), 'dogs ROC-AUC': roc_auc_score(ybd[~is_cat_d], p[~is_cat_d])} for k, p in oof_by_set.items()}).T.round(4)
print(ablation)
ablation.to_csv('ablation_dev.csv')
# Choose among app-usable sets (not F): lowest log loss, but only move to a bigger set if it beats the smaller one by at least 0.002
usable = [k for k in SETS if not k.startswith('F.')]
chosen = usable[0]
for k in usable[1:]:
    if ablation.loc[k, 'log loss'] < ablation.loc[chosen, 'log loss'] - 0.002:
        chosen = k
print('chosen feature set:', chosen)

# %% Cell 4: calibration (cross-fitted, as on Day 3) and tier cut-offs, with a separate Sponsor Me cut-off for cats only if it raises cat recall without dropping cat precision below the floor
p_raw = oof_by_set[chosen]
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
FITTERS = {'sigmoid': (lambda p, y: LogisticRegression(C=1e6).fit(logit(p), y), lambda m, p: m.predict_proba(logit(p))[:, 1]),
           'isotonic': (lambda p, y: IsotonicRegression(out_of_bounds='clip', y_min=0.001, y_max=0.999).fit(p, y), lambda m, p: m.predict(p))}
cross_fit = lambda name: pd.concat([pd.Series(FITTERS[name][1](FITTERS[name][0](p_raw[tr], ybd[tr]), p_raw[va]), index=va) for tr, va in inner]).sort_index().values
cal_p = {'raw': p_raw, 'sigmoid': cross_fit('sigmoid'), 'isotonic': cross_fit('isotonic')}
cal_table = pd.DataFrame({k: score(ybd, v) for k, v in cal_p.items()}).T.round(4)
cal_name = min(cal_table.index, key=lambda k: cal_table.loc[k, 'log loss'] + (0 if k == 'raw' else 0.001))  # a calibrator must win by 0.001
print(cal_table); print('calibration chosen:', cal_name)
p_use = cal_p[cal_name]
TIERS = ['Fast Mover', 'Boost Candidate', 'Sponsor Me']
t_low, t_high = np.quantile(p_use, [0.3, 0.7])
def tier_arr(p, cats, cat_high):
    hi = np.where(cats, cat_high, t_high)
    return np.where(p < t_low, TIERS[0], np.where(p < hi, TIERS[1], TIERS[2]))
def sponsor_stats(y, p, cats, cat_high, mask):
    flag = (tier_arr(p, cats, cat_high) == 'Sponsor Me')[mask]
    return precision_score(y[mask], flag, zero_division=0), recall_score(y[mask], flag), flag.mean()
cp0, cr0, cs0 = sponsor_stats(ybd, p_use, is_cat_d, t_high, is_cat_d)
dp0, dr0, ds0 = sponsor_stats(ybd, p_use, is_cat_d, t_high, ~is_cat_d)
PREC_FLOOR = max(0.65, cp0 - 0.05)
cands_hi = np.round(np.arange(max(t_low + 0.02, 0.40), t_high + 0.0001, 0.005), 3)
rows = [(h, *sponsor_stats(ybd, p_use, is_cat_d, h, is_cat_d)) for h in cands_hi]
ok = [r for r in rows if r[1] >= PREC_FLOOR and r[3] <= 0.45]
cat_high = min(ok, key=lambda r: r[0])[0] if ok else t_high
cp1, cr1, cs1 = sponsor_stats(ybd, p_use, is_cat_d, cat_high, is_cat_d)
print('global cut-offs %.3f / %.3f; cat Sponsor Me cut-off %.3f (precision floor %.2f)' % (t_low, t_high, cat_high, PREC_FLOOR))
print('cats  before: precision %.2f recall %.2f share %.2f | after: precision %.2f recall %.2f share %.2f' % (cp0, cr0, cs0, cp1, cr1, cs1))
print('dogs (unchanged): precision %.2f recall %.2f share %.2f' % (dp0, dr0, ds0))
fig, axs = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, (name, m) in zip(axs, [('Dogs', ~is_cat_d), ('Cats', is_cat_d)]):
    ax.plot([0, 1], [0, 1], '--', color='gray')
    fp, mp = calibration_curve(ybd[m], p_use[m], n_bins=8)
    ax.plot(mp, fp, 'o-', label='%s, %d pets' % (cal_name, m.sum()))
    ax.set_title(name + ': predicted vs actual (dev, out-of-fold)'); ax.set_xlabel('predicted chance of a slow adoption'); ax.set_ylabel('actual share slow'); ax.legend()
fig.savefig('calibration_by_type.png', dpi=120, bbox_inches='tight'); plt.show()

# %% Cell 5: fit the chosen model on the whole development part, then check it ONCE on the untouched test rescuers, next to the Day 3 model
num_final = SETS[chosen]
dev_f, hold_f = dev.copy(), hold.copy()
uses_text = 'text_score' in num_final
if uses_text:
    s_dev, s_hold, text_model = text_scores(dev_f, TEXT_C, other=hold_f)
    dev_f['text_score'], hold_f['text_score'] = s_dev, s_hold
else:
    text_model = None
svd_model = None
if any(c.startswith('svd') for c in num_final):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20000, sublinear_tf=True, strip_accents='unicode')
    svd = TruncatedSVD(32, random_state=42); a = svd.fit_transform(vec.fit_transform(text_of(dev_f))); b = svd.transform(vec.transform(text_of(hold_f)))
    dev_f = dev_f.assign(**{'svd%d' % i: a[:, i] for i in range(32)}); hold_f = hold_f.assign(**{'svd%d' % i: b[:, i] for i in range(32)})
    svd_model = make_pipeline(vec, svd)
final = fit_blend(dev_f, num_final)
cal_fit = {k: FITTERS[k][0](p_raw, ybd) for k in FITTERS}
calibrate = lambda p: p if cal_name == 'raw' else FITTERS[cal_name][1](cal_fit[cal_name], p)
p_test = calibrate(blend_predict(final, hold_f))
base = fit_blend(dev_f, SETS['A. Day 3 model (no text)'])
p_test_old = blend_predict(base, hold_f)
tier_new = tier_arr(p_test, is_cat_h, cat_high)
old_lo, old_hi = 0.389, 0.594
tier_old = np.where(p_test_old < old_lo, TIERS[0], np.where(p_test_old < old_hi, TIERS[1], TIERS[2]))
def report(p, tiers):
    flag = (tiers == 'Sponsor Me')
    r = score(ybh, p)
    for name, m in [('all', np.ones(len(ybh), bool)), ('dogs', ~is_cat_h), ('cats', is_cat_h)]:
        r['Sponsor Me precision (%s)' % name] = precision_score(ybh[m], flag[m], zero_division=0)
        r['Sponsor Me recall (%s)' % name] = recall_score(ybh[m], flag[m])
        r['Sponsor Me share (%s)' % name] = flag[m].mean()
    return r
test_table = pd.DataFrame({'Day 3 model (no text), Day 3 cut-offs': report(p_test_old, tier_old), 'Step 3 model: ' + chosen: report(p_test, tier_new)}).round(3)
print(test_table)
test_table.to_csv('test_old_vs_new.csv')
print('actual slow share per tier, new model:', pd.Series(ybh).groupby(tier_new).mean().round(3).reindex(TIERS).to_dict())

# %% Cell 6: 95% intervals by re-sampling whole rescuers in the test set (1,000 times)
rng = np.random.default_rng(0)
resc = hold['RescuerID'].values; uniq = np.unique(resc); idx_by = {r: np.where(resc == r)[0] for r in uniq}
boot = {'new ROC-AUC': [], 'old ROC-AUC': [], 'AUC gain': [], 'new log loss': [], 'new Sponsor Me precision': [], 'new Sponsor Me recall': [], 'new cat Sponsor Me recall': []}
for _ in range(1000):
    ii = np.concatenate([idx_by[r] for r in rng.choice(uniq, len(uniq), replace=True)])
    y, pn, po, fl, ct = ybh[ii], p_test[ii], p_test_old[ii], (tier_new[ii] == 'Sponsor Me'), is_cat_h[ii]
    if y.min() == y.max() or y[ct].min() == y[ct].max():
        continue
    a, b = roc_auc_score(y, pn), roc_auc_score(y, po)
    boot['new ROC-AUC'].append(a); boot['old ROC-AUC'].append(b); boot['AUC gain'].append(a - b)
    boot['new log loss'].append(log_loss(y, np.clip(pn, 1e-6, 1 - 1e-6)))
    boot['new Sponsor Me precision'].append(precision_score(y, fl, zero_division=0)); boot['new Sponsor Me recall'].append(recall_score(y, fl))
    boot['new cat Sponsor Me recall'].append(recall_score(y[ct], fl[ct]))
intervals = pd.DataFrame({k: {'2.5%': np.percentile(v, 2.5), 'median': np.median(v), '97.5%': np.percentile(v, 97.5)} for k, v in boot.items()}).T.round(3)
print(intervals); intervals.to_csv('test_intervals.csv')

# %% Cell 7: reasons (LightGBM part), text features shown together as one reason "Description wording", speed and size check, then save
expl = final['lgb']
FEATURES = CAT + num_final
NICE = {'Age': 'age', 'Breed1_grp': 'breed', 'Sterilized': 'sterilised or not', 'Quantity': 'number of pets in the listing', 'PhotoAmt': 'number of photos', 'desc_words': 'description length', 'Gender': 'gender', 'State': 'state', 'Color1': 'main colour', 'Fee': 'adoption fee', 'FurLength': 'fur length', 'mixed_breed': 'mixed breed', 'MaturitySize': 'adult size', 'Dewormed': 'dewormed or not', 'Vaccinated': 'vaccinated or not', 'Health': 'health', 'has_name': 'has a name', 'Type': 'dog or cat', 'VideoAmt': 'videos', 'is_free': 'free adoption',
        'text_score': 'description wording', 'desc_chars': 'description wording', 'nonlatin_share': 'description wording', 'need_flag': 'description wording', **{'svd%d' % i: 'description wording' for i in range(32)}}
TEXT_PARTS = [f for f in FEATURES if NICE.get(f) == 'description wording' or f == 'desc_words']
X1, _ = tables(hold_f.head(200), num_final)
t1 = time.time(); [blend_predict(final, hold_f.iloc[[i]]) for i in range(20)]; per_pet_ms = (time.time() - t1) / 20 * 1000
if uses_text:
    t1 = time.time(); [text_model.predict_proba(text_of(hold_f.iloc[[i]])) for i in range(20)]; per_pet_ms += (time.time() - t1) / 20 * 1000
artifact = {'fitted': {'LightGBM binary': final['lgb'], 'Random Forest binary': final['rf']}, 'calibrators': cal_fit, 'explainer': expl, 'text_model': text_model, 'svd_model': svd_model}
joblib.dump(artifact, 'adoption_model_v4.joblib', compress=3)
size_mb = os.path.getsize('adoption_model_v4.joblib') / 1e6
print('model file %.1f MB | about %.0f ms per pet for the model part' % (size_mb, per_pet_ms))
meta_v4 = {'version': 4, 'features': FEATURES, 'categorical': CAT, 'numeric': num_final, 'common_breeds': common_breeds,
           'categories': {c: [int(v) for v in cat_types[c].categories] for c in CAT}, 'onehot_columns': final['oh_cols'],
           'model': 'Blend: LightGBM binary + RF', 'components': {'LightGBM binary': {'table': 'cat', 'slow_classes': [1]}, 'Random Forest binary': {'table': 'onehot', 'slow_classes': [1]}},
           'feature_set': chosen, 'text_C': TEXT_C, 'max_text_chars': MAX_TEXT, 'flag_words': FLAG_WORDS, 'text_parts': TEXT_PARTS, 'calibration': cal_name,
           'tiers': TIERS, 'tier_cutoffs': [float(t_low), float(t_high)], 'cat_sponsor_cutoff': float(cat_high),
           'ablation_dev': ablation.to_dict(orient='index'), 'test_old_vs_new': test_table.to_dict(), 'test_intervals': intervals.to_dict(orient='index'),
           'cat_dev_before_after': {'before': [cp0, cr0, cs0], 'after': [cp1, cr1, cs1], 'floor': PREC_FLOOR},
           'label': 'slow = adopted after 31+ days or not adopted after 100 days', 'model_mb': round(size_mb, 1),
           'library_versions': {'lightgbm': lgb.__version__, 'scikit-learn': sklearn.__version__, 'pandas': pd.__version__, 'numpy': np.__version__, 'joblib': joblib.__version__}}
json.dump(meta_v4, open('model_meta_v4_new_parts.json', 'w'), indent=2, default=float)
m2 = joblib.load('adoption_model_v4.joblib')
re_p = (m2['fitted']['LightGBM binary'].predict_proba(tables(hold_f.head(50), num_final)[0])[:, 1] + m2['fitted']['Random Forest binary'].predict_proba(tables(hold_f.head(50), num_final, final['oh_cols'])[1])[:, 1]) / 2
print('re-loaded model gives the same chances:', np.allclose(calibrate(re_p), p_test[:50]))
print('files saved:', sorted(f for f in os.listdir('.') if not f.startswith('.')))

# %% Cell 8: full app settings file (model_meta_v4.json) = the Day 3/4 app settings (texts, names, limits) + the new model parts
import base64, gzip
V3_META_B64 = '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'
meta = json.loads(gzip.decompress(base64.b64decode(V3_META_B64)).decode('utf-8'))
for k in ['features', 'categorical', 'numeric', 'common_breeds', 'categories', 'onehot_columns', 'model', 'components', 'calibration', 'tiers', 'tier_cutoffs', 'cat_sponsor_cutoff', 'feature_set', 'text_C', 'max_text_chars', 'flag_words', 'text_parts', 'label', 'library_versions', 'model_mb', 'version']:
    meta[k] = meta_v4[k]
meta['reason_names'] = {f: NICE[f] for f in FEATURES}
meta['reason_groups'] = {**meta['reason_groups'], **{f: 'can change' for f in FEATURES if NICE[f] == 'description wording'}}
meta['test_scores_untouched_rescuers'] = {k: round(float(v), 4) for k, v in score(ybh, p_test).items()}
meta['test_slow_share_per_tier'] = {k: round(float(v), 3) for k, v in pd.Series(ybh).groupby(tier_new).mean().reindex(TIERS).items()}
meta['naive_baseline_test'] = {k: round(v, 3) for k, v in score(ybh, np.full(len(ybh), ybd.mean())).items() if k in ['Brier', 'log loss']}
ft = test_table.iloc[:, 1]
meta['recall_note'] = ('Sponsor Me catches about %d%% of slow pets (precision %.2f), so pets in other tiers can still wait long. '
                       'Cats use a lower Sponsor Me cut-off (chosen on development data only), so about %d%% of slow cats are caught instead of %d%%.'
                       % (round(ft['Sponsor Me recall (all)'] * 100), ft['Sponsor Me precision (all)'], round(ft['Sponsor Me recall (cats)'] * 100), round(test_table.iloc[:, 0]['Sponsor Me recall (cats)'] * 100)))
meta['model_change_note'] = ('New in this version: the model also reads the description wording (a small text model trained on past listings). '
                             'On the same unseen rescuers ROC-AUC went from %.3f to %.3f and log loss from %.3f to %.3f; %s'
                             % (test_table.iloc[:, 0]['ROC-AUC'], ft['ROC-AUC'], test_table.iloc[:, 0]['log loss'], ft['log loss'],
                                'the 95% range of the gain is above zero.' if intervals.loc['AUC gain', '2.5%'] > 0 else 'the gain is small and its 95% range still includes zero.'))
meta['labels'] = {**meta['labels'], 'factors': meta['labels']['factors']}
meta['step3_results'] = {'ablation_dev': meta_v4['ablation_dev'], 'test_old_vs_new': meta_v4['test_old_vs_new'], 'test_intervals': meta_v4['test_intervals'], 'cat_dev_before_after': meta_v4['cat_dev_before_after']}
json.dump(meta, open('model_meta_v4.json', 'w'), indent=2, default=float)
os.remove('model_meta_v4_new_parts.json')
print(meta['recall_note']); print(meta['model_change_note'])
print('settings keys:', len(meta), '| files:', sorted(f for f in os.listdir('.') if not f.startswith('.')))

# %% Cell 9: test the real app code with this new model, inside Kaggle (the new app files are packed below; the poster fonts come from the public GitHub repo). Nothing here is saved.
import subprocess, sys, io, tarfile, shutil, random
APP_B64 = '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f7vx56/94oafd3/8wBOcF27a/+hPPX/spAcO+/Mff3n+g2ce8/bvf//W+b/s++GHH3/ksXPXnH7vvffc1n/Qm7fetvmMH2Uzv7hy+jXf+d1LL/3d/n96ovTB8rfHUrWpW484x9pgPu/EQzJ33ffpGzY/+M5r3nPjN3ovnTvbGf7O5359wU23fewNP3z8qIvP2u+kk5POijf/+d4fb566/8+v/+hTN6dOmHvvKcXVn/1O9P7I9GnPmVyXPqjv/u6PnfDKww/ZecWODcdfVn+x85Prt+885bu/OPu4X9QuvPD8+978tuc98bKfXnvR6cvW3Vi85MqLLr3yoZNv73zbhZectuElP/lSx9/mnn/B+m998ZXHjj9ygPOeI9/2kYsfqP71yZVbU8/5/LnfSP76hPs//Rzte3c98P5dp196zP5PvaV4UOKPP9//zbdv+coD/c/59S0XPF7cesmlV7/rg7u+aJ97+xWDZ1163b1dM/kDjjlo380zr5x/4LdXz907/N2//OkHZ37017e+/4wzf/L9FZ97w6e+u+azN3zyE7cee8D+Dzq7fjb8+JfvXnHGBVd+ct/S1OrbDmi74DfXXK3tOPDr50xOfvzEd//+/iP7P9W+bG5b38eiP721dOnuS5912a33X3PPuQ/cc0t0H6Ap9++XW/21VX2PXHDpR3+w7J6rTvngcw+d1g8/+ej8a/UN/37t17+w/Ppl/7Zzx7G/+fjyje/90xt+dNexiTWJMxvOx+78aOXHpzm/OKL+ggON3z12xuX332Fc+qd7T/634rP/8MXT7j77vtd95Cv1L39n8Nzis+65/Wsrjzij/8OvfPGd1z18W/6sUzrqlUO///tVj79v+p79T/zBivM+kH777MvysxPVMx772FPnXjF84gX1j5z7zVtvePZM/pcXHXblf/z8Z685+tiVn33ir9c+MnT2W9L3H/unUs/vP/fEez5w29M/fmLrSdePr7z8yIce/u3zNr/iX2tH/OrRzBm//sqbZ1c6X1r98gPf/NpTnr72aXvFCxONoTbrP494weSRZ664/eWDtx9/6heduw9L9ETfeNY9P9z4zdniOx84aNOxn/vTRfetPv8Vbz2gf+bez928+q133fH1P9q3fuSMZROXH/qLj5xx4UPmyKfe/dUHNhxx5rbH5r+zevThneYpmZd89WWlE394/NwTB9z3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'
shutil.rmtree('/kaggle/tmp/app_test', ignore_errors=True); os.makedirs('/kaggle/tmp/app_test')
tarfile.open(fileobj=io.BytesIO(base64.b64decode(APP_B64)), mode='r:gz').extractall('/kaggle/tmp/app_test')
import urllib.request
os.makedirs('/kaggle/tmp/app_test/assets', exist_ok=True)
for fnt in ['DejaVuSans.ttf', 'DejaVuSans-Bold.ttf']:  # poster fonts, from the public repo
    urllib.request.urlretrieve('https://raw.githubusercontent.com/sathishkumarrbh-debug/ai-fur-good/main/assets/' + fnt, '/kaggle/tmp/app_test/assets/' + fnt)
shutil.copy('adoption_model_v4.joblib', '/kaggle/tmp/app_test/'); shutil.copy('model_meta_v4.json', '/kaggle/tmp/app_test/')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'streamlit==1.68.0'], check=False)
sys.path.insert(0, '/kaggle/tmp/app_test'); os.chdir('/kaggle/tmp/app_test')
import importlib, petcore as pc, shelter as sh
importlib.reload(pc); importlib.reload(sh)
models, meta_app = pc.load()
print('app loads:', pc.MODEL_PATH.name, '| features:', len(meta_app['features']), '| cat cut-off:', meta_app.get('cat_sponsor_cutoff'))
# 1) the app gives the same chances as the training code for 300 test pets
rows = hold.sample(300, random_state=1)
pets = [{k: (None if pd.isna(r[k]) else r[k]) for k in ['Type', 'Name', 'Age', 'Breed1', 'Breed2', 'Gender', 'Color1', 'MaturitySize', 'FurLength', 'Vaccinated', 'Dewormed', 'Sterilized', 'Health', 'Quantity', 'Fee', 'State', 'VideoAmt', 'PhotoAmt', 'Description']} for _, r in rows.iterrows()]
app_p = np.array([pc.assess(p, models, meta_app)['chance'] for p in pets])
train_p = calibrate(blend_predict(final, hold_f.loc[rows.index]))
inside = np.array([all(lo <= float(p[k] or 0) <= hi for k, (lo, hi) in meta_app['input_limits'].items()) and len(str(p['Description'] or '')) <= MAX_TEXT for p in pets])
print('app vs training chances, max difference (pets inside the app limits, %d of 300): %.2e' % (inside.sum(), np.abs(app_p - train_p)[inside].max()))
# 2) the dashboard scores match the single-pet check
many = sh.assess_many(pets, models, meta_app)
print('dashboard vs single check: max difference %.2e, tier differences %d' % (np.abs(many['chance'].values - app_p).max(), sum(a != pc.assess(p, models, meta_app)['tier'] for a, p in zip(many['tier'], pets))))
# 3) speed of one full check (features + text + model + reasons + post)
t1 = time.time(); [pc.assess(p, models, meta_app) for p in pets[:50]]; print('one full check: %.0f ms' % ((time.time() - t1) / 50 * 1000))
# 4) the Streamlit app runs: all tabs, the three example pets, the dashboard
from streamlit.testing.v1 import AppTest
at = AppTest.from_file('/kaggle/tmp/app_test/app.py', default_timeout=120); at.run()
print('app exceptions:', [e.value for e in at.exception], '| tabs:', [t.label for t in at.tabs])
print('dashboard metrics:', [(m.label, m.value) for m in at.metric][:4])
print('first reasons shown:', [m.value for m in at.markdown if 'wait' in m.value and len(m.value) < 200][:4])
for b in [b for b in at.button if b.label in ('Puppy with photos', 'Young cat', 'Older dog, no photo')]:
    b.click().run(); print(b.label, '->', [t for t in meta_app['tiers'] if any(t in m.value for m in at.markdown)][:1], '| exceptions:', len(at.exception))
os.chdir('/kaggle/working'); shutil.rmtree('/kaggle/tmp/app_test', ignore_errors=True)
print('output files:', sorted(f for f in os.listdir('.') if not f.startswith('.')))

# %% Cell 10: a like-for-like number for the old competition. The 2019 teams were scored by QWK on the 5 speed classes, with random folds (the same rescuer can be in train and test).
# Here: LightGBM regression on AdoptionSpeed, random stratified 5-fold over all 14,993 pets, text score made out-of-fold inside each training part, then the usual rounding cut-offs fitted on the out-of-fold predictions (as the old teams did).
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import cohen_kappa_score
from scipy.optimize import minimize
allp = add_grp(df.copy()); allp['rescuer_count'] = allp.groupby('RescuerID')['PetID'].transform('size')
y5 = allp['AdoptionSpeed'].values
make_reg = lambda: lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1)
def qwk_cuts(pred, y):
    f = lambda c: -cohen_kappa_score(y, np.digitize(pred, np.sort(c)), weights='quadratic')
    best = minimize(f, [1.5, 2.0, 2.5, 3.0], method='Nelder-Mead', options={'maxiter': 2000})
    return np.sort(best.x), -best.fun
def oof_reg(num, group_split):
    folds = (StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=3).split(allp, y5, allp['RescuerID']) if group_split
             else StratifiedKFold(n_splits=5, shuffle=True, random_state=3).split(allp, y5))
    pred = np.zeros(len(allp))
    for tr, va in folds:
        tr_d, va_d = allp.iloc[tr].copy(), allp.iloc[va].copy()
        if 'text_score' in num:
            tr_d['text_score'], va_d['text_score'], _ = text_scores(tr_d, TEXT_C, other=va_d)
        pred[va] = make_reg().fit(tables(tr_d, num)[0], tr_d['AdoptionSpeed']).predict(tables(va_d, num)[0])
    return pred
like = {}
for name, num, grp in [('no text, random folds (old style)', NUM_BASE, False), ('+ text score, random folds (old style)', NUM_BASE + ['text_score'], False),
                       ('+ text + rescuer count, random folds (old style)', NUM_BASE + ['text_score', 'rescuer_count'], False),
                       ('+ text score, rescuer-grouped folds (our strict style)', NUM_BASE + ['text_score'], True)]:
    pr = oof_reg(num, grp); cuts, q = qwk_cuts(pr, y5); like[name] = round(q, 4)
    print('%-58s QWK %.4f' % (name, q))
json.dump(like, open('qwk_like_for_like.json', 'w'), indent=2)
print('For reference: the 2019 top teams reached about 0.45 on the private board, with photo and sentiment data and random-split validation.')
