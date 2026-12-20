# Training code for the AI Fur Good adoption-speed model, copied cell by cell from the Kaggle notebook "AI Fur Good - Day 3 calibration and tiers".
# Run it on Kaggle with the PetFinder.my - AI Fur Good competition data attached. No competition data files are included in this repository.
# It writes adoption_model_v3.joblib and model_meta_v3.json (the app ships the same model saved with joblib compress=3).
# The plain breed and state names in model_meta_v3.json ("names") were added afterwards by the notebook "AI Fur Good - Day 4 shelter app".

# Day 3, Cell 1: same shelter-input features as Day 2, then lock away 20% of rescuers as a final test set we touch only once
import glob, json, joblib, numpy as np, pandas as pd, matplotlib.pyplot as plt, lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss, precision_score, recall_score
featurize = lambda d: d.assign(mixed_breed=((d['Breed2'] > 0) | (d['Breed1'] == 307)).astype(int), is_free=(d['Fee'] == 0).astype(int), has_name=(d['Name'].fillna('').astype(str).str.len() > 2).astype(int), desc_words=d['Description'].fillna('').astype(str).str.split().str.len())
files = glob.glob('/kaggle/input/*/petfinder-adoption-prediction/train/train.csv') + glob.glob('/kaggle/input/*/*/petfinder-adoption-prediction/train/train.csv')
df = featurize(pd.read_csv(files[0]))
df['slow'] = (df['AdoptionSpeed'] >= 3).astype(int)
CAT = ['Type', 'Breed1_grp', 'Gender', 'Color1', 'MaturitySize', 'FurLength', 'Vaccinated', 'Dewormed', 'Sterilized', 'Health', 'State']
NUM = ['Age', 'Quantity', 'Fee', 'is_free', 'PhotoAmt', 'VideoAmt', 'has_name', 'desc_words', 'mixed_breed']
FEATURES = CAT + NUM
outer = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=7).split(df, df['AdoptionSpeed'], df['RescuerID']))
dev = df.iloc[outer[0][0]].reset_index(drop=True); hold = df.iloc[outer[0][1]].reset_index(drop=True)
# Rare breeds and category lists come from the development part only, so the test set stays untouched
breed_counts = dev['Breed1'].value_counts(); common_breeds = sorted(int(b) for b in breed_counts[breed_counts >= 20].index)
prep0 = lambda d: d.assign(Breed1_grp=d['Breed1'].where(d['Breed1'].isin(common_breeds), -1))[FEATURES]
cat_types = {c: pd.CategoricalDtype(sorted(int(v) for v in prep0(dev)[c].unique())) for c in CAT}
prep = lambda d: prep0(d).astype(cat_types)
Xd, Xh = prep(dev), prep(hold)
oh = pd.get_dummies(pd.concat([Xd, Xh]), columns=CAT, dtype=float); Xd_oh, Xh_oh = oh.iloc[:len(Xd)], oh.iloc[len(Xd):]
y5d, ybd, ybh = dev['AdoptionSpeed'].values, dev['slow'].values, hold['slow'].values
inner = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(Xd, y5d, dev['RescuerID']))
print('development pets:', len(dev), '| test pets:', len(hold), '| rescuers shared between them:', len(set(dev['RescuerID']) & set(hold['RescuerID'])), '| slow share dev/test:', round(ybd.mean(), 3), round(ybh.mean(), 3))

# ---- next notebook cell ----
# Day 3, Cell 2: which model gives the best slow-adoption chance? Same grouped folds, development part only
make_lgb = lambda: lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1)
make_rf = lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=42)
# name: (model maker, which table it uses, target, which predicted classes add up to 'slow')
MODELS = {'LightGBM 5-class (P3+P4)': (make_lgb, 'cat', y5d, [3, 4]), 'LightGBM binary': (make_lgb, 'cat', ybd, [1]), 'Random Forest binary': (make_rf, 'onehot', ybd, [1])}
pick_X = lambda kind, part: {('cat', 'dev'): Xd, ('onehot', 'dev'): Xd_oh, ('cat', 'test'): Xh, ('onehot', 'test'): Xh_oh}[(kind, part)]
oof = lambda name: pd.concat([pd.Series(MODELS[name][0]().fit(pick_X(MODELS[name][1], 'dev').iloc[tr], MODELS[name][2][tr]).predict_proba(pick_X(MODELS[name][1], 'dev').iloc[va])[:, MODELS[name][3]].sum(1), index=va) for tr, va in inner]).sort_index().values
cands = {name: oof(name) for name in MODELS}
cands['Blend: LightGBM binary + RF'] = (cands['LightGBM binary'] + cands['Random Forest binary']) / 2
COMPONENTS = {name: [name] for name in MODELS}; COMPONENTS['Blend: LightGBM binary + RF'] = ['LightGBM binary', 'Random Forest binary']
score = lambda y, p: {'ROC-AUC': roc_auc_score(y, p), 'PR-AUC': average_precision_score(y, p), 'Brier': brier_score_loss(y, p), 'log loss': log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))}
fold_spread = lambda p: np.std([roc_auc_score(ybd[va], p[va]) for tr, va in inner])
compare = pd.DataFrame({k: {**score(ybd, v), 'ROC-AUC spread': fold_spread(v)} for k, v in cands.items()}).T.round(4)
best = compare['log loss'].idxmin()
print('chosen by lowest log loss:', best)
compare

# ---- next notebook cell ----
# Day 3, Cell 3: calibration test. Each fold's calibrator learns only from the other folds' chances, so the comparison stays honest
p_raw = cands[best]
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
FITTERS = {'sigmoid': (lambda p, y: LogisticRegression(C=1e6).fit(logit(p), y), lambda m, p: m.predict_proba(logit(p))[:, 1]), 'isotonic': (lambda p, y: IsotonicRegression(out_of_bounds='clip', y_min=0.001, y_max=0.999).fit(p, y), lambda m, p: m.predict(p))}
cross_fit = lambda name: pd.concat([pd.Series(FITTERS[name][1](FITTERS[name][0](p_raw[tr], ybd[tr]), p_raw[va]), index=va) for tr, va in inner]).sort_index().values
cal_p = {'raw': p_raw, 'sigmoid': cross_fit('sigmoid'), 'isotonic': cross_fit('isotonic')}
cal_table = pd.DataFrame({k: score(ybd, v) for k, v in cal_p.items()}).T.round(4)
cal_name = cal_table['log loss'].idxmin()
print('calibration chosen by lowest log loss:', cal_name)
print(cal_table)
fig, ax = plt.subplots(figsize=(5, 5)); ax.plot([0, 1], [0, 1], '--', color='gray', label='perfect')
[ax.plot(*calibration_curve(ybd, v, n_bins=10)[::-1], 'o-', label=k) for k, v in cal_p.items()]
ax.set_xlabel('predicted chance of slow adoption'); ax.set_ylabel('actual share that was slow'); ax.set_title('Calibration check (development, out-of-fold)'); ax.legend(); fig.savefig('calibration_check.png', dpi=120, bbox_inches='tight'); plt.show()

# ---- next notebook cell ----
# Day 3, Cell 4: tiers, how stable they are, and where the model goes wrong (development part, out-of-fold)
p_use = cal_p[cal_name]
t_low, t_high = np.quantile(p_use, [0.3, 0.7])
TIERS = ['Fast Mover', 'Boost Candidate', 'Sponsor Me']
tier_of = lambda p, lo, hi: np.where(p < lo, TIERS[0], np.where(p < hi, TIERS[1], TIERS[2]))
tier = tier_of(p_use, t_low, t_high)
print('tier cut-offs:', round(t_low, 3), round(t_high, 3))
print('actual slow share per tier:', pd.Series(ybd).groupby(tier).mean().round(3).reindex(TIERS).to_dict())
# Stability: cut-offs re-made from each fold's training part. How many pets would land in a different tier?
fold_cuts = [np.quantile(p_use[tr], [0.3, 0.7]) for tr, va in inner]
print('cut-offs per fold:', [tuple(np.round(c, 3)) for c in fold_cuts])
print('share of pets that change tier with another fold cut-off: %.1f%%' % (100 * np.mean([np.mean(tier_of(p_use, *c) != tier) for c in fold_cuts])))
near = (np.abs(p_use - t_low) < 0.03) | (np.abs(p_use - t_high) < 0.03)
print('share of pets near a boundary (within 3 points): %.1f%%' % (100 * near.mean()))
# Errors: Sponsor Me flag vs pets that were really slow
flag = (tier == 'Sponsor Me').astype(int)
print('Sponsor Me flag: precision %.2f (of flagged pets, share really slow), recall %.2f (of slow pets, share flagged)' % (precision_score(ybd, flag), recall_score(ybd, flag)))
kinds = np.select([(ybd == 1) & (tier == 'Fast Mover'), (ybd == 0) & (tier == 'Sponsor Me')], ['missed slow (said Fast Mover)', 'false alarm (said Sponsor Me)'], 'other')
profile = dev.assign(kind=kinds, dog=(dev['Type'] == 1).astype(int), no_photo=(dev['PhotoAmt'] == 0).astype(int)).groupby('kind').agg(pets=('slow', 'size'), age_months=('Age', 'median'), photos=('PhotoAmt', 'median'), dog_share=('dog', 'mean'), no_photo_share=('no_photo', 'mean'), never_adopted_share=('AdoptionSpeed', lambda s: (s == 4).mean()), same_week_share=('AdoptionSpeed', lambda s: (s <= 1).mean())).round(2)
profile

# ---- next notebook cell ----
# Day 3, Cell 5: train the chosen model on the whole development part, then check it ONCE on the untouched test rescuers
fitted = {n: MODELS[n][0]().fit(pick_X(MODELS[n][1], 'dev'), MODELS[n][2]) for n in COMPONENTS[best]}
to_onehot = lambda X: pd.get_dummies(X, columns=CAT, dtype=float).reindex(columns=Xd_oh.columns, fill_value=0.0)
predict_raw = lambda X: np.mean([fitted[n].predict_proba(to_onehot(X) if MODELS[n][1] == 'onehot' else X)[:, MODELS[n][3]].sum(1) for n in COMPONENTS[best]], axis=0)
cal_fit = {k: FITTERS[k][0](p_raw, ybd) for k in FITTERS}
calibrate = lambda p: p if cal_name == 'raw' else FITTERS[cal_name][1](cal_fit[cal_name], p)
predict_slow = lambda X: calibrate(predict_raw(X))
p_test = predict_slow(Xh)
tier_test = tier_of(p_test, t_low, t_high)
print(pd.DataFrame({'development (out-of-fold)': score(ybd, p_use), 'untouched test rescuers': score(ybh, p_test)}).T.round(3))
test_tiers = pd.Series(ybh).groupby(tier_test).agg(['size', 'mean']).reindex(TIERS).rename(columns={'size': 'pets', 'mean': 'actual slow share'}).round(3)
print(test_tiers)
flag_t = (tier_test == 'Sponsor Me').astype(int)
print('test Sponsor Me flag: precision %.2f, recall %.2f' % (precision_score(ybh, flag_t), recall_score(ybh, flag_t)))
fig, ax = plt.subplots(figsize=(5, 3.5)); ax.bar(TIERS, test_tiers['actual slow share'] * 100, color=['#4C9F70', '#E0A030', '#D0573C'])
[ax.text(i, v * 100 + 1, '%d%%' % round(v * 100), ha='center') for i, v in enumerate(test_tiers['actual slow share'])]
ax.set_ylabel('% that waited 31+ days or were never adopted'); ax.set_ylim(0, 100); ax.set_title('Untouched test rescuers: actual slow share per tier'); fig.savefig('tier_chart.png', dpi=120, bbox_inches='tight'); plt.show()

# ---- next notebook cell ----
# Day 3, Cell 6: plain-language reasons, the photo what-if, and 10 made-up new pets (including odd inputs) to test the whole flow
expl = make_lgb().fit(Xd, ybd)  # the LightGBM binary part, used only to explain the top reasons
NICE = {'Age': 'age', 'Breed1_grp': 'breed', 'Sterilized': 'sterilised or not', 'Quantity': 'number of pets in the listing', 'PhotoAmt': 'number of photos', 'desc_words': 'description length', 'Gender': 'gender', 'State': 'state', 'Color1': 'main colour', 'Fee': 'adoption fee', 'FurLength': 'fur length', 'mixed_breed': 'mixed breed', 'MaturitySize': 'adult size', 'Dewormed': 'dewormed or not', 'Vaccinated': 'vaccinated or not', 'Health': 'health', 'has_name': 'has a name', 'Type': 'dog or cat', 'VideoAmt': 'videos', 'is_free': 'free adoption'}
GROUP = {**{f: 'fixed fact' for f in ['Age', 'Breed1_grp', 'Type', 'Gender', 'Color1', 'MaturitySize', 'FurLength', 'Quantity', 'State', 'mixed_breed']}, **{f: 'care info' for f in ['Vaccinated', 'Dewormed', 'Sterilized', 'Health']}, **{f: 'can change' for f in ['PhotoAmt', 'VideoAmt', 'has_name', 'desc_words', 'Fee', 'is_free']}}
contrib = lambda X: pd.DataFrame(expl.predict(X, pred_contrib=True)[:, :-1], columns=FEATURES)
reasons_for = lambda c: [NICE[f] + (' adds to the wait' if c[f] > 0 else ' shortens the wait') + ' (' + GROUP[f] + ')' for f in c.abs().sort_values(ascending=False).index[:3]]
LIMITS = {'Age': (0, 255), 'Quantity': (1, 20), 'Fee': (0, 3000), 'PhotoAmt': (0, 30), 'VideoAmt': (0, 8)}
clean = lambda d: d.assign(**{k: d[k].clip(*v) for k, v in LIMITS.items()})
base = {'Type': 1, 'Name': 'Milo', 'Age': 3, 'Breed1': 307, 'Breed2': 0, 'Gender': 1, 'Color1': 2, 'MaturitySize': 2, 'FurLength': 1, 'Vaccinated': 2, 'Dewormed': 2, 'Sterilized': 2, 'Health': 1, 'Quantity': 1, 'Fee': 0, 'State': 41326, 'VideoAmt': 0, 'PhotoAmt': 3, 'Description': 'Friendly playful puppy, good with kids, house trained.'}
tests = [('typical puppy', {}), ('older dog, no photo', {'Age': 60, 'PhotoAmt': 0, 'Name': ''}), ('kitten', {'Type': 2, 'Breed1': 266, 'Name': 'Luna', 'Age': 2}), ('senior cat, no text', {'Type': 2, 'Breed1': 266, 'Name': 'Tom', 'Age': 120, 'Description': ''}), ('rare breed', {'Breed1': 5, 'Age': 18}), ('odd age 400', {'Age': 400}), ('fee 5000', {'Fee': 5000}), ('litter of 8, phone in text', {'Quantity': 8, 'Name': 'Pups', 'Description': 'Eight puppies need homes. Call 012-345 6789 or mail rescuer@example.com'}), ('30 photos + video', {'PhotoAmt': 30, 'VideoAmt': 2}), ('unknown state, black adult', {'State': 99999, 'Color1': 1, 'Age': 24})]
pets = pd.DataFrame([{**base, **chg} for n, chg in tests], index=[n for n, chg in tests])
Xn = prep(featurize(clean(pets)))
pn = predict_slow(Xn)
photo_if = np.where(Xn['PhotoAmt'] == 0, predict_slow(Xn.assign(PhotoAmt=1)), np.nan)
cn = contrib(Xn)
pd.set_option('display.max_colwidth', 300)
out = pd.DataFrame({'slow chance': pn.round(2), 'tier': tier_of(pn, t_low, t_high), 'near boundary': (np.abs(pn - t_low) < 0.03) | (np.abs(pn - t_high) < 0.03), 'with 1 photo (model estimate)': np.round(photo_if, 2), 'top 3 reasons': [' | '.join(reasons_for(cn.iloc[i])) for i in range(len(cn))]}, index=pets.index)
out

# ---- next notebook cell ----
# Day 3, Cell 7: fix after the test above. 'Why' uses only fixed facts and care info (photo count and text length gave confusing signs),
# and 'what you can do' comes from simple rules: the photo tip is the only one with a number, because only photos showed a clear pattern
import re
reasons_for = lambda c: [NICE[f] + (' adds to the wait' if c[f] > 0 else ' shortens the wait') for f in c[[f for f in FEATURES if GROUP[f] != 'can change']].abs().sort_values(ascending=False).index[:3]]
PHOTO_TIPS = ['Add at least one clear photo first: in past listings, pets with no photo waited much longer.', 'Show the face at eye level, in daylight or bright light.', 'Use a plain background, without cage bars or clutter if you can.', 'Add one full-body photo and one that shows personality (playing, cuddling).', 'Keep it honest: no heavy filters.']
todo_for = lambda row, p1: (['Add one clear photo (model estimate: slow chance %d%% instead of %d%%, a past pattern, not a promise).' % (round(p1 * 100), round(row['p'] * 100))] if row['PhotoAmt'] == 0 else []) + ['Share the post on your page and in local groups.', 'Keep the listing up to date (vaccination, sterilisation, temperament).']
TEMPLATES = {'Fast Mover': 'Meet {name}! {name} is a {age} old {kind} looking for a loving home. {about} Interested? Contact the shelter through its official page to arrange a visit.', 'Boost Candidate': 'Please help us share! {name}, a {age} old {kind}, is waiting for a home. {about} A share or a small donation helps us give {name} more visibility and care until adoption day.', 'Sponsor Me': 'Sponsor {name}! {name} is a {age} old {kind} who may wait longer than most for a home. {about} A small sponsorship covers food, vet care and extra promotion so {name} gets noticed. Every share helps too.'}
FOOTER = '[Draft: please check and approve before posting. Add your shelter\'s own official donation link. Donors: please check the shelter is real before giving.]'
age_text = lambda a: ('%d-year' % (a // 12)) if a >= 12 else ('%d-month' % max(a, 1))
scrub = lambda s: ' '.join(re.sub(r'\S+@\S+|\+?\d[\d\s().-]{6,}\d', '[contact removed]', str(s)).split()[:30]) or 'Friendly and ready for a loving home.'
make_post = lambda r, t: TEMPLATES[t].format(name=(str(r['Name']).strip() or 'Our friend'), kind=('dog' if r['Type'] == 1 else 'cat'), age=age_text(int(min(r['Age'], 255))), about=scrub(r['Description'])) + '\n' + FOOTER
card = pets.assign(p=pn, tier=out['tier'].values)
report = pd.DataFrame({'slow chance': pn.round(2), 'tier': out['tier'].values, 'why (top 3)': [' | '.join(reasons_for(cn.iloc[i])) for i in range(len(cn))], 'what you can do': [' '.join(todo_for(card.iloc[i], photo_if[i])) for i in range(len(card))]}, index=pets.index)
print(report.to_string())
print('\nPHOTO TIPS:'); print('\n'.join('- ' + t for t in PHOTO_TIPS))
[print('\n--- %s (%s) ---\n%s' % (i, card.loc[i, 'tier'], make_post(card.loc[i], card.loc[i, 'tier']))) for i in ['kitten', 'litter of 8, phone in text', 'older dog, no photo']];

# ---- next notebook cell ----
# Day 3, Cell 8: two small post fixes from the test (missing name, litters), then save what the app needs (no dataset files) and re-load it to check
import os
kind_text = lambda r: ('dog' if r['Type'] == 1 else 'cat') + (' (one of %d in this listing)' % r['Quantity'] if r['Quantity'] > 1 else '')
make_post = lambda r, t: TEMPLATES[t].format(name=(str(r['Name']).strip() or '[pet name]'), kind=kind_text(r), age=age_text(int(min(r['Age'], 255))), about=scrub(r['Description'])) + '\n' + FOOTER
print(make_post(card.loc['older dog, no photo'], 'Sponsor Me')); print(make_post(card.loc['litter of 8, phone in text'], 'Boost Candidate'))
LIMITATIONS = ['Built from past PetFinder.my listings in Malaysia; other shelters, places and years may differ.', 'The chance shows a pattern from past listings, not why one pet waits or what will happen to it.', 'Tiers are relative priority for promotion and fundraising, not a judgement of any animal.', 'The photo what-if is a model estimate from past patterns, not a guarantee.', 'Posts are drafts; the shelter checks and approves every word and adds its own donation link.']
joblib.dump({'fitted': fitted, 'calibrators': cal_fit, 'explainer': expl}, 'adoption_model_v3.joblib')
meta = {'features': FEATURES, 'categorical': CAT, 'numeric': NUM, 'common_breeds': common_breeds, 'categories': {c: [int(v) for v in cat_types[c].categories] for c in CAT}, 'onehot_columns': list(Xd_oh.columns), 'model': best, 'components': {n: {'table': MODELS[n][1], 'slow_classes': MODELS[n][3]} for n in COMPONENTS[best]}, 'calibration': cal_name, 'tiers': TIERS, 'tier_cutoffs': [float(t_low), float(t_high)], 'near_boundary_band': 0.03, 'input_limits': LIMITS, 'reason_names': NICE, 'reason_groups': GROUP, 'photo_tips': PHOTO_TIPS, 'post_templates': TEMPLATES, 'post_footer': FOOTER, 'limitations': LIMITATIONS, 'test_scores_untouched_rescuers': {k: round(float(v), 4) for k, v in score(ybh, p_test).items()}, 'test_slow_share_per_tier': {k: round(float(v), 3) for k, v in test_tiers['actual slow share'].items()}, 'label': 'slow = adopted after 31+ days or not adopted after 100 days'}
json.dump(meta, open('model_meta_v3.json', 'w'), indent=2)
pets.reset_index(names='case').to_json('test_pets_made_up.json', orient='records', indent=2)
m = joblib.load('adoption_model_v3.joblib'); meta2 = json.load(open('model_meta_v3.json'))
re_raw = np.mean([m['fitted'][n].predict_proba(to_onehot(Xn) if meta2['components'][n]['table'] == 'onehot' else Xn)[:, meta2['components'][n]['slow_classes']].sum(1) for n in meta2['components']], axis=0)
print('\nre-loaded model gives the same chances for the 10 made-up pets:', np.allclose(calibrate(re_raw), pn))
print('\nLIMITATIONS:'); print('\n'.join('- ' + t for t in LIMITATIONS))
print('\nfiles saved:', sorted(f for f in os.listdir('.') if not f.startswith('.')))

# ---- next notebook cell ----
# Day 3, Cell 9: fixes from the end-of-day review by ChatGPT and Gemini. The test set is NOT used to change the model, only to report.
import sklearn
base_rate = ybd.mean()
keep = lambda s: {k: round(v, 3) for k, v in s.items() if k in ['Brier', 'log loss']}
naive_test = keep(score(ybh, np.full(len(ybh), base_rate)))
print('untouched test. naive baseline (every pet gets the dev slow rate %.3f):' % base_rate, naive_test, '| our blend:', keep(score(ybh, p_test)))
# Unusual inputs: warn the shelter instead of silently changing the value
out_of_range = lambda d: ['%s %s is outside the usual range %s to %s, please check it (the app will use %s).' % (k, d[k], lo, hi, min(max(d[k], lo), hi)) for k, (lo, hi) in LIMITS.items() if not lo <= d[k] <= hi]
print(out_of_range(pets.loc['odd age 400'])); print(out_of_range(pets.loc['fee 5000'])); print(out_of_range(pets.loc['typical puppy']))
LABELS = {'chance': 'Estimated chance of a slow adoption (31+ days or not adopted), based on past listings', 'factors': 'Top 3 factors influencing this estimate (they describe the model, not proven causes; explained with the LightGBM part of the blend)', 'photo_whatif': 'Model scenario estimate with 1 clear photo: {p1}% instead of {p0}%. A past pattern, not a proven or guaranteed effect.', 'photo_ok': 'Good, this listing already has a photo. The photo tips can help make it even clearer.', 'near_boundary': 'Borderline: close to the next tier, so treat both tiers as possible.'}
TIER_TEXT = {'Fast Mover': 'Lower estimated wait than most pets. It still needs the same care and a good listing.', 'Boost Candidate': 'Middle group: extra sharing and a clearer listing may help it get noticed.', 'Sponsor Me': 'Higher estimated wait: a good candidate for sponsorship and extra promotion. This is a priority for support, not a judgement of the animal.'}
meta.update({'labels': LABELS, 'tier_text': TIER_TEXT, 'out_of_range': 'warn the shelter, then use the nearest allowed value', 'naive_baseline_test': naive_test, 'recall_note': 'Sponsor Me catches about 46% of slow pets (precision 0.71), so pets in other tiers can still wait long.', 'library_versions': {'lightgbm': lgb.__version__, 'scikit-learn': sklearn.__version__, 'pandas': pd.__version__, 'numpy': np.__version__, 'joblib': joblib.__version__}})
json.dump(meta, open('model_meta_v3.json', 'w'), indent=2)
print('library versions to pin in the app:', meta['library_versions'])
print('meta keys:', list(meta))
