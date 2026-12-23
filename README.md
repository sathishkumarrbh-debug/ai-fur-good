# AI Fur Good: a free helper for shelters

Enter a pet's details and get, in under a minute:
- an estimated chance that the pet waits 31+ days or is not adopted, from past PetFinder.my listings
- a tier: Fast Mover, Boost Candidate or Sponsor Me, with an action plan for that tier
- the top 3 factors influencing the estimate, plus photo tips
- a draft adoption or sponsorship post (contact details removed), a WhatsApp draft link and a poster PNG
- a monthly sponsorship ask (amount, shelter name and the shelter's own link) in the post and poster
- an illustrative impact and cost view for the shelter

Estimates describe past patterns, not promises. Posts and posters are drafts for the shelter to check.

![Demo: a made-up older dog is checked, lands in Sponsor Me, gets a sponsorship post and poster](assets/demo.gif)

*Demo with a made-up pet. Percentages are estimated chances of a slow adoption.*

## How it was checked
- Model: average of a LightGBM and a Random Forest classifier, using only details a shelter types in,
  plus a "description wording" score from a small text model (TF-IDF words and character pieces, then
  logistic regression, built only from other pets' descriptions so it never sees its own answer).
- 20% of rescuers were kept completely aside and used once at the end:
  ROC-AUC 0.699 (0.695 without the text score), log loss 0.630 (guess-the-average baseline 0.693).
  The text gain is small: its 95% range from re-sampling rescuers is -0.005 to +0.014.
- On those unseen rescuers, the share of pets that really waited 31+ days or were not adopted:
  Fast Mover 31%, Boost Candidate 44%, Sponsor Me 71%.
- Sponsor Me catches about 50% of slow pets (was 46%). Cats get their own Sponsor Me cut-off, chosen on
  development data only, so it catches about 43% of slow cats (was 33%; 95% range 38% to 48%), at a
  precision of 0.65 instead of 0.68.
- For comparison with the 2019 PetFinder competition (QWK on 5 speed classes, random folds): 0.416.
  That split lets the same rescuer appear in training and test; on our stricter rescuer split it is 0.377.

## Live demo
Live app: https://ai-fur-good.streamlit.app (free, no login).

It runs on Streamlit Community Cloud's free tier. If nobody has used it for about 12 hours it goes to sleep:
press "Yes, get this app back up!" and it is ready in about a minute. If a build ever fails on Python 3.13,
the app can be redeployed on Python 3.12 with the same pinned packages.

![smoke test](https://github.com/sathishkumarrbh-debug/ai-fur-good/actions/workflows/smoke-test.yml/badge.svg)

## Run it on your own computer (Python 3.13)
```
pip install -r requirements.txt
python demo.py        # 10 made-up pets, poster and privacy checks
streamlit run app.py
```

## Reproduce the model (training code)
- `training/train_step3.py` is the current training code (the text model, cat cut-off, calibration check,
  tests and the 2019-style QWK), copied cell by cell from the Kaggle notebook "AI Fur Good - Step 3 text model".
  Run it on Kaggle (CPU, about 30 minutes) with the PetFinder.my - AI Fur Good competition data attached.
  It writes `adoption_model_v4.joblib` (9.7 MB, compress=3) and `model_meta_v4.json`; the app uses v4 when it is present.
- `training/train_day3.py` is the earlier model (`adoption_model_v3.joblib`, kept as a fallback).
- Training environment: `training/requirements-train.txt`. Random seeds: 7 for the outer rescuer split
  (20% of rescuers kept as the untouched test set), 42 for the inner folds and both models.
- Inference: `petcore.py` (used by `app.py` and `demo.py`). Library versions are pinned in `requirements.txt`.
- Model file check: SHA-256 of `adoption_model_v4.joblib` is
  `d5b3fe47f7d67bf41a7ae17eef1ac70bda51ce5cb142e51f0d06f2a91b1cda9c`; of `adoption_model_v3.joblib`
  `48887fc40a677e259ee5f3859ba4db9c8305ce292d1aaf09b2b13c0b831ee9b6`.

## Files
- `training/train_step3.py`, `training/train_day3.py` training code (needs the competition data on Kaggle)
- `petcore.py` all logic (no UI), `app.py` the Streamlit screens, `demo.py` the smoke test
- `adoption_model_v4.joblib`, `model_meta_v4.json` the frozen model and its settings (v3 files: the earlier model)
- `assets/` DejaVu Sans fonts (free licence) so posters look the same on any server
- No PetFinder data files are included.
- `packages.txt` system library for LightGBM on Streamlit Cloud; `.github/workflows/smoke-test.yml` runs `demo.py` on every push

## Privacy and safeguards
Nothing typed or uploaded is stored. Photos are used only in memory to draw the poster, and their metadata
is dropped. Phone numbers and email addresses are removed from posts. Inputs outside the usual range are
flagged to the user. There are no paid AI services and no accounts.
The "pledge" button is a demo only: no payment is taken and nothing is stored.

## Limitations
- Built from past PetFinder.my listings in Malaysia; other shelters, places and years may differ.
- The estimate shows a pattern, not why one pet waits. Tiers are a priority for support, not a judgement of any animal.
- Sponsor Me catches about 50% of slow pets, so pets in other tiers can still wait long.

## Data, rules and licences
- No PetFinder.my competition data files are in this repository. The training code reads them only on Kaggle.
- The app never scrapes or queries the live PetFinder.my website or app; it uses only the details the shelter types in.
- Code: MIT licence (see `LICENSE`). Written documentation (this README): CC BY 4.0 (see `LICENSE-docs.md`).
- Fonts in `assets/`: DejaVu fonts, under their own free licence (`assets/LICENSE_DEJAVU.txt`).
