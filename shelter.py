"""Shelter dashboard logic: many pets at once. Uses the same input checks and model as the single-pet check."""
from __future__ import annotations

import io
import re
import zipfile

import numpy as np
import pandas as pd

import petcore as pc

MAX_PETS = 200
MAX_POSTERS = 20
DEFAULT_GOAL_RM = 100

# CSV column -> model field. Text values are matched without caring about case or extra spaces.
REQUIRED = ["name", "dog_or_cat", "age_months"]
COLUMNS = {
    "name": "Name", "dog_or_cat": "Type", "age_months": "Age", "gender": "Gender", "main_breed": "Breed1",
    "photos": "PhotoAmt", "sterilised": "Sterilized", "description": "Description",
    "vaccinated": "Vaccinated", "dewormed": "Dewormed", "adult_size": "MaturitySize", "fur_length": "FurLength",
    "main_colour": "Color1", "health": "Health", "state": "State", "pets_in_listing": "Quantity",
    "fee_rm": "Fee", "videos": "VideoAmt",
}
MONEY = ["monthly_goal_rm", "raised_rm"]
TEMPLATE_COLUMNS = ["name", "dog_or_cat", "age_months"] + MONEY + [c for c in COLUMNS if c not in ("name", "dog_or_cat", "age_months")]
ALIASES = {"type": "dog_or_cat", "species": "dog_or_cat", "age": "age_months", "breed": "main_breed",
           "photo_count": "photos", "sterilized": "sterilised", "colour": "main_colour", "color": "main_colour",
           "size": "adult_size", "fur": "fur_length", "fee": "fee_rm", "goal": "monthly_goal_rm",
           "raised": "raised_rm", "quantity": "pets_in_listing"}

EXAMPLE_ROWS = [  # made-up pets for the demo table, not real listings
    ["Bobby", "Dog", 72, 100, 40, "Male", "Mixed Breed", 0, "Yes", "Loyal, quiet senior dog, house trained and good on a lead."],
    ["Luna", "Cat", 8, 80, 0, "Female", "Domestic Short Hair", 2, "No", "Calm, gentle cat who likes quiet corners."],
    ["Milo", "Dog", 3, 60, 0, "Male", "Mixed Breed", 4, "No", "Playful, friendly puppy who loves people."],
    ["Shadow", "Cat", 36, 80, 25, "Male", "Domestic Short Hair", 0, "Yes", "Shy at first, then very affectionate."],
    ["Daisy", "Dog", 48, 120, 90, "Female", "Mixed Breed", 1, "Yes", "Gentle dog, a little nervous with loud noises."],
    ["Kiki", "Cat", 2, 50, 0, "Female", "Domestic Medium Hair", 3, "No", "Tiny kitten, curious and playful."],
]
EXAMPLE_COLUMNS = ["name", "dog_or_cat", "age_months", "monthly_goal_rm", "raised_rm", "gender", "main_breed",
                   "photos", "sterilised", "description"]


def example_table() -> pd.DataFrame:
    return pd.DataFrame(EXAMPLE_ROWS, columns=EXAMPLE_COLUMNS)


def template_csv() -> bytes:
    """A blank template with one made-up example row."""
    row = {c: "" for c in TEMPLATE_COLUMNS}
    row.update(dict(zip(EXAMPLE_COLUMNS, EXAMPLE_ROWS[0])))
    return pd.DataFrame([row], columns=TEMPLATE_COLUMNS).to_csv(index=False).encode("utf-8")


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).strip().lower()).strip("_")


def _lookup(meta: dict) -> dict:
    """Plain words -> codes for every choice field, case-insensitive."""
    names = meta.get("names", {})
    out = {field: {v.lower(): k for k, v in opts.items()} for field, opts in pc.CHOICES.items()}
    out["Breed1"] = {v.lower(): int(k) for k, v in names.get("breeds", {}).items()}
    out["State"] = {v.lower(): int(k) for k, v in names.get("states", {}).items()}
    out["Gender"].update({"mixed": 3, "group": 3, "m": 1, "f": 2})
    out["Type"].update({"d": 1, "c": 2, "kitten": 2, "puppy": 1})
    out["Sterilized"].update({"y": 1, "n": 2, "true": 1, "false": 2})
    return out


def read_table(raw: pd.DataFrame, meta: dict):
    """Turn an uploaded or edited table into pets. Returns (pets, money, problems, fatal)."""
    if raw is None or raw.empty:
        return [], [], [], "The table is empty. Add at least one pet."
    table = raw.copy()
    table.columns = [ALIASES.get(_key(c), _key(c)) for c in table.columns]
    table = table.loc[:, ~table.columns.duplicated()]
    missing = [c for c in REQUIRED if c not in table.columns]
    if missing:
        return [], [], [], ("These columns are missing: " + ", ".join(missing)
                            + ". Download the template to see the column names.")
    table = table.dropna(how="all")
    filled = table.astype(object).where(table.notna(), "").map(lambda v: str(v).strip())
    table = table[(filled != "").any(axis=1)]
    if len(table) > MAX_PETS:
        return [], [], [], f"The table has {len(table)} pets. Please upload at most {MAX_PETS} at a time."
    lookup = _lookup(meta)
    pets, money, problems = [], [], []
    seen = set()
    for idx, row in table.iterrows():
        i = int(idx) + 1 if isinstance(idx, (int, np.integer)) else idx
        pet = dict(pc.DEFAULTS)
        for col, field in COLUMNS.items():
            if col not in table.columns:
                continue
            value = row[col]
            if value is None or pd.isna(value) or str(value).strip() == "":
                continue
            text = str(value).strip()
            if field in lookup:
                code = lookup[field].get(text.lower())
                if code is None and text.lstrip("-").isdigit():
                    code = int(text)
                if code is None:
                    problems.append(f"Row {i}: '{text[:30]}' is not a known {col.replace('_', ' ')}, "
                                    f"so the usual value is used.")
                    continue
                pet[field] = code
            elif field in ("Name", "Description"):
                pet[field] = text
            else:
                try:
                    pet[field] = int(round(float(text)))
                except ValueError:
                    problems.append(f"Row {i}: {col.replace('_', ' ')} '{text[:20]}' is not a number, "
                                    "so the usual value is used.")
        key = (pet["Name"].lower(), pet["Type"], pet["Age"], pet["Description"][:40].lower())
        if key in seen:
            problems.append(f"Row {i}: looks like a repeat of an earlier pet ({pet['Name'] or 'no name'}).")
        seen.add(key)
        m = {}
        for col in MONEY:
            try:
                v = row[col] if col in table.columns else None
                m[col] = 0 if v is None or pd.isna(v) or str(v).strip() == "" else max(0, int(round(float(v))))
            except (TypeError, ValueError):
                m[col] = 0
                problems.append(f"Row {i}: {col.replace('_', ' ')} is not a number, so 0 is used.")
        pets.append(pet)
        money.append(m)
    return pets, money, problems, ""


def assess_many(pets: list[dict], models: dict, meta: dict) -> pd.DataFrame:
    """Score many pets in one pass, with the same checks, features, model and tiers as pc.assess."""
    cleaned, warnings = [], []
    for pet in pets:
        clean, warn = pc.check_inputs(pet, meta)
        cleaned.append(clean)
        warnings.append(warn)
    X = pc.to_frame(cleaned, meta)
    p = pc.predict_slow(X, models, meta)
    contrib = models["explainer"].predict(X, pred_contrib=True)[:, :-1]
    allowed = [j for j, f in enumerate(meta["features"]) if meta["reason_groups"][f] != "can change"]
    names = meta.get("names", {})
    rows = []
    for i, clean in enumerate(cleaned):
        tier = pc.tier_of(float(p[i]), meta)
        j = max(allowed, key=lambda k: abs(contrib[i, k]))
        f = meta["features"][j]
        reason = (f"{meta['reason_names'][f].capitalize()} ({pc.value_text(f, clean, names)}) "
                  f"{'adds to' if contrib[i, j] > 0 else 'shortens'} the wait")
        action = ("Add one clear photo first." if clean["PhotoAmt"] == 0 else pc.TIER_ACTIONS[tier][0])
        rows.append({"pet": clean, "chance": float(p[i]), "tier": tier, "reason": reason,
                     "action": action, "warnings": warnings[i]})
    out = pd.DataFrame(rows)
    out["row"] = np.arange(1, len(out) + 1)
    return out


def _safe(value):
    """Stop spreadsheet programs from running a cell as a formula."""
    text = str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else value


def ranked_csv(ranked: pd.DataFrame, meta: dict) -> bytes:
    names = meta.get("names", {}).get("breeds", {})
    table = pd.DataFrame({
        "rank": range(1, len(ranked) + 1),
        "name": [r["Name"] for r in ranked["pet"]],
        "dog_or_cat": [pc.CHOICES["Type"][r["Type"]] for r in ranked["pet"]],
        "age_months": [r["Age"] for r in ranked["pet"]],
        "main_breed": [names.get(str(r["Breed1"]), "Other") for r in ranked["pet"]],
        "chance_of_31plus_days_pct": (ranked["chance"] * 100).round().astype(int),
        "tier": ranked["tier"], "main_reason": ranked["reason"], "next_action": ranked["action"],
        "monthly_goal_rm": ranked["monthly_goal_rm"], "raised_rm": ranked["raised_rm"],
    })
    return table.map(_safe).to_csv(index=False).encode("utf-8")


def all_posts(ranked: pd.DataFrame, meta: dict, shelter: dict) -> str:
    parts = []
    for _, r in ranked[ranked["tier"] == "Sponsor Me"].iterrows():
        sponsor = {**shelter, "amount": int(r["monthly_goal_rm"])}
        parts.append(f"=== {r['pet']['Name'] or 'Unnamed pet'} ===\n" + pc.make_post(r["pet"], r["tier"], meta, sponsor))
    return "\n\n".join(parts)


def posters_zip(ranked: pd.DataFrame, meta: dict, shelter: dict) -> bytes:
    buf = io.BytesIO()
    sponsor_rows = ranked[ranked["tier"] == "Sponsor Me"].head(MAX_POSTERS)
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for n, (_, r) in enumerate(sponsor_rows.iterrows(), start=1):
            result = {"pet": r["pet"], "tier": r["tier"], "chance": r["chance"],
                      "sponsor": {**shelter, "amount": int(r["monthly_goal_rm"])}}
            name = re.sub(r"[^A-Za-z0-9]+", "_", r["pet"]["Name"] or "pet").strip("_") or "pet"
            zf.writestr(f"{n:02d}_{name}.png", pc.make_poster(result))
    return buf.getvalue()


def totals(ranked: pd.DataFrame) -> dict:
    sponsor = ranked[ranked["tier"] == "Sponsor Me"]
    goal, raised = int(sponsor["monthly_goal_rm"].sum()), int(sponsor["raised_rm"].clip(upper=sponsor["monthly_goal_rm"]).sum())
    return {"pets": len(ranked), "sponsor_pets": len(sponsor), "goal": goal, "raised": raised,
            "gap": max(goal - raised, 0)}
