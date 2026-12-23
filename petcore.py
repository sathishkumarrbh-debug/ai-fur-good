"""AI Fur Good: the app's core logic, kept apart from the Streamlit screens so it can be tested.

It loads the frozen Day 3 model and turns a shelter's pet form into: an estimated chance of slow
adoption (31+ days or not adopted), a tier, the top 3 factors, tier actions, photo tips, a draft
post, a WhatsApp share link, a poster PNG and an illustrative impact scenario.
Nothing is stored: every function works on the values it is given.
"""
from __future__ import annotations

import io
import json
import re
import urllib.parse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# The newest model in the folder is used: v4 (reads the description wording) if present, else v3
MODEL_PATH = next((p for p in (HERE / "adoption_model_v4.joblib", HERE / "adoption_model_v3.joblib") if p.exists()),
                  HERE / "adoption_model_v3.joblib")
META_PATH = HERE / MODEL_PATH.name.replace("adoption_model_", "model_meta_").replace(".joblib", ".json")
FONT_PATH = HERE / "assets" / "DejaVuSans.ttf"
BOLD_FONT_PATH = HERE / "assets" / "DejaVuSans-Bold.ttf"

MAX_DESCRIPTION_CHARS = 500
MAX_PHOTO_BYTES = 5 * 1024 * 1024

# Codes used by PetFinder.my listings, with plain names for the form
CHOICES = {
    "Type": {1: "Dog", 2: "Cat"},
    "Gender": {1: "Male", 2: "Female", 3: "Mixed (group)"},
    "MaturitySize": {1: "Small", 2: "Medium", 3: "Large", 4: "Extra large", 0: "Not sure"},
    "FurLength": {1: "Short", 2: "Medium", 3: "Long", 0: "Not sure"},
    "Vaccinated": {1: "Yes", 2: "No", 3: "Not sure"},
    "Dewormed": {1: "Yes", 2: "No", 3: "Not sure"},
    "Sterilized": {1: "Yes", 2: "No", 3: "Not sure"},
    "Health": {1: "Healthy", 2: "Minor injury", 3: "Serious injury", 0: "Not sure"},
    "Color1": {1: "Black", 2: "Brown", 3: "Golden", 4: "Yellow", 5: "Cream", 6: "Gray", 7: "White"},
}

DEFAULTS = {
    "Type": 1, "Name": "", "Age": 12, "Breed1": 307, "Breed2": 0, "Gender": 1, "Color1": 2,
    "MaturitySize": 2, "FurLength": 1, "Vaccinated": 3, "Dewormed": 3, "Sterilized": 3,
    "Health": 1, "Quantity": 1, "Fee": 0, "State": 41326, "VideoAmt": 0, "PhotoAmt": 1,
    "Description": "",
}

# Three ready-made made-up pets for the demo buttons (not real listings)
DEMO_PETS = {
    "Puppy with photos": {**DEFAULTS, "Name": "Milo", "Age": 3, "PhotoAmt": 4, "Vaccinated": 2,
                          "Dewormed": 2, "Sterilized": 2,
                          "Description": "Playful, friendly puppy who loves people and gets on with other dogs."},
    "Young cat": {**DEFAULTS, "Type": 2, "Name": "Luna", "Breed1": 266, "Age": 8, "Gender": 2,
                  "Color1": 7, "PhotoAmt": 2, "Vaccinated": 1, "Dewormed": 1, "Sterilized": 2,
                  "Description": "Calm, gentle cat who likes quiet corners and soft blankets."},
    "Older dog, no photo": {**DEFAULTS, "Name": "Bobby", "Age": 72, "Gender": 1, "Color1": 1,
                            "MaturitySize": 3, "PhotoAmt": 0, "Vaccinated": 1, "Dewormed": 1,
                            "Sterilized": 1,
                            "Description": "Loyal, quiet senior dog, house trained and good on a lead."},
}

TIER_ACTIONS = {
    "Fast Mover": [
        "Post the adoption post today, while interest is high.",
        "Reply to adopter messages quickly and keep the listing up to date.",
    ],
    "Boost Candidate": [
        "Improve the listing: clear photos and a short, warm description.",
        "Share the post in local groups and ask volunteers to reshare it.",
    ],
    "Sponsor Me": [
        "Use the sponsorship post and poster to ask supporters for a monthly sponsorship.",
        "Feature this pet more often in your posts and at adoption events.",
    ],
}

POSTER_HEADLINE = {"Fast Mover": "Ready for a home", "Boost Candidate": "Help me get noticed",
                   "Sponsor Me": "Sponsor me"}
POSTER_COLOUR = {"Fast Mover": (76, 159, 112), "Boost Candidate": (224, 160, 48),
                 "Sponsor Me": (208, 87, 60)}

CONTACT_PATTERN = re.compile(r"\S+@\S+|\+?\d[\d\s().-]{6,}\d")


# ---------- loading ----------

def load(model_path: Path = MODEL_PATH, meta_path: Path = META_PATH):
    """Load the frozen model bundle and its settings."""
    global _TEXT_MODEL
    models = joblib.load(model_path)
    meta = json.loads(Path(meta_path).read_text())
    _TEXT_MODEL = models.get("text_model")
    return models, meta


# ---------- inputs ----------

def check_inputs(pet: dict, meta: dict):
    """Fill gaps, keep numbers in the usual range and warn the shelter about anything changed."""
    clean, warnings = dict(DEFAULTS), []
    for key in DEFAULTS:
        if key in pet and pet[key] is not None and pet[key] != "":
            clean[key] = pet[key]
    for key in ("Name", "Description"):
        clean[key] = str(clean[key] or "")
    limit = meta.get("max_text_chars", MAX_DESCRIPTION_CHARS)
    if len(clean["Description"]) > limit:
        clean["Description"] = clean["Description"][:limit]
        warnings.append(f"The description was shortened to {limit} characters.")
    for key, (low, high) in meta["input_limits"].items():
        try:
            value = float(clean[key])
        except (TypeError, ValueError):
            warnings.append(f"{key} was not a number, so the usual value {DEFAULTS[key]} is used.")
            value = DEFAULTS[key]
        if not low <= value <= high:
            new = min(max(value, low), high)
            warnings.append(f"{key} {value:g} is outside the usual range {low} to {high}, "
                            f"please check it (the estimate uses {new:g}).")
            value = new
        clean[key] = int(round(value))
    for key in ("Type", "Gender", "Color1", "MaturitySize", "FurLength", "Vaccinated", "Dewormed",
                "Sterilized", "Health", "State", "Breed1", "Breed2"):
        try:
            clean[key] = int(clean[key])
        except (TypeError, ValueError):
            warnings.append(f"{key} was not understood, so the usual value is used.")
            clean[key] = DEFAULTS[key]
    if clean["State"] not in meta["categories"]["State"]:
        warnings.append("This state was not in the past listings, so the estimate treats it as unknown.")
    return clean, warnings


_TEXT_MODEL = None  # set by load(); the description-wording model of the v4 bundle


def _nonlatin_share(text: str) -> float:
    return sum(ord(ch) > 0x24F for ch in text) / len(text) if text else 0.0


def featurize(pets: pd.DataFrame, meta: dict | None = None, text_model=None) -> pd.DataFrame:
    """The same derived features the model was trained with."""
    limit = (meta or {}).get("max_text_chars")
    text = pets["Description"].fillna("").astype(str)
    if limit:
        text = text.str.slice(0, limit)
    out = pets.assign(
        mixed_breed=((pets["Breed2"] > 0) | (pets["Breed1"] == 307)).astype(int),
        is_free=(pets["Fee"] == 0).astype(int),
        has_name=(pets["Name"].fillna("").astype(str).str.len() > 2).astype(int),
        desc_words=text.str.split().str.len(),
    )
    features = (meta or {}).get("features", [])
    if "desc_chars" in features:
        out["desc_chars"] = text.str.len()
    if "nonlatin_share" in features:
        out["nonlatin_share"] = text.map(_nonlatin_share)
    if "need_flag" in features:
        out["need_flag"] = text.str.lower().str.contains(meta["flag_words"], regex=True).astype(int)
    if "text_score" in features:
        model = text_model if text_model is not None else _TEXT_MODEL
        out["text_score"] = model.predict_proba(text)[:, 1]
    return out


def to_frame(pets: list[dict], meta: dict, text_model=None) -> pd.DataFrame:
    """Model input table with the exact columns and categories used in training."""
    raw = featurize(pd.DataFrame(pets), meta, text_model)
    raw["Breed1_grp"] = raw["Breed1"].where(raw["Breed1"].isin(meta["common_breeds"]), -1)
    cat_types = {c: pd.CategoricalDtype(meta["categories"][c]) for c in meta["categorical"]}
    return raw[meta["features"]].astype(cat_types)


# ---------- prediction ----------

def predict_slow(X: pd.DataFrame, models: dict, meta: dict) -> np.ndarray:
    """Estimated chance of slow adoption: the average of the blend's parts."""
    onehot = pd.get_dummies(X, columns=meta["categorical"], dtype=float).reindex(
        columns=meta["onehot_columns"], fill_value=0.0)
    parts = []
    for name, spec in meta["components"].items():
        data = onehot if spec["table"] == "onehot" else X
        parts.append(models["fitted"][name].predict_proba(data)[:, spec["slow_classes"]].sum(1))
    p = np.mean(parts, axis=0)
    if meta["calibration"] == "sigmoid":
        logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
        p = models["calibrators"]["sigmoid"].predict_proba(logit)[:, 1]
    elif meta["calibration"] == "isotonic":
        p = models["calibrators"]["isotonic"].predict(p)
    return p


def cutoffs(meta: dict, pet_type: int | None = None) -> tuple[float, float]:
    """Tier cut-offs; v4 models may use a lower Sponsor Me cut-off for cats (chosen on development data)."""
    low, high = meta["tier_cutoffs"]
    if pet_type == 2 and meta.get("cat_sponsor_cutoff") is not None:
        high = meta["cat_sponsor_cutoff"]
    return low, high


def tier_of(p: float, meta: dict, pet_type: int | None = None) -> str:
    low, high = cutoffs(meta, pet_type)
    return meta["tiers"][0] if p < low else meta["tiers"][1] if p < high else meta["tiers"][2]


def near_boundary(p: float, meta: dict, pet_type: int | None = None) -> bool:
    return any(abs(p - c) < meta["near_boundary_band"] for c in cutoffs(meta, pet_type))


TEXT_KEY = "description wording"


def reason_contribs(row: np.ndarray, meta: dict) -> pd.Series:
    """Contributions per reason. Text parts (v4) are added up into one reason, 'description wording'."""
    contrib = pd.Series(row, index=meta["features"])
    parts = [f for f in meta.get("text_parts", []) if f in contrib.index]
    allowed = [f for f in meta["features"] if f not in parts and meta["reason_groups"].get(f) != "can change"]
    out = contrib[allowed]
    if parts:
        out = pd.concat([out, pd.Series({TEXT_KEY: contrib[parts].sum()})])
    return out


def value_text(feature: str, pet: dict, names: dict) -> str:
    """Show the pet's own value next to a factor, in plain words."""
    if feature == "Age":
        return age_words(pet["Age"])
    if feature == "Breed1_grp":
        return names.get("breeds", {}).get(str(pet["Breed1"]), "this breed")
    if feature == "State":
        return names.get("states", {}).get(str(pet["State"]), "this state")
    if feature == "Quantity":
        return f"{pet['Quantity']} in the listing"
    if feature in CHOICES:
        return CHOICES[feature].get(pet[feature], "not sure")
    if feature == "mixed_breed":
        return "mixed breed" if (pet["Breed2"] > 0 or pet["Breed1"] == 307) else "pure breed"
    return str(pet.get(feature, ""))


def top_factors(X: pd.DataFrame, pet: dict, models: dict, meta: dict, k: int = 3) -> list[str]:
    """Top factors influencing this estimate, from fixed facts and care info only."""
    contrib = reason_contribs(models["explainer"].predict(X, pred_contrib=True)[0, :-1], meta)
    chosen = contrib.abs().sort_values(ascending=False).index[:k]
    return [reason_text(f, contrib[f], pet, meta) + " the estimated wait" for f in chosen]


def reason_text(f: str, value: float, pet: dict, meta: dict) -> str:
    """'Age (6 years old) adds to' style text for one reason."""
    direction = "adds to" if value > 0 else "shortens"
    if f == TEXT_KEY:
        return f"Description wording ({'no description yet' if not pet.get('Description') else 'your text'}) {direction}"
    return f"{meta['reason_names'][f].capitalize()} ({value_text(f, pet, meta.get('names', {}))}) {direction}"


def assess(pet: dict, models: dict, meta: dict, sponsor: dict | None = None) -> dict:
    """Everything the result card needs for one pet."""
    clean, warnings = check_inputs(pet, meta)
    X = to_frame([clean], meta, models.get("text_model"))
    p = float(predict_slow(X, models, meta)[0])
    tier = tier_of(p, meta, clean["Type"])
    result = {
        "pet": clean, "warnings": warnings, "chance": p, "tier": tier,
        "tier_text": meta["tier_text"][tier], "near_boundary": near_boundary(p, meta, clean["Type"]),
        "factors": top_factors(X, clean, models, meta), "actions": list(TIER_ACTIONS[tier]),
        "photo_whatif": None, "photo_tips": meta["photo_tips"],
    }
    if clean["PhotoAmt"] == 0:
        p1 = float(predict_slow(to_frame([{**clean, "PhotoAmt": 1}], meta, models.get("text_model")), models, meta)[0])
        result["photo_whatif"] = {"with_one_photo": p1, "now": p,
                                  "text": meta["labels"]["photo_whatif"].format(
                                      p1=round(p1 * 100), p0=round(p * 100))
                                  + " Every other detail is kept the same."}
        result["actions"].insert(0, "Add one clear photo first.")
    result["sponsor"] = dict(sponsor or {})
    result["post"] = make_post(clean, tier, meta, sponsor)
    result["whatsapp"] = whatsapp_link(result["post"])
    return result


# ---------- posts ----------

def age_text(months: int) -> str:
    months = int(months)
    return f"{months // 12}-year" if months >= 12 else f"{max(months, 1)}-month"


def age_words(months: int) -> str:
    """'6 years old', '1 year old', '3 months old' for the factor list."""
    months = int(months)
    n, unit = (months // 12, "year") if months >= 12 else (max(months, 1), "month")
    return f"{n} {unit}{'s' if n != 1 else ''} old"


def scrub(text: str, limit_words: int = 30) -> str:
    """Remove phone numbers and email addresses before text goes into a public post."""
    words = CONTACT_PATTERN.sub("[contact removed]", str(text)).split()[:limit_words]
    return " ".join(words) or "Friendly and ready for a loving home."


def kind_text(pet: dict) -> str:
    kind = CHOICES["Type"].get(pet["Type"], "pet").lower()
    return kind + (f" (one of {pet['Quantity']} in this listing)" if pet["Quantity"] > 1 else "")


def aged(months: int) -> str:
    """'a 6-year-old', 'an 8-month-old', 'an 11-year-old'."""
    text = age_text(months) + "-old"
    return ("an " if text.startswith(("8", "11", "18")) else "a ") + text


def clean_link(link: str) -> str:
    """Keep only a plain https link the shelter typed itself; anything else is left out."""
    link = str(link or "").strip()
    return link if re.fullmatch(r"https://[^\s<>\"]{4,200}", link) else ""


def sponsor_parts(pet: dict, tier: str, sponsor: dict | None) -> tuple[str, str]:
    """The fundraising ask (a monthly amount the shelter sets) and the shelter's own link line."""
    sponsor = sponsor or {}
    name = str(pet["Name"]).strip() or "this pet"
    shelter = str(sponsor.get("shelter") or "").strip()[:60] or "our shelter"
    amount = int(sponsor.get("amount") or 0)
    lines = []
    if tier == "Sponsor Me" and amount > 0:
        lines.append(f"Sponsor {name} for RM {amount} a month to help {shelter} cover food and vet care.")
    elif tier == "Sponsor Me":
        lines.append(f"Sponsor {name} with a monthly gift to help {shelter} cover food and vet care.")
    link = clean_link(sponsor.get("link"))
    link_line = (("Sponsor or donate here: " if tier == "Sponsor Me" else "Adopt or donate here: ") + link) if link else ""
    return " ".join(lines), link_line


def sponsor_line(pet: dict, tier: str, sponsor: dict | None) -> str:
    return " ".join(part for part in sponsor_parts(pet, tier, sponsor) if part)


def make_post(pet: dict, tier: str, meta: dict, sponsor: dict | None = None) -> str:
    name = str(pet["Name"]).strip() or "[pet name]"
    template = meta["post_templates"][tier].replace("a {age} old", "{a_age}").replace("{age} old", "{age}-old")
    body = template.format(name=name, kind=kind_text(pet), a_age=aged(pet["Age"]),
                           age=age_text(pet["Age"]), about=scrub(pet["Description"]))
    ask = sponsor_line(pet, tier, sponsor)
    return body + ("\n" + ask if ask else "") + "\n" + meta["post_footer"]


def whatsapp_link(text: str) -> str:
    """Opens WhatsApp with the draft filled in. It never sends anything by itself."""
    return "https://wa.me/?text=" + urllib.parse.quote(text[:1500])


# ---------- poster ----------

def _font(size: int, bold: bool = False):
    from PIL import ImageFont
    path = BOLD_FONT_PATH if bold else FONT_PATH
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default()


def _wrap(draw, text: str, font, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        trial = (line + " " + word).strip()
        if draw.textlength(trial, font=font) <= width:
            line = trial
        else:
            lines.append(line)
            line = word
    return lines + [line] if line else lines


def _paw(draw, cx: int, cy: int, r: int, colour):
    draw.ellipse([cx - r, cy - int(r * 0.6), cx + r, cy + int(r * 1.1)], fill=colour)
    for dx, dy in ((-1.1, -1.25), (-0.4, -1.75), (0.4, -1.75), (1.1, -1.25)):
        tx, ty = cx + int(dx * r), cy + int(dy * r)
        draw.ellipse([tx - int(r * 0.38), ty - int(r * 0.45), tx + int(r * 0.38), ty + int(r * 0.45)],
                     fill=colour)


def make_poster(result: dict, photo_bytes: bytes | None = None) -> bytes:
    """A 1080x1350 PNG poster. A shelter photo is used only in memory, and its metadata is dropped."""
    from PIL import Image, ImageDraw, ImageOps
    pet, tier = result["pet"], result["tier"]
    colour = POSTER_COLOUR[tier]
    img = Image.new("RGB", (1080, 1350), (250, 247, 242))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 1080, 170], fill=colour)
    draw.text((60, 45), POSTER_HEADLINE[tier], font=_font(76, bold=True), fill="white")
    box = (60, 200, 1020, 860)
    photo = None
    if photo_bytes and len(photo_bytes) <= MAX_PHOTO_BYTES:
        try:
            with Image.open(io.BytesIO(photo_bytes)) as raw:
                photo = ImageOps.exif_transpose(raw).convert("RGB")
            photo = Image.frombytes("RGB", photo.size, photo.tobytes())  # fresh copy, no metadata
        except Exception:
            photo = None
    if photo is not None:
        img.paste(ImageOps.fit(photo, (box[2] - box[0], box[3] - box[1])), box[:2])
    else:
        draw.rectangle(box, fill=(235, 229, 220))
        _paw(draw, 540, 560, 120, colour)
    name = str(pet["Name"]).strip() or "[pet name]"
    draw.text((60, 890), name, font=_font(72, bold=True), fill=(40, 40, 40))
    facts = [f"{age_text(pet['Age'])}-old {kind_text(pet)}"]
    facts += [f"{label}: {CHOICES[key].get(pet[key], 'not sure').lower()}"
              for key, label in (("Vaccinated", "Vaccinated"), ("Sterilized", "Sterilised"))]
    y = 980
    for fact in facts:
        draw.text((60, y), "• " + fact, font=_font(38), fill=(60, 60, 60))
        y += 50
    ask, link_line = sponsor_parts(pet, tier, result.get("sponsor"))
    for line in _wrap(draw, ask, _font(32, bold=True), 960)[:2]:
        draw.text((60, y + 10), line, font=_font(32, bold=True), fill=colour)
        y += 40
    if link_line:
        short = link_line.replace("https://", "")
        short = short if len(short) <= 60 else short[:57] + "..."
        draw.text((60, y + 10), short, font=_font(28), fill=(40, 40, 40))
        y += 36
    footer = "Draft: please check and approve before sharing. Use only your shelter's own official link."
    for line in _wrap(draw, footer, _font(26), 960):
        draw.text((60, y + 20), line, font=_font(26), fill=(110, 110, 110))
        y += 32
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


# ---------- impact and cost ----------

def impact(pets_per_month: int, sponsor_share: float, response_rate: float, amount: float,
           minutes_saved_per_post: float, meta: dict) -> dict:
    """Illustrative only. One part comes from the validated test, the rest from the shelter's own assumptions."""
    sponsor_pets = pets_per_month * sponsor_share
    slow_share = meta["test_slow_share_per_tier"]["Sponsor Me"]
    return {
        "posts_ready": pets_per_month,
        "sponsor_me_pets": sponsor_pets,
        "likely_hard_to_place": sponsor_pets * slow_share,
        "validated_note": (f"Measured once on a held-out test of past PetFinder.my listings from rescuers the "
                           f"model never saw: {round(slow_share * 100)}% of pets placed in Sponsor Me waited "
                           "31+ days or were not adopted. Everything below is a scenario, not a result."),
        "staff_hours_saved": pets_per_month * minutes_saved_per_post / 60,
        "scenario_funds": sponsor_pets * response_rate * amount,
    }


COST_TABLE = [
    ("Paid AI services (APIs)", "None. The model runs inside the app."),
    ("Hosting", "Streamlit Community Cloud free tier (it may sleep after long idle time; the first visit then wakes it)."),
    ("Model size", "8.7 MB file, loaded once and shared by all visitors."),
    ("Speed and cost per 1,000 checks", "About 0.2 s per check on the live app (measured Dec 2026). USD 0 in API or model fees and USD 0 hosting on the free tier."),
]
