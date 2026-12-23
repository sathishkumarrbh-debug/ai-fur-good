"""AI Fur Good: a free helper for shelters. Run with: streamlit run app.py"""
import html
import io
import math
import time
from pathlib import Path

import pandas as pd
import streamlit as st

import petcore as pc
import shelter as sh

HERE = Path(__file__).parent
LOGO_SVG = (HERE / "assets" / "logo.svg").read_text(encoding="utf-8")
FAVICON = HERE / "assets" / "favicon.png"

st.set_page_config(page_title="AI Fur Good: shelter helper",
                   page_icon=str(FAVICON) if FAVICON.exists() else "🐾", layout="wide")

TEAL, ORANGE = "#0F5257", "#E8743B"
TIER_STYLE = {  # accent colour (border, gauge), light background, dark text colour, next step
    "Fast Mover": ("#2E7D4F", "#E7F4EC", "#1D5636", "Next: share the adoption post below."),
    "Boost Candidate": ("#C98A1E", "#FBF1DC", "#7A4E08", "Next: add a clear photo, then share the adoption post below."),
    "Sponsor Me": ("#D9622B", "#FCE8DC", "#9C3D12", "Next: share the sponsorship post or poster below."),
}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Pacifico&family=Lilita+One&display=swap');
.afg-display, .afg-card .tier, h1, h2, h3 {{font-family: 'Lilita One', 'Trebuchet MS', 'Segoe UI', sans-serif !important; font-weight: 400 !important; letter-spacing: 0.3px;}}
.afg-header .name {{font-family: 'Pacifico', 'Brush Script MT', cursive !important;}}
.block-container {{padding-top: 3.6rem; padding-bottom: 3rem; max-width: 1200px;}}
h1, h2, h3 {{color: {TEAL};}}
.afg-header {{display: flex; gap: 16px; align-items: center; background: {TEAL}; color: #fff;
  border-radius: 18px; padding: 14px 20px; margin-bottom: 10px;}}
.afg-header svg {{width: 64px; height: 64px; flex: 0 0 64px;}}
.afg-header .name {{font-size: 2.3rem; font-weight: 400; line-height: 1.25; color: #fff;}}
.afg-header .name span {{color: #F6A86F;}}
.afg-header .tag {{font-size: 0.98rem; opacity: 0.92; margin-top: 4px;}}
.afg-badges {{margin-top: 8px; display: flex; flex-wrap: wrap; gap: 6px;}}
.afg-badge {{background: rgba(255,255,255,0.15); border: 1px solid rgba(255,255,255,0.35);
  border-radius: 999px; padding: 2px 10px; font-size: 0.8rem; color: #fff;}}
.afg-card {{border-radius: 18px; padding: 16px 18px; border: 2px solid; margin: 4px 0 12px 0;}}
.afg-card .tier {{font-size: 1.9rem; font-weight: 400; margin: 0; line-height: 1.1;}}
.afg-card .meaning {{font-size: 1rem; margin: 6px 0 8px 0; color: #1F2A2E;}}
.afg-card .next {{font-weight: 700; font-size: 1rem; text-decoration: none; display: inline-block; margin-top: 2px;}}
.afg-card .row {{display: flex; gap: 14px; align-items: center; flex-wrap: wrap;}}
.afg-card .gauge {{flex: 0 0 190px;}}
.afg-card .words {{flex: 1 1 200px; min-width: 180px;}}
.afg-card .chance {{font-size: 0.95rem; color: #1F2A2E;}}
.afg-placeholder {{border: 2px dashed #E3C9B5; border-radius: 18px; padding: 22px; color: #5b6b70;}}
div.stButton > button, div.stFormSubmitButton > button, div.stDownloadButton > button, a[data-testid="stBaseLinkButton-secondary"] {{
  border-radius: 999px; min-height: 2.8rem; font-weight: 600;}}
div.stFormSubmitButton > button {{font-size: 1.05rem;}}
button:focus-visible, a:focus-visible {{outline: 3px solid {TEAL} !important; outline-offset: 2px; box-shadow: 0 0 0 6px #FFF8F1 !important;}}
.afg-jump {{display: none;}}
.afg-dgrid {{display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 10px; margin: 6px 0 10px;}}
.afg-dcard {{border: 2px solid; border-radius: 14px; padding: 10px 12px; background: #fff; font-size: 0.92rem;}}
.afg-dcard .top {{display: flex; justify-content: space-between; align-items: baseline; gap: 8px;}}
.afg-dcard .nm {{font-weight: 700; font-size: 1.05rem;}}
.afg-dcard .pct {{font-family: 'Lilita One', sans-serif; font-size: 1.3rem;}}
.afg-dcard .badge {{display: inline-block; border-radius: 999px; padding: 1px 9px; font-size: 0.78rem; font-weight: 700; margin: 2px 0 4px;}}
.afg-dcard .why {{color: #3d4a4f;}}
.afg-dcard .act {{color: #1F2A2E; margin-top: 3px;}}
.afg-bar {{height: 10px; border-radius: 999px; background: #E6DCD3; overflow: hidden; margin: 6px 0 3px;}}
.afg-bar span {{display: block; height: 100%; background: #2E7D4F;}}
@media (max-width: 640px) {{
  .afg-jump {{display: block; text-align: center; font-weight: 700; margin: 4px 0 8px; color: {TEAL};}}
  .afg-header {{padding: 12px 14px; gap: 12px;}}
  .afg-header svg {{width: 40px; height: 40px; flex-basis: 40px;}}
  .afg-header .name {{font-size: 1.6rem;}}
  .afg-header .tag {{font-size: 0.85rem; line-height: 1.3;}}
  .afg-badges {{margin-top: 6px;}}
  .block-container {{padding-left: 0.8rem; padding-right: 0.8rem;}}
}}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return pc.load()


models, meta = load_model()
names = meta.get("names", {})
breed_names = {int(k): v for k, v in names.get("breeds", {}).items()}
state_names = {int(k): v for k, v in names.get("states", {}).items()}

FIELD_KEYS = list(pc.DEFAULTS)


def fill_fields(pet: dict):
    """Put a pet's values straight into the form widgets' state, so an example button really refills the form."""
    for key in FIELD_KEYS:
        st.session_state["f_" + key] = pet[key] if isinstance(pet[key], str) else int(pet[key])


def run_check(pet: dict):
    started = time.perf_counter()
    st.session_state["result"] = pc.assess(pet, models, meta)
    st.session_state["check_ms"] = (time.perf_counter() - started) * 1000


if "pet" not in st.session_state:
    st.session_state["pet"] = dict(pc.DEMO_PETS["Puppy with photos"])
if "f_Type" not in st.session_state:
    fill_fields(st.session_state["pet"])
if "result" not in st.session_state and not st.session_state.get("blank"):  # first visit: show a made-up example's result straight away
    run_check(st.session_state["pet"])
    st.session_state["example"] = "Puppy with photos"


def set_demo(name: str):
    """An example button fills the form and shows its result straight away."""
    st.session_state["pet"] = dict(pc.DEMO_PETS[name])
    fill_fields(st.session_state["pet"])
    run_check(st.session_state["pet"])
    st.session_state["example"] = name


def start_blank():
    """Clear the example so it can't be mistaken for the user's own pet."""
    blank = dict(pc.DEFAULTS)
    st.session_state["pet"] = blank
    fill_fields(blank)
    st.session_state.pop("result", None)
    st.session_state.pop("example", None)
    st.session_state["blank"] = True


def pick(label, key, options, help_text=None):
    codes = list(options)
    if st.session_state.get("f_" + key) not in codes:
        st.session_state["f_" + key] = codes[0]
    return st.selectbox(label, codes, format_func=lambda c: options[c], key="f_" + key, help=help_text)


HIDDEN_FIELDS = [("Vaccinated", "Vaccinated"), ("Dewormed", "Dewormed"), ("MaturitySize", "Size"),
                 ("FurLength", "Fur"), ("Color1", "Colour"), ("Health", "Health"), ("State", "State"),
                 ("Quantity", "Pets in listing"), ("Fee", "Fee RM"), ("VideoAmt", "Videos")]


def assumed_line() -> str:
    """Show which values the hidden fields hold, so nobody is surprised by a default."""
    parts = []
    for key, label in HIDDEN_FIELDS:
        value = st.session_state.get("f_" + key)
        if key in pc.CHOICES:
            value = pc.CHOICES[key].get(value, value)
        elif key == "State":
            value = state_names.get(value, value)
        parts.append(f"{label}: {value}")
    return "Values used now (change any below): " + ", ".join(parts) + "."


def gauge_svg(p: float, colour: str) -> str:
    """Half-circle gauge for the chance of a slow adoption, with the two tier cut-offs marked."""
    def point(f, r=78):
        a = math.pi * (1 - f)
        return 100 + r * math.cos(a), 100 - r * math.sin(a)
    x, y = point(max(0.001, min(p, 0.999)))
    ticks = ""
    for cut in meta["tier_cutoffs"]:
        (x1, y1), (x2, y2) = point(cut, 66), point(cut, 90)
        ticks += f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#ffffff" stroke-width="3"/>'
    return (f'<svg viewBox="0 0 200 108" width="190" role="img" aria-label="Gauge: {round(p * 100)}%">'
            f'<path d="M22 100 A78 78 0 0 1 178 100" fill="none" stroke="#E6DCD3" stroke-width="18" stroke-linecap="round"/>'
            f'<path d="M22 100 A78 78 0 0 1 {x:.1f} {y:.1f}" fill="none" stroke="{colour}" stroke-width="18" stroke-linecap="round"/>'
            f'{ticks}<text x="100" y="96" text-anchor="middle" font-size="38" font-weight="800" fill="#1F2A2E">{round(p * 100)}%</text>'
            '</svg>')


def result_card(result: dict) -> str:
    colour, background, text_colour, next_step = TIER_STYLE[result["tier"]]
    if result["tier"] == "Boost Candidate" and result["pet"]["PhotoAmt"] > 0:
        next_step = "Next: share the adoption post below. The photo tips can help too."
    pct = round(result["chance"] * 100)
    return (f'<div class="afg-card" style="border-color:{colour}; background:{background};">'
            f'<div class="row"><div class="gauge">{gauge_svg(result["chance"], colour)}</div>'
            f'<div class="words"><p class="tier" style="color:{text_colour};">{result["tier"]}</p>'
            f'<div class="chance">Estimated chance of waiting 31+ days or not being adopted: <b>about {pct}%</b>. '
            f'A past pattern, not a promise.</div>'
            f'</div></div><div class="meaning">{result["tier_text"]}</div>'
            f'<a class="next" href="#share-it" style="color:{text_colour};">{next_step} &#8595;</a></div>')


# ---------- header ----------
st.markdown(f"""
<div class="afg-header">{LOGO_SVG}
  <div><div class="name">AI Fur <span>Good</span></div>
  <div class="tag">Find shelter pets that may wait longer for a home, and get a ready post and poster to find them
  an adopter or a sponsor.</div>
  <div class="afg-badges"><span class="afg-badge">Free</span><span class="afg-badge">No paid AI</span>
  <span class="afg-badge">Open source</span></div></div>
</div>
""", unsafe_allow_html=True)
st.caption("Estimates come from past PetFinder.my listings and are not promises. Not affiliated with PetFinder.my.")

tab_check, tab_dash, tab_impact, tab_about = st.tabs(["Check a pet", "Dashboard", "Impact", "About"])

with tab_check:
    left, right = st.columns([5, 6], gap="large")
    with left:
        st.caption("Try a made-up example (it checks straight away), or start with a blank form for your own pet:")
        with st.container(horizontal=True, gap="small"):
            for demo_name in pc.DEMO_PETS:
                st.button(demo_name, on_click=set_demo, args=(demo_name,), width="content")
            st.button("Start my own pet", on_click=start_blank, width="content", icon=":material/edit:")

        pet = st.session_state["pet"]
        with st.form("pet_form", border=True):
            a1, a2 = st.columns(2)
            with a1:
                type_ = pick("Dog or cat", "Type", pc.CHOICES["Type"])
                name = st.text_input("Name", max_chars=40, key="f_Name")
            with a2:
                gender = pick("Gender", "Gender", pc.CHOICES["Gender"])
                age = st.number_input("Age in months (12 = 1 year)", 0, 255, key="f_Age")
            breed_options = {**{b: breed_names.get(b, f"Breed {b}") for b in meta["common_breeds"]},
                             0: "Other or not sure"}
            breed = pick("Main breed", "Breed1", breed_options)
            b1, b2 = st.columns(2)
            with b1:
                photos = st.number_input("Number of photos", 0, 30, key="f_PhotoAmt")
            with b2:
                ster = pick("Sterilised", "Sterilized", pc.CHOICES["Sterilized"])
            desc = st.text_area("Short description (no phone numbers or addresses please)",
                                max_chars=meta.get("max_text_chars", pc.MAX_DESCRIPTION_CHARS), key="f_Description", height=90,
                                help="A few clear sentences about personality and needs help. Longer is not automatically better.")
            with st.expander("More details (optional: 11 more fields with sensible values already filled in)"):
                st.caption(assumed_line())
                d1, d2 = st.columns(2)
                with d1:
                    vacc = pick("Vaccinated", "Vaccinated", pc.CHOICES["Vaccinated"])
                    dew = pick("Dewormed", "Dewormed", pc.CHOICES["Dewormed"])
                    size = pick("Adult size", "MaturitySize", pc.CHOICES["MaturitySize"])
                    fur = pick("Fur length", "FurLength", pc.CHOICES["FurLength"])
                    colour = pick("Main colour", "Color1", pc.CHOICES["Color1"])
                with d2:
                    health = pick("Health", "Health", pc.CHOICES["Health"])
                    state_options = state_names or {pet["State"]: str(pet["State"])}
                    state = pick("State", "State", state_options)
                    qty = st.number_input("Pets in this listing", 1, 20, key="f_Quantity")
                    fee = st.number_input("Adoption fee (RM)", 0, 3000, key="f_Fee")
                    videos = st.number_input("Number of videos", 0, 8, key="f_VideoAmt")
            submitted = st.form_submit_button("Check this pet", type="primary", width="stretch")
        st.markdown('<a class="afg-jump" href="#afg-result">See the result &#8595;</a>', unsafe_allow_html=True)

        if submitted:
            form_pet = {"Type": type_, "Name": name, "Age": age, "Breed1": breed, "Breed2": 0, "Gender": gender,
                        "Color1": colour, "MaturitySize": size, "FurLength": fur, "Vaccinated": vacc,
                        "Dewormed": dew, "Sterilized": ster, "Health": health, "Quantity": qty, "Fee": fee,
                        "State": state, "VideoAmt": videos, "PhotoAmt": photos, "Description": desc}
            st.session_state["pet"] = form_pet
            st.session_state.pop("example", None)
            st.session_state["blank"] = False
            run_check(form_pet)

    with right:
        st.markdown('<div id="afg-result"></div>', unsafe_allow_html=True)
        result = st.session_state.get("result")
        if not result:
            st.markdown('<div class="afg-placeholder"><b>Your result appears here.</b><br>Tap an example above, '
                        'or fill in the form and press <b>Check this pet</b>.</div>', unsafe_allow_html=True)
        else:
            if st.session_state.get("example"):
                st.caption(f"Made-up example: {st.session_state['example']}")
            for warning in result["warnings"]:
                st.warning(warning)
            st.markdown(result_card(result), unsafe_allow_html=True)
            if result["near_boundary"]:
                st.info(meta["labels"]["near_boundary"])
            if result["photo_whatif"]:
                st.info(result["photo_whatif"]["text"])
            else:
                st.success(meta["labels"]["photo_ok"])
            st.markdown("**Why this estimate** (patterns the model learned, not proven causes)")
            for factor in result["factors"]:
                st.write("- " + factor)
            st.markdown("**What you can do**")
            for action in result["actions"]:
                st.write("- " + action)
            with st.expander("Photo tips"):
                for tip in result["photo_tips"]:
                    st.write("- " + tip)
            if st.session_state.get("check_ms"):
                st.caption(f"This check took {st.session_state['check_ms']:.0f} ms. Factor hints come from "
                           "the LightGBM half of the model.")

            st.subheader("Share it", anchor="share-it")
            with st.expander("Your shelter's details (added to the post and poster)"):
                shelter = st.text_input("Shelter name", max_chars=60, key="s_shelter")
                amount = st.number_input("Monthly sponsorship (RM)", 0, 5000, 50, step=10, key="s_amount")
                link = st.text_input("Your official donation or sponsor page (https://..., optional)",
                                     max_chars=200, key="s_link")
                if link and not pc.clean_link(link):
                    st.warning("Only a plain https:// link is added to the post, so this one was left out.")
            shelter = st.session_state.get("s_shelter", "")
            amount = st.session_state.get("s_amount", 50)
            link = st.session_state.get("s_link", "")
            result["sponsor"] = {"shelter": shelter, "amount": amount, "link": link}
            post_tab, poster_tab = st.tabs(["Post", "Poster"])
            with post_tab:
                post = pc.make_post(result["pet"], result["tier"], meta, result["sponsor"])
                st.caption("Check it, then use the copy icon at the top right of the box.")
                st.code(post, language=None, wrap_lines=True)
                st.link_button("Open in WhatsApp (you still press send)", pc.whatsapp_link(post),
                               width="stretch")
                if result["tier"] == "Sponsor Me" and st.button("Demo: pledge this sponsorship (no real payment)",
                                                               key="pledge", width="stretch"):
                    st.session_state["pledges"] = st.session_state.get("pledges", 0) + 1
                    st.session_state["pledged_rm"] = st.session_state.get("pledged_rm", 0) + int(amount)
                if st.session_state.get("pledges"):
                    st.caption(f"Demo pledges in this session: {st.session_state['pledges']} "
                               f"(RM {st.session_state['pledged_rm']} a month). Simulated only: no money moves "
                               "and nothing is saved. A shelter would link its own payment page here.")
            with poster_tab:
                photo = st.file_uploader("Optional: a photo for the poster (used only to draw it, not saved)",
                                         type=["jpg", "jpeg", "png"])
                photo_bytes = photo.getvalue() if photo is not None else None
                if photo_bytes and len(photo_bytes) > pc.MAX_PHOTO_BYTES:
                    st.warning("That photo is over 5 MB, so the poster uses the paw drawing instead.")
                    photo_bytes = None
                poster = pc.make_poster(result, photo_bytes)
                st.image(poster, caption="Poster preview", width=340)
                st.download_button("Download poster (PNG)", poster, file_name="poster.png", mime="image/png",
                                   width="stretch")

def editor_columns(df: pd.DataFrame) -> dict:
    """Friendly column titles; number and choice editors only where the column's values fit them."""
    titles = {"name": "Name", "dog_or_cat": "Dog or cat", "age_months": "Age (months)", "gender": "Gender",
              "main_breed": "Main breed", "photos": "Photos", "sterilised": "Sterilised",
              "description": "Description", "monthly_goal_rm": "Goal (RM/month)",
              "raised_rm": "Raised (RM/month)"}
    choices = {"dog_or_cat": ["Dog", "Cat"], "gender": ["Male", "Female", "Mixed (group)"],
               "sterilised": ["Yes", "No", "Not sure"]}
    config = {}
    for col in df.columns:
        title = titles.get(col, col)
        values = set(df[col].dropna().astype(str))
        if col in choices and values <= set(choices[col]):
            config[col] = st.column_config.SelectboxColumn(title, options=choices[col])
        elif pd.api.types.is_numeric_dtype(df[col]):
            config[col] = st.column_config.NumberColumn(title, min_value=0, step=1)
        else:
            config[col] = st.column_config.TextColumn(title)
    return config


def dash_card(r, money: bool = False) -> str:
    colour, background, text_colour, _ = TIER_STYLE[r["tier"]]
    pet = r["pet"]
    name = html.escape(pet["Name"] or "Unnamed pet")
    kind = pc.CHOICES["Type"].get(pet["Type"], "Pet")
    top = (f'<div class="top"><span class="nm">{name}</span>'
           f'<span class="pct" style="color:{text_colour};">{round(r["chance"] * 100)}%</span></div>'
           f'<div>{kind}, {html.escape(pc.age_words(pet["Age"]))}</div>'
           f'<span class="badge" style="background:{background}; color:{text_colour};">{r["tier"]}</span>')
    if money:
        goal, raised = int(r["monthly_goal_rm"]), int(r["raised_rm"])
        share = 0 if goal <= 0 else min(raised / goal, 1)
        body = (f'<div class="afg-bar"><span style="width:{share * 100:.0f}%;"></span></div>'
                f'<div>RM {raised} of RM {goal} a month ({share * 100:.0f}%, entered by the shelter)</div>'
                f'<div class="act">Still needed: <b>RM {max(goal - raised, 0)}</b> a month</div>')
    else:
        body = (f'<div class="why">{html.escape(r["reason"])}</div>'
                f'<div class="act"><b>Next:</b> {html.escape(r["action"])}</div>')
    return f'<div class="afg-dcard" style="border-color:{colour};">{top}{body}</div>'


def read_csv_upload(data: bytes):
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(data), dtype=str, encoding=enc), ""
        except UnicodeDecodeError:
            continue
        except Exception:
            return None, "This file could not be read as a CSV. Please save it as CSV (comma separated) and try again."
    return None, "This file could not be read as a CSV."


with tab_dash:
    st.subheader("Shelter dashboard")
    st.caption("Check many pets at once and see who needs help first. Six made-up pets are filled in: change them, "
               "add rows, or upload your own CSV (up to 200 pets). Nothing is stored, and a page refresh clears "
               "the table, so use the download button at the bottom to keep your numbers.")
    if "d_table" not in st.session_state:
        st.session_state["d_table"] = sh.example_table()
        st.session_state["d_ver"] = 0
    with st.expander("Upload a CSV instead"):
        st.download_button("Download the CSV template", sh.template_csv(), file_name="ai_fur_good_template.csv",
                           mime="text/csv")
        st.caption("Needed columns: name, dog_or_cat, age_months. Every other column is optional and uses the "
                   "same values as the single-pet check when left empty.")
        upload = st.file_uploader("Your CSV file (up to 200 pets, 1 MB)", type=["csv"], key="d_csv")
        if upload is not None:
            sig = (upload.name, upload.size)
            if upload.size > 1_000_000:
                st.error("That file is over 1 MB. Please split it into smaller files.")
            elif st.session_state.get("d_sig") != sig:
                df, err = read_csv_upload(upload.getvalue())
                if err:
                    st.error(err)
                else:
                    st.session_state["d_table"] = df
                    st.session_state["d_ver"] += 1
                    st.session_state["d_sig"] = sig
    with st.container(horizontal=True, gap="small", vertical_alignment="bottom"):
        goal_all = st.number_input("Same monthly goal for every pet (RM)", 0, 5000, sh.DEFAULT_GOAL_RM, step=10,
                                   key="d_goal_all", width=220)
        if st.button("Apply to all pets", key="d_apply"):
            base = st.session_state.get("d_edited", st.session_state["d_table"]).copy()
            base["monthly_goal_rm"] = goal_all
            st.session_state["d_table"] = base
            st.session_state["d_ver"] += 1
        if st.button("Reset to the made-up pets", key="d_reset"):
            st.session_state["d_table"] = sh.example_table()
            st.session_state["d_ver"] += 1
            st.session_state.pop("d_sig", None)
    edited = st.data_editor(
        st.session_state["d_table"], num_rows="dynamic", width="stretch", hide_index=True,
        key=f"d_editor_{st.session_state['d_ver']}",
        column_config=editor_columns(st.session_state["d_table"]))
    st.caption("Swipe the table sideways to see every column. On a phone, editing is easier on a computer "
               "or by uploading a CSV. Everything below updates as soon as the table changes.")
    st.session_state["d_edited"] = edited
    pets, money, problems, fatal = sh.read_table(edited, meta)
    if fatal:
        st.error(fatal)
    else:
        started = time.perf_counter()
        ranked = sh.assess_many(pets, models, meta)
        ranked["monthly_goal_rm"] = [m["monthly_goal_rm"] for m in money]
        ranked["raised_rm"] = [m["raised_rm"] for m in money]
        ranked = ranked.sort_values("chance", ascending=False, kind="stable").reset_index(drop=True)
        took = (time.perf_counter() - started) * 1000
        notes = problems + [f"{r['pet']['Name'] or 'Row ' + str(r['row'])}: {w}"
                            for _, r in ranked.iterrows() for w in r["warnings"]]
        if notes:
            with st.expander(f"{len(notes)} value(s) were adjusted, please check"):
                for note in notes[:50]:
                    st.write("- " + note)
        tot = sh.totals(ranked)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Pets checked", tot["pets"])
        m2.metric("Need a sponsor", tot["sponsor_pets"])
        m3.metric("Monthly goal", f"RM {tot['goal']}")
        m4.metric("Still needed", f"RM {tot['gap']}")
        st.caption(f"Scored {tot['pets']} pets in {took:.0f} ms with the same model as the single-pet check. "
                   "Goal and still needed count Sponsor Me pets only and cover the whole table, not the filter below. "
                   "Raised amounts are typed by the shelter and not checked by the app. The app takes no payments.")

        st.subheader("Who needs help first")
        f1, f2 = st.columns([3, 2])
        with f1:
            show = st.pills("Show", ["All", "Sponsor Me", "Boost Candidate", "Fast Mover"], default="All",
                            key="d_show") or "All"
        with f2:
            order = st.selectbox("Sort by", ["Highest chance of a long wait", "Oldest first", "Youngest first"],
                                 key="d_sort")
        view = ranked if show == "All" else ranked[ranked["tier"] == show]
        if order != "Highest chance of a long wait":
            ages = view["pet"].map(lambda p: p["Age"])
            view = view.iloc[ages.argsort(kind="stable")[::-1 if order == "Oldest first" else 1]]
        limit = len(view) if st.toggle("Show all pets", key="d_all", value=len(view) <= 12) else 12
        if view.empty:
            st.info("No pets in this group.")
        else:
            st.markdown('<div class="afg-dgrid">' + "".join(dash_card(r) for _, r in view.head(limit).iterrows())
                        + "</div>", unsafe_allow_html=True)
            if limit < len(view):
                st.caption(f"Showing {limit} of {len(view)} pets.")

        st.subheader("Sponsorship goals")
        sponsor_rows = ranked[ranked["tier"] == "Sponsor Me"]
        goal_order = st.radio("Order", ["Highest chance of a long wait", "Most RM still needed first"],
                              horizontal=True, key="d_goal_sort", label_visibility="collapsed")
        if goal_order == "Most RM still needed first" and not sponsor_rows.empty:
            still = (sponsor_rows["monthly_goal_rm"] - sponsor_rows["raised_rm"]).clip(lower=0)
            sponsor_rows = sponsor_rows.assign(_still=still.values).sort_values(
                ["_still", "chance"], ascending=[False, False], kind="stable")
        if sponsor_rows.empty:
            st.info("No pet is in the Sponsor Me group right now.")
        else:
            st.markdown('<div class="afg-dgrid">' + "".join(dash_card(r, money=True) for _, r in sponsor_rows.iterrows())
                        + "</div>", unsafe_allow_html=True)

        st.subheader("Download")
        with st.expander("Your shelter's details (added to the posts and posters)"):
            d_shelter = st.text_input("Shelter name", max_chars=60, key="d_shelter")
            d_link = st.text_input("Your official donation or sponsor page (https://..., optional)", max_chars=200,
                                   key="d_link")
            if d_link and not pc.clean_link(d_link):
                st.warning("Only a plain https:// link is added, so this one was left out.")
        shelter_info = {"shelter": st.session_state.get("d_shelter", ""), "link": st.session_state.get("d_link", "")}
        k1, k2 = st.columns(2)
        with k1:
            st.download_button("Ranked list (CSV)", sh.ranked_csv(ranked, meta), file_name="ranked_pets.csv",
                               mime="text/csv", width="stretch")
            st.download_button("Your table, to keep your numbers (CSV)",
                               edited.to_csv(index=False).encode("utf-8"), file_name="my_pets.csv",
                               mime="text/csv", width="stretch")
        with k2:
            st.download_button("Sponsorship posts for all Sponsor Me pets (TXT)",
                               sh.all_posts(ranked, meta, shelter_info) or "No Sponsor Me pets.",
                               file_name="sponsorship_posts.txt", mime="text/plain", width="stretch",
                               disabled=sponsor_rows.empty)
            n_posters = min(len(sponsor_rows), sh.MAX_POSTERS)
            if st.button(f"Make posters for {n_posters} of {len(sponsor_rows)} Sponsor Me pets", width="stretch",
                         disabled=sponsor_rows.empty, key="d_make_zip"):
                try:
                    st.session_state["d_zip"] = sh.posters_zip(ranked, meta, shelter_info)
                except Exception:
                    st.session_state.pop("d_zip", None)
                    st.error("The posters could not be made this time. Please try again.")
            if st.session_state.get("d_zip"):
                st.download_button("Download posters (ZIP)", st.session_state["d_zip"], file_name="posters.zip",
                                   mime="application/zip", width="stretch", type="primary")
        st.caption("Posts and posters are drafts: please check them before sharing. Phone numbers and email "
                   "addresses are removed from descriptions.")


with tab_impact:
    st.subheader("Impact for a shelter (illustrative)")
    st.caption("Change the numbers to match your shelter. Only the green line below comes from our tests; "
               "everything else is a scenario built from your own assumptions, not a promise of money.")
    c1, c2 = st.columns(2)
    with c1:
        n = st.number_input("Pets listed per month", 1, 2000, 40)
        share = st.slider("Share of pets in Sponsor Me", 0.0, 1.0, 0.30, 0.05)
        minutes = st.number_input("Minutes saved per ready post", 0, 120, 15)
    with c2:
        response = st.slider("Share of Sponsor Me pets that find a sponsor (your guess)", 0.0, 1.0, 0.10, 0.01)
        amount = st.number_input("Monthly sponsorship amount (RM)", 0, 10000, 50)
    out = pc.impact(n, share, response, amount, minutes, meta)
    st.success(out["validated_note"])
    if st.session_state.get("pledges"):
        st.info(f"Demo pledges made in this session on the Check a pet tab: {st.session_state['pledges']} "
                f"(RM {st.session_state['pledged_rm']} a month, simulated).")
    m1, m2 = st.columns(2)
    m1.metric("Ready posts", f"{out['posts_ready']}")
    m2.metric("Pets flagged for sponsorship", f"{out['sponsor_me_pets']:.0f}")
    m3, m4 = st.columns(2)
    m3.metric("Staff hours saved (scenario)", f"{out['staff_hours_saved']:.1f}")
    m4.metric("Monthly sponsorships (scenario, RM)", f"{out['scenario_funds']:,.0f}")
    st.subheader("Running cost")
    cost_rows = [(k, f"{meta['model_mb']} MB file, loaded once and shared by all visitors.")
                 if k == "Model size" and meta.get("model_mb") else (k, v) for k, v in pc.COST_TABLE]
    st.table({"Item": [r[0] for r in cost_rows], "Detail": [r[1] for r in cost_rows]})

with tab_about:
    st.subheader("How the estimate was checked")
    scores = meta["test_scores_untouched_rescuers"]
    st.write(f"The model learned from past PetFinder.my listings. We kept 20% of rescuers completely aside and "
             f"checked the final model on them once: ROC-AUC {scores['ROC-AUC']:.3f}, log loss "
             f"{scores['log loss']:.3f} (a guess-the-average baseline scores "
             f"{meta['naive_baseline_test']['log loss']:.3f}).")
    shares = meta["test_slow_share_per_tier"]
    st.write("Share of pets that really waited 31+ days or were not adopted, on those unseen rescuers: "
             + ", ".join(f"{k} {round(v * 100)}%" for k, v in shares.items()) + ".")
    st.write(meta["recall_note"])
    if meta.get("model_change_note"):
        st.write(meta["model_change_note"])
    st.subheader("Limitations")
    for line in meta["limitations"]:
        st.write("- " + line)
    st.subheader("Privacy")
    st.write("The app does not save pet details or photos. An uploaded photo is used only in memory to draw the "
             "poster, and its camera details are dropped. Posts have phone numbers and email addresses removed. "
             "There are no paid AI services and no accounts. The hosting service may keep its usual technical logs.")
    st.caption("Logo: a home with a cat ear, a dog ear and a heart for a door. Idea drawn with Google Gemini, then redrawn by us as a simple vector. Not affiliated with PetFinder.my.")
