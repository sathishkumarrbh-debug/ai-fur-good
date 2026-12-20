"""AI Fur Good: a free helper for shelters. Run with: streamlit run app.py"""
import time

import streamlit as st

import petcore as pc

st.set_page_config(page_title="AI Fur Good: shelter helper", page_icon="🐾", layout="wide")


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


if "pet" not in st.session_state:
    st.session_state["pet"] = dict(pc.DEMO_PETS["Puppy with photos"])
if "f_Type" not in st.session_state:
    fill_fields(st.session_state["pet"])


def set_demo(name: str):
    st.session_state["pet"] = dict(pc.DEMO_PETS[name])
    st.session_state.pop("result", None)
    fill_fields(st.session_state["pet"])


def pick(label, key, options, pet, help_text=None):
    codes = list(options)
    if st.session_state.get("f_" + key) not in codes:
        st.session_state["f_" + key] = codes[0]
    return st.selectbox(label, codes, format_func=lambda c: options[c], key="f_" + key, help=help_text)


st.title("🐾 AI Fur Good")
st.caption("A free helper for shelters: spot pets that may wait longer, and get a ready post and poster "
           "to find them a home or a sponsor. Estimates come from past PetFinder.my listings and are not promises.")

tab_check, tab_impact, tab_about = st.tabs(["Check a pet", "Impact and cost", "About and privacy"])

with tab_check:
    st.write("Try a made-up example, then change any field to check your own pet:")
    cols = st.columns(len(pc.DEMO_PETS))
    for col, demo_name in zip(cols, pc.DEMO_PETS):
        col.button(demo_name, on_click=set_demo, args=(demo_name,), use_container_width=True)

    pet = st.session_state["pet"]
    with st.form("pet_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            type_ = pick("Dog or cat", "Type", pc.CHOICES["Type"], pet)
            name = st.text_input("Name", max_chars=40, key="f_Name")
            age = st.number_input("Age in months", 0, 255, key="f_Age")
            breed_options = {**{b: breed_names.get(b, f"Breed {b}") for b in meta["common_breeds"]},
                             0: "Other or not sure"}
            breed = pick("Main breed", "Breed1", breed_options, pet)
            gender = pick("Gender", "Gender", pc.CHOICES["Gender"], pet)
            colour = pick("Main colour", "Color1", pc.CHOICES["Color1"], pet)
        with c2:
            size = pick("Adult size", "MaturitySize", pc.CHOICES["MaturitySize"], pet)
            fur = pick("Fur length", "FurLength", pc.CHOICES["FurLength"], pet)
            vacc = pick("Vaccinated", "Vaccinated", pc.CHOICES["Vaccinated"], pet)
            dew = pick("Dewormed", "Dewormed", pc.CHOICES["Dewormed"], pet)
            ster = pick("Sterilised", "Sterilized", pc.CHOICES["Sterilized"], pet)
            health = pick("Health", "Health", pc.CHOICES["Health"], pet)
        with c3:
            state_options = state_names or {pet["State"]: str(pet["State"])}
            state = pick("State", "State", state_options, pet)
            qty = st.number_input("Pets in this listing", 1, 20, key="f_Quantity")
            fee = st.number_input("Adoption fee (RM)", 0, 3000, key="f_Fee")
            photos = st.number_input("Number of photos", 0, 30, key="f_PhotoAmt")
            videos = st.number_input("Number of videos", 0, 8, key="f_VideoAmt")
        desc = st.text_area("Short description (no phone numbers or addresses please)",
                            max_chars=pc.MAX_DESCRIPTION_CHARS, key="f_Description")
        submitted = st.form_submit_button("Check this pet", type="primary")

    if submitted:
        form_pet = {"Type": type_, "Name": name, "Age": age, "Breed1": breed, "Breed2": 0, "Gender": gender,
                    "Color1": colour, "MaturitySize": size, "FurLength": fur, "Vaccinated": vacc,
                    "Dewormed": dew, "Sterilized": ster, "Health": health, "Quantity": qty, "Fee": fee,
                    "State": state, "VideoAmt": videos, "PhotoAmt": photos, "Description": desc}
        st.session_state["pet"] = form_pet
        started = time.perf_counter()
        st.session_state["result"] = pc.assess(form_pet, models, meta)
        st.session_state["check_ms"] = (time.perf_counter() - started) * 1000

    result = st.session_state.get("result")
    if result:
        for warning in result["warnings"]:
            st.warning(warning)
        left, right = st.columns([1, 1])
        with left:
            st.subheader(f"{result['tier']}")
            st.metric(meta["labels"]["chance"], f"{round(result['chance'] * 100)}%")
            st.write(result["tier_text"])
            if st.session_state.get("check_ms"):
                st.caption(f"Model ready: this check took {st.session_state['check_ms']:.0f} ms.")
            if result["near_boundary"]:
                st.info(meta["labels"]["near_boundary"])
            st.markdown("**" + meta["labels"]["factors"] + "**")
            for factor in result["factors"]:
                st.write("- " + factor)
            st.caption("Factor hints come from the LightGBM half of the model. They show a past pattern, not a cause.")
            st.markdown("**What you can do**")
            for action in result["actions"]:
                st.write("- " + action)
            if result["photo_whatif"]:
                st.info(result["photo_whatif"]["text"])
            else:
                st.success(meta["labels"]["photo_ok"])
            with st.expander("Photo tips"):
                for tip in result["photo_tips"]:
                    st.write("- " + tip)
        with right:
            st.markdown("**Fundraising details** (added to the post and poster)")
            f1, f2 = st.columns(2)
            shelter = f1.text_input("Shelter name", max_chars=60, key="s_shelter")
            amount = f2.number_input("Monthly sponsorship (RM)", 0, 5000, 50, step=10, key="s_amount")
            link = st.text_input("Your official donation or sponsor page (https://..., optional)",
                                 max_chars=200, key="s_link")
            if link and not pc.clean_link(link):
                st.warning("Only a plain https:// link is added to the post, so this one was left out.")
            result["sponsor"] = {"shelter": shelter, "amount": amount, "link": link}
            post = pc.make_post(result["pet"], result["tier"], meta, result["sponsor"])
            st.markdown("**Draft post** (check it, then copy it)")
            st.code(post, language=None, wrap_lines=True)
            st.link_button("Open in WhatsApp (you still press send)", pc.whatsapp_link(post))
            if result["tier"] == "Sponsor Me" and st.button("Demo: pledge this sponsorship (no real payment)",
                                                           key="pledge"):
                st.session_state["pledges"] = st.session_state.get("pledges", 0) + 1
                st.session_state["pledged_rm"] = st.session_state.get("pledged_rm", 0) + int(amount)
            if st.session_state.get("pledges"):
                st.caption(f"Demo pledges in this session: {st.session_state['pledges']} "
                           f"(RM {st.session_state['pledged_rm']} a month). Simulated only: no money moves "
                           "and nothing is saved. A shelter would link its own payment page here.")
            photo = st.file_uploader("Optional: a photo for the poster (used only to draw it, not saved)",
                                     type=["jpg", "jpeg", "png"])
            photo_bytes = photo.getvalue() if photo is not None else None
            if photo_bytes and len(photo_bytes) > pc.MAX_PHOTO_BYTES:
                st.warning("That photo is over 5 MB, so the poster uses the paw drawing instead.")
                photo_bytes = None
            poster = pc.make_poster(result, photo_bytes)
            st.image(poster, caption="Poster preview", width=360)
            st.download_button("Download poster (PNG)", poster, file_name="poster.png", mime="image/png")

with tab_impact:
    st.subheader("Impact for a shelter (illustrative)")
    st.caption("Change the numbers to match your shelter. Only the first line below comes from our tests; "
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
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Ready posts", f"{out['posts_ready']}")
    m2.metric("Pets flagged for sponsorship", f"{out['sponsor_me_pets']:.0f}")
    m3.metric("Staff hours saved (scenario)", f"{out['staff_hours_saved']:.1f}")
    m4.metric("Monthly sponsorships (scenario, RM)", f"{out['scenario_funds']:,.0f}")
    st.subheader("Running cost")
    st.table({"Item": [r[0] for r in pc.COST_TABLE], "Detail": [r[1] for r in pc.COST_TABLE]})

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
    st.subheader("Limitations")
    for line in meta["limitations"]:
        st.write("- " + line)
    st.subheader("Privacy")
    st.write("The app does not save pet details or photos. An uploaded photo is used only in memory to draw the "
             "poster, and its camera details are dropped. Posts have phone numbers and email addresses removed. "
             "There are no paid AI services and no accounts. The hosting service may keep its usual technical logs.")
