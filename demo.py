"""Smoke test: runs 10 made-up pets (including odd inputs) through the app logic, checks the poster
and the contact scrubber, and prints a short table. Run with: python demo.py"""
import time

import petcore as pc

models, meta = pc.load()
base = dict(pc.DEMO_PETS["Puppy with photos"])
CASES = {
    "typical puppy": {},
    "older dog, no photo": {"Age": 60, "PhotoAmt": 0, "Name": ""},
    "kitten": {"Type": 2, "Breed1": 266, "Name": "Luna", "Age": 2},
    "senior cat, no text": {"Type": 2, "Breed1": 266, "Name": "Tom", "Age": 120, "Description": ""},
    "rare breed": {"Breed1": 5, "Age": 18},
    "odd age 400": {"Age": 400},
    "fee 5000 and text fee": {"Fee": 5000, "Description": "2 years old, adoption fee RM 50, born 2024."},
    "litter of 8, phone in text": {"Quantity": 8, "Name": "Pups",
                                   "Description": "Call 012-345 6789 or mail rescuer@example.com"},
    "missing and wrong values": {"Age": "abc", "Gender": None, "State": 99999, "PhotoAmt": ""},
    "30 photos and video": {"PhotoAmt": 30, "VideoAmt": 2},
}

start = time.perf_counter()
rows = []
for case, change in CASES.items():
    r = pc.assess({**base, **change}, models, meta)
    assert 0.0 <= r["chance"] <= 1.0 and r["tier"] in meta["tiers"] and len(r["factors"]) == 3
    assert "@" not in r["post"] and "345 6789" not in r["post"], "contact details leaked into the post"
    assert r["whatsapp"].startswith("https://wa.me/?text=")
    rows.append((case, round(r["chance"] * 100), r["tier"], r["near_boundary"], len(r["warnings"]),
                 r["photo_whatif"]["text"] if r["photo_whatif"] else "-"))
elapsed_ms = (time.perf_counter() - start) * 1000 / len(CASES)

kept = pc.scrub("2 years old, adoption fee RM 50, born 2024.")
assert "2 years old" in kept and "RM 50" in kept and "2024" in kept, "the scrubber removed ordinary numbers"

result = pc.assess(base, models, meta)
poster = pc.make_poster(result)
assert poster[:8] == b"\x89PNG\r\n\x1a\n" and len(poster) > 10_000

# Fundraising ask, links and grammar
sponsor = {"shelter": "Happy Paws", "amount": 50, "link": "https://example.org/sponsor?id=7&x=1#top"}
older = pc.assess({**base, "Age": 72, "PhotoAmt": 0, "Name": "Bobby"}, models, meta, sponsor)
post = pc.make_post(older["pet"], "Sponsor Me", meta, sponsor)
assert "RM 50 a month" in post and "Happy Paws" in post and "https://example.org/sponsor" in post
assert "6-year-old" in post and "6-year old" not in post, "age wording"
assert pc.age_words(72) == "6 years old" and pc.age_words(12) == "1 year old" and pc.age_words(3) == "3 months old"
assert pc.aged(8) == "an 8-month-old" and pc.aged(132) == "an 11-year-old" and pc.aged(24) == "a 2-year-old"
assert pc.clean_link("javascript:alert(1)") == "" and pc.clean_link("http://x.org") == ""
assert pc.clean_link("https://x.org/a b") == "", "a link with spaces is left out"
link = pc.whatsapp_link(post)
assert "&" not in link.split("text=", 1)[1] and "#" not in link.split("text=", 1)[1], "WhatsApp text must be encoded"

# Poster from a real-looking photo with camera metadata (EXIF), in memory only
import io
from PIL import Image
img = Image.new("RGB", (800, 600), (120, 160, 200))
exif = Image.Exif(); exif[0x010F] = "TestCamera"
buf = io.BytesIO(); img.save(buf, format="JPEG", exif=exif.tobytes())
poster2 = pc.make_poster(older, buf.getvalue())
with Image.open(io.BytesIO(poster2)) as out_img:
    assert out_img.size == (1080, 1350) and not out_img.getexif(), "poster must have no camera metadata"
assert pc.make_poster(older, b"not an image")[:4] == b"\x89PNG", "a broken upload falls back to the paw drawing"

for row in rows:
    print(f"{row[0]:28s} {row[1]:3d}%  {row[2]:16s} near boundary: {str(row[3]):5s} warnings: {row[4]}  {row[5]}")
import resource
peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
print(f"\nAll checks passed. Average time per pet: {elapsed_ms:.0f} ms. Poster size: {len(poster) // 1024} KB. "
      f"Peak memory: {peak_mb:.0f} MB.")
