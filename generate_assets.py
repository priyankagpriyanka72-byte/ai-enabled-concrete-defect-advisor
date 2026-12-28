import os

os.makedirs("static/images", exist_ok=True)

logo_svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 80 80" width="80" height="80">
    <rect width="80" height="80" rx="16" fill="#0f172a"/>
    <rect x="2" y="2" width="76" height="76" rx="14" fill="none" stroke="#f59e0b" stroke-width="2"/>
    <rect x="18" y="18" width="44" height="44" rx="6" fill="none" stroke="#f59e0b" stroke-width="3"/>
    <circle cx="40" cy="40" r="8" fill="#38bdf8"/>
    <circle cx="40" cy="40" r="3" fill="#ffffff"/>
    <line x1="12" y1="40" x2="68" y2="40" stroke="#38bdf8" stroke-width="1.5" stroke-dasharray="3,2"/>
</svg>"""

with open("static/images/logo.svg", "w", encoding="utf-8") as f:
    f.write(logo_svg)
print("Generated static/images/logo.svg")
