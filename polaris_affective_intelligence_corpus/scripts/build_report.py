import os
import re

BASE_DIR = "/home/chixi/Documents/Projects /Polaris"
DRAFT_DIR = os.path.join(BASE_DIR, "artifacts/drafts")
OUT_WORKSPACE = os.path.join(BASE_DIR, "artifacts/affective_harness_architecture_report.md")
OUT_BRAIN = "/home/chixi/.gemini/antigravity/brain/de185e3d-85f5-43fc-9c4c-120c6be5766b/affective_harness_architecture_report.md"

def load_file(fname):
    with open(os.path.join(DRAFT_DIR, fname), "r", encoding="utf-8") as f:
        return f.read()

d1 = load_file("01_scientific_foundations.md")
d2 = load_file("02_architecture_and_schema.md")
d3 = load_file("03_systems_and_inference.md")
d4 = load_file("04_audit_and_benchmarking.md")

print("Drafts loaded successfully.")
