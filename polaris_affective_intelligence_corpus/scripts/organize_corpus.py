#!/usr/bin/env python3
import os
import shutil
import json
import re

BASE_DIR = "/home/chixi/Documents/Projects /Polaris"
CORPUS_DIR = os.path.join(BASE_DIR, "polaris_affective_intelligence_corpus")
DRAFTS_DIR = os.path.join(BASE_DIR, "artifacts/drafts")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")

# 1. Copy Master Report
master_src = os.path.join(ARTIFACTS_DIR, "affective_harness_architecture_report.md")
master_dst = os.path.join(CORPUS_DIR, "master_specification", "affective_harness_architecture_report.md")
shutil.copy2(master_src, master_dst)

# 2. Copy Foundations & Architecture
foundations_mapping = {
    "01_scientific_foundations.md": "01_scientific_foundations.md",
    "02_architecture_and_schema.md": "02_architecture_and_schema.md",
    "03_systems_and_inference.md": "03_systems_and_inference.md",
    "04_audit_and_benchmarking.md": "04_audit_and_benchmarking.md"
}
for src_name, dst_name in foundations_mapping.items():
    s = os.path.join(DRAFTS_DIR, src_name)
    d = os.path.join(CORPUS_DIR, "01_foundations_and_architecture", dst_name)
    shutil.copy2(s, d)

# 3. Copy Recent Literature (2021-2026)
recent_lit_mapping = {
    "recent_lit_active_inference_2022_2026.md": "active_inference_and_allostasis.md",
    "recent_lit_affective_llms_2022_2026.md": "affective_foundation_models.md",
    "recent_lit_llm_degradation_2022_2026.md": "llm_attention_degradation_and_sycophancy.md",
    "recent_lit_mech_interp_steering_2022_2026.md": "mechanistic_interpretability_and_steering.md",
    "recent_lit_neuro_cybernetics_2022_2026.md": "neuro_cybernetics_and_neuromodulation.md"
}
for src_name, dst_name in recent_lit_mapping.items():
    s = os.path.join(DRAFTS_DIR, src_name)
    d = os.path.join(CORPUS_DIR, "02_recent_literature_2021_2026", dst_name)
    shutil.copy2(s, d)

# 4. Copy Swarm Specialized Monographs
swarm_mapping = {
    "swarm_01_philosophy_and_ethics.md": "01_philosophy_sentience_and_moral_patiency.md",
    "swarm_02_computational_psychiatry.md": "02_computational_psychiatry_and_pathologies.md",
    "swarm_03_multimodal_somatics.md": "03_multimodal_somatics_and_prosody.md",
    "swarm_04_multiagent_social_dynamics.md": "04_multiagent_social_dynamics_and_contagion.md",
    "swarm_05_benchmarks_and_metrology.md": "05_affective_metrology_and_benchmarks.md",
    "swarm_06_neuromorphic_embodied_robotics.md": "06_neuromorphic_hardware_and_embodied_robotics.md",
    "swarm_07_affective_security_and_threats.md": "07_affective_security_and_threat_modeling.md",
    "swarm_08_governance_and_regulation.md": "08_governance_law_and_global_regulation.md"
}
for src_name, dst_name in swarm_mapping.items():
    s = os.path.join(DRAFTS_DIR, src_name)
    d = os.path.join(CORPUS_DIR, "03_specialized_swarm_monographs", dst_name)
    shutil.copy2(s, d)

# 5. Extract Schemas from 02_architecture_and_schema.md
with open(os.path.join(DRAFTS_DIR, "02_architecture_and_schema.md"), "r", encoding="utf-8") as f:
    d2_text = f.read()

# Extract JSON schemas
json_blocks = re.findall(r'```json\s*(\{.*?\})\s*```', d2_text, re.DOTALL)
if len(json_blocks) >= 2:
    with open(os.path.join(CORPUS_DIR, "04_schemas_and_code", "schemas", "interoceptive_state_vector.v1.json"), "w", encoding="utf-8") as f:
        f.write(json_blocks[0])
    with open(os.path.join(CORPUS_DIR, "04_schemas_and_code", "schemas", "event_bus_message.v1.json"), "w", encoding="utf-8") as f:
        f.write(json_blocks[1])

# Extract Python implementations from 03_systems_and_inference.md
with open(os.path.join(DRAFTS_DIR, "03_systems_and_inference.md"), "r", encoding="utf-8") as f:
    d3_text = f.read()

# Extract code blocks
py_blocks = re.findall(r'```python\s*(.*?)\s*```', d3_text, re.DOTALL)
if len(py_blocks) >= 2:
    with open(os.path.join(CORPUS_DIR, "04_schemas_and_code", "python", "parameter_steering.py"), "w", encoding="utf-8") as f:
        f.write(py_blocks[0])
    with open(os.path.join(CORPUS_DIR, "04_schemas_and_code", "python", "somatic_reranker.py"), "w", encoding="utf-8") as f:
        f.write(py_blocks[1])

# Extract complete daemon from Master Report
with open(master_src, "r", encoding="utf-8") as f:
    master_text = f.read()

master_py_blocks = re.findall(r'```python\s*(.*?)\s*```', master_text, re.DOTALL)
if master_py_blocks:
    with open(os.path.join(CORPUS_DIR, "04_schemas_and_code", "python", "polaris_daemon.py"), "w", encoding="utf-8") as f:
        f.write(master_py_blocks[-1])

# Copy scripts
scripts_src = os.path.join(BASE_DIR, "scripts")
for sf in os.listdir(scripts_src):
    if sf.endswith(".py"):
        shutil.copy2(os.path.join(scripts_src, sf), os.path.join(CORPUS_DIR, "scripts", sf))

print("All corpus files copied and extracted successfully.")
