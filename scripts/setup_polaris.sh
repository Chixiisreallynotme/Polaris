#!/usr/bin/env bash
set -euo pipefail

# Ensure ~/.local/bin is on PATH
export PATH="$HOME/.local/bin:$PATH"

# 1. Ensure uv is available
if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# 2. Install NVIDIA SkillSpector scanner globally with Python 3.12 managed runtime
if ! command -v skillspector >/dev/null 2>&1; then
    echo "Installing NVIDIA SkillSpector..."
    uv tool install --python 3.12 git+https://github.com/NVIDIA/SkillSpector.git
fi

# 3. Provision design skills
echo "Provisioning design skills..."
mkdir -p "$HOME/.hermes/skills" .skills

if [ ! -d "$HOME/.hermes/skills/apple-design-skill" ]; then
    git clone https://github.com/dickwu/apple-design-skill.git "$HOME/.hermes/skills/apple-design-skill"
else
    git -C "$HOME/.hermes/skills/apple-design-skill" pull --quiet || true
fi

if [ ! -d "$HOME/.hermes/skills/emilkowalski-skills" ]; then
    git clone https://github.com/emilkowalski/skills.git "$HOME/.hermes/skills/emilkowalski-skills"
else
    git -C "$HOME/.hermes/skills/emilkowalski-skills" pull --quiet || true
fi

rm -rf .skills/apple-design-skill .skills/emilkowalski-skills
cp -r "$HOME/.hermes/skills/apple-design-skill" .skills/
cp -r "$HOME/.hermes/skills/emilkowalski-skills" .skills/

# 4. Verify skillspector --help
echo "Verifying SkillSpector..."
skillspector --help >/dev/null

echo "Polaris setup completed successfully."
