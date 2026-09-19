#!/usr/bin/env bash
# Polaris Upstream Synchronization Engine
# Fetches upstream/main -> updates upstream-sync -> rebases polaris-core ->
# runs verification test suites -> fast-forwards main -> pushes to origin.
# Includes automatic rollback and conflict diagnostics.

set -eo pipefail

UPSTREAM_URL="https://github.com/NousResearch/hermes-agent.git"
DRY_RUN=false
NO_PUSH=false
SKIP_TESTS=false

# Parse flags
for arg in "$@"; do
    case "$arg" in
        --dry-run)
            DRY_RUN=true
            NO_PUSH=true
            ;;
        --no-push)
            NO_PUSH=true
            ;;
        --skip-tests)
            SKIP_TESTS=true
            ;;
        -h|--help)
            echo "Usage: $0 [--dry-run] [--no-push] [--skip-tests]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $arg"
            exit 1
            ;;
    esac
done

echo "========================================================"
echo "          POLARIS UPSTREAM SYNCHRONIZATION ENGINE       "
echo "========================================================"

# 1. Verify working directory cleanliness
if ! git diff-index --quiet HEAD --; then
    echo "[!] Error: Working tree has uncommitted changes. Please commit or stash before syncing."
    git status --short
    exit 1
fi

# 2. Verify upstream remote exists
if ! git remote | grep -q "^upstream$"; then
    echo "[*] Adding upstream remote: $UPSTREAM_URL"
    git remote add upstream "$UPSTREAM_URL"
fi

echo "[*] Fetching upstream/main into local ref upstream-sync..."
git fetch upstream main:upstream-sync --quiet

UPSTREAM_HEAD=$(git rev-parse upstream-sync)
echo "[+] Upstream sync ref updated to: $UPSTREAM_HEAD"

# 3. Ensure we are on polaris-core
CURRENT_BRANCH=$(git rev-parse --abbrev-ref HEAD)
if [ "$CURRENT_BRANCH" != "polaris-core" ]; then
    echo "[*] Switching from $CURRENT_BRANCH to polaris-core..."
    git checkout polaris-core --quiet
fi

ORIGINAL_POLARIS_SHA=$(git rev-parse HEAD)
echo "[*] Current polaris-core SHA: $ORIGINAL_POLARIS_SHA"

# 4. Attempt rebase on upstream-sync
echo "[*] Rebase: applying polaris-core on top of upstream-sync..."
if ! git rebase upstream-sync; then
    echo "========================================================"
    echo "[!] REBASE CONFLICT DETECTED IN UPSTREAM SYNC"
    echo "========================================================"
    echo "Conflicting files:"
    git status --porcelain | grep "^UU " || git status --short
    echo ""
    echo "[*] Aborting rebase to preserve pristine polaris-core state..."
    git rebase --abort
    echo "[+] Rollback complete. Repository restored to: $ORIGINAL_POLARIS_SHA"
    exit 1
fi

REBASED_POLARIS_SHA=$(git rev-parse HEAD)
echo "[+] Rebase completed successfully. New SHA: $REBASED_POLARIS_SHA"

# 5. Execute Verification Test Suite
if [ "$SKIP_TESTS" = false ]; then
    echo "[*] Running Polaris verification test suite..."
    PYTHON_EXEC="python3"
    if [ -x ".venv/bin/python" ]; then
        PYTHON_EXEC=".venv/bin/python"
    elif [ -x "/home/chixi/Documents/Projects /Polaris/.venv/bin/python" ]; then
        PYTHON_EXEC="/home/chixi/Documents/Projects /Polaris/.venv/bin/python"
    fi

    if ! "$PYTHON_EXEC" -m pytest tests/polaris/ -q; then
        echo "========================================================"
        echo "[!] TEST SUITE REGRESSION DETECTED POST-REBASE"
        echo "========================================================"
        echo "[*] Rolling back polaris-core to previous SHA: $ORIGINAL_POLARIS_SHA"
        git reset --hard "$ORIGINAL_POLARIS_SHA"
        echo "[+] Rollback complete."
        exit 2
    fi
    echo "[+] All Polaris verification tests passed."
fi

# 6. Fast-forward main branch
echo "[*] Fast-forwarding main branch to polaris-core ($REBASED_POLARIS_SHA)..."
git branch -f main polaris-core

# 7. Push to origin
if [ "$NO_PUSH" = true ]; then
    echo "[*] Skipping push (--no-push or --dry-run active)."
else
    echo "[*] Pushing branches (upstream-sync, polaris-core, main) to origin..."
    git push origin upstream-sync polaris-core main
    echo "[+] Push successful."
fi

echo "========================================================"
echo "[+] POLARIS UPSTREAM SYNC COMPLETED SUCCESSFULLY"
echo "    Upstream SHA:     $UPSTREAM_HEAD"
echo "    Polaris-Core SHA: $REBASED_POLARIS_SHA"
echo "========================================================"
