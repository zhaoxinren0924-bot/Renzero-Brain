#!/usr/bin/env bash
# Bootstrap the Renzero Brain ontology engine in a clean working tree.
#
# NOTE: This script is for Linux/macOS (bash). Windows users should
# follow the PowerShell instructions in README.md instead.
#
# What this does:
#   1. Refuse to run inside an existing git repo (avoids the "git scans
#      C:/Users/13826/" situation flagged in review).
#   2. Create a virtualenv .venv if missing.
#   3. Install runtime + dev dependencies.
#   4. Initialize a fresh git repo for this project alone.
#   5. Run the test suite to confirm everything works.
#
# Usage:  bash setup.sh
#
# Windows (PowerShell): see README.md "Installation" section.

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

# ---- Step 1: git isolation guard -----------------------------------
if git -C . rev-parse --show-toplevel >/dev/null 2>&1; then
    EXISTING_ROOT="$(git -C . rev-parse --show-toplevel)"
    if [[ "$EXISTING_ROOT" != "$PROJECT_DIR" ]]; then
        echo "ERROR: this directory is inside an existing git repo:"
        echo "       $EXISTING_ROOT"
        echo
        echo "Move the renzero_brain/ directory to a clean location"
        echo "(e.g. ~/projects/renzero_brain) before running setup."
        exit 1
    fi
fi

# ---- Step 2: virtualenv --------------------------------------------
if [[ ! -d .venv ]]; then
    echo "Creating .venv ..."
    python3 -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --quiet --upgrade pip

# ---- Step 3: dependencies ------------------------------------------
echo "Installing runtime dependencies ..."
pip install --quiet -r requirements.txt

echo "Installing dev dependencies ..."
pip install --quiet pytest pytest-cov

# ---- Step 4: init git ----------------------------------------------
if [[ ! -d .git ]]; then
    echo "Initializing local git repo ..."
    git init --quiet
    git add .
    git -c user.email=local@dev -c user.name=local commit \
        --quiet -m "Initial commit: renzero_brain ontology engine v1.0.0"
fi

# ---- Step 5: smoke test --------------------------------------------
echo "Running test suite ..."
python -m unittest renzero_brain.tests.test_engine -v 2>&1 | tail -5

echo
echo "Setup complete. Activate with:  source .venv/bin/activate"
echo "Run the demo with:              python -m renzero_brain.examples.daily_workflow"
