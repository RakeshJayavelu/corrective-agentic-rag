#!/usr/bin/env bash
# Lint, tests and (once it exists) the mock eval. Prints one PASS/FAIL line per step.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

failed=0
step() {
    local name="$1" output
    shift
    if output="$("$@" 2>&1)"; then
        echo "PASS $name: $(tail -n 1 <<<"$output")"
    else
        echo "FAIL $name"
        tail -n 30 <<<"$output"
        failed=1
    fi
}

step ruff uv run ruff check .
step pytest uv run pytest -q
if [[ -f evals/run_eval.py ]]; then
    step eval uv run python -m evals.run_eval --mode mock
fi
exit "$failed"
