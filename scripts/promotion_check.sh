#!/usr/bin/env bash
# Integrity gate for promoting a branch into main (docs/EVAL_PROTOCOL.md §4, §6).
#   scripts/promotion_check.sh exp/<name>            integrity checks, then locked evaluation
#   scripts/promotion_check.sh exp/<name> --no-eval  integrity checks only
#   scripts/promotion_check.sh exp/<name> --slurm    same, locked evaluation in parallel on the
#                                                    pascal nodes (scripts/locked_eval_slurm.sh)
#   ... --rule-b (with any of the above)             promotion rule b (EVAL_PROTOCOL §4): no regression
#                                                    on the test splits AND the real-dev plans improve.
#                                                    Temporary, until test-real has >= 40 human pages.
# The locked evaluation is scripts/locked_eval.py (built on an eval/* branch; see the protocol).
# Exit 0 = may be promoted; anything else = do not merge.
set -u
CAND=${1:?usage: promotion_check.sh <branch> [--no-eval|--slurm] [--rule-b]}
shift
MODE=""; SLURM=0; RULE=default; RULE_ARGS=()
for a in "$@"; do
  case "$a" in
    --no-eval) MODE="--no-eval" ;;
    --slurm) SLURM=1 ;;
    --rule-b) RULE=b; RULE_ARGS=(--rule b) ;;
    *) echo "unknown option $a" >&2; exit 64 ;;
  esac
done
[ "$RULE" = b ] && echo "PROMOTION RULE b (temporary real-plan rule, EVAL_PROTOCOL §4): a PASS is tagged and logged as rule b"
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
fail=0; bad() { echo "FAIL: $*"; fail=1; }
git fetch -q origin
BASE=$(git rev-parse origin/main); HEADC=$(git rev-parse "$CAND") || exit 2
MB=$(git merge-base "$BASE" "$HEADC")

PROTECTED="src/kelpod/evaluation scripts/benchmark.py scripts/promotion_check.sh scripts/locked_eval.py scripts/locked_eval_slurm.sh docs/EVAL_PROTOCOL.md eval"
case "$CAND" in
  eval/*) echo "eval branch: protected paths may change; it must not touch pipeline code"
          git diff --name-only "$MB" "$HEADC" -- src/kelpod | grep -v '^src/kelpod/evaluation/' | grep -q . \
            && bad "eval branch changes pipeline code" ;;
  *)      changed=$(git diff --name-only "$MB" "$HEADC" -- $PROTECTED)
          [ -n "$changed" ] && bad "protected eval paths changed (use an eval/* branch):
$changed" ;;
esac

# Pipeline code must not touch evaluation or ground truth.
leak=$(git grep -nE 'kelpod\.evaluation|ground_truth\.json|eval/manifests|kelpod-data/sealed' "$HEADC" -- src/kelpod \
        ':!src/kelpod/evaluation' 2>/dev/null)
[ -n "$leak" ] && bad "pipeline code references evaluation / ground truth:
$leak"

# No removed tests, no new skip/xfail.
added_skips=$(git diff "$MB" "$HEADC" -- tests | grep -E '^\+.*(pytest\.mark\.(skip|xfail)|pytest\.skip\(|@unittest\.skip)' )
[ -n "$added_skips" ] && bad "new skip/xfail markers:
$added_skips"
deleted_tests=$(git diff --diff-filter=D --name-only "$MB" "$HEADC" -- tests)
[ -n "$deleted_tests" ] && bad "test files deleted: $deleted_tests"

# Test count and test result, in a clean worktree of the candidate.
# --slurm: the worktrees must be on the shared file system (the shards run on other nodes)
if [ $SLURM -eq 1 ]; then TMPD="$HOME/kelpod-runs/promo-wt"; mkdir -p "$TMPD"; else TMPD=${TMPDIR:-/tmp}; fi
WT=$(mktemp -d -p "$TMPD"); git worktree add -q --detach "$WT" "$HEADC"
WB=$(mktemp -d -p "$TMPD"); git worktree add -q --detach "$WB" "$BASE"
count() { (cd "$1" && uv run --quiet pytest --collect-only -q 2>/dev/null | grep -oE '^[0-9]+ tests? collected' | grep -oE '^[0-9]+'); }
nc=$(count "$WT"); nb=$(count "$WB")
echo "tests collected: candidate=${nc:-?} main=${nb:-?}"
{ [ -z "$nc" ] || [ -z "$nb" ] || [ "$nc" -lt "$nb" ]; } && bad "test count dropped or could not be read"
(cd "$WT" && uv run --quiet pytest -q -x >/tmp/promo-pytest-$$.log 2>&1) || { tail -20 /tmp/promo-pytest-$$.log; bad "tests fail"; }

# Frozen splits and train/test overlap.
if [ -d eval/manifests ]; then
  (cd "$WT" && uv run --quiet python scripts/locked_eval.py --verify-manifests) || bad "manifest verification failed"
fi

if [ $fail -eq 0 ] && [ "$MODE" != "--no-eval" ]; then
  if [ -f "$WT/scripts/locked_eval.py" ]; then
    n=$(grep -c "| $CAND |" eval/TEST_LOG.md 2>/dev/null); n=${n:-0}  # grep -c prints 0 itself when nothing matches
    [ "$n" -ge 2 ] && bad "locked-run budget used up for $CAND (2 per branch)"
    RUND="$HOME/kelpod-runs/locked/$(date -u +%Y%m%d-%H%M%S)_${CAND//\//-}"; mkdir -p "$(dirname "$RUND")"
    if [ $fail -eq 0 ] && [ $SLURM -eq 1 ]; then
      (cd "$REPO" && "$REPO/scripts/locked_eval_slurm.sh" --script "$WT/scripts/locked_eval.py" --run-dir "$RUND" -- \
        --candidate "$WT" --baseline "$WB" --branch "$CAND" --log "$REPO/eval/TEST_LOG.md" ${RULE_ARGS[@]+"${RULE_ARGS[@]}"}) || bad "promotion rule not met"
    elif [ $fail -eq 0 ]; then
      (cd "$REPO" && uv run --quiet python "$WT/scripts/locked_eval.py" --run-dir "$RUND" \
        --candidate "$WT" --baseline "$WB" --branch "$CAND" --log eval/TEST_LOG.md ${RULE_ARGS[@]+"${RULE_ARGS[@]}"}) || bad "promotion rule not met"
    fi
    # A PASS needs evidence independent of the exit codes above: a decision file written by the
    # merge for this run AND exactly one new TEST_LOG line for this candidate saying PASS.
    if [ $fail -eq 0 ]; then
      n2=$(grep -c "| $CAND |" eval/TEST_LOG.md 2>/dev/null); n2=${n2:-0}
      (cd "$REPO" && uv run --quiet python scripts/locked_eval.py check --run-dir "$RUND" --require-pass) \
        || bad "no completed merge decision (decision.json) with PASS for this run"
      [ "$n2" -eq $((n + 1)) ] || bad "TEST_LOG has $n2 lines for $CAND, expected $((n + 1))"
      grep "| $CAND |" eval/TEST_LOG.md | tail -1 | grep -q "| PASS |" || bad "last TEST_LOG line for $CAND is not a PASS"
      if [ "$RULE" = b ]; then
        grep "| $CAND |" eval/TEST_LOG.md | tail -1 | grep -q "\[rule b\]" || bad "rule b PASS is not tagged [rule b] in TEST_LOG"
      fi
    fi
  else
    bad "scripts/locked_eval.py does not exist yet: build it on an eval/* branch first"
  fi
fi

git worktree remove --force "$WT"; git worktree remove --force "$WB"

# The run log is append-only and counts the locked-run budget: commit and push the new line at once,
# otherwise a fresh checkout would silently reset the budget (protocol §4.6, §5).
if [ "$MODE" != "--no-eval" ] && ! git -C "$REPO" diff --quiet -- eval/TEST_LOG.md 2>/dev/null; then
  git -C "$REPO" add eval/TEST_LOG.md
  git -C "$REPO" commit -q -m "eval: locked run of $CAND (TEST_LOG)" -- eval/TEST_LOG.md \
    && git -C "$REPO" push -q origin HEAD || echo "WARNING: could not commit/push eval/TEST_LOG.md; do it by hand"
fi
if [ $fail -eq 0 ]; then
  echo "PASS: $CAND may be promoted"
  [ "$RULE" = b ] && echo "PASSED UNDER RULE b: merge message and tag must say so (tag baseline-vN-ruleb)"
else echo "NOT PROMOTABLE: $CAND"; fi
exit $fail
