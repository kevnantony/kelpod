#!/usr/bin/env bash
# Parallel locked evaluation on Slurm (docs/EVAL_PROTOCOL.md §3; eval/README.md "Running in parallel").
# Same plans, same code, same numbers as the single-process run of scripts/locked_eval.py, just
# split over nodes:  plan job -> job array (one shard each) -> merge job (afterok).
#
#   scripts/locked_eval_slurm.sh [--shards N] [--cpus C] [--time HH:MM:SS] [--no-wait] \
#       [--script PATH/locked_eval.py] [--run-dir D] -- <locked_eval.py plan arguments>
#
# Needs a shared file system (worktrees, run directory). partitions pascal,volta,ampere (CPU only, no GPU requested; Slurm picks one with room), never on
# pascal-node02 (the agent job runs there). Blocks until the merge job ends and exits with its
# status (0 = PASS or smoke, 1 = promotion rule not met, 2 = integrity failure) unless --no-wait.
# The exit code is then confirmed from files (locked_eval.py check): no complete shard results,
# merge or decision.json means non-zero, whatever sbatch reported.
# A failed plan or shard job cancels the rest (--kill-on-invalid-dep); the merge also refuses
# when any shard result is missing, so a partial run can never be logged.
set -eu
REPO=$(cd "$(dirname "$0")/.." && pwd)
SHARDS=16 CPUS=16 TIME=04:00:00 WAIT=1 LE="$REPO/scripts/locked_eval.py" RUN_DIR=""
while [ $# -gt 0 ]; do
  case "$1" in
    --shards) SHARDS=$2; shift 2 ;;
    --cpus) CPUS=$2; shift 2 ;;
    --time) TIME=$2; shift 2 ;;
    --no-wait) WAIT=0; shift ;;
    --script) LE=$2; shift 2 ;;
    --run-dir) RUN_DIR=$2; shift 2 ;;
    --) shift; break ;;
    *) echo "unknown option $1 (plan arguments go after --)" >&2; exit 64 ;;
  esac
done
BRANCH=x; prev=""
for a in "$@"; do [ "$prev" = "--branch" ] && BRANCH=$a; prev=$a; done
[ -n "$RUN_DIR" ] || RUN_DIR="$HOME/kelpod-runs/locked/$(date -u +%Y%m%d-%H%M%S)_${BRANCH//\//-}"
mkdir -p "$RUN_DIR/logs"
LE=$(realpath "$LE")
COMMON=(--partition="${LEVAL_PARTITIONS:-pascal,volta,ampere}" --exclude="${LEVAL_EXCLUDE:-pascal-node02.l3s.intra}" --nodes=1 --ntasks=1 --chdir="$REPO"
        --kill-on-invalid-dep=yes --parsable)
RUN="uv run --quiet python $LE"
q() { printf '%q ' "$@"; }

plan=$(sbatch "${COMMON[@]}" -J kelpod-leval-plan -c "$CPUS" --time=02:00:00 \
  -o "$RUN_DIR/logs/plan-%j.out" \
  --wrap "$RUN plan $(q "$@") --run-dir $RUN_DIR --shards $SHARDS")
arr=$(sbatch "${COMMON[@]}" -J kelpod-leval-w -c "$CPUS" --time="$TIME" --array="0-$((SHARDS - 1))" \
  --dependency="afterok:$plan" -o "$RUN_DIR/logs/shard-%a-%A_%a.out" \
  --wrap "$RUN worker --run-dir $RUN_DIR --shard \$SLURM_ARRAY_TASK_ID")
mrg_args=("${COMMON[@]}" -J kelpod-leval-merge -c 4 --time=01:00:00 --dependency="afterok:$arr"
          -o "$RUN_DIR/logs/merge-%j.out")
[ "$WAIT" = 1 ] && mrg_args+=(--wait)
echo "run dir $RUN_DIR; plan job $plan, shard array $arr ($SHARDS x $CPUS cpus), merging after" >&2
rc=0
sbatch "${mrg_args[@]}" --wrap "$RUN merge --run-dir $RUN_DIR" >"$RUN_DIR/merge-job-id" || rc=$?
cat "$RUN_DIR/merge-job-id" >&2
if [ "$WAIT" = 1 ]; then
  # sbatch --wait returns the job's exit code; show the report
  cat "$RUN_DIR"/logs/merge-*.out 2>/dev/null || true
fi
if [ "$WAIT" = 1 ]; then
  # The exit code of sbatch --wait is NOT trusted (a merge cancelled by --kill-on-invalid-dep
  # looked like success). Final state from files only: every shard result complete, merge ran,
  # decision.json for this plan, its TEST_LOG line present. Its exit code is the result.
  crc=0
  uv run --quiet python "$REPO/scripts/locked_eval.py" check --run-dir "$RUN_DIR" || crc=$?
  if [ "$crc" -ne 0 ]; then
    echo "locked evaluation did not finish with a decision (check exit $crc); shard logs:" >&2
    grep -lE "Traceback|Error|FAIL" "$RUN_DIR"/logs/*.out 2>/dev/null | head -20 >&2 || true
    exit "$crc"
  fi
  [ "$rc" -ne 0 ] && exit "$rc"
  exit 0
fi
exit $rc
