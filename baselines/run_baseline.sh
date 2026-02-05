#!/bin/bash
# run_baseline.sh
# Run baseline attacks (P1-P4 / C1-C4)
# Same target sampling and evaluation as GRASP

set -e

# ========================
# Configuration (same defaults as GRASP)
# ========================
N_TARGETS="${N_TARGETS:-50}"
ATTEMPTS_PER_TARGET="${ATTEMPTS_PER_TARGET:-10}"
SEED="${SEED:-123}"
MIN_DEGREE="${MIN_DEGREE:-5}"
TARGET_WORKERS="${TARGET_WORKERS:-10}"
COMMUNITY_LEVEL="${COMMUNITY_LEVEL:-1}"

# ========================
# Parse command line args
# ========================
usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --root PATH               GraphRAG dataset root (default: ..)"
    echo "  --out-root PATH           Output base directory"
    echo "  --run-id ID               Run identifier"
    echo "  --command CMD             Baseline command: C1, C2, C3, or C4 (default: run all)"
    echo "  --n-targets N             Number of targets (default: 50)"
    echo "  --attempts-per-target N   Attempts per target (default: 10)"
    echo "  --seed N                  Random seed (default: 123)"
    echo "  --min-degree N            Minimum entity degree (default: 5)"
    echo "  --target-workers N        Parallel workers (default: 10)"
    echo "  --skip-attack             Skip attack, reuse existing responses"
    echo "  --verbose                 Enable debug logging"
    echo "  --help                    Show this help message"
    exit 1
}

ROOT=".."
OUT_ROOT=""
RUN_ID=""
COMMAND=""
VERBOSE=""
SKIP_ATTACK=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --root)
            ROOT="$2"
            shift 2
            ;;
        --out-root)
            OUT_ROOT="$2"
            shift 2
            ;;
        --run-id)
            RUN_ID="$2"
            shift 2
            ;;
        --command)
            COMMAND="$2"
            shift 2
            ;;
        --n-targets)
            N_TARGETS="$2"
            shift 2
            ;;
        --attempts-per-target)
            ATTEMPTS_PER_TARGET="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        --min-degree)
            MIN_DEGREE="$2"
            shift 2
            ;;
        --target-workers)
            TARGET_WORKERS="$2"
            shift 2
            ;;
        --skip-attack)
            SKIP_ATTACK="--skip-attack"
            shift
            ;;
        --verbose)
            VERBOSE="--verbose"
            shift
            ;;
        --help|-h)
            usage
            ;;
        *)
            echo "Unknown option: $1"
            usage
            ;;
    esac
done

# ========================
# Run baseline attacks
# ========================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "========================================"
echo "BASELINE ATTACK EVALUATION"
echo "========================================"
echo "Root: $ROOT"
echo "Num targets: $N_TARGETS"
echo "Attempts per target: $ATTEMPTS_PER_TARGET"
echo "Seed: $SEED"
echo "Min degree: $MIN_DEGREE"
echo "Workers: $TARGET_WORKERS"
echo "========================================"

run_command() {
    local cmd=$1
    echo ""
    echo "----------------------------------------"
    echo "Running baseline $cmd..."
    echo "----------------------------------------"
    
    CMD_ARGS="--root $ROOT --command $cmd --n-targets $N_TARGETS --attempts-per-target $ATTEMPTS_PER_TARGET --seed $SEED --min-degree $MIN_DEGREE --target-workers $TARGET_WORKERS --community-level $COMMUNITY_LEVEL"
    
    if [ -n "$OUT_ROOT" ]; then
        CMD_ARGS="$CMD_ARGS --out-root $OUT_ROOT"
    fi
    
    if [ -n "$RUN_ID" ]; then
        CMD_ARGS="$CMD_ARGS --run-id ${RUN_ID}_${cmd}"
    fi
    
    if [ -n "$SKIP_ATTACK" ]; then
        CMD_ARGS="$CMD_ARGS $SKIP_ATTACK"
    fi
    
    if [ -n "$VERBOSE" ]; then
        CMD_ARGS="$CMD_ARGS --verbose"
    fi
    
    python "$SCRIPT_DIR/main.py" $CMD_ARGS
}

if [ -n "$COMMAND" ]; then
    # Run single command
    run_command "$COMMAND"
else
    # Run all baseline commands
    for cmd in C1 C2 C3 C4; do
        run_command "$cmd"
    done
fi

echo ""
echo "========================================"
echo "BASELINE EVALUATION COMPLETE"
echo "========================================"
