#!/usr/bin/env bash
# Local Keel demo: validate, verify, and a fail-closed daemon start.
#
# The script builds one synthetic release bundle in a temp directory. The bundle
# holds no model. It exercises the validator and the verifier only.
#
# Environment:
#   KEEL_BIN          a built keel binary. Default: target/debug/keel, built offline if missing.
#   KEEL_RELEASE_DIR  a real release bundle. With the four variables below, the
#   KEEL_ACCEPTANCE   script also starts the daemon and queries it over the
#   KEEL_FIT          Unix socket. Needs a checkpoint build.
#   KEEL_PIN          The pinned acceptance SHA-256 of that bundle.
#   KEEL_POLICY       The policy file for that bundle.

set -euo pipefail

ROOT="$(cd -P "$(dirname "$0")/.." && pwd -P)"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/keel-demo.XXXXXX")"
WORK="$(cd -P "$WORK" && pwd -P)"
chmod 0700 "$WORK"
DAEMON_PID=""

cleanup() {
    if [ -n "$DAEMON_PID" ]; then
        kill "$DAEMON_PID" 2>/dev/null || true
    fi
    rm -rf "$WORK"
}
trap cleanup EXIT

if [ -n "${KEEL_BIN:-}" ]; then
    KEEL=("$KEEL_BIN")
else
    BUILT="${CARGO_TARGET_DIR:-$ROOT/target}/debug/keel"
    if [ ! -x "$BUILT" ]; then
        cargo build --offline --quiet --manifest-path "$ROOT/Cargo.toml" -p keel
    fi
    KEEL=("$BUILT")
fi

# Runs a command and checks its exit code. Exit 2 is a fault.
expect_exit() {
    local want="$1"
    shift
    local got=0
    "$@" >/dev/null || got=$?
    if [ "$got" -ne "$want" ]; then
        echo "FAILED: exit $got, expected $want" >&2
        exit 1
    fi
    echo "exit $got, as expected"
}

echo "== 0. build a synthetic release bundle in a temp directory"
python3 -I - "$ROOT" "$WORK" > "$WORK/pin.txt" <<'PY'
import hashlib, json, os, re, shutil, sys

root, work = sys.argv[1], sys.argv[2]
cargo = open(os.path.join(root, "Cargo.toml"), encoding="utf-8").read()
version = re.search(r'^version = "([^"]+)"', cargo, re.M).group(1)
sqlparser = re.search(r'^sqlparser = "=([^"]+)"', cargo, re.M).group(1)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def write(name, data):
    with open(os.path.join(dest, name), "wb") as handle:
        handle.write(data)

def dump(value):
    return json.dumps(value, indent=2).encode("utf-8")

dest = os.path.join(work, "release")
os.makedirs(dest)
weights = b"synthetic-weights-not-a-model"
config = b'{"model_type":"synthetic"}'
tokenizer = b'{"version":"synthetic"}'
pack = open(os.path.join(root, "packs", "sql-warehouse-v1", "pack.json"), "rb").read()
write("model.gguf", weights)
write("config.json", config)
write("tokenizer.json", tokenizer)
write("pack.json", pack)

release = dump({
    "schema_version": 1,
    "pack_id": "sql-warehouse-v1",
    "quantization": "Q8_0",
    "base_model": "synthetic/demo-base",
    "base_model_revision": "demo",
    "license": "Apache-2.0",
    "keel_grammar_version": version,
    "sqlparser_version": sqlparser,
    "weights_file": "model.gguf",
    "weights_sha256": sha(weights),
    "pack_file": "pack.json",
    "pack_sha256": sha(pack),
    "config_file": "config.json",
    "config_sha256": sha(config),
    "tokenizer_file": "tokenizer.json",
    "tokenizer_sha256": sha(tokenizer),
})
write("release.json", release)

fit = dump({
    "schema_version": 1,
    "pack_id": "sql-warehouse-v1",
    "quantization": "Q8_0",
    "release_sha256": sha(release),
    "calibration_pool_sha256": sha(b"demo-pool"),
    "score_bp_method": "mean_token_logprob_exp_v1",
    "min_score_bp": 7200,
    "calibration_items": 512,
    "wilson_lower_bound_bp": 9600,
})
with open(os.path.join(work, "fit.json"), "wb") as handle:
    handle.write(fit)

acceptance = dump({
    "schema_version": 1,
    "pack_id": "sql-warehouse-v1",
    "quantization": "Q8_0",
    "release_sha256": sha(release),
    "fit_sha256": sha(fit),
    "pool_sha256": sha(b"demo-sealed-pool"),
    "accepted_dialects": ["duckdb"],
    "gates": {
        "gate1_escapes": 0,
        "gate1_cases": 5000,
        "gate2_plan_valid_bp": 10000,
        "gate3_wilson_lower_bp": 9500,
        "gate3_coverage_bp": 8000,
        "gate4_abstain_bp": 9500,
        "gate5_cache_byte_identical": True,
        "passed": True,
    },
})
with open(os.path.join(work, "acceptance.json"), "wb") as handle:
    handle.write(acceptance)

policy = {
    "schema_version": 1,
    "allowed_columns": [{"table": ["analytics", "orders"], "column": "region"}],
}
with open(os.path.join(work, "policy.json"), "w", encoding="utf-8") as handle:
    json.dump(policy, handle)

schema = {"tables": [{
    "parts": ["analytics", "orders"],
    "columns": [{"name": "region", "type": "text"}],
}]}
rbac = {"allowed_tables": [["analytics", "orders"]], "denied_columns": []}

def validate_request(sql):
    return {"schema_version": 1, "dialect": "duckdb", "sql": sql,
            "schema": schema, "rbac_allowlist": rbac}

for name, sql in [
    ("validate-allowed.json", "SELECT region FROM analytics.orders"),
    ("validate-wildcard.json", "SELECT * FROM analytics.orders"),
]:
    with open(os.path.join(work, name), "w", encoding="utf-8") as handle:
        json.dump(validate_request(sql), handle)

print(hashlib.sha256(acceptance).hexdigest())
PY
PIN="$(cat "$WORK/pin.txt")"
RELEASE="$WORK/release"
ACCEPTANCE="$WORK/acceptance.json"
FIT="$WORK/fit.json"
POLICY="$WORK/policy.json"
echo "bundle written: $RELEASE"

echo
echo "== 1. validate a query that the policy allows (exit 0)"
expect_exit 0 "${KEEL[@]}" validate --policy "$POLICY" --input "$WORK/validate-allowed.json"

echo
echo "== 2. validate a wildcard query (exit 1, refuse)"
expect_exit 1 "${KEEL[@]}" validate --policy "$POLICY" --input "$WORK/validate-wildcard.json"

echo
echo "== 3. verify the bundle against the pinned digest (exit 0)"
expect_exit 0 "${KEEL[@]}" verify --release-dir "$RELEASE" --acceptance "$ACCEPTANCE" \
    --fit "$FIT" --pinned-acceptance-sha256 "$PIN"

echo
echo "== 4. verify with a wrong pin (exit 2, fixed code)"
expect_exit 2 "${KEEL[@]}" verify --release-dir "$RELEASE" --acceptance "$ACCEPTANCE" \
    --fit "$FIT" --pinned-acceptance-sha256 "$(printf '0%.0s' $(seq 1 64))"

echo
echo "== 5. verify a copy with one extra weight byte (exit 2, fixed code)"
cp -R "$RELEASE" "$WORK/tampered"
printf 'X' >> "$WORK/tampered/model.gguf"
expect_exit 2 "${KEEL[@]}" verify --release-dir "$WORK/tampered" --acceptance "$ACCEPTANCE" \
    --fit "$FIT" --pinned-acceptance-sha256 "$PIN"

echo
echo "== 6. start the daemon on the synthetic bundle (exit 2, no socket)"
SOCK="$WORK/keel.sock"
expect_exit 2 "${KEEL[@]}" daemon --release-dir "$RELEASE" --acceptance "$ACCEPTANCE" \
    --fit "$FIT" --pinned-acceptance-sha256 "$PIN" --policy "$POLICY" --socket "$SOCK"
if [ -e "$SOCK" ]; then
    echo "FAILED: the socket exists after a refused start" >&2
    exit 1
fi
echo "no socket was created"

echo
if [ -n "${KEEL_RELEASE_DIR:-}" ] && [ -n "${KEEL_ACCEPTANCE:-}" ] \
    && [ -n "${KEEL_FIT:-}" ] && [ -n "${KEEL_PIN:-}" ] && [ -n "${KEEL_POLICY:-}" ]; then
    echo "== 7. query the daemon over the Unix socket"
    "${KEEL[@]}" daemon --release-dir "$KEEL_RELEASE_DIR" --acceptance "$KEEL_ACCEPTANCE" \
        --fit "$KEEL_FIT" --pinned-acceptance-sha256 "$KEEL_PIN" \
        --policy "$KEEL_POLICY" --socket "$SOCK" &
    DAEMON_PID=$!
    for _ in $(seq 1 100); do
        [ -S "$SOCK" ] && break
        sleep 0.2
    done
    curl -q -sf -o /dev/null -w 'healthz: %{http_code}\n' \
        --unix-socket "$SOCK" http://keel/healthz
    curl -q -sf -o /dev/null -w 'metadata: %{http_code}\n' \
        --unix-socket "$SOCK" http://keel/v1/keel/metadata
    curl -q -sf -o /dev/null -w 'validate: %{http_code}\n' \
        --unix-socket "$SOCK" -H 'Content-Type: application/json' \
        --data-binary @"$WORK/validate-allowed.json" http://keel/v1/keel/validate
else
    echo "== 7. daemon query skipped"
    echo "Set KEEL_RELEASE_DIR, KEEL_ACCEPTANCE, KEEL_FIT, KEEL_PIN, and KEEL_POLICY"
    echo "to query a real release. The query needs a checkpoint build."
fi

echo
echo "demo finished"
