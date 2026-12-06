#!/usr/bin/env bash
set -euo pipefail

# 1. Reject absolute workstation paths in tracked files
if git grep -nE '(/Users/|/home/[a-zA-Z0-9._-]+/|C:\\Users\\)' -- . ':(exclude)scripts/check-repo.sh'; then
  echo "ERROR: absolute workstation path detected in tracked files"
  exit 1
fi

# 2. Enforce keel-eval is publish = false
if ! grep -Eq '^\s*publish\s*=\s*false\s*$' crates/keel-eval/Cargo.toml; then
  echo "ERROR: crates/keel-eval/Cargo.toml must set publish = false"
  exit 1
fi

# 3. Enforce exact sqlparser version pin in workspace Cargo.toml
if ! grep -Eq 'sqlparser\s*=\s*"=[0-9]+\.[0-9]+\.[0-9]+"' Cargo.toml; then
  echo "ERROR: Cargo.toml must pin sqlparser to an exact version (=x.y.z)"
  exit 1
fi

# 3b. SQLPARSER_VERSION in keel-grammar must match the exact Cargo.toml pin
cargo_pin=$(sed -nE 's/^sqlparser[[:space:]]*=[[:space:]]*"=([0-9]+\.[0-9]+\.[0-9]+)".*/\1/p' Cargo.toml)
const_pin=$(sed -nE 's/^pub const SQLPARSER_VERSION: &str = "([^"]+)";.*/\1/p' crates/keel-grammar/src/lib.rs)
if [ -z "$cargo_pin" ] || [ "$cargo_pin" != "$const_pin" ]; then
  echo "ERROR: keel_grammar::SQLPARSER_VERSION ('$const_pin') must equal the Cargo.toml sqlparser pin ('$cargo_pin')"
  exit 1
fi

# 4. Validate all JSON schemas parse cleanly
python3 -c '
import glob, json, sys
files = sorted(glob.glob("schemas/*.json"))
if not files:
    print("ERROR: no schema files found in schemas/", file=sys.stderr)
    sys.exit(1)
for f in files:
    with open(f, "r", encoding="utf-8") as fh:
        json.load(fh)
print(f"Validated {len(files)} JSON schema files.")
'

# 5. Check DCO Signed-off-by on all commits in HEAD
missing_dco=0
while IFS= read -r sha; do
  if ! git log -1 --format=%B "$sha" | grep -qE '^Signed-off-by: .+ <.+@.+>$'; then
    echo "ERROR: commit $sha is missing a DCO Signed-off-by trailer"
    missing_dco=1
  fi
done < <(git rev-list HEAD)

if [ "$missing_dco" -ne 0 ]; then
  exit 1
fi

echo "All repository hygiene checks passed."
