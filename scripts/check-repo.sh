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

# 3c. Enforce zero serde_json arbitrary_precision anywhere in workspace Cargo.toml or Cargo.lock
if grep -q 'arbitrary_precision' Cargo.toml Cargo.lock; then
  echo "ERROR: serde_json arbitrary_precision is forbidden in workspace Cargo.toml/Cargo.lock"
  exit 1
fi

# 3d. Enforce keel-foia version pin, digests, #![forbid(unsafe_code)], and float ban
foia_cargo_ver=$(sed -nE 's/^version[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' crates/keel-foia/Cargo.toml | head -n1)
foia_const_ver=$(sed -nE 's/^pub const KEEL_FOIA_VERSION: &str = "([^"]+)";.*/\1/p' crates/keel-foia/src/lib.rs)
if [ -z "$foia_cargo_ver" ] || [ "$foia_cargo_ver" != "$foia_const_ver" ]; then
  echo "ERROR: keel_foia::KEEL_FOIA_VERSION ('$foia_const_ver') must match crates/keel-foia/Cargo.toml ('$foia_cargo_ver')"
  exit 1
fi

if ! grep -q '#!\[forbid(unsafe_code)\]' crates/keel-foia/src/lib.rs; then
  echo "ERROR: crates/keel-foia/src/lib.rs must enforce #![forbid(unsafe_code)]"
  exit 1
fi

if ! grep -qE 'disallowed-types\s*=\s*\["f32",\s*"f64"\]' crates/keel-foia/clippy.toml; then
  echo "ERROR: crates/keel-foia/clippy.toml must set disallowed-types = [\"f32\", \"f64\"]"
  exit 1
fi

foia_cat_actual=$(shasum -a 256 packs/gov-foia-cui-v1/catalog-v1.json | awk '{print $1}')
foia_cat_const=$(python3 -c 'import re; s=open("crates/keel-foia/src/catalog_data.rs").read(); m=re.search(r"pub const CATALOG_SHA256: &str =\s*\"([0-9a-f]{64})\";", s); print(m.group(1) if m else "")')
if [ -z "$foia_cat_const" ] || [ "$foia_cat_actual" != "$foia_cat_const" ]; then
  echo "ERROR: keel_foia::CATALOG_SHA256 ('$foia_cat_const') must match packs/gov-foia-cui-v1/catalog-v1.json ('$foia_cat_actual')"
  exit 1
fi

foia_schema_actual=$(shasum -a 256 schemas/keel-foia-triage-package-v1.schema.json | awk '{print $1}')
foia_schema_const=$(python3 -c 'import re; s=open("crates/keel-foia/src/catalog_data.rs").read(); m=re.search(r"pub const PACKAGE_SCHEMA_SHA256: &str =\s*\"([0-9a-f]{64})\";", s); print(m.group(1) if m else "")')
if [ -z "$foia_schema_const" ] || [ "$foia_schema_actual" != "$foia_schema_const" ]; then
  echo "ERROR: keel_foia::PACKAGE_SCHEMA_SHA256 ('$foia_schema_const') must match schemas/keel-foia-triage-package-v1.schema.json ('$foia_schema_actual')"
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
