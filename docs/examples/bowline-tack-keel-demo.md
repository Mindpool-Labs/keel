# Bowline, Tack, and Keel: local demo

This guide shows how the three layers fit together. It also shows how to run the
Keel part on one machine. The script `scripts/demo-local.sh` runs without a model.
Bowline and Tack are separate components. This demo does not run them.

## The three layers

```text
  Caller (BI tool, coding agent, gateway)
        │
        ▼
  Tack  (advisory signals, bowline-tack-signals-v1)
        │  advisory only: no dispatch authority
        ▼
  Bowline  (deterministic placement, owned tier first)
        │  reads Keel metadata: content-free
        ▼
  Keel  (local daemon or MCP server, inside the trust boundary)
        ├─ /v1/keel/metadata   supply metadata, no content
        ├─ /v1/keel/validate   AST and access checks, no model
        └─ /v1/keel/sql        local model, then the same checks
```

Each layer has one job:

| Layer | Job | Sees content? |
|---|---|---|
| Tack | Gives advisory signals about a request | Inside its own boundary |
| Bowline | Picks a tier with fixed rules | No. It sees metadata only |
| Keel | Generates and checks one read-only query | Yes, inside the host only |

This demo does not test network egress. Full zero-egress verification runs a
prebuilt `--features checkpoint` binary in a network-denied sandbox.

## What the script runs

The script builds one synthetic release bundle in a temp directory. The
bundle holds no model. It runs the `validate` and `verify` commands and one
refused daemon start. It does not run `keel mcp`. It queries the daemon over
the socket only when given a real release (see the environment variables in
the script header).

| Step | Command | Expected exit |
|---|---|---|
| 1 | `keel validate` on an allowed query | `0` |
| 2 | `keel validate` on a `SELECT *` query | `1` (`wildcard_forbidden`) |
| 3 | `keel verify` with the right pin | `0` |
| 4 | `keel verify` with a wrong pin | `2` (`acceptance_pin_mismatch`) |
| 5 | `keel verify` on a copy with one extra byte in the weights | `2` (`weights_digest_mismatch`) |
| 6 | `keel daemon` on the synthetic bundle | `2`, and no socket file |
| 7 | Daemon query over the socket | Runs only with a real release |

Exit `2` means a fault. The fault prints one fixed code on stderr.

## Run it

From the repository root:

```sh
cargo build -p keel
KEEL_BIN=target/debug/keel ./scripts/demo-local.sh
```

Without `KEEL_BIN`, the script uses `target/debug/keel` when that file exists.
Otherwise it runs `cargo build --offline -p keel` first. The script removes
its temp directory when it exits.

## Query a real release over the socket

A real release needs a checkpoint build and model files. Build with the
feature, then start the daemon:

```sh
cargo build -p keel --features checkpoint

target/debug/keel daemon \
  --release-dir "$RELEASE_DIR" \
  --acceptance "$RELEASE_DIR/acceptance.json" \
  --fit "$RELEASE_DIR/fit.json" \
  --pinned-acceptance-sha256 "$PIN" \
  --policy "$POLICY" \
  --socket "$SOCK"
```

The daemon checks the bundle before it binds the socket. It fails closed on any
mismatch. The socket file has mode `0600`. Its parent directory must have mode
`0700` or stricter, so only the owning user can reach the socket.

Then send requests with `curl`:

```sh
curl -s --unix-socket "$SOCK" http://keel/healthz
curl -s --unix-socket "$SOCK" http://keel/v1/keel/metadata
curl -s -i --unix-socket "$SOCK" \
  -H 'Content-Type: application/json' \
  --data-binary @validate.json \
  http://keel/v1/keel/validate
```

The socket path must not contain `..` or a symlink, and the socket path must not
already exist. On macOS, `$TMPDIR` sits under a symlink. Resolve the directory
first with `cd -P` and `pwd -P`. Create the directory with `chmod 0700`.

Each request needs a `Host` header when it uses HTTP/1.1. Header values may not
hold control bytes other than tab.

## Endpoints

| Method | Path | Result |
|---|---|---|
| `GET` | `/healthz` | `{"status":"ok"}` |
| `GET` | `/v1/keel/metadata` | Content-free supply metadata |
| `POST` | `/v1/keel/validate` | Checks one query. No model runs. |
| `POST` | `/v1/keel/sql` | Generates one query, then checks it |
| `POST` | `/v1/chat/completions` | Same as `/v1/keel/sql`, in chat form |

Every SQL response carries an `x-keel-status` header. The value is `sql`,
`abstain`, or `refuse`. The body is always a `KeelSqlResponseV1` object.

The chat route accepts one `user` message. The message content is a
`KeelSqlRequestV1` JSON string. Streaming is refused with `400`.

## MCP over stdio

`keel mcp` takes the same release and policy arguments. It needs a checkpoint
build and a real release. It reads one JSON-RPC message per line on stdin:

```sh
printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"tools/list"}' \
  | target/debug/keel mcp \
      --release-dir "$RELEASE_DIR" \
      --acceptance "$RELEASE_DIR/acceptance.json" \
      --fit "$RELEASE_DIR/fit.json" \
      --pinned-acceptance-sha256 "$PIN" \
      --policy "$POLICY"
```

The server offers two tools: `keel_generate_sql` and `keel_validate_sql`.

## Limits

- The daemon handles one request at a time.
- Each connection carries one request, and the server answers with `Connection: close`.
- The request head is capped at 8 KiB. The body is capped at 64 KiB.
- Reading one whole request has a 30-second deadline, counted from accept.
- Writing one whole response has its own 30-second deadline.
- The MCP server reads at most 128 KiB per line. A longer line gets one error
  reply, and the session ends.
- The daemon and the MCP server log no prompts, schemas, SQL, or table names.

## What this demo does not prove

- It does not show model quality. The synthetic bundle has no model.
- It does not run Tack or Bowline.
- It does not check that a real release is calibrated. That is the job of the
  evaluation harness.
