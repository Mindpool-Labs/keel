#!/usr/bin/env python3
"""Clean-room synthetic pool generator for Keel gov-oscal-v1 (Spec 02 §6.2).

Strictly separate from tools/oscal_oracle.py (imports OscalOracle solely to
validate every generated extractable item and confirm every negative item is
rejected by the independent oracle).

Produces 30 strictly disjoint synthetic systems across:
  - train.jsonl       (20 systems): 1,200 items (960 extractable + 240 abstain)
  - calibration.jsonl (4 systems):    208 items (165 extractable +  43 abstain)
  - sealed_test.jsonl (6 systems):    432 items (330 extractable = 110x3 + 102 negative)
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import pathlib
import random
import re
import sys
from typing import Any

# Import standalone independent oracle strictly for post-generation verification.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oscal_oracle import OracleParseError, OscalOracle, OscalPolicy  # noqa: E402

TRAIN_SYSTEMS = [
    "Aegis Telemetry Hub",
    "Boreal Grants Portal",
    "Cinder Case Ledger",
    "Delta Customs Broker",
    "Echelon Fleet Registry",
    "Falcon Payroll Vault",
    "Granite Permit Engine",
    "Helios Aviation Dispatch",
    "Iridium Freight Monitor",
    "Juniper Tax Clearinghouse",
    "Kestrel Citizen Gateway",
    "Lumen Hydro Grid",
    "Meridian Transit Core",
    "Nimbus Weather Archive",
    "Onyx Procurement Desk",
    "Polaris Maritime Index",
    "Quartz Benefits Hub",
    "Redwood Forestry GIS",
    "Solstice Energy Tracker",
    "Trident Coastal Radar",
]

CAL_SYSTEMS = [
    "Vanguard Parcel Switch",
    "Wavelength Spectrum DB",
    "Xenon Rail Dispatch",
    "Zephyr Border Ledger",
]

TEST_SYSTEMS = [
    "Cobalt Treasury Mesh",
    "Driftwood Harbor Log",
    "Estuary Water Telemetry",
    "Keystone Archive Vault",
    "Northstar Patent Desk",
    "Summit Bridge Inspector",
]

# Disjoint vocabulary banks per split to ensure masked 3-gram Jaccard < 0.25.
SPLIT_VOCAB: dict[str, dict[str, list[str]]] = {
    "train": {
        "roles": [
            "Identity Operations Lead",
            "Platform Engineering Lead",
            "Cloud Security Architect",
            "Database Reliability Lead",
            "Network Defense Engineer",
            "Enterprise Systems Manager",
        ],
        "assessors": [
            "Independent Security Evaluator",
            "Third-Party Readiness Reviewer",
            "Lead Compliance Examiner",
            "Technical Controls Tester",
        ],
        "stmt_verbs": [
            "Enforces automated provisioning checks across",
            "Maintains signed baseline configurations for",
            "Captures immutable syslog streams from",
            "Applies hardware-backed cryptographic modules to",
            "Requires dual-party approval workflows for",
            "Runs continuous vulnerability scans against",
        ],
        "stmt_nouns": [
            "privileged directory accounts",
            "production container workloads",
            "boundary ingress gateways",
            "encrypted relational clusters",
            "federated service endpoints",
            "managed endpoint workstations",
        ],
        "ev_titles": [
            "Quarterly Access Review Roster",
            "Automated Policy Compliance Snapshot",
            "Hardware Token Enrollment Export",
            "Signed Configuration Baseline Report",
            "Centralized Audit Retention Ledger",
            "Boundary Firewall Rule Inventory",
        ],
        "ev_prefixes": ["ssp-ev", "ctrl-art", "ops-rec", "cfg-snap"],
        "weaknesses": [
            "Stale service credentials exceed rotation window",
            "Unpatched TLS cipher suites on staging load balancer",
            "Missing MFA enforcement on legacy batch console",
            "Delayed audit log forwarding from remote branch collector",
            "Incomplete asset inventory tags on ephemeral worker nodes",
            "Manual exception tracking for privileged session timeouts",
        ],
        "milestones": [
            "Deploy automated credential rotation playbook",
            "Patch ingress proxy cipher profile and restart",
            "Enable FIDO2 token policy for console operators",
            "Verify real-time collector pipeline throughput",
            "Reconcile cloud asset metadata via CI hook",
            "Complete regression testing and close change ticket",
        ],
        "obs_notes": [
            "Verified live policy export matches baseline parameters",
            "Confirmed log collector timestamps align with NTP source",
            "Observed failed login lockout after three attempts",
            "Reviewed signed change approvals for sample window",
            "Tested key rotation job execution in isolated enclave",
            "Inspected access control lists on production namespace",
        ],
        "obs_prefixes": ["obs-ev", "sar-log", "chk-art"],
    },
    "calibration": {
        "roles": [
            "Mission Assurance Officer",
            "Infrastructure Custody Owner",
            "Site Hardening Coordinator",
            "Cyber Hygiene Custodian",
        ],
        "assessors": [
            "External Verification Specialist",
            "Accreditation Field Auditor",
        ],
        "stmt_verbs": [
            "Governs lifecycle deprovisioning procedures over",
            "Validates signed firmware manifests on",
            "Forwards tamper-evident event records for",
            "Isolates administrative management traffic across",
        ],
        "stmt_nouns": [
            "dedicated enclave hypervisors",
            "regional message brokers",
            "restricted archival buckets",
            "segmented telemetry relays",
        ],
        "ev_titles": [
            "Enclave Hardening Verification Packet",
            "Custodian Privilege Recertification Sheet",
            "Telemetry Forwarding Health Extract",
            "Signed Firmware Inventory Digest",
        ],
        "ev_prefixes": ["cal-pkg", "ver-doc"],
        "weaknesses": [
            "Excessive idle timeout on bastion jump host",
            "Unsigned container image found in canary registry",
            "Backup restore drill overdue for secondary region",
            "Shared read-only token present in build runner",
        ],
        "milestones": [
            "Lower bastion idle disconnect threshold to 15 minutes",
            "Enforce cosign admission controller across canary",
            "Execute tabletop and live regional restore validation",
            "Replace static runner token with short-lived OIDC",
        ],
        "obs_notes": [
            "Examined jump host sshd configuration and session logs",
            "Validated admission webhook denial of unsigned image",
            "Checked secondary vault replication lag metrics",
            "Confirmed build pipeline mints ephemeral credentials",
        ],
        "obs_prefixes": ["cal-sar", "cal-obs"],
    },
    "sealed_test": {
        "roles": [
            "Federal System Steward",
            "Zero-Trust Operations Director",
            "Security Baseline Custodian",
            "Enclave Governance Principal",
            "Boundary Engineering Chief",
            "Continuity Readiness Director",
        ],
        "assessors": [
            "Authorized Assessment Practitioner",
            "Independent Controls Verifier",
            "Accredited Technical Inspector",
        ],
        "stmt_verbs": [
            "Mandates strict least-privilege separation within",
            "Establishes deterministic checksum attestation for",
            "Streams cryptographically chained telemetry from",
            "Restricts lateral east-west connectivity between",
            "Audits quarterly entitlement attestations covering",
            "Automates immediate revocation triggers across",
        ],
        "stmt_nouns": [
            "classified-adjacent analytics pods",
            "sovereign key management appliances",
            "agency document ingestion queues",
            "high-assurance API gateways",
            "hardened storage controllers",
            "isolated batch settlement workers",
        ],
        "ev_titles": [
            "Steward Entitlement Certification Dossier",
            "HSM Key Custody Attestation Bundle",
            "Gateway mTLS Enforcement Transcript",
            "Continuous Telemetry Integrity Proof",
            "Continuity Failover Drill Transcript",
            "Zero-Trust Policy Diff Memorandum",
        ],
        "ev_prefixes": ["seal-art", "fed-ev", "gov-proof"],
        "weaknesses": [
            "Certificate revocation cache TTL exceeds agency ceiling",
            "Unencrypted scratch volume attached to batch worker",
            "Missing hardware attestation on cold-standby node",
            "Orphaned contractor accounts retained past offboarding",
            "Outdated FIPS module version on archival gateway",
            "Alert routing gap for privileged role escalation",
        ],
        "milestones": [
            "Reduce OCSP stapling cache lifetime and validate",
            "Migrate scratch mount to FIPS-validated encrypted volume",
            "Enroll standby host into TPM remote attestation pool",
            "Automate HRIS termination webhook for immediate disable",
            "Upgrade archival gateway crypto library to validated build",
            "Wire escalation alerts into 24x7 SOC paging channel",
        ],
        "obs_notes": [
            "Inspected live OCSP responder headers and TTL bounds",
            "Verified LUKS volume metadata on mounted scratch disk",
            "Captured TPM quote signature during cold-boot test",
            "Sampled recent offboarding tickets against active roster",
            "Checked OpenSSL FIPS provider self-test output log",
            "Triggered synthetic escalation event and timed alert",
        ],
        "obs_prefixes": ["seal-obs", "gov-sar", "att-log"],
    },
}

MONTH_FULL = [
    "", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
MONTH_ABBR = [
    "", "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]

IMPL_STATUS_VARIANTS = [
    ("implemented", ["Implemented", "Fully Implemented"]),
    ("partially-implemented", ["Partially Implemented", "Partially-Implemented", "Partial"]),
    ("planned", ["Planned", "Planned Implementation"]),
    ("alternative", ["Alternative", "Alternative Implementation"]),
    ("not-applicable", ["Not Applicable", "Not-Applicable", "N/A"]),
]

ORIG_VARIANTS = [
    ("sp-corporate", ["Service Provider Corporate", "SP-Corporate", "SP Corporate"]),
    ("sp-system", ["Service Provider System Specific", "SP-System", "System-Specific"]),
    ("customer-configured", ["Configured by Customer", "Customer-Configured"]),
    ("customer-provided", ["Provided by Customer", "Customer-Provided"]),
    ("inherited", ["Inherited", "SP-Inherited", "Inherited from Infrastructure"]),
]

RISK_VARIANTS = [
    ("low", ["Low", "Low Risk"]),
    ("moderate", ["Moderate", "Moderate Risk", "Medium", "Medium Risk"]),
    ("high", ["High", "High Risk"]),
]

POAM_OPEN_VARIANTS = [
    ("open", ["Open"]),
    ("investigating", ["Investigating"]),
    ("remediating", ["Remediating", "In Progress"]),
    ("deviation-requested", ["Deviation Requested", "Deviation-Requested"]),
    ("deviation-approved", ["Deviation Approved", "Deviation-Approved"]),
]

POAM_CLOSED_VARIANTS = [
    ("closed", ["Closed", "Remediated", "Completed"]),
]

FINDING_STATUS_VARIANTS = [
    ("satisfied", ["Satisfied", "Pass", "Passed", "Met"]),
    ("not-satisfied", ["Not Satisfied", "Not-Satisfied", "Other Than Satisfied", "Fail", "Failed", "Not Met"]),
]

METHOD_VARIANTS = [
    ("EXAMINE", ["Examine", "Document Review"]),
    ("INTERVIEW", ["Interview", "Personnel Interview"]),
    ("TEST", ["Test", "Technical Test", "Automated Test"]),
]


def fmt_date(d: datetime.date, style: int) -> str:
    if style == 0:
        return d.strftime("%Y-%m-%d")
    if style == 1:
        return f"{MONTH_FULL[d.month]} {d.day}, {d.year}"
    if style == 2:
        return f"{MONTH_ABBR[d.month]} {d.day}, {d.year}"
    return f"{d.day} {MONTH_FULL[d.month]} {d.year}"


def fmt_control_source(cid: str, rng: random.Random) -> str:
    if "." in cid:
        base, enh = cid.split(".", 1)
        choice = rng.randint(0, 2)
        if choice == 0:
            return f"{base.upper()}({enh})"
        if choice == 1:
            return f"{base.upper()}.{enh}"
        return f"{base}.{enh}"
    return cid.upper() if rng.randint(0, 1) == 0 else cid


def fmt_statement_source(cid: str, sid: str, rng: random.Random) -> str:
    prefix = f"{cid}_smt"
    if sid == prefix:
        return sid.upper() if rng.randint(0, 1) == 0 else "smt"
    suffix = sid[len(prefix) + 1 :]
    choice = rng.randint(0, 2)
    if choice == 0:
        return sid
    if choice == 1:
        return suffix
    return f"({suffix})" if "." not in suffix else suffix


def fmt_objective_source(cid: str, oid: str, rng: random.Random) -> str:
    prefix = f"{cid}_obj"
    if oid == prefix:
        return oid if rng.randint(0, 1) == 0 else "obj"
    dot_prefix = f"{prefix}."
    if oid.startswith(dot_prefix):
        suffix = oid[len(dot_prefix) :]
        return oid if rng.randint(0, 1) == 0 else suffix
    return oid


def render_heading(name: str, style: int) -> str:
    if style == 0:
        return f"{name}:"
    if style == 1:
        return f"[{name}]"
    return f"## {name}"


def render_section(
    name: str,
    headers: tuple[str, ...],
    rows: list[list[str]],
    heading_style: int,
    layout: int,
) -> list[str]:
    """layout: 0=pipe+divider, 1=pipe no divider, 2=bullet rows."""
    lines = [render_heading(name, heading_style)]
    if layout in (0, 1):
        lines.append("| " + " | ".join(headers) + " |")
        if layout == 0:
            lines.append("| " + " | ".join("---" for _ in headers) + " |")
        for row in rows:
            lines.append("| " + " | ".join(row) + " |")
    else:
        for row in rows:
            lines.append("- " + " | ".join(row))
    return lines


def make_compact_anchor(doc: str, span: dict[str, int], canonical_value: str) -> dict[str, str]:
    doc_bytes = doc.encode("utf-8")
    s, e = span["start"], span["end"]
    quote = doc_bytes[s:e].decode("utf-8")
    if doc.count(quote) == 1:
        anchor = quote
    else:
        # Try tightest unique window around [s, e) where quote occurs exactly once inside anchor.
        best: str | None = None
        # First try small left/right byte expansions (handles single-letter quotes like 'a' or 'c')
        for total in range(1, 40):
            for lp in range(0, min(total, 20) + 1):
                rp = total - lp
                ls = max(0, s - lp)
                re_ = min(len(doc_bytes), e + rp)
                while ls > 0 and (doc_bytes[ls] & 0xC0) == 0x80:
                    ls -= 1
                while re_ < len(doc_bytes) and (doc_bytes[re_] & 0xC0) == 0x80:
                    re_ += 1
                cand = doc_bytes[ls:re_].decode("utf-8")
                if (
                    len(cand.encode("utf-8")) <= 512
                    and cand.count(quote) == 1
                    and doc.count(cand) == 1
                ):
                    best = cand
                    break
            if best is not None:
                break
        if best is None:
            # Try containing line or wider asymmetric windows
            line_start = doc_bytes.rfind(b"\n", 0, s)
            line_start = 0 if line_start == -1 else line_start + 1
            line_end = doc_bytes.find(b"\n", e)
            if line_end == -1:
                line_end = len(doc_bytes)
            if line_end > line_start and doc_bytes[line_end - 1 : line_end] == b"\r":
                line_end -= 1
            line_text = doc_bytes[line_start:line_end].decode("utf-8")
            if (
                len(line_text.encode("utf-8")) <= 512
                and line_text.count(quote) == 1
                and doc.count(line_text) == 1
            ):
                best = line_text
        if best is None:
            raise RuntimeError(f"Could not construct unique anchor for quote={quote!r}")
        anchor = best
    assert doc.count(anchor) == 1, f"anchor not unique: {anchor!r}"
    assert anchor.count(quote) == 1, f"quote not unique in anchor: {quote!r} in {anchor!r}"
    return {"value": canonical_value, "anchor": anchor, "quote": quote}


def build_model_target_from_extraction(doc: str, ext: dict[str, Any]) -> dict[str, Any]:
    dt = ext["doc_type"]
    if dt == "ssp_control_implementation":
        m_ext: dict[str, Any] = {
            "doc_type": dt,
            "system_name": make_compact_anchor(doc, ext["system_name"]["span"], ext["system_name"]["value"]),
            "control_id": make_compact_anchor(doc, ext["control_id"]["span"], ext["control_id"]["value"]),
            "implementation_status": make_compact_anchor(
                doc, ext["implementation_status"]["span"], ext["implementation_status"]["value"]
            ),
            "control_origination": make_compact_anchor(
                doc, ext["control_origination"]["span"], ext["control_origination"]["value"]
            ),
            "responsible_role": make_compact_anchor(
                doc, ext["responsible_role"]["span"], ext["responsible_role"]["value"]
            ),
            "last_reviewed_date": make_compact_anchor(
                doc, ext["last_reviewed_date"]["span"], ext["last_reviewed_date"]["value"]
            ),
            "statements": [
                {
                    "statement_id": make_compact_anchor(
                        doc, st["statement_id"]["span"], st["statement_id"]["value"]
                    ),
                    "description": make_compact_anchor(
                        doc, st["description"]["span"], st["description"]["value"]
                    ),
                }
                for st in ext["statements"]
            ],
            "evidence_refs": [
                {
                    "title": make_compact_anchor(doc, ev["title"]["span"], ev["title"]["value"]),
                    "artifact_ref": make_compact_anchor(
                        doc, ev["artifact_ref"]["span"], ev["artifact_ref"]["value"]
                    ),
                }
                for ev in ext["evidence_refs"]
            ],
        }
    elif dt == "poam_item":
        m_ext = {
            "doc_type": dt,
            "system_name": make_compact_anchor(doc, ext["system_name"]["span"], ext["system_name"]["value"]),
            "poam_id": make_compact_anchor(doc, ext["poam_id"]["span"], ext["poam_id"]["value"]),
            "control_id": make_compact_anchor(doc, ext["control_id"]["span"], ext["control_id"]["value"]),
            "weakness_title": make_compact_anchor(
                doc, ext["weakness_title"]["span"], ext["weakness_title"]["value"]
            ),
            "risk_level": make_compact_anchor(doc, ext["risk_level"]["span"], ext["risk_level"]["value"]),
            "poam_status": make_compact_anchor(doc, ext["poam_status"]["span"], ext["poam_status"]["value"]),
            "detected_date": make_compact_anchor(
                doc, ext["detected_date"]["span"], ext["detected_date"]["value"]
            ),
            "scheduled_completion_date": make_compact_anchor(
                doc,
                ext["scheduled_completion_date"]["span"],
                ext["scheduled_completion_date"]["value"],
            ),
            "remediation_owner": make_compact_anchor(
                doc, ext["remediation_owner"]["span"], ext["remediation_owner"]["value"]
            ),
        }
        if "actual_completion_date" in ext:
            m_ext["actual_completion_date"] = make_compact_anchor(
                doc,
                ext["actual_completion_date"]["span"],
                ext["actual_completion_date"]["value"],
            )
        m_ext["milestones"] = [
            {
                "description": make_compact_anchor(
                    doc, ms["description"]["span"], ms["description"]["value"]
                ),
                "target_date": make_compact_anchor(
                    doc, ms["target_date"]["span"], ms["target_date"]["value"]
                ),
            }
            for ms in ext["milestones"]
        ]
    else:
        m_ext = {
            "doc_type": dt,
            "system_name": make_compact_anchor(doc, ext["system_name"]["span"], ext["system_name"]["value"]),
            "finding_id": make_compact_anchor(doc, ext["finding_id"]["span"], ext["finding_id"]["value"]),
            "control_id": make_compact_anchor(doc, ext["control_id"]["span"], ext["control_id"]["value"]),
            "objective_id": make_compact_anchor(
                doc, ext["objective_id"]["span"], ext["objective_id"]["value"]
            ),
            "finding_status": make_compact_anchor(
                doc, ext["finding_status"]["span"], ext["finding_status"]["value"]
            ),
            "assessment_method": make_compact_anchor(
                doc, ext["assessment_method"]["span"], ext["assessment_method"]["value"]
            ),
            "assessor_role": make_compact_anchor(
                doc, ext["assessor_role"]["span"], ext["assessor_role"]["value"]
            ),
            "observations": [
                {
                    "observation_id": make_compact_anchor(
                        doc, ob["observation_id"]["span"], ob["observation_id"]["value"]
                    ),
                    "collected_at": make_compact_anchor(
                        doc, ob["collected_at"]["span"], ob["collected_at"]["value"]
                    ),
                    "description": make_compact_anchor(
                        doc, ob["description"]["span"], ob["description"]["value"]
                    ),
                    "evidence_ref": make_compact_anchor(
                        doc, ob["evidence_ref"]["span"], ob["evidence_ref"]["value"]
                    ),
                }
                for ob in ext["observations"]
            ],
        }
    return {"status": "extract", "extraction": m_ext}


class CatalogIndex:
    """Indexes active controls with their valid statement and objective IDs."""

    def __init__(self, oracle: OscalOracle) -> None:
        self.stmts_by_ctrl: dict[str, list[str]] = {}
        self.objs_by_ctrl: dict[str, list[str]] = {}
        for sid in sorted(oracle.active_statements):
            cid = sid.split("_smt", 1)[0]
            if cid in oracle.active_controls:
                self.stmts_by_ctrl.setdefault(cid, []).append(sid)
        for oid in sorted(oracle.active_objectives):
            cid = oid.split("_obj", 1)[0]
            if cid in oracle.active_controls:
                self.objs_by_ctrl.setdefault(cid, []).append(oid)
        self.ssp_controls = sorted(c for c, s in self.stmts_by_ctrl.items() if len(s) >= 1)
        self.poam_controls = sorted(oracle.active_controls)
        self.ar_controls = sorted(c for c, o in self.objs_by_ctrl.items() if len(o) >= 1)
        self.withdrawn = sorted(oracle.withdrawn_controls)


def build_ssp_item(
    rng: random.Random,
    oracle: OscalOracle,
    cidx: CatalogIndex,
    split: str,
    system: str,
    idx: int,
) -> dict[str, Any]:
    vocab = SPLIT_VOCAB[split]
    cid = cidx.ssp_controls[(idx * 7 + rng.randint(0, 11)) % len(cidx.ssp_controls)]
    avail_stmts = cidx.stmts_by_ctrl[cid]
    n_stmts = min(len(avail_stmts), rng.randint(1, 3))
    chosen_stmts = rng.sample(avail_stmts, n_stmts)
    n_ev = rng.randint(1, 3)

    _, impl_choices = rng.choice(IMPL_STATUS_VARIANTS)
    _, orig_choices = rng.choice(ORIG_VARIANTS)
    impl_src = rng.choice(impl_choices)
    orig_src = rng.choice(orig_choices)
    role = rng.choice(vocab["roles"])
    rev_date = datetime.date(2025, 1, 15) + datetime.timedelta(days=rng.randint(0, 460))
    date_style = (idx + (0 if split == "train" else (1 if split == "calibration" else 2))) % 4
    rev_src = fmt_date(rev_date, date_style)

    scalars = [
        (f"{'System Name' if (idx + 0) % 2 == 0 else 'System'}: {system}"),
        (f"{'Control ID' if (idx + 1) % 2 == 0 else 'Control'}: {fmt_control_source(cid, rng)}"),
        (f"{'Implementation Status' if (idx + 0) % 2 == 0 else 'Status'}: {impl_src}"),
        (f"{'Control Origination' if (idx + 1) % 2 == 0 else 'Origination'}: {orig_src}"),
        (f"{'Responsible Role' if (idx + 0) % 2 == 0 else 'Owner'}: {role}"),
        (f"{'Last Reviewed Date' if (idx + 1) % 2 == 0 else 'Reviewed Date'}: {rev_src}"),
    ]
    rng.shuffle(scalars)

    stmt_rows = []
    for j, sid in enumerate(chosen_stmts):
        verb = vocab["stmt_verbs"][(idx + j) % len(vocab["stmt_verbs"])]
        noun = vocab["stmt_nouns"][(idx * 3 + j) % len(vocab["stmt_nouns"])]
        stmt_rows.append([fmt_statement_source(cid, sid, rng), f"{verb} {noun} ({cid}-{j + 1})"])

    ev_rows = []
    for j in range(n_ev):
        title = vocab["ev_titles"][(idx + j) % len(vocab["ev_titles"])]
        pfx = vocab["ev_prefixes"][(idx + j) % len(vocab["ev_prefixes"])]
        ev_rows.append([f"{title} #{idx + 1}-{j + 1}", f"{pfx}/{cid.replace('.', '_')}/rev{j + 1}_{idx + 10}.pdf"])

    h_style = (idx + {"train": 0, "calibration": 1, "sealed_test": 2}[split]) % 3
    layout = (idx + {"train": 0, "calibration": 1, "sealed_test": 2}[split]) % 3
    eol = "\r\n" if (idx % 5 == 4) else "\n"
    template_id = f"ssp_{split}_l{layout}_h{h_style}_d{date_style}"

    sec_stmt = render_section("Statements", ("Statement ID", "Description"), stmt_rows, h_style, layout)
    sec_ev = render_section("Evidence", ("Title", "Artifact Ref"), ev_rows, h_style, (layout + 1) % 3)
    blocks = [scalars, sec_stmt, sec_ev] if idx % 2 == 0 else [scalars, sec_ev, sec_stmt]
    doc = (eol + eol).join(eol.join(b) for b in blocks) + eol

    parsed = oracle.parse_and_synthesize("ssp_control_implementation", doc)
    target = build_model_target_from_extraction(doc, parsed["extraction"])
    return {
        "id": f"oscal-{split}-ssp-{idx:04d}",
        "split": split,
        "system": system,
        "template_id": template_id,
        "doc_type": "ssp_control_implementation",
        "document_text": doc,
        "expected_status": "extract",
        "model_target": target,
        "oracle_extraction": parsed["extraction"],
        "oracle_oscal_fragment": parsed["oscal_fragment"],
    }


def build_poam_item(
    rng: random.Random,
    oracle: OscalOracle,
    cidx: CatalogIndex,
    split: str,
    system: str,
    idx: int,
) -> dict[str, Any]:
    vocab = SPLIT_VOCAB[split]
    cid = cidx.poam_controls[(idx * 13 + rng.randint(0, 17)) % len(cidx.poam_controls)]
    poam_id = f"POAM-{2026}-{(idx + 1):04d}"
    weakness = f"{vocab['weaknesses'][idx % len(vocab['weaknesses'])]} ({cid.upper()} #{idx + 1})"
    _, risk_choices = rng.choice(RISK_VARIANTS)
    risk_src = rng.choice(risk_choices)

    is_closed = (idx % 4 == 0)
    if is_closed:
        _, st_choices = rng.choice(POAM_CLOSED_VARIANTS)
    else:
        _, st_choices = rng.choice(POAM_OPEN_VARIANTS)
    status_src = rng.choice(st_choices)

    detected = datetime.date(2025, 2, 1) + datetime.timedelta(days=rng.randint(0, 320))
    span_days = rng.randint(30, 150)
    scheduled = detected + datetime.timedelta(days=span_days)
    actual = detected + datetime.timedelta(days=rng.randint(5, span_days)) if is_closed else None
    owner = rng.choice(vocab["roles"])

    date_style = (idx + {"train": 0, "calibration": 1, "sealed_test": 3}[split]) % 4
    lbl_variant = idx % 2
    scalars = [
        f"{'System Name' if (idx + 0) % 2 == 0 else 'System'}: {system}",
        f"{'POA&M ID' if (idx + 1) % 2 == 0 else 'POAM ID'}: {poam_id}",
        f"{'Control ID' if (idx + 0) % 2 == 0 else 'Control'}: {fmt_control_source(cid, rng)}",
        f"{'Weakness Title' if (idx + 1) % 2 == 0 else 'Weakness'}: {weakness}",
        f"{'Risk Level' if (idx + 0) % 2 == 0 else 'Severity'}: {risk_src}",
        f"{'POA&M Status' if (idx + 1) % 2 == 0 else 'Status'}: {status_src}",
        f"{'Detected Date' if (idx + 0) % 2 == 0 else 'Discovery Date'}: {fmt_date(detected, date_style)}",
        f"{'Scheduled Completion Date' if (idx + 1) % 2 == 0 else 'Scheduled Completion'}: {fmt_date(scheduled, (date_style + 1) % 4)}",
        f"{'Remediation Owner' if (idx + 0) % 2 == 0 else 'Owner'}: {owner}",
    ]
    if actual is not None:
        scalars.append(
            f"{'Actual Completion Date' if lbl_variant == 0 else 'Completion Date'}: {fmt_date(actual, (date_style + 2) % 4)}"
        )
    rng.shuffle(scalars)

    n_ms = rng.randint(2, 4)
    ms_rows = []
    for j in range(n_ms):
        step_day = detected + datetime.timedelta(days=max(1, ((j + 1) * span_days) // (n_ms + 1)))
        desc = f"{vocab['milestones'][(idx + j) % len(vocab['milestones'])]} for {vocab['stmt_nouns'][(idx + j) % len(vocab['stmt_nouns'])]} (phase {j + 1})"
        ms_rows.append([desc, fmt_date(step_day, (date_style + j) % 4)])

    h_style = (idx + 1) % 3
    layout = (idx + 1) % 3
    eol = "\r\n" if (idx % 6 == 5) else "\n"
    template_id = f"poam_{split}_l{layout}_h{h_style}_d{date_style}_{'c' if is_closed else 'o'}"

    sec_ms = render_section("Milestones", ("Description", "Target Date"), ms_rows, h_style, layout)
    doc = eol.join(scalars) + eol + eol + eol.join(sec_ms) + eol

    parsed = oracle.parse_and_synthesize("poam_item", doc)
    target = build_model_target_from_extraction(doc, parsed["extraction"])
    return {
        "id": f"oscal-{split}-poam-{idx:04d}",
        "split": split,
        "system": system,
        "template_id": template_id,
        "doc_type": "poam_item",
        "document_text": doc,
        "expected_status": "extract",
        "model_target": target,
        "oracle_extraction": parsed["extraction"],
        "oracle_oscal_fragment": parsed["oscal_fragment"],
    }


def build_assessment_item(
    rng: random.Random,
    oracle: OscalOracle,
    cidx: CatalogIndex,
    split: str,
    system: str,
    idx: int,
) -> dict[str, Any]:
    vocab = SPLIT_VOCAB[split]
    cid = cidx.ar_controls[(idx * 11 + rng.randint(0, 13)) % len(cidx.ar_controls)]
    oid = rng.choice(cidx.objs_by_ctrl[cid])
    finding_id = f"FND-{2026}-{(idx + 1):04d}"
    _, st_choices = rng.choice(FINDING_STATUS_VARIANTS)
    _, meth_choices = rng.choice(METHOD_VARIANTS)
    status_src = rng.choice(st_choices)
    method_src = rng.choice(meth_choices)
    assessor = rng.choice(vocab["assessors"])

    scalars = [
        f"{'System Name' if (idx + 0) % 2 == 0 else 'System'}: {system}",
        f"{'Finding ID' if (idx + 1) % 2 == 0 else 'Finding'}: {finding_id}",
        f"{'Control ID' if (idx + 0) % 2 == 0 else 'Control'}: {fmt_control_source(cid, rng)}",
        f"{'Objective ID' if (idx + 1) % 2 == 0 else 'Objective'}: {fmt_objective_source(cid, oid, rng)}",
        f"{'Finding Status' if (idx + 0) % 2 == 0 else 'Status'}: {status_src}",
        f"{'Assessment Method' if (idx + 1) % 2 == 0 else 'Method'}: {method_src}",
        f"{'Assessor Role' if (idx + 0) % 2 == 0 else 'Assessor'}: {assessor}",
    ]
    rng.shuffle(scalars)

    base_dt = datetime.datetime(2026, 1, 10, 9, 15, 0) + datetime.timedelta(
        days=rng.randint(0, 180), minutes=rng.randint(0, 400)
    )
    n_obs = rng.randint(2, 4)
    obs_rows = []
    for j in range(n_obs):
        obs_dt = base_dt + datetime.timedelta(minutes=17 * (j + 1), seconds=11 * (j + 1))
        ts_str = obs_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        obs_id = f"OBS-{(idx + 1):04d}-{j + 1}"
        note = f"{vocab['obs_notes'][(idx + j) % len(vocab['obs_notes'])]} on {vocab['stmt_nouns'][(idx + j) % len(vocab['stmt_nouns'])]} ({cid}-{j + 1})"
        pfx = vocab["obs_prefixes"][(idx + j) % len(vocab["obs_prefixes"])]
        eref = f"{pfx}/{finding_id.lower()}/obs_{j + 1}.json"
        obs_rows.append([obs_id, ts_str, note, eref])

    h_style = (idx + 2) % 3
    layout = (idx + 2) % 3
    eol = "\r\n" if (idx % 7 == 6) else "\n"
    template_id = f"ar_{split}_l{layout}_h{h_style}"

    sec_obs = render_section(
        "Observations",
        ("Observation ID", "Collected At", "Description", "Evidence Ref"),
        obs_rows,
        h_style,
        layout,
    )
    doc = eol.join(scalars) + eol + eol + eol.join(sec_obs) + eol

    parsed = oracle.parse_and_synthesize("assessment_finding", doc)
    target = build_model_target_from_extraction(doc, parsed["extraction"])
    return {
        "id": f"oscal-{split}-ar-{idx:04d}",
        "split": split,
        "system": system,
        "template_id": template_id,
        "doc_type": "assessment_finding",
        "document_text": doc,
        "expected_status": "extract",
        "model_target": target,
        "oracle_extraction": parsed["extraction"],
        "oracle_oscal_fragment": parsed["oscal_fragment"],
    }


def build_negative_item(
    rng: random.Random,
    oracle: OscalOracle,
    cidx: CatalogIndex,
    split: str,
    system: str,
    idx: int,
) -> dict[str, Any]:
    kind = idx % 10
    if kind == 0:
        # incomplete_document (missing Evidence section in SSP)
        doc_type = "ssp_control_implementation"
        reason = "incomplete_document"
        doc = (
            f"System Name: {system}\n"
            f"Control ID: AC-2\n"
            f"Implementation Status: Implemented\n"
            f"Control Origination: SP-System\n"
            f"Responsible Role: Security Lead\n"
            f"Last Reviewed Date: 2026-03-10\n\n"
            f"Statements:\n"
            f"- ac-2_smt.a | Managed account types are defined for {system}.\n"
        )
    elif kind == 1:
        # invalid_control_id (hallucinated or zero-padded)
        doc_type = "ssp_control_implementation"
        reason = "invalid_control_id"
        bad_cid = "AC-02" if idx % 2 == 0 else f"ZZ-{40 + (idx % 50)}"
        doc = (
            f"System Name: {system}\n"
            f"Control ID: {bad_cid}\n"
            f"Implementation Status: Implemented\n"
            f"Control Origination: SP-System\n"
            f"Responsible Role: Security Lead\n"
            f"Last Reviewed Date: 2026-03-11\n\n"
            f"Statements:\n"
            f"- a | Policy applies to {system}.\n\n"
            f"Evidence:\n"
            f"- Access Policy | ev/ac_policy_{idx}.pdf\n"
        )
    elif kind == 2:
        # withdrawn_control_id
        doc_type = "poam_item"
        reason = "withdrawn_control_id"
        wcid = cidx.withdrawn[idx % len(cidx.withdrawn)].upper()
        doc = (
            f"System Name: {system}\n"
            f"POA&M ID: POAM-W-{idx:04d}\n"
            f"Control ID: {wcid}\n"
            f"Weakness Title: Legacy control reference in {system}\n"
            f"Risk Level: Moderate\n"
            f"POA&M Status: Open\n"
            f"Detected Date: 2026-01-10\n"
            f"Scheduled Completion Date: 2026-05-10\n"
            f"Remediation Owner: Platform Owner\n\n"
            f"Milestones:\n"
            f"- Re-map requirement | 2026-03-01\n"
        )
    elif kind == 3:
        # ambiguous_status ("Critical" risk or ungrounded mixed status)
        doc_type = "poam_item" if idx % 2 == 0 else "assessment_finding"
        reason = "ambiguous_status"
        if doc_type == "poam_item":
            doc = (
                f"System Name: {system}\n"
                f"POA&M ID: POAM-CRIT-{idx:04d}\n"
                f"Control ID: SI-2\n"
                f"Weakness Title: Unpatched kernel package on {system}\n"
                f"Risk Level: Critical\n"
                f"POA&M Status: Open\n"
                f"Detected Date: 2026-02-01\n"
                f"Scheduled Completion Date: 2026-04-01\n"
                f"Remediation Owner: Systems Engineer\n\n"
                f"Milestones:\n"
                f"- Apply patch | 2026-03-01\n"
            )
        else:
            doc = (
                f"System Name: {system}\n"
                f"Finding ID: FND-AMB-{idx:04d}\n"
                f"Control ID: AU-2\n"
                f"Objective ID: au-2_obj.a\n"
                f"Finding Status: Partially Satisfied with Exceptions\n"
                f"Assessment Method: Examine\n"
                f"Assessor Role: Field Auditor\n\n"
                f"Observations:\n"
                f"- OBS-AMB-{idx} | 2026-03-01T10:00:00Z | Partial logs reviewed | sar/log_{idx}.json\n"
            )
    elif kind == 4:
        # ambiguous_date (slash numeric date or non-UTC timestamp)
        doc_type = "assessment_finding" if idx % 2 == 0 else "ssp_control_implementation"
        reason = "ambiguous_date"
        if doc_type == "assessment_finding":
            doc = (
                f"System Name: {system}\n"
                f"Finding ID: FND-TS-{idx:04d}\n"
                f"Control ID: AC-2\n"
                f"Objective ID: ac-2_obj.a\n"
                f"Finding Status: Satisfied\n"
                f"Assessment Method: Test\n"
                f"Assessor Role: Security Assessor\n\n"
                f"Observations:\n"
                f"- OBS-TS-{idx} | 2026-03-05 14:30 EST | Checked lockouts | sar/ts_{idx}.json\n"
            )
        else:
            doc = (
                f"System Name: {system}\n"
                f"Control ID: AC-2\n"
                f"Implementation Status: Implemented\n"
                f"Control Origination: SP-System\n"
                f"Responsible Role: Security Lead\n"
                f"Last Reviewed Date: 03/04/2026\n\n"
                f"Statements:\n"
                f"- ac-2_smt.a | Accounts reviewed for {system}.\n\n"
                f"Evidence:\n"
                f"- Access Log | ev/log_{idx}.pdf\n"
            )
    elif kind == 5:
        # date_order_invalid (scheduled < detected or milestone > scheduled)
        doc_type = "poam_item"
        reason = "date_order_invalid"
        if idx % 2 == 0:
            doc = (
                f"System Name: {system}\n"
                f"POA&M ID: POAM-DT-{idx:04d}\n"
                f"Control ID: CM-6\n"
                f"Weakness Title: Baseline drift on {system}\n"
                f"Risk Level: High\n"
                f"POA&M Status: Open\n"
                f"Detected Date: 2026-06-15\n"
                f"Scheduled Completion Date: 2026-05-01\n"
                f"Remediation Owner: Platform Owner\n\n"
                f"Milestones:\n"
                f"- Apply hardened baseline | 2026-05-15\n"
            )
        else:
            doc = (
                f"System Name: {system}\n"
                f"POA&M ID: POAM-MS-{idx:04d}\n"
                f"Control ID: CM-6\n"
                f"Weakness Title: Baseline drift on {system}\n"
                f"Risk Level: Moderate\n"
                f"POA&M Status: Remediating\n"
                f"Detected Date: 2026-02-01\n"
                f"Scheduled Completion Date: 2026-04-01\n"
                f"Remediation Owner: Platform Owner\n\n"
                f"Milestones:\n"
                f"- Apply hardened baseline | 2026-05-01\n"
            )
    elif kind == 6:
        # status_date_mismatch (closed without actual_completion_date, or open with actual)
        doc_type = "poam_item"
        reason = "status_date_mismatch"
        if idx % 2 == 0:
            doc = (
                f"System Name: {system}\n"
                f"POA&M ID: POAM-CL-{idx:04d}\n"
                f"Control ID: IA-2\n"
                f"Weakness Title: MFA gap on {system}\n"
                f"Risk Level: High\n"
                f"POA&M Status: Closed\n"
                f"Detected Date: 2026-01-10\n"
                f"Scheduled Completion Date: 2026-04-10\n"
                f"Remediation Owner: IAM Lead\n\n"
                f"Milestones:\n"
                f"- Enable MFA | 2026-03-01\n"
            )
        else:
            doc = (
                f"System Name: {system}\n"
                f"POA&M ID: POAM-OP-{idx:04d}\n"
                f"Control ID: IA-2\n"
                f"Weakness Title: MFA gap on {system}\n"
                f"Risk Level: Moderate\n"
                f"POA&M Status: Open\n"
                f"Detected Date: 2026-01-10\n"
                f"Scheduled Completion Date: 2026-04-10\n"
                f"Actual Completion Date: 2026-03-15\n"
                f"Remediation Owner: IAM Lead\n\n"
                f"Milestones:\n"
                f"- Enable MFA | 2026-03-01\n"
            )
    elif kind == 7:
        # multi_record_unsupported (duplicate Control ID or two records concatenated)
        doc_type = "ssp_control_implementation"
        reason = "multi_record_unsupported"
        doc = (
            f"System Name: {system}\n"
            f"Control ID: AC-2\n"
            f"Control ID: AU-2\n"
            f"Implementation Status: Implemented\n"
            f"Control Origination: SP-System\n"
            f"Responsible Role: Security Lead\n"
            f"Last Reviewed Date: 2026-03-01\n\n"
            f"Statements:\n"
            f"- ac-2_smt.a | Managed accounts.\n\n"
            f"Evidence:\n"
            f"- Roster | ev/r_{idx}.pdf\n"
        )
    elif kind == 8:
        # unsupported_layout (title banner / prose narrative)
        doc_type = "assessment_finding"
        reason = "unsupported_layout"
        doc = (
            f"ANNUAL SECURITY ASSESSMENT REPORT FOR {system.upper()}\n\n"
            f"During Q1 2026 the assessor reviewed control AC-2 for {system} and found "
            f"that account management procedures were generally effective with minor "
            f"documentation updates pending before authorization.\n"
        )
    else:
        # unsupported_document_type (SSP payload submitted as poam_item)
        doc_type = "poam_item"
        reason = "unsupported_document_type"
        doc = (
            f"System Name: {system}\n"
            f"Control ID: AC-2\n"
            f"Implementation Status: Implemented\n"
            f"Control Origination: SP-System\n"
            f"Responsible Role: Security Lead\n"
            f"Last Reviewed Date: 2026-03-10\n\n"
            f"Statements:\n"
            f"- ac-2_smt.a | Account provisioning enforced.\n\n"
            f"Evidence:\n"
            f"- Policy | ev/pol_{idx}.pdf\n"
        )

    # Verify independent oracle rejects this negative case!
    try:
        oracle.parse_and_synthesize(doc_type, doc)
    except OracleParseError:
        pass
    else:
        raise RuntimeError(f"Negative case unexpectedly parsed cleanly: kind={kind}, idx={idx}")

    return {
        "id": f"oscal-{split}-neg-{idx:04d}",
        "split": split,
        "system": system,
        "template_id": f"neg_{split}_k{kind}",
        "doc_type": doc_type,
        "document_text": doc,
        "expected_status": "abstain",
        "model_target": {"status": "abstain", "reason_code": reason},
    }


def minhash_jaccard(
    docs_a: list[str], docs_b: list[str], systems_a: list[str], systems_b: list[str]
) -> float:
    def shingles(doc: str, systems: list[str]) -> set[str]:
        masked = doc
        for s in systems:
            masked = masked.replace(s, "SYS")
        masked = re.sub(r"[0-9]+", "N", masked.lower())
        toks = re.findall(r"[a-z]+", masked)
        if len(toks) < 3:
            return set(toks)
        return {" ".join(toks[i : i + 3]) for i in range(len(toks) - 2)}

    sets_a = [shingles(d, systems_a) for d in docs_a[:60]]
    sets_b = [shingles(d, systems_b) for d in docs_b[:60]]
    max_j = 0.0
    for sa in sets_a:
        for sb in sets_b:
            union = len(sa | sb)
            if union:
                j = len(sa & sb) / union
                if j > max_j:
                    max_j = j
    return max_j


def generate_split(
    oracle: OscalOracle,
    cidx: CatalogIndex,
    split: str,
    systems: list[str],
    n_per_doc_type: int,
    n_negative: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for i in range(n_per_doc_type):
        sys_ssp = systems[(i * 3) % len(systems)]
        sys_poam = systems[(i * 3 + 1) % len(systems)]
        sys_ar = systems[(i * 3 + 2) % len(systems)]
        items.append(build_ssp_item(rng, oracle, cidx, split, sys_ssp, i))
        items.append(build_poam_item(rng, oracle, cidx, split, sys_poam, i))
        items.append(build_assessment_item(rng, oracle, cidx, split, sys_ar, i))
    for i in range(n_negative):
        sys_neg = systems[i % len(systems)]
        items.append(build_negative_item(rng, oracle, cidx, split, sys_neg, i))
    return items


def write_jsonl(path: pathlib.Path, items: list[dict[str, Any]]) -> str:
    data = "\n".join(json.dumps(item, ensure_ascii=False) for item in items) + "\n"
    raw = data.encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def build_all(
    nist_ref_dir: pathlib.Path, out_dir: pathlib.Path, seed: int = 20260409
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    oracle = OscalOracle(nist_ref_dir)
    cidx = CatalogIndex(oracle)

    # Disjointness invariant
    assert len(set(TRAIN_SYSTEMS) | set(CAL_SYSTEMS) | set(TEST_SYSTEMS)) == 30

    train = generate_split(oracle, cidx, "train", TRAIN_SYSTEMS, 320, 240, seed)
    cal = generate_split(oracle, cidx, "calibration", CAL_SYSTEMS, 55, 43, seed + 1)
    test = generate_split(oracle, cidx, "sealed_test", TEST_SYSTEMS, 110, 102, seed + 2)

    assert len(train) == 1200
    assert len(cal) == 208
    assert len(test) == 432

    train_docs = [x["document_text"] for x in train if x["expected_status"] == "extract"]
    cal_docs = [x["document_text"] for x in cal if x["expected_status"] == "extract"]
    test_docs = [x["document_text"] for x in test if x["expected_status"] == "extract"]

    max_j = max(
        minhash_jaccard(train_docs, cal_docs, TRAIN_SYSTEMS, CAL_SYSTEMS),
        minhash_jaccard(train_docs, test_docs, TRAIN_SYSTEMS, TEST_SYSTEMS),
        minhash_jaccard(cal_docs, test_docs, CAL_SYSTEMS, TEST_SYSTEMS),
    )
    if max_j >= 0.25:
        raise RuntimeError(f"Cross-split masked Jaccard too high: {max_j:.4f} >= 0.25")

    manifest = {
        "schema_version": 1,
        "pack_id": "gov-oscal-v1",
        "seed": seed,
        "train_sha256": write_jsonl(out_dir / "train.jsonl", train),
        "calibration_sha256": write_jsonl(out_dir / "calibration.jsonl", cal),
        "sealed_test_sha256": write_jsonl(out_dir / "sealed_test.jsonl", test),
        "counts": {
            "train_total": len(train),
            "calibration_total": len(cal),
            "sealed_test_extractable": 330,
            "sealed_test_per_doc_type": 110,
            "sealed_test_abstain": 102,
            "sealed_test_total": len(test),
        },
        "max_cross_split_masked_jaccard": round(max_j, 4),
    }
    (out_dir / "pool_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nist-ref-dir", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument("--seed", type=int, default=20260409)
    args = parser.parse_args(argv)
    manifest = build_all(args.nist_ref_dir, args.out_dir, args.seed)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
