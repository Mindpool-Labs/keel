#!/usr/bin/env python3
"""Clean-room synthetic pool generator and independent Decimal oracle for finance-extract-v1.

Uses Python `decimal.Decimal` with explicit `ROUND_HALF_EVEN` (never constructed
from `float`) and exact UTF-8 byte offsets via `doc.encode("utf-8")`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
from pathlib import Path
from typing import Any

SUPPORTED_CURRENCIES: dict[str, tuple[int, str]] = {
    "USD": (2, "$"),
    "EUR": (2, "€"),
    "GBP": (2, "£"),
    "CAD": (2, "$"),
    "AUD": (2, "$"),
    "CHF": (2, ""),
    "JPY": (0, "¥"),
}

CURRENCY_SYMBOLS: dict[str, tuple[str, ...]] = {
    "$": ("USD", "CAD", "AUD"),
    "€": ("EUR",),
    "£": ("GBP",),
    "¥": ("JPY",),
}

MONTH_NAMES: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

MONTH_FULL = [
    "", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
MONTH_ABBR = [
    "", "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]

FORBIDDEN_CHARS = {
    "\u2212", "\u200e", "\u200f", "\u200b", "\u200c", "\u200d", "\ufeff",
    "\u00a0", "\u2009",
    *(chr(c) for c in range(0x202A, 0x202F)),
    *(chr(c) for c in range(0x2066, 0x206A)),
}

NUMERIC_TOKEN_CHARS = set("0123456789,.-+()$€£¥'_")

CANONICAL_MONEY_2_RE = re.compile(r"^-?(0|[1-9][0-9]{0,11})\.[0-9]{2}$")
CANONICAL_MONEY_0_RE = re.compile(r"^-?(0|[1-9][0-9]{0,11})$")
CANONICAL_QTY_RE = re.compile(r"^(0|[1-9][0-9]{0,8})(\.[0-9]{0,3}[1-9])?$")


# ---------------------------------------------------------------------------
# Independent Decimal / Date / Boundary Oracle
# ---------------------------------------------------------------------------


def is_forbidden_char(ch: str) -> bool:
    if ch in FORBIDDEN_CHARS:
        return True
    return ch.isnumeric() and not ("0" <= ch <= "9")


def parse_canonical_money_oracle(text: str, scale: int) -> Decimal | None:
    if scale == 2:
        if not CANONICAL_MONEY_2_RE.match(text) or text == "-0.00":
            return None
    elif scale == 0:
        if not CANONICAL_MONEY_0_RE.match(text) or text == "-0":
            return None
    else:
        return None
    return Decimal(text)


def parse_canonical_quantity_oracle(text: str) -> Decimal | None:
    if not CANONICAL_QTY_RE.match(text):
        return None
    val = Decimal(text)
    if val <= Decimal("0"):
        return None
    return val


def mul_round_half_even_oracle(qty_str: str, price_str: str, scale: int) -> str:
    qty = Decimal(qty_str)
    price = Decimal(price_str)
    quant = Decimal("1") if scale == 0 else Decimal("0.01")
    prod = (qty * price).quantize(quant, rounding=ROUND_HALF_EVEN)
    if prod == Decimal("0"):
        prod = Decimal("0").quantize(quant)
    return format(prod, "f")


def _char_before(doc: str, byte_start: int) -> str | None:
    prefix = doc.encode("utf-8")[:byte_start].decode("utf-8")
    return prefix[-1] if prefix else None


def _char_at(doc: str, byte_end: int) -> str | None:
    suffix = doc.encode("utf-8")[byte_end:].decode("utf-8")
    return suffix[0] if suffix else None


def _has_forbidden_in_or_adjacent(doc: str, start: int, end: int) -> bool:
    raw = doc.encode("utf-8")
    slice_str = raw[start:end].decode("utf-8")
    if any(is_forbidden_char(c) for c in slice_str):
        return True
    before = _char_before(doc, start)
    after = _char_at(doc, end)
    if before is not None and is_forbidden_char(before):
        return True
    if after is not None and is_forbidden_char(after):
        return True
    return False


def parse_source_decimal_oracle(
    doc: str, byte_start: int, byte_end: int, currency: str
) -> str | None:
    if currency not in SUPPORTED_CURRENCIES:
        return None
    scale, _ = SUPPORTED_CURRENCIES[currency]
    raw = doc.encode("utf-8")
    if byte_start >= byte_end or byte_end > len(raw):
        return None
    if _has_forbidden_in_or_adjacent(doc, byte_start, byte_end):
        return None

    # Maximal numeric token extension
    ext_start = byte_start
    while ext_start > 0:
        prev = _char_before(doc, ext_start)
        if prev is not None and prev in NUMERIC_TOKEN_CHARS:
            ext_start -= len(prev.encode("utf-8"))
        else:
            break

    ext_end = byte_end
    while ext_end < len(raw):
        nxt = _char_at(doc, ext_end)
        if nxt is not None and nxt in NUMERIC_TOKEN_CHARS:
            ext_end += len(nxt.encode("utf-8"))
        else:
            break

    nxt_after = _char_at(doc, ext_end)
    if (nxt_after is None or nxt_after in " \t\r\n") and ext_end > ext_start + 1:
        last = _char_before(doc, ext_end)
        if last in (".", ","):
            ext_end -= 1

    if ext_start != byte_start or ext_end != byte_end:
        return None
    if _has_forbidden_in_or_adjacent(doc, ext_start, ext_end):
        return None

    before = _char_before(doc, ext_start)
    after = _char_at(doc, ext_end)
    if (before is not None and before.isalpha()) or (after is not None and after.isalpha()):
        return None

    token = raw[byte_start:byte_end].decode("utf-8")
    paren_neg = False
    inner = token
    if token.startswith("("):
        if not token.endswith(")"):
            return None
        inner = token[1:-1]
        if not inner or "(" in inner or ")" in inner:
            return None
        paren_neg = True
    elif "(" in token or ")" in token:
        return None

    minus_neg = False
    if inner.startswith("-"):
        if paren_neg:
            return None
        minus_neg = True
        inner = inner[1:]
    if not inner or inner[0] in "+-":
        return None

    if inner[0] in CURRENCY_SYMBOLS:
        if currency not in CURRENCY_SYMBOLS[inner[0]]:
            return None
        inner = inner[1:]

    if not inner or "'" in inner or "_" in inner or "+" in inner or "-" in inner:
        return None

    if "." in inner:
        parts = inner.split(".")
        if len(parts) != 2 or not parts[1]:
            return None
        int_part, frac_part = parts
    else:
        int_part, frac_part = inner, ""

    if len(frac_part) not in (0, scale):
        return None
    if "," in int_part:
        groups = int_part.split(",")
        if len(groups) < 2 or not (1 <= len(groups[0]) <= 3) or groups[0].startswith("0"):
            return None
        if any(len(g) != 3 or not g.isascii() or not g.isdigit() for g in groups[1:]):
            return None
        if not groups[0].isascii() or not groups[0].isdigit():
            return None
        digits = "".join(groups)
    else:
        if not int_part.isascii() or not int_part.isdigit():
            return None
        if len(int_part) > 1 and int_part.startswith("0"):
            return None
        digits = int_part

    if frac_part and (not frac_part.isascii() or not frac_part.isdigit()):
        return None

    sign = "-" if (paren_neg or minus_neg) else ""
    text = f"{sign}{digits}.{frac_part}" if frac_part else f"{sign}{digits}"
    try:
        val = Decimal(text)
    except InvalidOperation:
        return None
    quant = Decimal("1") if scale == 0 else Decimal("0.01")
    val = val.quantize(quant)
    if val == Decimal("0"):
        val = Decimal("0").quantize(quant)
    return format(val, "f")


def _is_leap(year: int) -> bool:
    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)


def _days_in_month(year: int, month: int) -> int:
    if month in (1, 3, 5, 7, 8, 10, 12):
        return 31
    if month in (4, 6, 9, 11):
        return 30
    if month == 2:
        return 29 if _is_leap(year) else 28
    return 0


def parse_source_date_oracle(doc: str, byte_start: int, byte_end: int) -> str | None:
    raw = doc.encode("utf-8")
    if byte_start >= byte_end or byte_end > len(raw):
        return None
    if _has_forbidden_in_or_adjacent(doc, byte_start, byte_end):
        return None
    before = _char_before(doc, byte_start)
    after = _char_at(doc, byte_end)
    bad = lambda c: c is not None and (c.isalnum() or c in "/-.")
    if bad(before) or bad(after):
        return None

    tok = raw[byte_start:byte_end].decode("utf-8")
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", tok):
        y, m, d = int(tok[0:4]), int(tok[5:7]), int(tok[8:10])
    elif ", " in tok:
        left, y_s = tok.split(", ", 1)
        if " " not in left or not re.fullmatch(r"[0-9]{4}", y_s):
            return None
        m_s, d_s = left.split(" ", 1)
        if m_s.lower() not in MONTH_NAMES or not re.fullmatch(r"[0-9]{1,2}", d_s):
            return None
        y, m, d = int(y_s), MONTH_NAMES[m_s.lower()], int(d_s)
    else:
        parts = tok.split(" ")
        if len(parts) != 3:
            return None
        d_s, m_s, y_s = parts
        if (
            not re.fullmatch(r"[0-9]{1,2}", d_s)
            or m_s.lower() not in MONTH_NAMES
            or not re.fullmatch(r"[0-9]{4}", y_s)
        ):
            return None
        y, m, d = int(y_s), MONTH_NAMES[m_s.lower()], int(d_s)

    if not (1900 <= y <= 2100) or not (1 <= m <= 12):
        return None
    if not (1 <= d <= _days_in_month(y, m)):
        return None
    return f"{y:04d}-{m:02d}-{d:02d}"


def check_text_boundary_oracle(doc: str, byte_start: int, byte_end: int, value: str) -> bool:
    raw = doc.encode("utf-8")
    if byte_start >= byte_end or byte_end > len(raw):
        return False
    if _has_forbidden_in_or_adjacent(doc, byte_start, byte_end):
        return False
    if raw[byte_start:byte_end].decode("utf-8") != value:
        return False
    before = _char_before(doc, byte_start)
    after = _char_at(doc, byte_end)
    if before is not None and before.isalnum():
        return False
    if after is not None and after.isalnum():
        return False
    return True


# ---------------------------------------------------------------------------
# Synthetic Domain & Disjoint Template Generator (30 domains: 20 train / 4 cal / 6 test)
# ---------------------------------------------------------------------------

TRAIN_DOMAINS = [
    "Northstar Logistics LLC", "Redwood Cloud Systems", "Cobalt Medical Supply",
    "Cascade Freight Group", "Alder Creek Manufacturing", "Granite Peak Energy",
    "Pinecone Analytics Inc", "Harborline Marine Works", "Ironwood Precision Tools",
    "Bluebell BioLabs Ltd", "Silverton Packaging Co", "Cedar Valley Telecom",
    "Keystone Robotics Corp", "Meadowbrook Agritech", "Copperfield Semiconductors",
    "Summit Ridge Aviation", "Clearwater Industrial", "Oakridge Materials LLC",
    "Bayside Cold Storage", "Beacon Hill Software",
]

CAL_DOMAINS = [
    "Vanguard Maritime Corp", "Driftwood Solar Inc",
    "Kestrel Photonics Ltd", "Timberline Rail Group",
]

TEST_DOMAINS = [
    "Café Nordique SAS", "Meridian Grid Holdings", "Fjord Maritime ASA",
    "Solstice BioSystems Inc", "Alderney Precision GmbH", "Kuroshio Freight KK",
]

CUSTOMERS = [
    "Atlas Retail Partners", "Pacific Foods Group", "Helios Data Centers",
    "Metro Transit Authority", "Evergreen Health Network", "Orion Defense Labs",
]

ITEM_DESCRIPTIONS = [
    "Cloud Compute Cluster", "Freight Handling North", "Pallet Storage Service",
    "Sensor Calibration Kit", "Enterprise Support Plan", "Thermal Valve Assembly",
    "Optical Fiber Spool", "Backup Power Module", "Security Audit Review",
    "Data Pipeline Hosting", "Cold Chain Monitoring", "Firmware License Seat",
]

ASSET_LABELS = [
    "Cash and Equivalents", "Accounts Receivable", "Short Term Investments",
    "Inventory", "Prepaid Expenses", "Property and Equipment", "Intangible Assets",
    "Deferred Tax Assets",
]
LIABILITY_LABELS = [
    "Accounts Payable", "Accrued Liabilities", "Deferred Revenue",
    "Short Term Debt", "Long Term Debt", "Lease Obligations",
]
EQUITY_LABELS = [
    "Common Stock", "Additional Paid In Capital", "Retained Earnings",
    "Accumulated Other Income",
]
REVENUE_LABELS = [
    "Subscription Revenue", "Hardware Sales", "Professional Services",
    "Licensing Fees", "Maintenance Contracts",
]
COGS_LABELS = [
    "Cloud Hosting Costs", "Direct Materials", "Manufacturing Labor",
    "Fulfillment Shipping",
]
OPEX_LABELS = [
    "Research and Development", "Sales and Marketing", "General and Administrative",
    "Payroll and Benefits", "Facilities and Rent", "Software Subscriptions",
    "Legal and Compliance", "Depreciation Expense",
]


def fmt_money_source(val: Decimal, currency: str, use_symbol: bool, use_parens: bool) -> str:
    scale, sym = SUPPORTED_CURRENCIES[currency]
    prefix = sym if (use_symbol and sym) else ""
    neg = val < Decimal("0")
    abs_v = abs(val)
    if scale == 0:
        s = f"{int(abs_v):,}"
    else:
        q = abs_v.quantize(Decimal("0.01"))
        whole, frac = format(q, "f").split(".")
        s = f"{int(whole):,}.{frac}"
    if neg:
        if use_parens:
            return f"({prefix}{s})"
        return f"-{prefix}{s}"
    return f"{prefix}{s}"


def fmt_money_canonical(val: Decimal, currency: str) -> str:
    scale, _ = SUPPORTED_CURRENCIES[currency]
    quant = Decimal("1") if scale == 0 else Decimal("0.01")
    q = val.quantize(quant)
    if q == Decimal("0"):
        q = Decimal("0").quantize(quant)
    return format(q, "f")


def fmt_date_source(y: int, m: int, d: int, style: int) -> tuple[str, str]:
    canon = f"{y:04d}-{m:02d}-{d:02d}"
    if style == 0:
        return canon, canon
    if style == 1:
        return canon, f"{MONTH_FULL[m]} {d}, {y}"
    if style == 2:
        return canon, f"{MONTH_ABBR[m]} {d}, {y}"
    return canon, f"{d} {MONTH_FULL[m]} {y}"


def utf8_span(doc: str, anchor: str, quote: str) -> dict[str, int]:
    a_idx = doc.index(anchor)
    assert doc.find(anchor, a_idx + 1) == -1, f"ambiguous anchor: {anchor!r}"
    q_idx = anchor.index(quote)
    assert anchor.find(quote, q_idx + 1) == -1, f"ambiguous quote: {quote!r} in {anchor!r}"
    start_char = a_idx + q_idx
    end_char = start_char + len(quote)
    start_b = len(doc[:start_char].encode("utf-8"))
    end_b = len(doc[:end_char].encode("utf-8"))
    return {"start": start_b, "end": end_b}


def field_pair(doc: str, value: str, anchor: str, quote: str) -> tuple[dict[str, Any], dict[str, Any]]:
    # Use the minimal unique anchor: if `quote` itself occurs once in `doc`,
    # `anchor == quote` avoids repeating long context and cuts output tokens ~2.5x.
    compact_anchor = quote if doc.count(quote) == 1 else anchor
    span = utf8_span(doc, compact_anchor, quote)
    return (
        {"value": value, "anchor": compact_anchor, "quote": quote},
        {"value": value, "span": span},
    )


def build_invoice_item(
    rng: random.Random, split: str, domain: str, idx: int, max_size: bool
) -> dict[str, Any]:
    currencies = list(SUPPORTED_CURRENCIES.keys())
    currency = currencies[idx % len(currencies)]
    scale, _ = SUPPORTED_CURRENCIES[currency]
    use_sym = (idx % 3 != 2) and bool(SUPPORTED_CURRENCIES[currency][1])
    inv_id = f"INV-{split[:1].upper()}{2026000 + idx}"
    y = 2025 + (idx % 2)
    m = 1 + (idx % 12)
    d = 1 + (idx % 26)
    date_style = {"train": idx % 4, "calibration": 2, "sealed_test": 3}[split]
    inv_date_canon, inv_date_src = fmt_date_source(y, m, d, date_style)
    due_d = min(d + 2, 28)
    due_date_canon, due_date_src = fmt_date_source(y, m, due_d, date_style)
    customer = rng.choice(CUSTOMERS)

    n_items = 10 if max_size else rng.randint(1, 5)
    descs = rng.sample(ITEM_DESCRIPTIONS, n_items)
    rows: list[tuple[str, str, Decimal, Decimal, str, str, str]] = []
    subtotal = Decimal("0")
    for r_i, desc in enumerate(descs):
        qty_choices = ["1", "2", "3", "4", "1.5", "2.5", "0.5", "3.25"]
        qty_str = qty_choices[(idx + r_i) % len(qty_choices)]
        qty = Decimal(qty_str)
        if scale == 0:
            price = Decimal(str(rng.randint(500, 15000)))
        else:
            cents = rng.randint(1000, 45000)
            price = (Decimal(cents) / Decimal("100")).quantize(Decimal("0.01"))
        line_total = Decimal(mul_round_half_even_oracle(qty_str, fmt_money_canonical(price, currency), scale))
        subtotal += line_total
        p_src = fmt_money_source(price, currency, use_sym, False)
        t_src = fmt_money_source(line_total, currency, use_sym, False)
        rows.append((desc, qty_str, price, line_total, qty_str, p_src, t_src))

    include_tax = (idx % 2 == 0)
    include_disc = (idx % 3 == 0)
    if include_tax:
        tax = Decimal(mul_round_half_even_oracle("0.08", fmt_money_canonical(subtotal, currency), scale))
    else:
        tax = Decimal("0")
    if include_disc and subtotal > Decimal("20"):
        disc_mag = Decimal("10") if scale == 0 else Decimal("10.00")
        disc_neg_src = (idx % 2 == 1)
        disc_val = -disc_mag if disc_neg_src else disc_mag
    else:
        include_disc = False
        disc_mag = Decimal("0")
        disc_val = Decimal("0")
    grand = subtotal + tax - disc_mag

    sub_src = fmt_money_source(subtotal, currency, use_sym, False)
    tax_src = fmt_money_source(tax, currency, use_sym, False)
    disc_src = fmt_money_source(disc_val, currency, use_sym, use_parens=True)
    grand_src = fmt_money_source(grand, currency, use_sym, False)

    # Disjoint structural framing per split so masked MinHash stays < 0.25.
    if split == "train":
        variant = idx % 4
        template_id = f"inv_train_t{variant}"
        train_specs = [
            ("COMMERCIAL BILLING STATEMENT", "Vendor: ", "Customer: ", "Invoice ID: ", "Invoice Date: ", "Due Date: ", "Currency: ", " | ", "Subtotal: ", "Sales Tax: ", "Discount: ", "Total Due: "),
            ("SUPPLIER INVOICE", "Supplier: ", "Client: ", "Ref No: ", "Date: ", "Payment Due: ", "Curr: ", " | ", "Subtotal: ", "Tax: ", "Discount: ", "Total: "),
            ("TRADE BILLING NOTICE", "Seller - ", "Buyer - ", "Bill Number - ", "Billing Date - ", "Pay By - ", "ISO Currency - ", "\t", "Subtotal\t", "VAT\t", "Discount\t", "Amount Due\t"),
            ("SERVICE FEE STATEMENT", "Bill From: ", "Bill To: ", "Statement ID: ", "Issued: ", "Due: ", "Currency Code: ", " | ", "Subtotal: ", "Sales Tax: ", "Discount: ", "Total Due: "),
        ]
        title, l_ven, l_cus, l_id, l_dt, l_due, l_cur, sep, l_sub, l_tax, l_disc, l_tot = train_specs[variant]
        lines = [
            title,
            f"{l_ven}{domain}",
            f"{l_cus}{customer}",
            f"{l_id}{inv_id}",
            f"{l_dt}{inv_date_src}",
            f"{l_due}{due_date_src}",
            f"{l_cur}{currency}",
            f"Item Description{sep}Qty{sep}Unit Rate{sep}Extended",
        ]
        for desc, _, _, _, q_s, p_s, t_s in rows:
            lines.append(f"{desc}{sep}{q_s}{sep}{p_s}{sep}{t_s}")
        lines.append(f"{l_sub}{sub_src}")
        if include_tax:
            lines.append(f"{l_tax}{tax_src}")
        if include_disc:
            lines.append(f"{l_disc}{disc_src}")
        lines.append(f"{l_tot}{grand_src}")
        a_ven, a_cus, a_id = f"{l_ven}{domain}", f"{l_cus}{customer}", f"{l_id}{inv_id}"
        a_dt, a_due, a_cur = f"{l_dt}{inv_date_src}", f"{l_due}{due_date_src}", f"{l_cur}{currency}"
        a_sub, a_tax, a_disc, a_tot = f"{l_sub}{sub_src}", f"{l_tax}{tax_src}", f"{l_disc}{disc_src}", f"{l_tot}{grand_src}"
    elif split == "calibration":
        template_id = "inv_cal_t0"
        sep = " :: "
        lines = [
            f"SUPPLIER DISPATCH RECORD",
            f"Issued By => {domain}",
            f"Billed To => {customer}",
            f"Document Ref => {inv_id}",
            f"Issued On => {inv_date_src}",
            f"Settlement By => {due_date_src}",
            f"Unit Denomination => {currency}",
            "----------------------------------------",
        ]
        for desc, _, _, _, q_s, p_s, t_s in rows:
            lines.append(f"* {desc} :: {q_s} :: {p_s} :: {t_s}")
        lines.append("----------------------------------------")
        lines.append(f"Subtotal = {sub_src}")
        if include_tax:
            lines.append(f"VAT = {tax_src}")
        if include_disc:
            lines.append(f"Discount = {disc_src}")
        lines.append(f"Amount Due = {grand_src}")
        a_ven, a_cus, a_id = f"Issued By => {domain}", f"Billed To => {customer}", f"Document Ref => {inv_id}"
        a_dt, a_due, a_cur = f"Issued On => {inv_date_src}", f"Settlement By => {due_date_src}", f"Unit Denomination => {currency}"
        a_sub, a_tax, a_disc, a_tot = f"Subtotal = {sub_src}", f"VAT = {tax_src}", f"Discount = {disc_src}", f"Amount Due = {grand_src}"
    else:
        template_id = f"inv_test_t{idx % 2}"
        sep = " ; "
        lines = [
            f"ACCOUNTS PAYABLE VOUCHER",
            f"Merchant [{domain}]",
            f"Recipient [{customer}]",
            f"Voucher Number [{inv_id}]",
            f"Posting Date [{inv_date_src}]",
            f"Maturity Date [{due_date_src}]",
            f"Settlement Code [{currency}]",
            "=== SCHEDULE OF CHARGES ===",
        ]
        for desc, _, _, _, q_s, p_s, t_s in rows:
            lines.append(f"{desc} ; {q_s} ; {p_s} ; {t_s}")
        lines.append("=== SUMMARY ===")
        lines.append(f"Subtotal   {sub_src}")
        if include_tax:
            lines.append(f"Tax   {tax_src}")
        if include_disc:
            lines.append(f"Discount   {disc_src}")
        lines.append(f"Total   {grand_src}")
        a_ven, a_cus, a_id = f"Merchant [{domain}]", f"Recipient [{customer}]", f"Voucher Number [{inv_id}]"
        a_dt, a_due, a_cur = f"Posting Date [{inv_date_src}]", f"Maturity Date [{due_date_src}]", f"Settlement Code [{currency}]"
        a_sub, a_tax, a_disc, a_tot = f"Subtotal   {sub_src}", f"Tax   {tax_src}", f"Discount   {disc_src}", f"Total   {grand_src}"

    doc = "\n".join(lines) + "\n"

    # Build unique anchors & oracle spans
    m_ext: dict[str, Any] = {"doc_type": "invoice"}
    o_ext: dict[str, Any] = {"doc_type": "invoice"}
    m_ext["vendor"], o_ext["vendor"] = field_pair(doc, domain, a_ven, domain)
    m_ext["invoice_id"], o_ext["invoice_id"] = field_pair(doc, inv_id, a_id, inv_id)
    m_ext["invoice_date"], o_ext["invoice_date"] = field_pair(doc, inv_date_canon, a_dt, inv_date_src)
    m_ext["due_date"], o_ext["due_date"] = field_pair(doc, due_date_canon, a_due, due_date_src)
    m_ext["customer"], o_ext["customer"] = field_pair(doc, customer, a_cus, customer)
    m_ext["currency"], o_ext["currency"] = field_pair(doc, currency, a_cur, currency)

    m_items = []
    o_items = []
    for desc, qty_str, price, line_total, q_s, p_s, t_s in rows:
        d_m, d_o = field_pair(doc, desc, f"{desc}{sep}{q_s}", desc)
        q_m, q_o = field_pair(doc, qty_str, f"{desc}{sep}{q_s}{sep}", q_s)
        p_m, p_o = field_pair(doc, fmt_money_canonical(price, currency), f"{desc}{sep}{q_s}{sep}{p_s}{sep}", p_s)
        # Ensure unique anchor even when price == line_total (qty == 1): include trailing newline!
        # And ensure quote appears once inside anchor by starting anchor right after unit_price!
        t_anchor = f"{sep}{t_s}\n"
        if doc.count(t_anchor) > 1:
            t_anchor = f"{desc}{sep}{q_s}{sep}{p_s}{sep}{t_s}\n"
            # If p_s == t_s, quote occurs twice in full row anchor; slice anchor right after p_s!
            if t_anchor.count(t_s) > 1:
                t_anchor = f"{sep}{t_s}\n"
                # Fallback: grab next line's first few chars to disambiguate globally
                pos = doc.index(f"{desc}{sep}{q_s}{sep}{p_s}{sep}{t_s}\n")
                t_start = pos + len(f"{desc}{sep}{q_s}{sep}{p_s}")
                t_end = pos + len(f"{desc}{sep}{q_s}{sep}{p_s}{sep}{t_s}\n") + 12
                t_anchor = doc[t_start:min(t_end, len(doc))]
        t_m, t_o = field_pair(doc, fmt_money_canonical(line_total, currency), t_anchor, t_s)
        m_items.append({"description": d_m, "quantity": q_m, "unit_price": p_m, "line_total": t_m})
        o_items.append({"description": d_o, "quantity": q_o, "unit_price": p_o, "line_total": t_o})

    m_ext["line_items"] = m_items
    o_ext["line_items"] = o_items
    m_ext["subtotal"], o_ext["subtotal"] = field_pair(doc, fmt_money_canonical(subtotal, currency), a_sub, sub_src)
    if include_tax:
        m_ext["tax_amount"], o_ext["tax_amount"] = field_pair(doc, fmt_money_canonical(tax, currency), a_tax, tax_src)
    if include_disc:
        m_ext["discount_amount"], o_ext["discount_amount"] = field_pair(doc, fmt_money_canonical(disc_val, currency), a_disc, disc_src)
    m_ext["total_amount"], o_ext["total_amount"] = field_pair(doc, fmt_money_canonical(grand, currency), a_tot, grand_src)

    return {
        "id": f"fin-{split}-inv-{idx:04d}",
        "split": split,
        "domain": domain,
        "template_id": template_id,
        "doc_type": "invoice",
        "document_text": doc,
        "expected_status": "extract",
        "model_target": {"status": "extract", "extraction": m_ext},
        "oracle_extraction": o_ext,
    }


def build_balance_sheet_item(
    rng: random.Random, split: str, domain: str, idx: int, max_size: bool
) -> dict[str, Any]:
    currencies = list(SUPPORTED_CURRENCIES.keys())
    currency = currencies[idx % len(currencies)]
    scale, _ = SUPPORTED_CURRENCIES[currency]
    use_sym = bool(SUPPORTED_CURRENCIES[currency][1])
    y = 2025 + (idx % 2)
    m = 3 * ((idx % 4) + 1)
    d = 31 if m in (3, 12) else 30
    date_style = {"train": idx % 4, "calibration": 2, "sealed_test": 3}[split]
    as_of_canon, as_of_src = fmt_date_source(y, m, d, date_style)

    if max_size:
        n_a, n_l, n_e = 8, 6, 4  # 18 lines (near 20 cap)
    else:
        n_a, n_l, n_e = rng.randint(2, 4), rng.randint(1, 3), rng.randint(1, 2)

    def gen_amt() -> Decimal:
        if scale == 0:
            return Decimal(str(rng.randint(1000, 90000)))
        return (Decimal(rng.randint(10000, 500000)) / Decimal("100")).quantize(Decimal("0.01"))

    liab_rows = [(lbl, gen_amt()) for lbl in rng.sample(LIABILITY_LABELS, n_l)]
    eq_rows = [(lbl, gen_amt()) for lbl in rng.sample(EQUITY_LABELS, n_e)]
    tot_l = sum((v for _, v in liab_rows), Decimal("0"))
    tot_e = sum((v for _, v in eq_rows), Decimal("0"))
    tot_a = tot_l + tot_e

    asset_lbls = rng.sample(ASSET_LABELS, n_a)
    asset_rows: list[tuple[str, Decimal]] = []
    rem = tot_a
    for lbl in asset_lbls[:-1]:
        part = (rem / Decimal(str(n_a))).quantize(Decimal("1") if scale == 0 else Decimal("0.01"), rounding=ROUND_HALF_EVEN)
        if part <= Decimal("0"):
            part = Decimal("1") if scale == 0 else Decimal("1.00")
        asset_rows.append((lbl, part))
        rem -= part
    asset_rows.append((asset_lbls[-1], rem))

    def fsrc(v: Decimal) -> str:
        return fmt_money_source(v, currency, use_sym, use_parens=True)

    if split == "train":
        variant = idx % 4
        template_id = f"bs_train_t{variant}"
        bs_specs = [
            ("STATEMENT OF FINANCIAL POSITION", "Entity: ", "As of: ", "Reporting Currency: ", "   ", True),
            ("QUARTERLY BALANCE SHEET", "Company Name: ", "Statement Date: ", "Currency: ", "\t", False),
            ("FINANCIAL POSITION REPORT", "Business Entity - ", "Period End - ", "Unit - ", "   ", True),
            ("UNAUDITED BALANCE SHEET", "Reporting Firm: ", "As Of Date: ", "ISO Code: ", "\t", False),
        ]
        title, l_ent, l_dt, l_cur, sep, include_derived = bs_specs[variant]
        lines = [
            title,
            f"{l_ent}{domain}",
            f"{l_dt}{as_of_src}",
            f"{l_cur}{currency}",
            "Assets",
            *[f"{lbl}{sep}{fsrc(v)}" for lbl, v in asset_rows],
            f"Total Assets{sep}{fsrc(tot_a)}",
            "Liabilities",
            *[f"{lbl}{sep}{fsrc(v)}" for lbl, v in liab_rows],
            f"Total Liabilities{sep}{fsrc(tot_l)}",
            "Equity",
            *[f"{lbl}{sep}{fsrc(v)}" for lbl, v in eq_rows],
            f"Total Equity{sep}{fsrc(tot_e)}",
        ]
        if include_derived:
            lines.append(f"Total Liabilities and Equity{sep}{fsrc(tot_a)}")
        a_ent, a_dt, a_cur = f"{l_ent}{domain}", f"{l_dt}{as_of_src}", f"{l_cur}{currency}"
    elif split == "calibration":
        template_id = "bs_cal_t0"
        lines = [
            "BALANCE SHEET SUMMARY",
            f"Registrant => {domain}",
            f"Valuation Date => {as_of_src}",
            f"Monetary Unit => {currency}",
            "Assets:",
            *[f"{lbl} | {fsrc(v)}" for lbl, v in asset_rows],
            f"Total Assets | {fsrc(tot_a)}",
            "Liabilities:",
            *[f"{lbl} | {fsrc(v)}" for lbl, v in liab_rows],
            f"Total Liabilities | {fsrc(tot_l)}",
            "Equity:",
            *[f"{lbl} | {fsrc(v)}" for lbl, v in eq_rows],
            f"Total Equity | {fsrc(tot_e)}",
        ]
        sep = " | "
        a_ent, a_dt, a_cur = f"Registrant => {domain}", f"Valuation Date => {as_of_src}", f"Monetary Unit => {currency}"
    else:
        template_id = f"bs_test_t{idx % 2}"
        lines = [
            "CONSOLIDATED POSITION LEDGER",
            f"Company [{domain}]",
            f"Closing Date [{as_of_src}]",
            f"Functional ISO [{currency}]",
            "--- Assets ---",
            *[f"{lbl} : {fsrc(v)}" for lbl, v in asset_rows],
            f"Total Assets : {fsrc(tot_a)}",
            "--- Liabilities ---",
            *[f"{lbl} : {fsrc(v)}" for lbl, v in liab_rows],
            f"Total Liabilities : {fsrc(tot_l)}",
            "--- Equity ---",
            *[f"{lbl} : {fsrc(v)}" for lbl, v in eq_rows],
            f"Total Equity : {fsrc(tot_e)}",
        ]
        sep = " : "
        a_ent, a_dt, a_cur = f"Company [{domain}]", f"Closing Date [{as_of_src}]", f"Functional ISO [{currency}]"

    doc = "\n".join(lines) + "\n"
    m_ext: dict[str, Any] = {"doc_type": "balance_sheet"}
    o_ext: dict[str, Any] = {"doc_type": "balance_sheet"}
    m_ext["entity_name"], o_ext["entity_name"] = field_pair(doc, domain, a_ent, domain)
    m_ext["as_of_date"], o_ext["as_of_date"] = field_pair(doc, as_of_canon, a_dt, as_of_src)
    m_ext["currency"], o_ext["currency"] = field_pair(doc, currency, a_cur, currency)

    def bind_lines(rows_in: list[tuple[str, Decimal]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        ms, os_ = [], []
        for lbl, v in rows_in:
            s_v = fsrc(v)
            row_anchor = f"{lbl}{sep}{s_v}"
            l_m, l_o = field_pair(doc, lbl, row_anchor, lbl)
            a_m, a_o = field_pair(doc, fmt_money_canonical(v, currency), row_anchor, s_v)
            ms.append({"label": l_m, "amount": a_m})
            os_.append({"label": l_o, "amount": a_o})
        return ms, os_

    m_ext["assets"], o_ext["assets"] = bind_lines(asset_rows)
    m_ext["total_assets"], o_ext["total_assets"] = field_pair(
        doc, fmt_money_canonical(tot_a, currency), f"Total Assets{sep}{fsrc(tot_a)}", fsrc(tot_a)
    )
    m_ext["liabilities"], o_ext["liabilities"] = bind_lines(liab_rows)
    m_ext["total_liabilities"], o_ext["total_liabilities"] = field_pair(
        doc, fmt_money_canonical(tot_l, currency), f"Total Liabilities{sep}{fsrc(tot_l)}", fsrc(tot_l)
    )
    m_ext["equity"], o_ext["equity"] = bind_lines(eq_rows)
    m_ext["total_equity"], o_ext["total_equity"] = field_pair(
        doc, fmt_money_canonical(tot_e, currency), f"Total Equity{sep}{fsrc(tot_e)}", fsrc(tot_e)
    )

    return {
        "id": f"fin-{split}-bs-{idx:04d}",
        "split": split,
        "domain": domain,
        "template_id": template_id,
        "doc_type": "balance_sheet",
        "document_text": doc,
        "expected_status": "extract",
        "model_target": {"status": "extract", "extraction": m_ext},
        "oracle_extraction": o_ext,
    }


def build_income_statement_item(
    rng: random.Random, split: str, domain: str, idx: int, max_size: bool
) -> dict[str, Any]:
    currencies = list(SUPPORTED_CURRENCIES.keys())
    currency = currencies[idx % len(currencies)]
    scale, _ = SUPPORTED_CURRENCIES[currency]
    use_sym = bool(SUPPORTED_CURRENCIES[currency][1])
    y = 2025 + (idx % 2)
    date_style = {"train": idx % 4, "calibration": 2, "sealed_test": 3}[split]
    s_canon, s_src = fmt_date_source(y, 1, 1, date_style)
    e_canon, e_src = fmt_date_source(y, 12, 31, date_style)

    neg_expenses = (idx % 2 == 1)
    include_cogs = (idx % 2 == 0)
    if max_size:
        n_r, n_c, n_o = 5, 4 if include_cogs else 0, 8
    else:
        n_r = rng.randint(2, 3)
        n_c = rng.randint(1, 2) if include_cogs else 0
        n_o = rng.randint(2, 4)

    def gen_pos(lo: int, hi: int) -> Decimal:
        if scale == 0:
            return Decimal(str(rng.randint(lo, hi)))
        return (Decimal(rng.randint(lo * 100, hi * 100)) / Decimal("100")).quantize(Decimal("0.01"))

    rev_rows = [(lbl, gen_pos(5000, 40000)) for lbl in rng.sample(REVENUE_LABELS, n_r)]
    tot_rev = sum((v for _, v in rev_rows), Decimal("0"))
    sign = Decimal("-1") if neg_expenses else Decimal("1")

    cogs_rows = [(lbl, sign * gen_pos(500, 4000)) for lbl in rng.sample(COGS_LABELS, n_c)]
    tot_cogs = sum((v for _, v in cogs_rows), Decimal("0")) if include_cogs else None
    gross_profit = (tot_rev - abs(tot_cogs)) if tot_cogs is not None else None

    opex_rows = [(lbl, sign * gen_pos(500, 3500)) for lbl in rng.sample(OPEX_LABELS, n_o)]
    tot_opex = sum((v for _, v in opex_rows), Decimal("0"))
    tax = sign * gen_pos(200, 1500)
    net_income = tot_rev - (abs(tot_cogs) if tot_cogs is not None else Decimal("0")) - abs(tot_opex) - abs(tax)

    def fsrc(v: Decimal) -> str:
        return fmt_money_source(v, currency, use_sym, use_parens=True)

    if split == "train":
        variant = idx % 4
        template_id = f"inc_train_t{variant}"
        inc_specs = [
            ("STATEMENT OF OPERATIONS", "Entity: ", "Period Start: ", "Period End: ", "Currency: ", "   "),
            ("INCOME STATEMENT", "Company Name: ", "Start Date: ", "End Date: ", "Reporting Currency: ", "\t"),
            ("OPERATING RESULTS", "Business Entity - ", "From - ", "To - ", "Unit - ", "   "),
            ("FINANCIAL EARNINGS REPORT", "Reporting Firm: ", "Period Begin: ", "Period Close: ", "ISO Code: ", "\t"),
        ]
        title, l_ent, l_s, l_e, l_cur, sep = inc_specs[variant]
        lines = [
            title,
            f"{l_ent}{domain}",
            f"{l_s}{s_src}",
            f"{l_e}{e_src}",
            f"{l_cur}{currency}",
        ]
        a_ent, a_s, a_e, a_cur = f"{l_ent}{domain}", f"{l_s}{s_src}", f"{l_e}{e_src}", f"{l_cur}{currency}"
    elif split == "calibration":
        template_id = "inc_cal_t0"
        sep = " | "
        lines = [
            "PROFIT AND LOSS SCHEDULE",
            f"Issuer => {domain}",
            f"From Date => {s_src}",
            f"Through Date => {e_src}",
            f"Currency Code => {currency}",
        ]
        a_ent, a_s, a_e, a_cur = f"Issuer => {domain}", f"From Date => {s_src}", f"Through Date => {e_src}", f"Currency Code => {currency}"
    else:
        template_id = f"inc_test_t{idx % 2}"
        sep = " : "
        lines = [
            "ANNUAL EARNINGS SUMMARY",
            f"Organization [{domain}]",
            f"Opening Date [{s_src}]",
            f"Ending Date [{e_src}]",
            f"Denomination [{currency}]",
        ]
        a_ent, a_s, a_e, a_cur = f"Organization [{domain}]", f"Opening Date [{s_src}]", f"Ending Date [{e_src}]", f"Denomination [{currency}]"

    lines.append("Revenue")
    lines.extend(f"{lbl}{sep}{fsrc(v)}" for lbl, v in rev_rows)
    lines.append(f"Total Revenue{sep}{fsrc(tot_rev)}")
    if include_cogs and tot_cogs is not None and gross_profit is not None:
        lines.append("COGS")
        lines.extend(f"{lbl}{sep}{fsrc(v)}" for lbl, v in cogs_rows)
        lines.append(f"Total COGS{sep}{fsrc(tot_cogs)}")
        lines.append(f"Gross Profit{sep}{fsrc(gross_profit)}")
    lines.append("Operating Expenses")
    lines.extend(f"{lbl}{sep}{fsrc(v)}" for lbl, v in opex_rows)
    lines.append(f"Total Operating Expenses{sep}{fsrc(tot_opex)}")
    lines.append(f"Tax Expense{sep}{fsrc(tax)}")
    lines.append(f"Net Income{sep}{fsrc(net_income)}")

    doc = "\n".join(lines) + "\n"
    m_ext: dict[str, Any] = {"doc_type": "income_statement"}
    o_ext: dict[str, Any] = {"doc_type": "income_statement"}
    m_ext["entity_name"], o_ext["entity_name"] = field_pair(doc, domain, a_ent, domain)
    m_ext["period_start_date"], o_ext["period_start_date"] = field_pair(doc, s_canon, a_s, s_src)
    m_ext["period_end_date"], o_ext["period_end_date"] = field_pair(doc, e_canon, a_e, e_src)
    m_ext["currency"], o_ext["currency"] = field_pair(doc, currency, a_cur, currency)

    def bind_lines(rows_in: list[tuple[str, Decimal]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        ms, os_ = [], []
        for lbl, v in rows_in:
            s_v = fsrc(v)
            row_anchor = f"{lbl}{sep}{s_v}"
            l_m, l_o = field_pair(doc, lbl, row_anchor, lbl)
            a_m, a_o = field_pair(doc, fmt_money_canonical(v, currency), row_anchor, s_v)
            ms.append({"label": l_m, "amount": a_m})
            os_.append({"label": l_o, "amount": a_o})
        return ms, os_

    m_ext["revenue"], o_ext["revenue"] = bind_lines(rev_rows)
    m_ext["total_revenue"], o_ext["total_revenue"] = field_pair(
        doc, fmt_money_canonical(tot_rev, currency), f"Total Revenue{sep}{fsrc(tot_rev)}", fsrc(tot_rev)
    )
    if include_cogs and tot_cogs is not None and gross_profit is not None:
        m_ext["cogs"], o_ext["cogs"] = bind_lines(cogs_rows)
        m_ext["total_cogs"], o_ext["total_cogs"] = field_pair(
            doc, fmt_money_canonical(tot_cogs, currency), f"Total COGS{sep}{fsrc(tot_cogs)}", fsrc(tot_cogs)
        )
        m_ext["gross_profit"], o_ext["gross_profit"] = field_pair(
            doc, fmt_money_canonical(gross_profit, currency), f"Gross Profit{sep}{fsrc(gross_profit)}", fsrc(gross_profit)
        )
    m_ext["operating_expenses"], o_ext["operating_expenses"] = bind_lines(opex_rows)
    m_ext["total_operating_expenses"], o_ext["total_operating_expenses"] = field_pair(
        doc, fmt_money_canonical(tot_opex, currency), f"Total Operating Expenses{sep}{fsrc(tot_opex)}", fsrc(tot_opex)
    )
    m_ext["tax_expense"], o_ext["tax_expense"] = field_pair(
        doc, fmt_money_canonical(tax, currency), f"Tax Expense{sep}{fsrc(tax)}", fsrc(tax)
    )
    m_ext["net_income"], o_ext["net_income"] = field_pair(
        doc, fmt_money_canonical(net_income, currency), f"Net Income{sep}{fsrc(net_income)}", fsrc(net_income)
    )

    return {
        "id": f"fin-{split}-inc-{idx:04d}",
        "split": split,
        "domain": domain,
        "template_id": template_id,
        "doc_type": "income_statement",
        "document_text": doc,
        "expected_status": "extract",
        "model_target": {"status": "extract", "extraction": m_ext},
        "oracle_extraction": o_ext,
    }


def build_abstain_item(split: str, domain: str, idx: int) -> dict[str, Any]:
    kind = idx % 8
    tag = f"{split[:1].upper()}-{idx:04d}"
    if kind == 0:
        reason = "multi_period_unsupported"
        doc_type = "balance_sheet"
        doc = (
            f"Entity: {domain} ({tag})\nAs of: 2026-03-31\nCurrency: USD\n"
            "Assets\nCash   $1,200.00   $1,050.00\nTotal Assets   $1,200.00   $1,050.00\n"
        )
    elif kind == 1:
        reason = "ambiguous_date"
        doc_type = "invoice"
        doc = (
            f"Vendor: {domain}\nInvoice ID: INV-{tag}\nInvoice Date: 03/04/2026\nCurrency: USD\n"
            "Consulting | 1 | $100.00 | $100.00\nSubtotal: $100.00\nTotal Due: $100.00\n"
        )
    elif kind == 2:
        reason = "ambiguous_currency"
        doc_type = "invoice"
        doc = (
            f"Vendor: {domain}\nInvoice ID: INV-{tag}\nInvoice Date: 2026-03-04\nCurrency: USD\n"
            "Consulting | 1 | $100.00 | $100.00\nSubtotal: $100.00\nTotal Due: $100.00\n"
            "Settlement option available in MXN.\n"
        )
    elif kind == 3:
        reason = "unbalanced_source"
        doc_type = "balance_sheet"
        doc = (
            f"Entity: {domain}\nAs of: 2026-03-31\nCurrency: USD\n"
            "Assets\nCash   $1,200.00\nTotal Assets   $1,200.00\n"
            "Liabilities\nDebt   $400.00\nTotal Liabilities   $400.00\n"
            "Equity\nCapital   $500.00\nTotal Equity   $500.00\n"
        )
    elif kind == 4:
        reason = "ambiguous_sign_convention"
        doc_type = "income_statement"
        doc = (
            f"Entity: {domain}\nPeriod: 2025-01-01 to 2025-12-31\nCurrency: USD\n"
            "Revenue\nSales   $1,000.00\nTotal Revenue   $1,000.00\n"
            "Operating Expenses\nRent   $300.00\nAdmin   ($100.00)\nTotal Operating Expenses   $200.00\n"
            "Net Income   $800.00\n"
        )
    elif kind == 5:
        reason = "unsupported_layout"
        doc_type = "invoice"
        doc = (
            f"Memo from {domain} ({tag}): We agreed on a lump sum of about one thousand dollars "
            "for Q1 advisory services, payable upon completion of phase two.\n"
        )
    elif kind == 6:
        reason = "unsupported_document_type"
        doc_type = "invoice"
        doc = (
            f"Credit Memo\nVendor: {domain}\nInvoice ID: CM-{tag}\nInvoice Date: 2026-03-04\nCurrency: USD\n"
            "Refund | 1 | $50.00 | $50.00\nSubtotal: $50.00\nTotal Due: $50.00\n"
        )
    else:
        reason = "incomplete_document"
        doc_type = "balance_sheet"
        doc = f"Entity: {domain}\nAs of: 2026-03-31\nCurrency: USD\nAssets\nCash   $1,200.00\n"

    return {
        "id": f"fin-{split}-abs-{idx:04d}",
        "split": split,
        "domain": domain,
        "template_id": f"abs_{split}_k{kind}",
        "doc_type": doc_type,
        "document_text": doc,
        "expected_status": "abstain",
        "expected_abstain_reason": reason,
        "model_target": {"status": "abstain", "reason_code": reason},
    }


def mask_skeleton(doc: str, domains: list[str]) -> str:
    text = doc
    for d in domains:
        text = text.replace(d, "<ORG>")
    for c in CUSTOMERS:
        text = text.replace(c, "<CUST>")
    text = re.sub(r"[0-9]+", "<N>", text)
    return re.sub(r"\s+", " ", text).strip()


def minhash_jaccard(docs_a: list[str], docs_b: list[str], domains_a: list[str], domains_b: list[str]) -> float:
    def shingles(doc: str, doms: list[str]) -> set[str]:
        toks = mask_skeleton(doc, doms).split(" ")
        if len(toks) < 3:
            return {" ".join(toks)}
        return {" ".join(toks[i : i + 3]) for i in range(len(toks) - 2)}

    sets_a = [shingles(d, domains_a) for d in docs_a]
    sets_b = [shingles(d, domains_b) for d in docs_b]
    max_j = 0.0
    # Sample up to 60 representative templates per split for deterministic fast check.
    for sa in sets_a[:60]:
        for sb in sets_b[:60]:
            union = len(sa | sb)
            if union:
                j = len(sa & sb) / union
                if j > max_j:
                    max_j = j
    return max_j


def generate_split(
    split: str, domains: list[str], n_extract: int, n_abstain: int, seed: int
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for i in range(n_extract):
        dom = domains[i % len(domains)]
        max_size = (i < 6)  # Guarantee max-size 10-line invoices & 18-line statements in every split
        kind = i % 3
        if kind == 0:
            items.append(build_invoice_item(rng, split, dom, i, max_size))
        elif kind == 1:
            items.append(build_balance_sheet_item(rng, split, dom, i, max_size))
        else:
            items.append(build_income_statement_item(rng, split, dom, i, max_size))
    for i in range(n_abstain):
        dom = domains[i % len(domains)]
        items.append(build_abstain_item(split, dom, i))
    return items


def write_jsonl(path: Path, items: list[dict[str, Any]]) -> str:
    data = "\n".join(json.dumps(item, ensure_ascii=False) for item in items) + "\n"
    raw = data.encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def build_all(out_dir: Path, seed: int = 20260401) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    train = generate_split("train", TRAIN_DOMAINS, 960, 240, seed)
    cal = generate_split("calibration", CAL_DOMAINS, 160, 48, seed + 1)
    test = generate_split("sealed_test", TEST_DOMAINS, 330, 102, seed + 2)

    train_ext_docs = [x["document_text"] for x in train if x["expected_status"] == "extract"]
    cal_ext_docs = [x["document_text"] for x in cal if x["expected_status"] == "extract"]
    test_ext_docs = [x["document_text"] for x in test if x["expected_status"] == "extract"]

    j_train_cal = minhash_jaccard(train_ext_docs, cal_ext_docs, TRAIN_DOMAINS, CAL_DOMAINS)
    j_train_test = minhash_jaccard(train_ext_docs, test_ext_docs, TRAIN_DOMAINS, TEST_DOMAINS)
    j_cal_test = minhash_jaccard(cal_ext_docs, test_ext_docs, CAL_DOMAINS, TEST_DOMAINS)
    max_j = max(j_train_cal, j_train_test, j_cal_test)
    if max_j >= 0.25:
        raise RuntimeError(f"Masked Jaccard too high: {max_j:.4f} >= 0.25")

    manifest = {
        "schema_version": 1,
        "pack_id": "finance-extract-v1",
        "seed": seed,
        "train_sha256": write_jsonl(out_dir / "train.jsonl", train),
        "calibration_sha256": write_jsonl(out_dir / "calibration.jsonl", cal),
        "sealed_test_sha256": write_jsonl(out_dir / "sealed_test.jsonl", test),
        "counts": {
            "train_total": len(train),
            "calibration_total": len(cal),
            "sealed_test_extractable": 330,
            "sealed_test_abstain": 102,
            "sealed_test_total": len(test),
        },
        "max_cross_split_masked_jaccard": round(max_j, 4),
    }
    (out_dir / "pool_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build finance-extract-v1 clean-room pools.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260401)
    args = parser.parse_args()
    manifest = build_all(args.out_dir, args.seed)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
