"""Clean and centralise MediAgent evaluation data into one dataset.

Input:  data/test_cases/expanded_build/raw_expanded.json (scripts/build_expanded_dataset.py)
        data/test_cases/golden_dataset.json             (3 hand-written cases)
Output: data/test_cases/mediagent_eval_dataset.json     (the single evaluation file)
        data/test_cases/expanded_build/cleaning_report.json

The 50-case silver set is not merged: its labels were written by Gemini (the model
under test) and it has no risk level or guideline topics. The 11 silver notes that
have a medication section are already in the raw expanded set with rule-based labels.

Every rule below is a drop reason recorded in the report, so the numbers can be audited.
    python scripts/clean_dataset.py
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import zlib
from collections import Counter, defaultdict
from pathlib import Path

from build_expanded_dataset import topics_for  # same KB topic rules as the rest of the set

ROOT = Path(__file__).resolve().parent.parent
TC = ROOT / "data" / "test_cases"
RAW = TC / "expanded_build" / "raw_expanded.json"
GOLDEN = TC / "golden_dataset.json"
OUT = TC / "mediagent_eval_dataset.json"
REPORT = TC / "expanded_build" / "cleaning_report.json"

MIN_CHARS, MAX_CHARS = 300, 8000      # very long notes dilute retrieval and cost the most tokens
MAX_MEDS_CASE_REPORT = 6              # case reports list every treatment over time; long lists are mostly history
NEAR_DUP_JACCARD = 0.7                # on 5-word shingles; 2% edited copies score ~0.83, unrelated notes ~0
MIN_TOTAL, MAX_TOTAL = 1000, 5000
DEV_SHARE = 0.10
SEED = 42

# Condition items that are not conditions.
JUNK_CONDITION = re.compile(
    r"^(previously healthy|healthy|none|unknown|normal|unremarkable|noncontributory|negative|"
    r"pain management|treatment|follow[- ]?up|surgery|procedure|history|n/?a|nil|as above|stable|"
    r"no (known|significant|other|past)\b.*|otherwise healthy|not (mentioned|specified|applicable).*)$",
    re.I,
)


# Findings that MTSamples IMPRESSION/ASSESSMENT sections list next to diagnoses.
FINDING = re.compile(
    r"^(labs?|laboratory|ekg|ecg|chest x-?ray|x-?rays?|ct|mri|ultrasound|echo(cardiogram)?|cbc|bmp|"
    r"urinalysis|vital signs|per |denied|denies|see |sports physical|routine|well[- ]child|physical exam|"
    r"admission|discharge|status|plan|recommend|follow|differential|other risk|risk factors?|medically free|"
    r"born at|need|rule out|r/o|questionable|initially|as described)\b", re.I)
GRADED = re.compile(r"\b(type|stage|grade|class|gold|nyha|cin|ckd|t\d|c\d|g\d|covid)[\s-]*\w{0,4}\d", re.I)


PROCEDURE = re.compile(r"(catheterization|resected|retrieved|fundoplication|\btube\b|ectomy\b|otomy\b|ostomy\b|"
                       r"plasty\b|scopy\b|graft(ing)?\b|repair\b|biopsy\b|injection\b|placement\b)", re.I)


def clean_conditions(items: list[str], drugs: list[str] = ()) -> list[str]:
    drug_rx = [re.compile(rf"\b{re.escape(d.lower())}\b") for d in drugs if len(d) >= 4]
    out, seen = [], set()
    for c in items:
        c = re.sub(r"\s+", " ", str(c)).strip(" ,.;:-")
        c = re.sub(r"\s*\(\s*[A-Z]?\d{2,3}(\.\d+)?\s*\)", "", c).strip()  # ICD codes "(331.5)"
        c = re.sub(r"^(significant for|positive for|consistent with|probable|presumed)\s+", "", c, flags=re.I)
        if FINDING.match(c) or PROCEDURE.search(c):
            continue
        if any(r.search(c.lower()) for r in drug_rx):
            continue  # a medication listed under PMH/assessment
        if re.search(r"\d", c) and not GRADED.search(c):
            continue  # a measurement ("INR 1.36", "white count of 20,000"), not a diagnosis
        if not c or len(c) < 3 or len(c.split()) > 8 or JUNK_CONDITION.match(c):
            continue
        if re.search(r"\b(was|were|is|are|had|has|presented|underwent|showed|revealed)\b", c, re.I):
            continue  # a sentence fragment, not a diagnosis
        k = c.lower()
        if k not in seen:
            seen.add(k)
            out.append(c)
    return out


def shingles(text: str, k: int = 5) -> set[int]:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {zlib.crc32(" ".join(w[i:i + k]).encode()) for i in range(max(1, len(w) - k + 1))}


def minhash(sh: set[int], seeds: list[int]) -> tuple[int, ...]:
    return tuple(min((h ^ s) & 0xFFFFFFFF for h in sh) for s in seeds)


def near_duplicates(cases: list[dict]) -> set[str]:
    """MinHash LSH (16 bands x 4 rows), confirmed with exact Jaccard. Keeps the first of each cluster."""
    rng = random.Random(SEED)
    seeds = [rng.getrandbits(32) for _ in range(64)]
    sh = {c["case_id"]: shingles(c["raw_text"]) for c in cases}
    sig = {cid: minhash(s, seeds) for cid, s in sh.items()}
    buckets = defaultdict(list)
    for cid, sg in sig.items():
        for b in range(16):
            buckets[(b, sg[b * 4:(b + 1) * 4])].append(cid)
    drop = set()
    order = {c["case_id"]: i for i, c in enumerate(cases)}
    for ids in buckets.values():
        if len(ids) < 2:
            continue
        ids = sorted(ids, key=order.get)
        for i, a in enumerate(ids):
            if a in drop:
                continue
            for b in ids[i + 1:]:
                if b in drop:
                    continue
                inter = len(sh[a] & sh[b])
                if inter / len(sh[a] | sh[b]) >= NEAR_DUP_JACCARD:
                    drop.add(b)
    return drop


def golden_cases() -> list[dict]:
    """Hand-written cases, mapped to the unified schema (labels kept as written, names lower-cased)."""
    out = []
    for g in json.loads(GOLDEN.read_text()):
        e = g["expected_output"]
        ddi = [{"drugs": [d.lower() for d in x["drugs"]], "severity": x.get("severity", "unknown"),
                "source": "manual", "needs_name_alias": False, "reason": x.get("reason")} for x in e["expected_ddi"]]
        out.append({
            "source": "golden_manual", "source_id": g["case_id"], "description": g["description"],
            "raw_text": g["raw_text"], "tests": g.get("tests", []),
            "label_provenance": {"medications": "manual", "conditions": "manual", "ddi_and_risk": "manual"},
            "expected_output": {
                "medications_extracted": [m.lower() for m in e["medications_extracted"]],
                "medication_mentions": list(e.get("brand_to_generic_mapping", {}).keys()) or e["medications_extracted"],
                "conditions": e["conditions"],
                "expected_ddi": ddi,
                "ddi_unknown_severity": [],
                "distractor_drugs_not_current": [],
                "expected_risk_level": e["expected_risk_level"],
                # free-text topics ("Hypertension treatment targets") mapped onto KB topic names
                "expected_guideline_topics": topics_for(
                    e["conditions"] + e.get("implied_conditions", []) + e["expected_guideline_topics"]),
                "expected_guideline_topics_original": e["expected_guideline_topics"],
                **{k: e[k] for k in ("implied_conditions", "symptoms", "abnormal_labs", "expected_flags", "allergies") if k in e},
            },
        })
    return out


def main():
    raw = json.loads(RAW.read_text())
    report = {"input": {"raw_expanded": len(raw), "golden": 0}, "dropped": Counter(), "modified": Counter()}
    kept: list[dict] = []
    seen_text = set()

    for c in raw:
        e = c["expected_output"]
        text = c["raw_text"]
        key = hashlib.sha1(re.sub(r"\W+", "", text.lower()).encode()).hexdigest()
        if key in seen_text:
            report["dropped"]["exact_duplicate"] += 1
            continue
        seen_text.add(key)
        if not (MIN_CHARS <= len(text) <= MAX_CHARS):
            report["dropped"]["text_length_out_of_range"] += 1
            continue
        if not e["medications_extracted"]:
            report["dropped"]["no_medications"] += 1
            continue
        low = text.lower()
        if any(m.lower() not in low for m in e["medication_mentions"]):
            report["dropped"]["medication_not_grounded_in_text"] += 1
            continue
        if c["source"] == "augmented_clinical_notes" and len(e["medications_extracted"]) > MAX_MEDS_CASE_REPORT:
            report["dropped"]["case_report_treatment_history_too_long"] += 1
            continue
        if c["source"] == "synthetic_guideline_vignette":
            conds = e["conditions"]  # generated, exact by construction
        else:
            conds = clean_conditions(e["conditions"], e["medication_mentions"] + e["medications_extracted"])
        if len(conds) < len(e["conditions"]):
            report["modified"]["noisy_condition_items_removed"] += len(e["conditions"]) - len(conds)
        if not conds:
            report["dropped"]["no_usable_conditions"] += 1
            continue
        e["conditions"] = conds
        # unknown-severity pairs are not graded evidence: keep them, but out of the scored list
        unknown = [d for d in e["expected_ddi"] if d["severity"] == "unknown"]
        if unknown:
            report["modified"]["unknown_severity_pairs_moved"] += len(unknown)
        e["ddi_unknown_severity"] = unknown
        e["expected_ddi"] = [d for d in e["expected_ddi"] if d["severity"] != "unknown"]
        c.pop("in_original_silver", None)
        e.setdefault("distractor_drugs_not_current", [])
        kept.append(c)

    # synthetic vignettes share templates, so text similarity is meaningless for them:
    # dedupe on the label signature instead
    syn_seen, after_syn = set(), []
    for c in kept:
        if c["source"] == "synthetic_guideline_vignette":
            e = c["expected_output"]
            sig = (tuple(sorted(e["medications_extracted"])), tuple(sorted(x.lower() for x in e["expected_guideline_topics"])))
            if sig in syn_seen:
                report["dropped"]["synthetic_same_regimen"] += 1
                continue
            syn_seen.add(sig)
        after_syn.append(c)
    kept = after_syn

    real = [c for c in kept if c["source"] != "synthetic_guideline_vignette"]
    nd = near_duplicates(real)
    report["dropped"]["near_duplicate_text"] += len(nd)
    kept = [c for c in kept if c["case_id"] not in nd]

    gold = golden_cases()
    report["input"]["golden"] = len(gold)
    cases = gold + kept
    if not (MIN_TOTAL <= len(cases) <= MAX_TOTAL):
        raise SystemExit(f"cleaned size {len(cases)} outside [{MIN_TOTAL}, {MAX_TOTAL}]: adjust the thresholds")

    # stable ids and a stratified dev split (source x has-DDI); golden cases always in dev
    rng = random.Random(SEED)
    rng.shuffle(kept)
    cases = gold + kept
    strata = defaultdict(list)
    for c in kept:
        strata[(c["source"], bool(c["expected_output"]["expected_ddi"]))].append(c)
    dev = {c["source_id"] for c in gold}
    for g in strata.values():
        dev |= {c["source_id"] for c in g[:round(len(g) * DEV_SHARE)]}
    final = []
    for i, c in enumerate(cases, 1):
        c = dict(c)
        c.pop("case_id", None)
        c.pop("split", None)
        final.append({"case_id": f"MA-{i:05d}", "split": "dev" if c["source_id"] in dev else "test", **c})

    OUT.write_text(json.dumps(final, ensure_ascii=False, indent=1))

    e = [c["expected_output"] for c in final]
    report["output"] = {
        "total": len(final),
        "by_source": Counter(c["source"] for c in final),
        "by_split": Counter(c["split"] for c in final),
        "risk_levels": Counter(x["expected_risk_level"] for x in e),
        "cases_with_graded_ddi": sum(bool(x["expected_ddi"]) for x in e),
        "graded_ddi_pairs": sum(len(x["expected_ddi"]) for x in e),
        "ddi_severity": Counter(d["severity"] for x in e for d in x["expected_ddi"]),
        "alias_pairs": sum(d["needs_name_alias"] for x in e for d in x["expected_ddi"]),
        "cases_with_guideline_topic": sum(bool(x["expected_guideline_topics"]) for x in e),
        "guideline_topics": Counter(t for x in e for t in x["expected_guideline_topics"]),
        "median_chars": sorted(len(c["raw_text"]) for c in final)[len(final) // 2],
    }
    REPORT.write_text(json.dumps(report, indent=1, default=dict))
    print(json.dumps(report, indent=1, default=dict))


if __name__ == "__main__":
    main()
