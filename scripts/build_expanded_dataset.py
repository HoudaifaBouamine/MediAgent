"""Build the expanded MediAgent evaluation dataset (~5,000 cases).

Why a new builder instead of raising n in generate_silver_dataset.py:
  * MTSamples has 4,999 rows but only ~2,357 unique transcriptions and ~550
    with a medication section, so it cannot supply 5,000 useful cases alone.
  * The old silver labels came from Gemini, the same model family under test,
    and carried no risk level or guideline topics.

Sources (all public, no credentials):
  1. MTSamples (HF NickyNicky/medical_mtsamples): deduplicated real notes.
  2. AGBonnet/augmented-clinical-notes (MIT): PMC case reports with a
     GPT-4-extracted structured summary (treatments, conditions).
  3. Guideline-grounded synthetic vignettes: regimens drawn from the five
     guidelines in data/guidelines/processed (ADA, ACC/AHA, GOLD, AHA HF, KDIGO),
     with distractors (allergies, stopped drugs), brand names and misspellings.

Labels are deterministic, no LLM is called:
  * medications: drug-lexicon matches (DDInter vocabulary + RxNorm brand map),
    normalised to the RxNorm ingredient name the DDI agent also produces.
  * expected_ddi / expected_risk_level: every pair looked up in the repo's own
    DDInter parquet + fallback JSON, risk computed with the DDI checker's rules.
    These measure "did the pipeline find what its own database says", not
    clinical truth.
  * expected_guideline_topics: knowledge-base conditions matched in the labels.

Run (needs network once; downloads are cached in data/test_cases/.build_cache/):
    uv run python scripts/build_expanded_dataset.py --target 5000
    uv run python scripts/clean_dataset.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import httpx
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "test_cases"
CACHE = OUT_DIR / ".build_cache"
RXNORM_CACHE = OUT_DIR / "expanded_build" / "rxnorm_cache.json"
DDINTER = ROOT / "data" / "drug_interactions" / "ddinter_combined.parquet"
FALLBACK = ROOT / "data" / "drug_interactions" / "common_interactions.json"
RXNAV = "https://rxnav.nlm.nih.gov/REST"

MTS_URL = "https://huggingface.co/datasets/NickyNicky/medical_mtsamples/resolve/main/mtsamples%20(1).csv"
ACN_URL = "https://huggingface.co/datasets/AGBonnet/augmented-clinical-notes/resolve/main/augmented_notes_30K.jsonl"

# Knowledge-base topics: the string must occur in the retrieved chunk's
# "section text condition" (see eval/evaluate.py score_guidelines and
# src/rag/ingest.py _detect_condition).
KB_TOPICS = {
    "Type 2 Diabetes": re.compile(r"diabet|\bt2dm\b|\bdm ?(ii|2)\b|\bniddm\b", re.I),
    "Hypertension": re.compile(r"(?<!pulmonary )(?<!portal )(?<!intracranial )(?<!ocular )hypertension|\bhtn\b|high blood pressure", re.I),
    "COPD": re.compile(r"\bcopd\b|chronic obstructive|emphysema|chronic bronchitis", re.I),
    "Heart Failure": re.compile(r"heart failure|\bchf\b|\bhfref\b|\bhfpef\b|reduced ejection fraction", re.I),
    "Chronic Kidney Disease": re.compile(r"chronic kidney|\bckd\b|chronic renal (failure|insufficiency|disease)|end[- ]stage renal|\besrd\b|diabetic nephropathy", re.I),
}
EXCLUDE_TOPIC = {"Type 2 Diabetes": re.compile(r"type (1|i)\b|gestational|insipidus|\biddm\b", re.I)}

# Abbreviations common in US notes; not in RxNorm as names.
ABBREV = {
    "asa": "aspirin", "hctz": "hydrochlorothiazide", "ntg": "nitroglycerin",
    "apap": "acetaminophen", "kcl": "potassium chloride", "mtx": "methotrexate",
    "tylenol": "acetaminophen", "motrin": "ibuprofen", "advil": "ibuprofen",
    "coumadin": "warfarin", "lasix": "furosemide", "plavix": "clopidogrel",
    "vicodin": "hydrocodone|acetaminophen", "percocet": "oxycodone|acetaminophen",
    "norco": "hydrocodone|acetaminophen", "bactrim": "sulfamethoxazole|trimethoprim",
    "augmentin": "amoxicillin|clavulanate", "zosyn": "piperacillin|tazobactam",
}
# Lexicon hits that are almost always not a medication in these notes
# (lab analytes, procedures, anatomy, common words).
STOP = {
    "oxygen", "sodium", "potassium", "calcium", "magnesium", "glucose", "chloride",
    "iron", "water", "air", "alcohol", "ethanol", "nitrogen", "urea", "creatinine",
    "albumin", "bicarbonate", "phosphorus", "cholesterol", "ammonia", "lactate",
    "contrast", "barium", "dextrose", "saline", "zinc", "copper", "gold", "lead",
    "silver", "carbon dioxide", "nicotine", "caffeine", "cocaine", "heparin flush",
    "tobacco", "lactose", "fluorine", "iodine", "folate", "thrombin", "collagen",
    "histamine", "dopamine", "serotonin", "epinephrine", "norepinephrine",
    "insulin", "estrogen", "testosterone", "cortisol", "thyroid", "vitamin d",
}
# Epinephrine/insulin etc. are endogenous terms too; their drug use is caught
# by explicit forms ("insulin glargine", "epinephrine 1:100,000" is excluded on purpose:
# local-anaesthetic co-formulation, the old silver set wrongly called it a DDI).


# ---------------------------------------------------------------- downloads

def fetch(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url} -> {dest}")
    with httpx.stream("GET", url, follow_redirects=True, timeout=600) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
        tmp.rename(dest)
    return dest


class RxNorm:
    """Tiny cached RxNav client (cache is committed for reproducibility)."""

    def __init__(self, path: Path):
        self.path = path
        self.cache = json.loads(path.read_text()) if path.exists() else {}
        self.client = httpx.Client(timeout=30)
        self.dirty = 0
        self.lock = threading.RLock()

    @staticmethod
    def key(endpoint: str, **params) -> str:
        return endpoint + "?" + "&".join(f"{k}={v}" for k, v in sorted(params.items()))

    def prefetch(self, requests: list[tuple[str, dict]], workers: int = 10):
        """Fill the cache in parallel (NLM allows 20 req/s; RxNav latency here ~1 s)."""
        todo = [(e, p) for e, p in requests if self.key(e, **p) not in self.cache]
        todo = list({self.key(e, **p): (e, p) for e, p in todo}.values())
        if not todo:
            return
        print(f"    RxNav prefetch: {len(todo)} requests")
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(lambda ep: self.get(ep[0], **ep[1]), todo))
        self.save()

    def get(self, endpoint: str, **params) -> dict:
        key = self.key(endpoint, **params)
        if key not in self.cache:
            for attempt in range(4):
                try:
                    r = self.client.get(f"{RXNAV}/{endpoint}", params=params)
                    r.raise_for_status()
                    self.cache[key] = r.json()
                    break
                except httpx.HTTPError:
                    time.sleep(1 + attempt * 2)
            else:
                self.cache[key] = {}
            with self.lock:
                self.dirty += 1
                if self.dirty % 500 == 0:
                    self.save()
        return self.cache[key]

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock:
            snapshot = dict(self.cache)
        self.path.write_text(json.dumps(snapshot, sort_keys=True))

    def concepts(self, tty: str) -> list[dict]:
        return self.get("allconcepts.json", tty=tty).get("minConceptGroup", {}).get("minConcept", [])

    def related(self, rxcui: str, tty: str) -> list[str]:
        data = self.get(f"rxcui/{rxcui}/related.json", tty=tty)
        out = []
        for g in data.get("relatedGroup", {}).get("conceptGroup", []) or []:
            for c in g.get("conceptProperties", []) or []:
                out.append(c["name"].lower())
        return out


# ---------------------------------------------------------------- DDI oracle

class DDIOracle:
    """DDInter + fallback lookup, indexed by RxNorm ingredient names.

    The pipeline looks up the RxNorm-normalised name directly in DDInter, whose
    names are INN-style ('acetylsalicylic acid', 'salbutamol'). Here every DDInter
    name is mapped to its RxNorm ingredient so the label reflects what the
    database contains; pairs that only match through that mapping are tagged
    needs_name_alias=True (the current pipeline cannot find them).
    """

    def __init__(self, rx: RxNorm):
        df = pl.read_parquet(DDINTER)
        fallback = json.loads(FALLBACK.read_text())
        raw_names = set(df["drug_1_normalized"]) | set(df["drug_2_normalized"])
        raw_names |= {e[k].lower() for e in fallback for k in ("drug_a", "drug_b")}
        in_names = {c["name"].lower() for c in rx.concepts("IN")}
        self.canon: dict[str, str] = {}
        todo = [n for n in raw_names if n not in in_names]
        base = {n: re.sub(r"\s*\(.*?\)", "", n).strip() for n in todo}
        rx.prefetch([("rxcui.json", {"name": base[n], "search": 2}) for n in todo])
        miss = [n for n in todo if not rx.get("rxcui.json", name=base[n], search=2).get("idGroup", {}).get("rxnormId")]
        rx.prefetch([("approximateTerm.json", {"term": base[n], "maxEntries": 1}) for n in miss])
        ids = []
        for n in todo:
            got = rx.get("rxcui.json", name=base[n], search=2).get("idGroup", {}).get("rxnormId")
            if got:
                ids.append(got[0])
            else:
                c = rx.get("approximateTerm.json", term=base[n], maxEntries=1).get("approximateGroup", {}).get("candidate") or []
                if c:
                    ids.append(c[0]["rxcui"])
        rx.prefetch([(f"rxcui/{i}/related.json", {"tty": "IN"}) for i in ids])
        for n in sorted(raw_names):
            self.canon[n] = n if n in in_names else (self._to_rxnorm(rx, n) or n)
        self.pairs: dict[frozenset, tuple[str, bool]] = {}
        rows = df.select("drug_1_normalized", "drug_2_normalized", "severity").iter_rows()
        fb_rows = ((e["drug_a"].lower(), e["drug_b"].lower(), e["severity"]) for e in fallback)
        for a, b, sev in list(rows) + list(fb_rows):
            ca, cb = self.canon[a], self.canon[b]
            if ca == cb:
                continue
            aliased = (ca, cb) != (a, b)
            key = frozenset((ca, cb))
            prev = self.pairs.get(key)
            # keep the direct (non-aliased) hit if both exist, it is what the pipeline sees
            if prev is None or (prev[1] and not aliased):
                self.pairs[key] = (sev, aliased)
        self.vocab = {n for p in self.pairs for n in p}
        n_alias = sum(1 for k, v in self.canon.items() if k != v)
        print(f"  DDInter names mapped to a different RxNorm ingredient: {n_alias}")

    @staticmethod
    def _to_rxnorm(rx: RxNorm, name: str) -> str | None:
        base = re.sub(r"\s*\(.*?\)", "", name).strip()
        ids = rx.get("rxcui.json", name=base, search=2).get("idGroup", {}).get("rxnormId") or []
        if not ids:
            cand = rx.get("approximateTerm.json", term=base, maxEntries=1).get("approximateGroup", {}).get("candidate") or []
            if not cand or float(cand[0].get("score", 0)) < 8:
                return None
            ids = [cand[0]["rxcui"]]
        ins = rx.related(ids[0], "IN")
        return ins[0] if len(ins) == 1 else None

    def check(self, generics: list[str]) -> tuple[list[dict], str]:
        found = []
        for a, b in combinations(sorted(set(generics)), 2):
            hit = self.pairs.get(frozenset((a, b)))
            if hit:
                found.append({"drugs": [a, b], "severity": hit[0], "source": "DDInter 2.0",
                              "needs_name_alias": hit[1]})
        majors = sum(f["severity"] == "major" for f in found)
        mods = sum(f["severity"] == "moderate" for f in found)
        if majors >= 2:
            risk = "critical"
        elif majors == 1 or mods >= 3:
            risk = "high"
        elif mods >= 1:
            risk = "moderate"
        else:
            risk = "low"
        return found, risk


# ---------------------------------------------------------------- lexicon

def english_words() -> set[str]:
    words = set()
    for p in ("/usr/share/dict/words", "/usr/share/dict/cracklib-small", "/usr/share/dict/wordlist-probable.txt"):
        fp = Path(p)
        if fp.exists():
            words |= {w.strip().lower() for w in fp.read_text(errors="ignore").splitlines()}
    return words


class Lexicon:
    """Maps surface strings (generic, brand, abbreviation) to ingredient names."""

    def __init__(self, rx: RxNorm, oracle: DDIOracle):
        self.rx = rx
        self.terms: dict[str, list[str]] = {}
        vocab = oracle.vocab
        for raw, canon in oracle.canon.items():
            for surface in (raw, canon):
                if surface not in STOP and canon not in STOP and len(surface) >= 4 \
                        and not re.search(r"[^a-z0-9 \-]", surface):
                    self.terms[surface] = [canon]
        for k, v in ABBREV.items():
            self.terms[k] = [i for i in v.split("|") if i in vocab]
        words = english_words()
        # brand -> ingredient(s), resolved lazily for brands seen in the corpus
        self.brands: dict[str, str] = {}
        for c in rx.concepts("BN"):
            name = c["name"].lower()
            if len(name) < 5 or name in words or not re.fullmatch(r"[a-z][a-z0-9\- ]+", name):
                continue
            self.brands[name] = c["rxcui"]
        self.vocab = vocab
        self.max_ngram = 4

    def prefetch_brands(self, texts):
        """Find brand candidates in all texts, then resolve them to ingredients in parallel."""
        found = set()
        for text in texts:
            low = [t.lower() for t in re.findall(r"[A-Za-z][A-Za-z0-9\-]*", text)]
            for i in range(len(low)):
                for n in range(1, min(self.max_ngram, len(low) - i) + 1):
                    cand = " ".join(low[i:i + n])
                    if cand in self.brands and cand not in self.terms:
                        found.add(cand)
        self.rx.prefetch([(f"rxcui/{self.brands[b]}/related.json", {"tty": "IN"}) for b in found])

    def resolve_brand(self, name: str) -> list[str]:
        if name in self.terms:
            return self.terms[name]
        ings = [i for i in self.rx.related(self.brands[name], "IN") if i in self.vocab and i not in STOP]
        self.terms[name] = ings
        return ings

    def find(self, text: str) -> list[tuple[str, list[str]]]:
        """Return (surface, ingredients) for every drug mention, longest match first."""
        toks = re.findall(r"[A-Za-z][A-Za-z0-9\-]*", text)
        low = [t.lower() for t in toks]
        out, i = [], 0
        while i < len(low):
            hit = None
            for n in range(min(self.max_ngram, len(low) - i), 0, -1):
                cand = " ".join(low[i:i + n])
                if cand in self.terms and self.terms[cand]:
                    hit = (cand, self.terms[cand], n)
                    break
                if cand in self.brands:
                    ings = self.resolve_brand(cand)
                    if ings:
                        hit = (cand, ings, n)
                        break
            if hit:
                out.append((" ".join(toks[i:i + hit[2]]), hit[1]))
                i += hit[2]
            else:
                i += 1
        return out


def topics_for(conditions: list[str]) -> list[str]:
    joined = " | ".join(conditions)
    out = []
    for topic, rx in KB_TOPICS.items():
        hits = [c for c in conditions if rx.search(c)]
        if topic in EXCLUDE_TOPIC:
            hits = [c for c in hits if not EXCLUDE_TOPIC[topic].search(c)]
        if hits:
            out.append(topic)
    return out if joined else []


def dedupe_keep_order(xs):
    seen, out = set(), []
    for x in xs:
        k = x.lower()
        if k not in seen:
            seen.add(k)
            out.append(x)
    return out


# ---------------------------------------------------------------- MTSamples

HEADER = re.compile(r"([A-Z][A-Z0-9 /&\-\(\)]{2,60}):")
MED_HDR = re.compile(r"MEDICATION|\bMEDS\b|HOME MED|DISCHARGE MED", re.I)
NON_CURRENT_HDR = re.compile(r"ALLERG|ANESTH|PREOPERATIVE MED|INTRAOPERATIVE", re.I)
DX_HDR = re.compile(r"DIAGNOS|ASSESSMENT|IMPRESSION|PAST MEDICAL HISTORY|PROBLEM LIST|\bPMH\b", re.I)
NEG = re.compile(r"^\W*(none|no |nil|denies|n/a|noncontributory|unremarkable|see (above|hpi)|as above)", re.I)


def sections(text: str) -> list[tuple[str, str]]:
    parts = HEADER.split(text)
    out = []
    for i in range(1, len(parts) - 1, 2):
        out.append((parts[i].strip(), parts[i + 1].strip(" ,.")))
    return out


def split_items(body: str) -> list[str]:
    body = re.sub(r"\s+", " ", body)
    items = re.split(r"\s*(?:\b\d{1,2}\.\s+|;|,(?=\s*[A-Z])|\.\s+(?=[A-Z]))", body)
    out = []
    for it in items:
        it = it.strip(" ,.-:")
        if (3 <= len(it) <= 90 and len(it.split()) <= 10 and not NEG.match(it)
                and not re.fullmatch(r"[\d\s.]+", it)
                and not re.match(r"(this|unable|she|he|the patient|patient)\b", it, re.I)):
            out.append(it)
    return out


def build_mtsamples(lex: Lexicon, oracle: DDIOracle, existing_texts: set[str]) -> list[dict]:
    df = pl.read_csv(fetch(MTS_URL, CACHE / "mtsamples.csv"))
    df = df.filter(pl.col("transcription").is_not_null())
    lex.prefetch_brands(df["transcription"].to_list())
    seen, cases = set(), []
    for row in df.iter_rows(named=True):
        text = row["transcription"].strip()
        key = hashlib.sha1(re.sub(r"\W+", "", text.lower()).encode()).hexdigest()
        if key in seen or len(text) < 300:
            continue
        seen.add(key)
        secs = sections(text)
        med_bodies = [b for h, b in secs if MED_HDR.search(h) and not NON_CURRENT_HDR.search(h)]
        dx_bodies = [b for h, b in secs if DX_HDR.search(h) and not re.search(r"FAMILY", h)]
        if not med_bodies:
            continue  # without a medication list the meds label would be guesswork
        mentions, generics = [], []
        for b in med_bodies:
            if NEG.match(b):
                continue
            for surface, ings in lex.find(b):
                mentions.append(surface)
                generics.extend(ings)
        conditions = dedupe_keep_order([c for b in dx_bodies for c in split_items(b)])[:15]
        generics = dedupe_keep_order(generics)
        ddi, risk = oracle.check(generics)
        cases.append({
            "source": "mtsamples",
            "source_id": f"mts-{key[:10]}",
            "description": (row.get("medical_specialty") or "").strip() + " | " + (row.get("sample_name") or "").strip(),
            "raw_text": text,
            "in_original_silver": text in existing_texts,
            "label_provenance": {
                "medications": "rule: lexicon match inside MEDICATIONS sections (allergy/anesthesia sections excluded)",
                "conditions": "rule: items of DIAGNOSIS/ASSESSMENT/IMPRESSION/PMH sections (noisy)",
                "ddi_and_risk": "DDInter 2.0 + fallback lookup on labelled generics",
            },
            "expected_output": {
                "medications_extracted": generics,
                "medication_mentions": dedupe_keep_order(mentions),
                "conditions": conditions,
                "expected_ddi": ddi,
                "expected_risk_level": risk,
                "expected_guideline_topics": topics_for(conditions),
            },
        })
    return cases


# ---------------------------------------------------------------- augmented clinical notes

def none(v) -> bool:
    return v is None or str(v).strip().lower() in ("", "none", "n/a", "not mentioned", "unknown")


def build_acn(lex: Lexicon, oracle: DDIOracle, rng: random.Random) -> list[dict]:
    path = fetch(ACN_URL, CACHE / "augmented_notes_30K.jsonl")
    names = []
    with open(path) as f:
        for line in f:
            try:
                for t in json.loads(json.loads(line)["summary"]).get("treatments") or []:
                    if isinstance(t, dict) and not none(t.get("name")):
                        names.append(str(t["name"]))
            except (json.JSONDecodeError, TypeError, AttributeError):
                continue
    lex.prefetch_brands(names)
    cases, seen = [], set()
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            # the 30K file holds ~5.7K repeated notes (24,341 unique)
            key = hashlib.sha1(re.sub(r"\W+", "", r["full_note"].lower()).encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            try:
                s = json.loads(r["summary"])
            except (json.JSONDecodeError, TypeError):
                continue
            note = r["full_note"]
            note_low = note.lower()
            mentions, generics, conds = [], [], []
            for t in s.get("treatments") or []:
                if not isinstance(t, dict) or none(t.get("name")):
                    continue
                for surface, ings in lex.find(str(t["name"])):
                    if surface.lower() in note_low:  # grounding: must appear in the note
                        mentions.append(surface)
                        generics.extend(ings)
                if not none(t.get("related condition")):
                    conds.append(str(t["related condition"]))
            for d in s.get("diagnosis tests") or []:
                if isinstance(d, dict) and not none(d.get("condition")):
                    conds.append(str(d["condition"]))
            pmh = s.get("patient medical history") or {}
            if isinstance(pmh, dict):
                for k in ("physiological context", "psychological context"):
                    if not none(pmh.get(k)):
                        conds.extend(split_items(str(pmh[k])))
            generics = dedupe_keep_order(generics)
            if not generics:
                continue
            conds = dedupe_keep_order([c for c in conds if len(c) <= 120])[:15]
            ddi, risk = oracle.check(generics)
            cases.append({
                "source": "augmented_clinical_notes",
                "source_id": f"acn-{r['idx']}",
                "description": "PMC case report",
                "raw_text": note,
                "label_provenance": {
                    "medications": "GPT-4 summary treatments[] filtered by drug lexicon and grounded in note text",
                    "conditions": "GPT-4 summary: treatments.related condition + diagnosis tests.condition + medical history",
                    "ddi_and_risk": "DDInter 2.0 + fallback lookup on labelled generics",
                    "caveat": "case reports list all treatments over time, not only current medications",
                },
                "expected_output": {
                    "medications_extracted": generics,
                    "medication_mentions": dedupe_keep_order(mentions),
                    "conditions": conds,
                    "expected_ddi": ddi,
                    "expected_risk_level": risk,
                    "expected_guideline_topics": topics_for(conds),
                },
            })
    return cases


# ---------------------------------------------------------------- synthetic vignettes

# Regimens per guideline file in data/guidelines/processed.
REGIMENS = {
    "Type 2 Diabetes": ["metformin", "glipizide", "glimepiride", "sitagliptin", "empagliflozin",
                         "dapagliflozin", "liraglutide", "semaglutide", "insulin glargine", "pioglitazone"],
    "Hypertension": ["lisinopril", "losartan", "amlodipine", "hydrochlorothiazide", "chlorthalidone",
                     "valsartan", "metoprolol", "enalapril"],
    "COPD": ["tiotropium", "salmeterol", "fluticasone", "albuterol", "budesonide", "formoterol",
             "umeclidinium", "roflumilast", "azithromycin"],
    "Heart Failure": ["carvedilol", "metoprolol", "valsartan", "spironolactone", "furosemide",
                      "dapagliflozin", "empagliflozin", "digoxin", "eplerenone", "hydralazine", "isosorbide dinitrate"],
    "Chronic Kidney Disease": ["lisinopril", "losartan", "dapagliflozin", "finerenone", "sodium bicarbonate",
                               "calcitriol", "sevelamer", "furosemide", "atorvastatin"],
}
COMORBID = {
    "Atrial fibrillation": ["warfarin", "apixaban", "amiodarone", "diltiazem", "digoxin"],
    "Coronary artery disease": ["aspirin", "clopidogrel", "atorvastatin", "nitroglycerin", "metoprolol"],
    "Hyperlipidemia": ["atorvastatin", "simvastatin", "rosuvastatin", "ezetimibe"],
    "Major depressive disorder": ["sertraline", "fluoxetine", "citalopram", "escitalopram", "trazodone"],
    "GERD": ["omeprazole", "pantoprazole", "famotidine"],
    "Osteoarthritis": ["ibuprofen", "naproxen", "acetaminophen", "tramadol", "meloxicam"],
    "Hypothyroidism": ["levothyroxine"],
    "Gout": ["allopurinol", "colchicine"],
    "Chronic pain": ["oxycodone", "gabapentin", "tramadol", "duloxetine"],
    "Insomnia": ["zolpidem", "trazodone"],
    "Generalized anxiety disorder": ["alprazolam", "buspirone", "sertraline"],
    "Benign prostatic hyperplasia": ["tamsulosin", "finasteride"],
    "Urinary tract infection": ["ciprofloxacin", "nitrofurantoin", "sulfamethoxazole", "trimethoprim"],
    "Community-acquired pneumonia": ["clarithromycin", "levofloxacin", "amoxicillin"],
    "Oral candidiasis": ["fluconazole"],
    "Rheumatoid arthritis": ["methotrexate", "prednisone", "hydroxychloroquine"],
}
COND_SURFACE = {
    "Type 2 Diabetes": ["Type 2 diabetes mellitus", "T2DM", "DM type 2", "non-insulin-dependent diabetes"],
    "Hypertension": ["Hypertension", "HTN", "Essential hypertension", "high blood pressure"],
    "COPD": ["COPD", "Chronic obstructive pulmonary disease", "COPD (GOLD group E)", "Emphysema"],
    "Heart Failure": ["Heart failure with reduced ejection fraction", "CHF", "HFrEF", "Congestive heart failure"],
    "Chronic Kidney Disease": ["CKD stage 3b", "Chronic kidney disease stage 4", "CKD", "Chronic renal insufficiency"],
}
LABS = {
    "Type 2 Diabetes": lambda r: f"HbA1c {r.uniform(6.4, 10.8):.1f}%, fasting glucose {r.randint(110, 240)} mg/dL",
    "Hypertension": lambda r: f"BP {r.randint(128, 178)}/{r.randint(78, 104)} mmHg",
    "COPD": lambda r: f"FEV1/FVC {r.uniform(0.45, 0.69):.2f}, FEV1 {r.randint(35, 78)}% predicted, SpO2 {r.randint(88, 96)}% on room air",
    "Heart Failure": lambda r: f"LVEF {r.randint(20, 38)}%, NT-proBNP {r.randint(900, 6500)} pg/mL",
    "Chronic Kidney Disease": lambda r: f"eGFR {r.randint(18, 44)} mL/min/1.73m2, creatinine {r.uniform(1.5, 3.4):.1f} mg/dL, UACR {r.randint(40, 900)} mg/g, K {r.uniform(4.0, 5.6):.1f} mEq/L",
}
# Realistic sig per drug (adult dosing ranges from the label / guideline).
SIG = {
    "metformin": ["500 mg BID", "1000 mg BID", "850 mg daily"], "glipizide": ["5 mg daily", "10 mg BID"],
    "glimepiride": ["2 mg daily", "4 mg daily"], "sitagliptin": ["100 mg daily", "50 mg daily"],
    "empagliflozin": ["10 mg daily", "25 mg daily"], "dapagliflozin": ["10 mg daily"],
    "liraglutide": ["1.2 mg SC daily", "1.8 mg SC daily"], "semaglutide": ["0.5 mg SC weekly", "1 mg SC weekly"],
    "insulin glargine": ["20 units SC at bedtime", "32 units SC daily"], "pioglitazone": ["15 mg daily", "30 mg daily"],
    "lisinopril": ["10 mg daily", "20 mg daily", "40 mg daily"], "losartan": ["50 mg daily", "100 mg daily"],
    "amlodipine": ["5 mg daily", "10 mg daily"], "hydrochlorothiazide": ["12.5 mg daily", "25 mg daily"],
    "chlorthalidone": ["12.5 mg daily", "25 mg daily"], "valsartan": ["80 mg daily", "160 mg BID"],
    "metoprolol": ["metoprolol succinate 50 mg daily", "25 mg BID", "100 mg daily"], "enalapril": ["10 mg BID", "5 mg daily"],
    "tiotropium": ["18 mcg inhaled daily", "2 puffs daily"], "salmeterol": ["50 mcg inhaled BID"],
    "fluticasone": ["250 mcg inhaled BID", "2 puffs BID"], "albuterol": ["2 puffs q4-6h PRN", "90 mcg 2 puffs PRN"],
    "budesonide": ["160 mcg 2 puffs BID"], "formoterol": ["12 mcg inhaled BID"], "umeclidinium": ["62.5 mcg inhaled daily"],
    "roflumilast": ["500 mcg daily"], "azithromycin": ["250 mg three times weekly", "250 mg daily"],
    "carvedilol": ["6.25 mg BID", "25 mg BID"], "spironolactone": ["25 mg daily", "12.5 mg daily"],
    "furosemide": ["40 mg daily", "20 mg BID", "80 mg daily"], "digoxin": ["0.125 mg daily", "0.25 mg daily"],
    "eplerenone": ["25 mg daily", "50 mg daily"], "hydralazine": ["25 mg TID", "50 mg TID"],
    "isosorbide dinitrate": ["20 mg TID"], "finerenone": ["10 mg daily", "20 mg daily"],
    "sodium bicarbonate": ["650 mg BID", "1300 mg TID"], "calcitriol": ["0.25 mcg daily", "0.5 mcg daily"],
    "sevelamer": ["800 mg TID with meals"], "atorvastatin": ["20 mg daily", "40 mg daily", "80 mg at bedtime"],
    "warfarin": ["5 mg daily", "2.5 mg daily (INR goal 2-3)"], "apixaban": ["5 mg BID", "2.5 mg BID"],
    "amiodarone": ["200 mg daily"], "diltiazem": ["120 mg ER daily", "240 mg ER daily"],
    "aspirin": ["81 mg daily", "325 mg daily"], "clopidogrel": ["75 mg daily"], "nitroglycerin": ["0.4 mg SL PRN chest pain"],
    "simvastatin": ["20 mg at bedtime", "40 mg at bedtime"], "rosuvastatin": ["10 mg daily", "20 mg daily"],
    "ezetimibe": ["10 mg daily"], "sertraline": ["50 mg daily", "100 mg daily"], "fluoxetine": ["20 mg daily", "40 mg daily"],
    "citalopram": ["20 mg daily"], "escitalopram": ["10 mg daily"], "trazodone": ["50 mg at bedtime"],
    "omeprazole": ["20 mg daily", "40 mg daily"], "pantoprazole": ["40 mg daily"], "famotidine": ["20 mg BID"],
    "ibuprofen": ["400 mg TID PRN", "600 mg TID"], "naproxen": ["500 mg BID"], "acetaminophen": ["650 mg q6h PRN", "1 g TID"],
    "tramadol": ["50 mg q6h PRN"], "meloxicam": ["7.5 mg daily", "15 mg daily"], "levothyroxine": ["50 mcg daily", "100 mcg daily"],
    "allopurinol": ["100 mg daily", "300 mg daily"], "colchicine": ["0.6 mg daily"], "oxycodone": ["5 mg q6h PRN", "10 mg q8h PRN"],
    "gabapentin": ["300 mg TID", "100 mg at bedtime"], "duloxetine": ["60 mg daily"], "zolpidem": ["5 mg at bedtime PRN"],
    "alprazolam": ["0.25 mg TID PRN", "0.5 mg BID"], "buspirone": ["10 mg BID"], "tamsulosin": ["0.4 mg daily"],
    "finasteride": ["5 mg daily"], "ciprofloxacin": ["500 mg BID x7 days"], "nitrofurantoin": ["100 mg BID x5 days"],
    "sulfamethoxazole": ["800 mg BID (as TMP-SMX DS)"], "trimethoprim": ["160 mg BID (as TMP-SMX DS)"],
    "clarithromycin": ["500 mg BID x7 days"], "levofloxacin": ["750 mg daily x5 days"], "amoxicillin": ["1 g TID x7 days"],
    "fluconazole": ["150 mg once", "100 mg daily x14 days"], "methotrexate": ["15 mg once weekly"],
    "prednisone": ["5 mg daily", "40 mg daily x5 days"], "hydroxychloroquine": ["200 mg BID"],
}
# Common single-ingredient US brands (combination brands such as Azor are avoided on purpose).
BRAND = {
    "metformin": "Glucophage", "glipizide": "Glucotrol", "glimepiride": "Amaryl", "sitagliptin": "Januvia",
    "empagliflozin": "Jardiance", "dapagliflozin": "Farxiga", "liraglutide": "Victoza", "semaglutide": "Ozempic",
    "insulin glargine": "Lantus", "pioglitazone": "Actos", "lisinopril": "Zestril", "losartan": "Cozaar",
    "amlodipine": "Norvasc", "valsartan": "Diovan", "metoprolol": "Toprol XL", "enalapril": "Vasotec",
    "tiotropium": "Spiriva", "salmeterol": "Serevent", "fluticasone": "Flovent", "albuterol": "ProAir HFA",
    "budesonide": "Pulmicort", "roflumilast": "Daliresp", "azithromycin": "Zithromax", "carvedilol": "Coreg",
    "spironolactone": "Aldactone", "furosemide": "Lasix", "digoxin": "Lanoxin", "eplerenone": "Inspra",
    "finerenone": "Kerendia", "sevelamer": "Renvela", "calcitriol": "Rocaltrol", "atorvastatin": "Lipitor",
    "warfarin": "Coumadin", "apixaban": "Eliquis", "amiodarone": "Pacerone", "diltiazem": "Cardizem CD",
    "clopidogrel": "Plavix", "simvastatin": "Zocor", "rosuvastatin": "Crestor", "ezetimibe": "Zetia",
    "sertraline": "Zoloft", "fluoxetine": "Prozac", "citalopram": "Celexa", "escitalopram": "Lexapro",
    "omeprazole": "Prilosec", "pantoprazole": "Protonix", "famotidine": "Pepcid", "ibuprofen": "Motrin",
    "naproxen": "Naprosyn", "acetaminophen": "Tylenol", "tramadol": "Ultram", "meloxicam": "Mobic",
    "levothyroxine": "Synthroid", "allopurinol": "Zyloprim", "gabapentin": "Neurontin", "duloxetine": "Cymbalta",
    "zolpidem": "Ambien", "alprazolam": "Xanax", "tamsulosin": "Flomax", "finasteride": "Proscar",
    "ciprofloxacin": "Cipro", "levofloxacin": "Levaquin", "fluconazole": "Diflucan", "hydroxychloroquine": "Plaquenil",
    "colchicine": "Colcrys", "oxycodone": "Roxicodone", "nitroglycerin": "Nitrostat",
}
# At most one drug per class: real regimens do not stack two ACE inhibitors.
CLASSES = [
    {"lisinopril", "enalapril", "losartan", "valsartan"},  # RAAS blockade (ACEi/ARB, no dual)
    {"metoprolol", "carvedilol"}, {"empagliflozin", "dapagliflozin"}, {"liraglutide", "semaglutide"},
    {"glipizide", "glimepiride"}, {"atorvastatin", "simvastatin", "rosuvastatin"},
    {"sertraline", "fluoxetine", "citalopram", "escitalopram"}, {"omeprazole", "pantoprazole", "famotidine"},
    {"ibuprofen", "naproxen", "meloxicam"}, {"warfarin", "apixaban"}, {"oxycodone", "tramadol"},
    {"hydrochlorothiazide", "chlorthalidone"}, {"spironolactone", "eplerenone", "finerenone"},
    {"ciprofloxacin", "levofloxacin"},
]


def class_ok(drug: str, meds: list[str]) -> bool:
    return not any(drug in c and any(m in c for m in meds) for c in CLASSES)


ALLERGY_DRUGS = ["penicillin", "sulfa drugs", "codeine", "amoxicillin", "lisinopril", "aspirin", "morphine", "cephalexin"]


def misspell(w: str, r: random.Random) -> str:
    if len(w) < 6:
        return w
    i = r.randint(2, len(w) - 3)
    return w[:i] + w[i + 1] + w[i] + w[i + 2:]


def build_synthetic(n: int, lex: Lexicon, oracle: DDIOracle, rng: random.Random) -> list[dict]:
    pool = {d for v in list(REGIMENS.values()) + list(COMORBID.values()) for d in v}
    missing = sorted(d for d in pool if d not in oracle.vocab)
    if missing:
        print(f"  synthetic: not in DDInter vocab (kept, no DDI possible): {missing}")
    assert pool <= set(SIG), sorted(pool - set(SIG))
    # major pairs indexed by drug, so a drug with many partners (fluconazole) is not over-drawn
    major_by_drug: dict[str, list[str]] = {}
    for p, (sev, _) in oracle.pairs.items():
        if sev == "major" and p <= pool and len(p) == 2:
            a, b = sorted(p)
            major_by_drug.setdefault(a, []).append(b)
            major_by_drug.setdefault(b, []).append(a)
    scenarios = ["major_pair", "major_pair", "moderate_mix", "polypharmacy", "no_ddi", "allergy_distractor", "stopped_drug"]
    cases = []
    while len(cases) < n:
        sc = scenarios[len(cases) % len(scenarios)]
        kb = rng.sample(list(REGIMENS), k=rng.choice([1, 1, 2, 2, 3]))
        extra = rng.sample(list(COMORBID), k=rng.choice([0, 1, 1, 2, 3]))
        meds: list[str] = []
        def add(d):
            if d not in meds and class_ok(d, meds):
                meds.append(d)
        for c in kb:
            for d in rng.sample(REGIMENS[c], k=min(len(REGIMENS[c]), rng.choice([1, 2, 2, 3]))):
                add(d)
        for c in extra:
            add(rng.choice(COMORBID[c]))
        if sc == "major_pair" and major_by_drug:
            a = rng.choice(sorted(major_by_drug))
            b = rng.choice(sorted(major_by_drug[a]))
            meds[:] = [m for m in meds if m not in (a, b) and class_ok(m, [a, b])] + [a, b]
        if sc == "polypharmacy":
            goal = rng.randint(7, 11)
            for _ in range(200):
                if len(meds) >= goal:
                    break
                add(rng.choice(sorted(pool)))
        if sc == "no_ddi":
            kept = []
            for m in meds:
                if all(frozenset((m, k)) not in oracle.pairs for k in kept):
                    kept.append(m)
            meds = kept
        stopped = []
        if sc == "stopped_drug":
            cand = [d for d in sorted(pool) if d not in meds]
            stopped = [d for d in rng.sample(cand, k=4) if class_ok(d, meds)][:2] or rng.sample(cand, k=1)
        allergies = rng.sample(ALLERGY_DRUGS, k=rng.choice([0, 1, 2])) if sc != "allergy_distractor" else rng.sample(ALLERGY_DRUGS, k=2)
        allergies = [a for a in allergies if a not in meds]

        # render medication lines with brand / misspelling / case noise
        lines, mentions = [], []
        for m in meds:
            roll = rng.random()
            if roll < 0.25 and m in BRAND:
                surf = BRAND[m]
            elif roll < 0.33:
                surf = misspell(m, rng)
            elif roll < 0.40:
                surf = m.upper()
            else:
                surf = m.capitalize()
            mentions.append(surf)
            sig = rng.choice(SIG[m])
            if sig.startswith(m + " "):  # e.g. "metoprolol succinate 50 mg daily"
                sig = sig[len(m) + 1:]
                surf = f"{surf} {sig.split()[0]}"
                sig = " ".join(sig.split()[1:])
            lines.append(f"{surf} {sig}")
        cond_text = [rng.choice(COND_SURFACE[c]) for c in kb] + extra
        age, sex = rng.randint(38, 89), rng.choice(["male", "female"])
        style = rng.choice(["hp", "soap", "narrative", "discharge"])
        labs = "; ".join(LABS[c](rng) for c in kb)
        allergy_txt = ", ".join(a.capitalize() for a in allergies) if allergies else "No known drug allergies"
        stop_txt = (f" {', '.join(s.capitalize() for s in stopped)} were discontinued last year due to side effects."
                    if stopped else "")
        cc = rng.choice(["fatigue", "worsening dyspnea on exertion", "dizziness", "bilateral leg swelling",
                         "routine follow-up", "palpitations", "poor glycemic control", "productive cough"])
        if style == "hp":
            text = (f"CHIEF COMPLAINT: {cc.capitalize()}.\nHISTORY OF PRESENT ILLNESS: {age}-year-old {sex} presents with {cc}.{stop_txt}\n"
                    f"PAST MEDICAL HISTORY: {'; '.join(cond_text)}.\nMEDICATIONS:\n" + "\n".join(f"{i+1}. {l}" for i, l in enumerate(lines))
                    + f"\nALLERGIES: {allergy_txt}.\nLABS: {labs}.\nASSESSMENT AND PLAN: Continue current regimen, review interactions, follow up in 4 weeks.")
        elif style == "soap":
            text = (f"S: {age} y/o {sex[0].upper()} with {', '.join(cond_text)} here for {cc}.{stop_txt} Meds: {'; '.join(lines)}. Allergies: {allergy_txt}.\n"
                    f"O: {labs}.\nA: {'; '.join(cond_text)}.\nP: Medication reconciliation, labs in 3 months.")
        elif style == "narrative":
            text = (f"The patient is a {age}-year-old {sex} with a history of {', '.join(cond_text[:-1]) + ' and ' + cond_text[-1] if len(cond_text) > 1 else cond_text[0]}, "
                    f"who presents with {cc}. Current medications include {', '.join(lines[:-1]) + ', and ' + lines[-1] if len(lines) > 1 else (lines[0] if lines else 'none')}.{stop_txt} "
                    f"Allergies: {allergy_txt}. Recent results: {labs}.")
        else:
            text = (f"DISCHARGE DIAGNOSES: {'; '.join(cond_text)}.\nHOSPITAL COURSE: {age}-year-old {sex} admitted for {cc}, treated and stabilized.{stop_txt}\n"
                    f"DISCHARGE MEDICATIONS:\n" + "\n".join(f"- {l}" for l in lines) + f"\nALLERGIES: {allergy_txt}.\nPERTINENT LABS: {labs}.")
        ddi, risk = oracle.check(meds)
        conditions = list(cond_text)  # as written in the note, so substring matching is fair
        cases.append({
            "source": "synthetic_guideline_vignette",
            "source_id": f"syn-{len(cases)+1:05d}",
            "description": f"Synthetic {style} note, scenario={sc}",
            "raw_text": text,
            "tests": [sc, f"style_{style}"] + (["brand_or_misspelled_names"] if any(s.lower() != m for s, m in zip(mentions, meds)) else []),
            "label_provenance": {
                "medications": "exact (generated)", "conditions": "exact (generated)",
                "ddi_and_risk": "DDInter 2.0 + fallback lookup on generated generics",
            },
            "expected_output": {
                "medications_extracted": meds,
                "medication_mentions": mentions,
                "distractor_drugs_not_current": stopped + allergies,
                "conditions": conditions,
                "expected_ddi": ddi,
                "expected_risk_level": risk,
                "expected_guideline_topics": kb,
            },
        })
    return cases


# ---------------------------------------------------------------- assembly

def stratified_sample(cases: list[dict], k: int, rng: random.Random) -> list[dict]:
    """Prefer DDI-bearing and KB-topic cases, keep a share of negatives."""
    if len(cases) <= k:
        return cases
    def bucket(c):
        e = c["expected_output"]
        return (bool(e["expected_ddi"]), bool(e["expected_guideline_topics"]), e["expected_risk_level"])
    groups: dict = {}
    for c in cases:
        groups.setdefault(bucket(c), []).append(c)
    for g in groups.values():
        rng.shuffle(g)
    # weight: DDI+topic 3, DDI 2, topic 2, neither 1
    w = {key: (1 + key[0] + key[1]) * len(g) for key, g in groups.items()}
    total = sum(w.values())
    quota = {key: min(len(groups[key]), round(k * w[key] / total)) for key in groups}
    picked = [c for key in groups for c in groups[key][:quota[key]]]
    rest = [c for key in groups for c in groups[key][quota[key]:]]
    rng.shuffle(rest)
    picked += rest[: max(0, k - len(picked))]
    return picked[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=5000)
    ap.add_argument("--synthetic", type=int, default=1200)
    ap.add_argument("--dev-size", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    rx = RxNorm(RXNORM_CACHE)
    print("Resolving DDInter names to RxNorm ingredients ...")
    oracle = DDIOracle(rx)
    rx.save()
    lex = Lexicon(rx, oracle)
    existing = {c["raw_text"].strip() for c in json.loads((OUT_DIR / "silver_dataset.json").read_text())}

    print("MTSamples ...")
    mts = build_mtsamples(lex, oracle, existing)
    print(f"  {len(mts)} unique notes with a medication section")
    print("Synthetic vignettes ...")
    syn = build_synthetic(args.synthetic, lex, oracle, rng)
    print(f"  {len(syn)}")
    print("Augmented clinical notes ...")
    acn_all = build_acn(lex, oracle, rng)
    rx.save()
    need = max(0, args.target - len(mts) - len(syn))
    acn = stratified_sample(acn_all, need, rng)
    print(f"  {len(acn_all)} with grounded meds, sampled {len(acn)}")

    cases = mts + syn + acn
    rng.shuffle(cases)
    # stratified dev split: every source, DDI and no-DDI represented
    by_src: dict = {}
    for c in cases:
        by_src.setdefault((c["source"], bool(c["expected_output"]["expected_ddi"])), []).append(c)
    dev_ids = set()
    for key, g in by_src.items():
        take = round(args.dev_size * len(g) / len(cases))
        dev_ids |= {c["source_id"] for c in g[:take]}
    for i, c in enumerate(cases):
        c["case_id"] = f"EXP-{i+1:05d}"
        c["split"] = "dev" if c["source_id"] in dev_ids else "test"
        c = {k: c[k] for k in ["case_id", "split"] + [k for k in c if k not in ("case_id", "split")]}
        cases[i] = c

    # intermediate: scripts/clean_dataset.py turns this into data/test_cases/mediagent_eval_dataset.json
    out = OUT_DIR / "expanded_build" / "raw_expanded.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cases, ensure_ascii=False, indent=1))

    stats = {
        "total": len(cases),
        "by_source": Counter(c["source"] for c in cases),
        "by_split": Counter(c["split"] for c in cases),
        "risk_levels": Counter(c["expected_output"]["expected_risk_level"] for c in cases),
        "cases_with_ddi": sum(bool(c["expected_output"]["expected_ddi"]) for c in cases),
        "ddi_pairs": sum(len(c["expected_output"]["expected_ddi"]) for c in cases),
        "ddi_severity": Counter(d["severity"] for c in cases for d in c["expected_output"]["expected_ddi"]),
        "guideline_topics": Counter(t for c in cases for t in c["expected_output"]["expected_guideline_topics"]),
        "cases_with_topic": sum(bool(c["expected_output"]["expected_guideline_topics"]) for c in cases),
        "median_meds": sorted(len(c["expected_output"]["medications_extracted"]) for c in cases)[len(cases) // 2],
    }
    (OUT_DIR / "expanded_build").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "expanded_build" / "stats.json").write_text(json.dumps(stats, indent=1, default=dict))
    print(json.dumps(stats, indent=1, default=dict))


if __name__ == "__main__":
    main()
