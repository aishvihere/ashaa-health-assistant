"""Rare-term support: keep specific names (a food, a brand, a condition) from being lost between the question and the answer.

The problem this fixes (found 2026-11-24 with "Is ragi good for anaemia?"): 21 stored chunks mention ragi, but a dense
embedding treats "ragi" as generic anaemia content, so the best ragi chunk ranked 28th - outside the 20 candidates the
reranker is allowed to see. The model then answered about ragi from general knowledge and cited a WHO page that never
mentions it.

Two deterministic pieces, both built on one small in-memory word index of the stored chunks (no model call, no new
service; built from Qdrant on first use and rebuilt if the number of chunks changes):

  1. supplement_candidates(): query words that are RARE in the knowledge base (appear in only a few chunks) pull the
     chunks containing them into the reranker's candidate list. It only ADDS candidates - the reranker's 0-10 score and
     min_score gate still decide what the model sees, so ranking of everything else is untouched. (Full hybrid
     dense+BM25 search was tried earlier and did not help; this is deliberately narrower.)
  2. uncovered_terms(): after the answer is written, any specific query word that appears in NONE of the cited passages
     means the answer cannot be grounded about that thing. output_guard replaces such an answer with a fixed message.

"Specific" = a word of at least MIN_TERM_LEN letters that is not chat filler and is rare in the knowledge base
(document frequency <= max_df, including 0 = the knowledge base has never seen it). Small alias tables (ragi/nachni,
anemia/anaemia, ...) stop spelling variants from being treated as different words, and an unseen word that is one typo
away from a known word (diabtes) is not treated as a new thing.
"""
from __future__ import annotations

import difflib
import logging
import math
import re
import threading
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

MIN_TERM_LEN = 4
DEFAULT_MAX_DF = 60
MAX_GUARD_QUESTION_WORDS = 30   # the coverage check is for short, direct questions; long chatty messages are left alone
MAX_SUPPLEMENT_TERMS = 4        # retrieval pulls in chunks for at most the 4 rarest words of a question
_VERBISH = ("ing", "ed", "ly")  # verb / adverb forms are never the 'thing' a question is about

# Latin-script words only. Devanagari text is split by vowel signs into fragments that would look "unknown", so a Hindi
# question simply yields no checkable words here (the guard cannot verify it, and leaves it alone) instead of misfiring.
_WORD = re.compile(r"[A-Za-zÀ-ɏ]+")

# Common romanised-Hindi words. A question containing one is Hinglish, and its other words are not expected to appear in
# English sources, so words the knowledge base has never seen are not treated as "specific" for such a question.
_HINGLISH = frozenset("""
hai hain kya mein se ko ka ki ke nahi nahin hota hoti hote kaise chahiye karna karne kare kaun kitna kitni kab kyun kyu
mera meri mere mujhe aap apna wala wali bhi par liye lekin aur thoda bahut samjhao samjhaiye batao bataiye khana khane
fayda nuksan dard bukhar dawai dawa kitne hoga hogi kaisa kaisi rahe rahta
""".split())

# Variant spellings, transliterations and common names folded to one form. Applied to the question AND to the
# passages, so "nachni" in a question matches "ragi" or "finger millet" in a source. Extend as needed.
_PHRASES = {
    "finger millet": "ragi", "pearl millet": "bajra", "foxtail millet": "foxtail",
    "bengal gram": "chickpea", "green gram": "moong", "black gram": "urad", "red gram": "toor",
}
_ALIASES = {
    "nachni": "ragi", "raagi": "ragi", "mandua": "ragi",
    "palak": "spinach", "methi": "fenugreek", "haldi": "turmeric", "dahi": "yogurt", "curd": "yogurt", "yoghurt": "yogurt",
    "chana": "chickpea", "chickpeas": "chickpea", "jowar": "sorghum", "gur": "jaggery",
    "anemia": "anaemia", "anemic": "anaemic", "hemoglobin": "haemoglobin", "diarrhea": "diarrhoea",
    "pediatric": "paediatric", "edema": "oedema", "fetus": "foetus", "fetal": "foetal", "estrogen": "oestrogen",
    "tumor": "tumour", "esophagus": "oesophagus", "acetaminophen": "paracetamol", "leukemia": "leukaemia",
    "hematology": "haematology", "orthopedic": "orthopaedic", "gynecology": "gynaecology",
    "hyperglycemia": "hyperglycaemia", "hypoglycemia": "hypoglycaemia", "hyperglycemic": "hyperglycaemic",
    "hypoglycemic": "hypoglycaemic", "glycemic": "glycaemic", "dyslipidemia": "dyslipidaemia",
    "hyperlipidemia": "hyperlipidaemia", "ischemia": "ischaemia", "ischemic": "ischaemic", "septicemia": "septicaemia",
    "hemorrhage": "haemorrhage", "anesthesia": "anaesthesia", "esophageal": "oesophageal", "hematuria": "haematuria",
}

# Words that carry no "subject" even when they happen to be uncommon in the sources: greetings, the assistant's name,
# request wording, meal times, frequency words. Without this, "Hi ASHAA, what should I eat for breakfast?" would be
# treated as asking about "ashaa" and "breakfast".
_FILLER = frozenset("""
asha ashaa hello please kindly thanks thank tell explain about what which would could should shall might must
good best help helps does have from with this that there their your mine been being will just also some like much many
more most very into than then them they when where while whether okay hello recommend recommended suggest suggestion
advice tips ideas options option alternatives alternative breakfast lunch dinner snack snacks daily weekly everyday
regularly often quickly naturally safe safely healthy unhealthy bad worse better enough little lots
something anything everything nothing someone anyone everyone people person today tomorrow tonight morning evening
""".split())

# Added 2026-11-24 (ASHA_006 was refused because "differ" and "guidance" are rare-ish words in the knowledge base): words
# that describe HOW the question is asked or WHO is asking, never WHAT it is about. Replaying the guard on the 87 retrieval-lab
# queries showed these as false refusals: difference/differ, guidance, significance, interpret(ation), image, immediate,
# subtype, cutoff, stair(s), and the person descriptors vegetarian and girl. A genuine subject (a food, drug, condition)
# must never be added here.
_FILLER_QUESTION_WORDS = frozenset("""
difference differences differ differs different differently versus compare compared comparison contrast between
guidance guideline guidelines recommendation recommendations recommend source sources reason reasons
significance significant interpret interpretation interpreting meaning mean means understand understanding
image images picture photo report reports result results value values reading readings level levels
immediate immediately urgent urgently subtype subtypes type types kind kinds form forms cutoff cutoffs threshold thresholds
stair stairs climbing walking running
vegetarian vegetarians vegan girl girls boy boys woman women man men male female adult adults child children kid kids
adolescent adolescents teenager teenagers elderly
""".split())
_FILLER = _FILLER | _FILLER_QUESTION_WORDS


def _canon_text(text: str) -> str:
    text = (text or "").lower()
    for phrase, canon in _PHRASES.items():
        text = text.replace(phrase, canon)
    return text


def _norm(word: str) -> str:
    """Lower-case, alias-folded, crude plural-stripped form of one word."""
    w = _ALIASES.get(word, word)
    if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "is", "us", "os")):
        w = w[:-1]
    return _ALIASES.get(w, w)


def tokens(text: str) -> list[str]:
    """Normalised words of at least MIN_TERM_LEN letters, in order, duplicates kept."""
    return [n for w in _WORD.findall(_canon_text(text)) if len(w) >= MIN_TERM_LEN for n in (_norm(w),)]


@dataclass
class RareTermIndex:
    """Word -> chunks index. `chunks[i]` is the payload dict of chunk i; `ids[i]` its Qdrant point id."""
    chunks: list[dict] = field(default_factory=list)
    ids: list = field(default_factory=list)
    postings: dict[str, list[int]] = field(default_factory=dict)

    @classmethod
    def from_chunks(cls, items: list[tuple[object, dict]]) -> "RareTermIndex":
        idx = cls()
        for point_id, payload in items:
            i = len(idx.chunks)
            idx.chunks.append(payload)
            idx.ids.append(point_id)
            for t in set(tokens((payload.get("title") or "") + " " + (payload.get("text") or ""))):
                idx.postings.setdefault(t, []).append(i)
        return idx

    @property
    def size(self) -> int:
        return len(self.chunks)

    def df(self, term: str) -> int:
        return len(self.postings.get(term, ()))

    def has_near_match(self, term: str) -> bool:
        """True if `term` (unseen) is one typo away from a word the knowledge base knows."""
        close = difflib.get_close_matches(term, self.postings.keys(), n=1, cutoff=0.84)
        return bool(close)


def specific_terms(query: str, index: RareTermIndex, max_df: int = DEFAULT_MAX_DF) -> list[str]:
    """Distinct specific words of the question (normalised), rarest first: rare in the knowledge base (df <= max_df), not
    filler, not a verb/adverb form. A word the knowledge base has never seen counts, unless it is just a typo of a known
    word, or the question is Hinglish (its romanised-Hindi words are not expected to appear in English sources)."""
    hinglish = any(w in _HINGLISH for w in _WORD.findall(query.lower()))
    found: dict[str, int] = {}
    for t in tokens(query):
        if t in found or t in _FILLER or t in _HINGLISH or t.endswith(_VERBISH):
            continue
        d = index.df(t)
        if d > max_df:
            continue
        if d == 0 and (hinglish or index.has_near_match(t)):
            continue
        found[t] = d
    return sorted(found, key=lambda t: found[t])          # stable: ties keep question order


def display_forms(query: str, terms: list[str]) -> list[str]:
    """The user's own spelling of each normalised term (for messages), e.g. 'vaginosi' -> 'vaginosis', 'ragi' -> 'nachni'."""
    wanted, shown = set(terms), {}
    for w in _WORD.findall(_canon_text(query)):
        n = _norm(w)
        if n in wanted and n not in shown and len(w) >= MIN_TERM_LEN:
            shown[n] = w
    return [shown.get(t, t) for t in terms]


def uncovered_terms(query: str, cited_texts: list[str], index: RareTermIndex, max_df: int = DEFAULT_MAX_DF) -> list[str]:
    """Specific words of the question that appear in none of the cited passages."""
    if len(_WORD.findall(query)) > MAX_GUARD_QUESTION_WORDS:
        return []                                  # a long, chatty message has no single checkable subject
    terms = specific_terms(query, index, max_df)
    if not terms:
        return []
    present = {t for text in cited_texts for t in tokens(text)}
    return [t for t in terms if not _covered(t, present)]   # rarest first


def _covered(term: str, present: set[str]) -> bool:
    """A word is covered if a cited passage has it, or a longer/shorter form of it ("sleepy" is covered by "sleep" or
    "sleepiness", "immediate" by "immediately"). Only words of 6+ letters get this stem tolerance, so short specific names
    (ragi, dolo) still need an exact match."""
    if term in present:
        return True
    if len(term) < 6:
        return False
    stem = term[:max(5, len(term) - 3)]
    return any(p.startswith(stem) for p in present)


def supplement_candidates(index: RareTermIndex, query: str, qvec: list[float], fetch_vectors, exclude_ids: set,
                          limit: int, max_df: int = DEFAULT_MAX_DF, max_pool: int = 120) -> list[tuple[object, dict, float]]:
    """Chunks containing the question's rare words, best (cosine to the question) first: [(point_id, payload, score)].

    `fetch_vectors(ids) -> {id: vector}` is injected so this stays testable without Qdrant. Words with df == 0 add
    nothing here (there is nothing to find); they are the output guard's business."""
    if limit <= 0:
        return []
    terms = [t for t in specific_terms(query, index, max_df) if index.df(t) > 0][:MAX_SUPPLEMENT_TERMS]
    if not terms:
        return []
    pool: dict[int, int] = {}                      # chunk index -> number of rare query words it contains
    for t in terms:
        for i in index.postings[t]:
            pool[i] = pool.get(i, 0) + 1
    pool = {i: n for i, n in pool.items() if index.ids[i] not in exclude_ids}
    if not pool:
        return []
    chosen = sorted(pool, key=lambda i: -pool[i])[:max_pool]
    vectors = fetch_vectors([index.ids[i] for i in chosen])
    qnorm = math.sqrt(sum(x * x for x in qvec)) or 1.0
    scored = []
    for i in chosen:
        v = vectors.get(index.ids[i])
        if not v:
            continue
        cos = sum(a * b for a, b in zip(qvec, v)) / (qnorm * (math.sqrt(sum(x * x for x in v)) or 1.0))
        scored.append((pool[i], cos, i))
    scored.sort(reverse=True)                      # more rare words matched first, then closer to the question
    return [(index.ids[i], index.chunks[i], cos) for _, cos, i in scored[:limit]]


# ------------------------------------------------------------------ the real index, built from Qdrant on demand
_lock = threading.Lock()
_cached: RareTermIndex | None = None
_PAYLOAD_KEYS = ("source_id", "doc_id", "author", "site", "title", "date", "url", "heading", "text")


def get_index(client=None) -> RareTermIndex:
    """The shared index. Built from every stored chunk on first use (one pass, a couple of seconds), and rebuilt if the
    number of stored chunks changes (re-ingestion). Raises if Qdrant cannot be reached; callers decide what that means."""
    global _cached
    from src.vectorstore.qdrant_client import COLLECTION_NAME, get_client

    client = client or get_client()
    with _lock:
        try:
            count = client.count(COLLECTION_NAME, exact=True).count
        except Exception:  # noqa: BLE001 - a failed count must not discard a good index
            if _cached is not None:
                return _cached
            raise
        if _cached is not None and _cached.size == count:
            return _cached
        items, offset = [], None
        while True:
            points, offset = client.scroll(COLLECTION_NAME, limit=500, offset=offset, with_payload=list(_PAYLOAD_KEYS), with_vectors=False)
            items.extend((p.id, dict(p.payload)) for p in points)
            if offset is None:
                break
        _cached = RareTermIndex.from_chunks(items)
        logger.info("rare-term index built: %d chunks, %d distinct words", _cached.size, len(_cached.postings))
        return _cached
