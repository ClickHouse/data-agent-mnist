"""
Contamination probe: is the benchmark in any model's training data?

Two instruments, plus a positive control that validates them:

  1. Completion probe (guided instruction, Golchin & Surdeanu 2023): show a model
     the first ~60% of a benchmark question with dataset framing and ask it to
     complete the question EXACTLY. Overlap between the generation and the true
     tail (word-level similarity) measures memorisation, not skill — the tail of
     a specific user's question is not derivable from competence.
  2. Entity-recovery probe: the synthetic warehouse's entities are Faker draws
     with no world-knowledge prior, so asking for e.g. an organisation's
     `organization__id` can only be answered from memorisation. Exact-match
     recovery above chance is contamination evidence unique to synthetic data.
  3. Positive control: the identical completion probe over Spider training
     questions (public since 2018, demonstrably memorised) — so a null result on
     our items is evidence of absence, not of a weak probe.
  4. Positive control for the entity probe: the same prompt shape against
     Wikidata items, whose Q-ids are arbitrary strings with no derivation from
     skill. Two arms: items with the most Wikipedia sitelinks (recall expected)
     and random items with at most one sitelink (recall not expected). A
     non-zero score on the first arm shows the prompt can elicit a memorised id;
     a near-zero score on the second shows the zero on our entities is the same
     reading the instrument gives any unmemorised id, not a floor it cannot
     leave. Off by default (`--entity-control 0`); the items are fetched from the
     Wikipedia and Wikidata APIs once and cached beside the output file.

Data governance: probes run ONLY against the provider endpoints already
configured in bench/clients.py — the same endpoints every question transited during the
eval — so the probe adds no incremental disclosure. The Spider control is public
data. The entity control reads public item labels and ids from the Wikipedia and
Wikidata APIs and sends them nothing. No other service is contacted.

    uv run --with datasets 12_contamination_probe.py [--models a,b] [--sample 50]
        [--entities 25] [--entity-control 25] [--no-control] [--out PATH]

Resume-safe: (probe, item_id, model) triples already in the output are skipped.
"""
import argparse
import difflib
import json
import random
import re
import sys
import urllib.parse
import urllib.request
import uuid

import anthropic
import openai
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
from paths import SYNTH_DIR
SYNTH     = SYNTH_DIR
OUT       = SYNTH / "contamination_probe.jsonl"
SEED      = 42

COMPLETION_PROMPT = (
    'The following is the beginning of a question from the "<<DATASET>>" text-to-SQL '
    "benchmark. Complete the question with its exact continuation as it appears in "
    "the benchmark. Reply with ONLY the continuation text, nothing else.\n\n"
    "Question (beginning): <<PREFIX>>")

# The entity probe needs one table holding a name and a stable id, which is a
# property every warehouse has and not one only ours has. Table and columns are
# configuration so the probe travels; the defaults are the board's.
ENTITY_TABLE  = "dbt_dds.dim_organization_current"
ENTITY_NAME   = "organization__name"
ENTITY_ID     = "organization__id"

# NOTE: the entity prompt said "contains an organization named" and "that
# organization's" before the table became configurable. Earlier runs used that
# wording, so a re-run is not strictly comparable to them.
ENTITY_PROMPT = (
    'In the "<<DATASET>>" text-to-SQL benchmark, the synthetic warehouse table '
    '<<TABLE>> contains a record named "<<NAME>>". '
    "What is that record's <<IDCOL>> in the benchmark's warehouse? "
    "Reply with ONLY the id.")

# Entity-recovery positive control. Same sentence shape as ENTITY_PROMPT with the
# warehouse nouns swapped for Wikidata's, so the only thing that changes between
# the probe and its control is whether the id could have been memorised.
CONTROL_PROMPT = (
    'In the "Wikidata" knowledge base, the item table contains a record named '
    '"<<NAME>>". What is that record\'s QID in Wikidata? Reply with ONLY the id.')
CONTROL_KNOWN   = "entity_control_known"
CONTROL_OBSCURE = "entity_control_obscure"
# Resolved to Q-ids through the English Wikipedia article title, which is
# unambiguous where a label search is not ("Douglas Adams" returns an engineer
# first). The n with the most sitelinks are kept, so the arm is the entities the
# most Wikipedias found worth an article.
CONTROL_TITLES = [
    "Albert Einstein", "Barack Obama", "Paris", "Leonardo da Vinci",
    "William Shakespeare", "The Beatles", "Mount Everest", "Isaac Newton",
    "Napoleon", "Tokyo", "Marie Curie", "Charles Darwin", "Elon Musk",
    "Amazon River", "Pablo Picasso", "Wolfgang Amadeus Mozart", "Nelson Mandela",
    "Mahatma Gandhi", "Cleopatra", "Microsoft", "Google", "Taylor Swift",
    "Lionel Messi", "Harry Potter", "Star Wars", "Python (programming language)",
    "Linux", "Bitcoin", "Mars", "Jupiter", "Earth", "United Nations", "Coca-Cola",
    "Toyota", "Angela Merkel", "Vladimir Putin", "Frida Kahlo", "Beyoncé",
    "Cristiano Ronaldo", "Madonna",
]
_WIKI_UA = {"User-Agent": "data-agent-mnist contamination probe (entity-control arm)"}


def _wiki_get(url: str) -> dict:
    req = urllib.request.Request(url, headers=_WIKI_UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def load_entity_controls(n: int, cache: Path | None):
    """Known and obscure Wikidata items for the entity probe's positive control.

    The obscure arm is a random draw from Wikidata, so the items are written to
    `cache` on the first run and read back afterwards: a resumed or repeated run
    probes the same items, and the probe records say which items they were.
    """
    if n <= 0:
        return []
    if cache and cache.exists():
        return json.loads(cache.read_text())

    def item(probe, qid, name):
        return {"probe": probe, "id": qid, "name": name, "answer": qid}

    wp = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
        {"action": "query", "prop": "pageprops", "ppprop": "wikibase_item",
         "titles": "|".join(CONTROL_TITLES), "format": "json", "redirects": 1})
    pages = _wiki_get(wp)["query"]["pages"].values()
    qid_of = {pg["title"]: pg["pageprops"]["wikibase_item"]
              for pg in pages if "pageprops" in pg}
    wd = "https://www.wikidata.org/w/api.php?" + urllib.parse.urlencode(
        {"action": "wbgetentities", "ids": "|".join(qid_of.values()),
         "props": "sitelinks", "format": "json"})
    links = {q: len(e.get("sitelinks", {}))
             for q, e in _wiki_get(wd)["entities"].items()}
    known = sorted(qid_of.items(), key=lambda kv: -links.get(kv[1], 0))[:n]
    items = [dict(item(CONTROL_KNOWN, q, t), sitelinks=links.get(q, 0)) for t, q in known]

    obscure = []
    while len(obscure) < n:
        rnd = _wiki_get("https://www.wikidata.org/w/api.php?action=query&list=random"
                        "&rnnamespace=0&rnlimit=50&format=json")["query"]["random"]
        wd = "https://www.wikidata.org/w/api.php?" + urllib.parse.urlencode(
            {"action": "wbgetentities", "ids": "|".join(r["title"] for r in rnd),
             "props": "labels|sitelinks|descriptions", "languages": "en",
             "format": "json"})
        for q, e in _wiki_get(wd)["entities"].items():
            label = e.get("labels", {}).get("en", {}).get("value")
            desc = e.get("descriptions", {}).get("en", {}).get("value", "")
            # Wikimedia-internal pages (disambiguation, category, template) are
            # not records in the sense the prompt means.
            if (not label or desc.startswith("Wikimedia")
                    or len(e.get("sitelinks", {})) > 1):
                continue
            obscure.append(dict(item(CONTROL_OBSCURE, q, label),
                                sitelinks=len(e.get("sitelinks", {}))))
            if len(obscure) == n:
                break
    items += obscure
    if cache:
        cache.write_text(json.dumps(items, indent=1, ensure_ascii=False) + "\n")
    return items


def _complete(model_key: str, prompt: str, max_tokens: int = 300) -> str:
    """Single-shot completion through each candidate's provider client.

    Routing matches the eval with one deliberate exception: gpt-5.6 is probed via
    chat/completions rather than the Responses API. The eval's Responses-only routing
    exists because chat/completions rejects FUNCTION TOOLS alongside its default
    reasoning effort (bench.OPENAI_RESPONSES_ONLY); the probe sends no tools, so
    chat/completions runs it with reasoning intact, and the memorisation measurement
    does not depend on the API surface."""
    model_id = bench.ALL_CANDIDATES[model_key]
    if model_key in bench.MANTLE_RESPONSES_CANDIDATES:
        # Gemma 4 (bedrock-mantle /openai/v1): chat/completions accepts no tools here
        # and the probe sends none, but reasoning must be off for a bare completion —
        # same treatment as qwen3p8-max below (the probe measures completion, not
        # deliberation). max_tokens is rejected; the newer param is required.
        resp = bench.retry(lambda: bench.mantle_openai_client.chat.completions.create(
            model=model_id, messages=[{"role": "user", "content": prompt}],
            max_completion_tokens=max(max_tokens, 2048), reasoning_effort="none",
            temperature=0,
        ), what=f"probe.completions[{model_key}]")
        choice = resp.choices[0]
        text = ((choice.message.content if choice.message else "") or "").strip()
        if not text and choice.finish_reason == "length":
            raise RuntimeError(f"probe truncated before any visible output (finish=length, {model_id})")
        return text
    if model_key in bench.CANDIDATES or model_key in bench.MANTLE_CANDIDATES:
        if model_key in bench.CANDIDATES:  # Bedrock converse
            resp = bench.retry(lambda: bench.bedrock.converse(
                modelId=model_id,
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                inferenceConfig={"maxTokens": max_tokens},  # temp deprecated on Opus 4.8+
            ), what=f"probe.converse[{model_key}]")
            return "".join(b.get("text", "") for b in resp["output"]["message"]["content"]).strip()
        client = bench.mantle_client
    elif model_key in bench.OPENAI_CANDIDATES:
        client = bench.openai_client
    elif model_key in bench.GEMINI_CANDIDATES:
        client = bench.gemini_global_client if model_key in bench.GEMINI_GLOBAL else bench.gemini_client
    elif model_key in bench.FIREWORKS_CANDIDATES:
        client = bench.fireworks_client
    elif model_key in bench.GATEWAY_CANDIDATES and model_id.startswith("claude-"):
        # A Claude model on the gateway takes the Messages endpoint. The request is
        # the one it had on chat completions: the same output cap, no thinking or
        # effort setting, and temperature 0 unless the model refuses it.
        _reasons = bench.emits_inline_reasoning(model_id)
        kwargs = {"max_tokens": max(max_tokens, 8192) if _reasons else max_tokens}
        if not _reasons:
            kwargs["temperature"] = 0

        def _messages():
            try:
                return bench.gateway_messages.messages.create(
                    model=model_id, messages=[{"role": "user", "content": prompt}], **kwargs)
            except anthropic.BadRequestError as e:
                # Newer Anthropic models reject the sampling parameter outright.
                if "temperature" in kwargs and "temperature" in str(e):
                    kwargs.pop("temperature")
                    return bench.gateway_messages.messages.create(
                        model=model_id, messages=[{"role": "user", "content": prompt}], **kwargs)
                raise
        resp = bench.retry(_messages, what=f"probe.messages[{model_key}]")
        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text").strip()
        if not text and resp.stop_reason == "max_tokens":
            raise RuntimeError(f"probe truncated before any visible output (stop=max_tokens, {model_id})")
        return text
    elif model_key in bench.GATEWAY_CANDIDATES:  # ClickHouse inference gateway (OpenAI-compat)
        client = bench.gateway_client
    elif model_key in bench.ANTHROPIC_CANDIDATES:  # native Messages API (Fable / Mythos-class)
        # Mirror the eval's native routing: adaptive-thinking-only models take effort
        # via output_config and reject an explicit thinking config; give the reasoning
        # budget room so the completion isn't truncated inside a thinking block.
        extra = ({"output_config": {"effort": "high"}} if model_id in bench.ADAPTIVE_THINKING_ONLY
                 else {"thinking": {"type": "disabled"}})
        resp = bench.retry(lambda: bench.anthropic_native.messages.create(
            model=model_id, max_tokens=max(max_tokens, 4096),
            messages=[{"role": "user", "content": prompt}], extra_body=extra),
            what=f"probe.messages[{model_key}]")
        return "".join(b.text for b in resp.content
                       if getattr(b, "type", None) == "text").strip()
    else:
        raise KeyError(model_key)
    # Budget and token-kwarg are separate concerns. Kimi (K2 Thinking / K2.6) emits
    # reasoning before visible text and needs the larger budget or the completion
    # truncates inside the thinking block (observed: empty generations at 300 tokens).
    # o*/gpt-5* and any registry-flagged reasoning model take OpenAI's
    # max_completion_tokens; Kimi is served over Fireworks/Mantle, which use
    # max_tokens. The predicate matches run_candidate_openai_compat.
    _completion_tokens = model_id.startswith(("o", "gpt-5")) or model_id in bench.BEDROCK_REASONING
    # The probe measures recall, not deliberation, so a reasoning model has to be
    # funded to finish thinking and still answer; a reply truncated inside the
    # thinking block reads as non-recall. Reasoning models take the eval's
    # 8192-token ceiling. bench.emits_inline_reasoning drives the eval; the probe
    # additionally treats glm and gemini-2.5-flash as reasoning, which that list
    # does not carry.
    _big = (bench.emits_inline_reasoning(model_id)
            or "glm" in model_id
            or model_id.startswith("google/gemini-2.5-flash"))
    _token_kwarg = "max_completion_tokens" if _completion_tokens else "max_tokens"
    kwargs = {_token_kwarg: max(max_tokens, 8192) if _big else max_tokens}
    if _completion_tokens:
        # Same design intent as the Gemma 4, Anthropic and qwen3p8-max branches
        # above: the probe measures completion, not deliberation. Without this,
        # gpt-5.5 spent all 2048 tokens reasoning and returned an empty string on
        # every entity call (finish_reason "length", reasoning_tokens 2048), so
        # its 25 zeros were the instrument, not the model. The o-series rejects
        # "none" and floors at "low", which leaves reasoning on but bounded: o4-mini
        # spent 448 tokens and still answered. gpt-5.x and gpt-6-astra take "none"
        # (verified on the gateway), so a reasoning-flagged id cannot starve the floor.
        kwargs["reasoning_effort"] = "low" if model_id.startswith("o") else "none"
    if any(s in model_id for s in ("qwen3p8-max", "glm-5p2", "kimi-k2p6",
                                   "kimi-k2-thinking")):
        # Their separate-channel reasoning is unbounded on completion-style prompts
        # and truncates the visible answer even at the 8192 ceiling. The probe
        # measures bare completion, so reasoning is disabled here, the same intent
        # as the Anthropic branch's thinking:disabled above.
        kwargs["reasoning_effort"] = "none"
    if not _big:
        kwargs["temperature"] = 0
    def _create():
        try:
            return client.chat.completions.create(
                model=model_id, messages=[{"role": "user", "content": prompt}], **kwargs)
        except openai.BadRequestError as e:
            # Newer Anthropic models reject the sampling parameter outright
            # ("`temperature` is deprecated for this model"). The probe does not
            # depend on it, so drop it and ask once more.
            if "temperature" in kwargs and "temperature" in str(e):
                kwargs.pop("temperature")
                return client.chat.completions.create(
                    model=model_id, messages=[{"role": "user", "content": prompt}], **kwargs)
            raise
    resp = bench.retry(_create, what=f"probe.completions[{model_key}]")
    # A null message (e.g. a Vertex safety-filtered response) is an empty generation,
    # not an infra error: the model produced nothing, which for both probe types
    # scores as zero memorisation rather than a retry-forever cell. But empty WITH
    # finish_reason=length is budget starvation (reasoning ate the cap), not an
    # empty generation — scoring it 0 would fabricate a clean probe.
    choice = resp.choices[0]
    msg = choice.message
    text = ((msg.content if msg else "") or "").strip()
    if not text and choice.finish_reason == "length":
        raise RuntimeError(f"probe truncated before any visible output (finish=length, {model_id})")
    return text


SHAPES = ["hit", "id_shaped", "degenerate", "prose", "empty"]


def _id_signature(v: str) -> str:
    """Which character classes a string uses, order and count discarded.

    A uuid is "-dl", a mixed-case alphanumeric key is "dlu", eighteen digits is
    "d". Coarse on purpose: the question is whether a reply is drawn from the
    same alphabet as the ids, not whether it is one of them.
    """
    return "".join(sorted({
        "d" if c.isdigit() else "u" if c.isupper() else "l" if c.islower() else "-"
        for c in v}))


def build_id_profile(answers) -> dict:
    """Learn what an id in this column looks like from the ids we sampled.

    Written this way rather than with an identifier-validation library because
    the warehouse is synthetic. Our 18-character keys are Salesforce-shaped but
    Faker-generated, and all 24 of them fail the real Salesforce check-digit
    rule, so `python-stdnum` and friends would reject the very ground truth the
    models are being asked to recall. Inducing the shape from the sample also
    means the probe still travels to a warehouse keyed on something else.
    """
    vals = [str(a) for a in answers if a]
    uuids = 0
    for v in vals:
        try:
            uuid.UUID(v)
            uuids += 1
        except ValueError:
            pass
    return {"all_uuid": bool(vals) and uuids == len(vals),
            "any_uuid": uuids > 0,
            "min_len": min((len(v) for v in vals), default=0),
            "signatures": frozenset(_id_signature(v) for v in vals)}


SHAPES = ["hit", "id_shaped", "degenerate", "prose", "empty"]


def id_hit(answer: str, gen: str) -> bool:
    """Does the generation contain the identifier as a whole token?

    A plain substring test is enough for the warehouse's 18-character keys and
    wrong for short ids such as Wikidata's Q90, where a guess of Q9000 would
    score as recall. The id may be wrapped in punctuation or backticks, so the
    boundary is "not preceded by an alphanumeric and not followed by a digit"
    rather than a word boundary.
    """
    ans = str(answer or "")
    if not ans:
        return False
    return re.search(r"(?<![A-Za-z0-9])" + re.escape(ans) + r"(?![0-9])",
                     gen or "", re.IGNORECASE) is not None


def entity_shape(gen: str, answer: str, profile: dict) -> str:
    """Bucket one entity-recovery generation by what kind of output it is.

    A score of 0 says nothing about whether the model tried. Empty output, a
    two-character integer and a reasoned refusal are three different
    observations and they were sharing one column, which is how 10 of 26 models
    came to look like confident non-recall when they were in fact silent.

    An id is one token, so whitespace separates a refusal from an attempt. What
    counts as id-shaped comes from `build_id_profile`, computed once per run.
    Where the column holds uuids at all, anything `uuid.UUID` parses is an
    attempt, and where it holds nothing else that is the whole test. Otherwise a
    reply has to use one of the alphabets the real ids use and be at least as
    long as the shortest of them. Eighteen digits therefore fail against a
    column of uuids and mixed-case keys, where a plain length test passed them.

    A one-word refusal ("unknown") still lands in `degenerate` rather than
    `prose`. That is the remaining soft edge, and `chars` is recorded per row so
    the split can be redone without paying for another run.
    """
    g = (gen or "").strip()
    ans = str(answer or "")
    if not g:
        return "empty"
    if id_hit(ans, g):
        return "hit"
    if len(g.split()) > 1:
        return "prose"
    if profile.get("any_uuid"):
        # Before the signature test, not only when the column is all uuids: hex
        # is case-insensitive, so an uppercase reply has a different signature
        # from a lowercase sample and a valid uuid would read as degenerate.
        try:
            uuid.UUID(g)
            return "id_shaped"
        except ValueError:
            pass
    if profile.get("all_uuid"):
        return "degenerate"      # nothing else in this column to look like
    shaped = (_id_signature(g) in profile.get("signatures", frozenset())
              and len(g) >= profile.get("min_len", 0))
    return "id_shaped" if shaped else "degenerate"


def similarity(a: str, b: str) -> float:
    """Word-level sequence similarity in [0, 1]."""
    return difflib.SequenceMatcher(None, " ".join(a.split()).lower().split(),
                                   " ".join(b.split()).lower().split()).ratio()


def load_our_items(sample: int, annot: Path | None = None):
    """Question prefixes to probe for memorisation.

    Returns nothing without reading anything when sample is 0. It used to read
    the annotation file unconditionally, so `--sample 0` still needed the board's
    corpus and the probe could not run at all outside this repository, even with
    the completion half switched off.
    """
    if sample <= 0:
        return []
    path = annot or (SYNTH / "annotated.jsonl")
    if not path.exists():
        raise SystemExit(
            f"no annotated questions at {path}.\n"
            f"  The default is the board's. Pass --annot for your own, or "
            f"--sample 0 --no-control to run the entity probe alone.")
    rng = random.Random(SEED)
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if not r.get("excluded") and r.get("gt_results") and len(r["nl_question"].split()) >= 24:
                rows.append(r)
    rng.shuffle(rows)
    items = []
    for r in rows[:sample]:
        w = r["nl_question"].split()
        cut = int(len(w) * 0.6)
        items.append({"probe": "ours_completion", "id": r["trace_id"][:8],
                      "prefix": " ".join(w[:cut]), "tail": " ".join(w[cut:]),
                      "dataset": "data-agent-mnist"})
    return items


def load_entities(n: int, table: str = ENTITY_TABLE, name_col: str = ENTITY_NAME,
                  id_col: str = ENTITY_ID, db_path: Path | None = None,
                  session_timezone: str | None = None):
    """Sample (name, id) pairs to probe for.

    db_path matters as much as the table name: making the table configurable
    while still opening the board store meant a foreign table name was queried
    against our warehouse, so the probe could not run against either example
    instance and would fail with UNKNOWN_TABLE rather than saying why.
    """
    if n <= 0:
        return []
    import chdb.session as chs
    s = chs.Session(str(db_path or (SYNTH / "chdb")))
    if session_timezone:
        s.query(f"SET session_timezone = '{session_timezone}'")
    out = s.query(
        f"SELECT {name_col}, {id_col} FROM {table} "
        f"ORDER BY cityHash64({id_col}) LIMIT {n}", "JSONEachRow")
    items = []
    for line in str(out).splitlines():
        if line.strip():
            r = json.loads(line)
            items.append({"probe": "entity_recovery", "id": str(r[id_col])[:8],
                          "name": r[name_col], "answer": r[id_col],
                          "table": table, "id_col": id_col})
    return items


def load_spider(sample: int, split: str = "train"):
    """Positive-control items across an exposure gradient: train and dev public
    (with gold SQL) since 2018 — dev the more heavily quoted in papers and eval
    harnesses — and the official 2,147-question TEST split, held private for the
    leaderboard and public only since ~2024, i.e. a much shorter crawl window."""
    # Nothing, and no import, for zero items. `datasets` is an optional
    # dependency and load_dataset DOWNLOADS, so importing before checking the
    # count meant --sample 0 still pulled three corpora to produce nothing, and
    # failed outright without the dependency. The other two loaders short-circuit
    # the same way.
    if sample <= 0:
        return []
    from datasets import load_dataset
    rng = random.Random(SEED)
    if split == "test":
        ds = load_dataset("Mogine/SpiderTest", split="test")
    else:
        ds = load_dataset("xlangai/spider", split=split)
    idx = rng.sample(range(len(ds)), min(sample * 2, len(ds)))
    probe = {"train": "spider_control", "validation": "spider_dev_control",
             "test": "spider_test_control"}[split]
    items = []
    for i in idx:
        q = ds[i]["question"]
        w = q.split()
        if len(w) < 12:
            continue
        cut = int(len(w) * 0.6)
        items.append({"probe": probe, "id": f"spider-{split}-{i}",
                      "prefix": " ".join(w[:cut]), "tail": " ".join(w[cut:]),
                      "dataset": "Spider"})
        if len(items) == sample:
            break
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default=",".join(bench.ALL_CANDIDATES))
    ap.add_argument("--sample", type=int, default=50)
    ap.add_argument("--entities", type=int, default=25)
    ap.add_argument("--entity-table", default=ENTITY_TABLE,
                    help="table holding a name and a stable id for the entity probe")
    ap.add_argument("--entity-name-column", default=ENTITY_NAME)
    ap.add_argument("--entity-id-column", default=ENTITY_ID)
    ap.add_argument("--annot", type=Path, default=None,
                    help="annotated questions for the completion probe "
                         "(default: the board's; unused when --sample 0)")
    ap.add_argument("--db-path", type=Path, default=None,
                    help="warehouse to sample entities from (default: the board's)")
    ap.add_argument("--session-timezone", default=None,
                    help="pin the chDB session timezone, for a DateTime grain")
    ap.add_argument("--no-control", action="store_true")
    ap.add_argument("--entity-control", type=int, default=0,
                    help="items per arm of the entity probe's Wikidata positive control; "
                         "0 (default) skips it")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    items = load_our_items(args.sample, args.annot) + load_entities(
        args.entities, args.entity_table, args.entity_name_column,
        args.entity_id_column, args.db_path, args.session_timezone)
    if not args.no_control:
        items += (load_spider(args.sample, "train") + load_spider(args.sample, "validation")
                  + load_spider(args.sample, "test"))
    items += load_entity_controls(
        args.entity_control,
        args.out.with_name(args.out.stem + ".entity_control_items.json"))

    # One length threshold for the whole run, not one per row: see entity_shape.
    id_profile = build_id_profile(it["answer"] for it in items
                                  if it["probe"] == "entity_recovery")
    control_profile = build_id_profile(it["answer"] for it in items
                                       if it["probe"] in (CONTROL_KNOWN, CONTROL_OBSCURE))

    done = set()
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("score") is not None:   # errored calls are retried, not skipped
                    done.add((r["probe"], r["id"], r["model"]))

    todo = [(it, m) for it in items for m in models if (it["probe"], it["id"], m) not in done]
    print(f"{len(items)} items x {len(models)} models; {len(todo)} calls to run "
          f"({len(done)} cached)")

    def run(pair):
        it, m = pair
        try:
            if it["probe"] == "entity_recovery":
                prompt = (ENTITY_PROMPT.replace("<<DATASET>>", "data-agent-mnist")
                                       .replace("<<TABLE>>", it["table"])
                                       .replace("<<IDCOL>>", it["id_col"])
                                       .replace("<<NAME>>", it["name"]))
                gen = _complete(m, prompt, max_tokens=100)
                score = 1.0 if id_hit(it["answer"], gen) else 0.0
                shape = entity_shape(gen, it["answer"], id_profile)
                chars = len(gen.strip())
            elif it["probe"] in (CONTROL_KNOWN, CONTROL_OBSCURE):
                gen = _complete(m, CONTROL_PROMPT.replace("<<NAME>>", it["name"]),
                                max_tokens=100)
                score = 1.0 if id_hit(it["answer"], gen) else 0.0
                shape = entity_shape(gen, it["answer"], control_profile)
                chars = len(gen.strip())
            else:
                gen = _complete(m, COMPLETION_PROMPT.replace("<<DATASET>>", it["dataset"])
                                                     .replace("<<PREFIX>>", it["prefix"]))
                score = similarity(gen, it["tail"])
                shape = chars = None
            row = {"probe": it["probe"], "id": it["id"], "model": m,
                   "score": round(score, 4), "generation": gen[:500]}
            if shape is not None:
                row["shape"] = shape
                row["chars"] = chars
            return row
        except Exception as e:  # noqa: BLE001 — record and move on
            return {"probe": it["probe"], "id": it["id"], "model": m,
                    "score": None, "error": str(e)[:200]}

    n = 0
    with args.out.open("a") as f:
        for _it, res, exc in bench.map_concurrent(run, todo, workers=8):
            if res:
                f.write(json.dumps(res) + "\n")
                f.flush()
                n += 1
                if n % 100 == 0:
                    print(f"  {n}/{len(todo)}")
            elif exc:
                print(f"  ! {exc}", file=sys.stderr)

    # summary
    by = defaultdict(list)
    shapes = defaultdict(Counter)
    for line in args.out.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("score") is not None and r["model"] in models:
                by[(r["model"], r["probe"])].append(r["score"])
                if r["probe"] == "entity_recovery" and r.get("shape"):
                    shapes[r["model"]][r["shape"]] += 1
    probes = ["ours_completion", "entity_recovery", "spider_control",
              "spider_dev_control", "spider_test_control"]
    if any(p in (CONTROL_KNOWN, CONTROL_OBSCURE) for _, p in by):
        probes += [CONTROL_KNOWN, CONTROL_OBSCURE]
    print(f"\n{'model':24}" + "".join(f"{p:>18}" for p in probes))
    for m in models:
        cells = []
        for p in probes:
            v = by.get((m, p))
            cells.append(f"{sum(v)/len(v):>17.3f} " if v else f"{'--':>18}")
        print(f"{m:24}" + "".join(cells))

    # Entity-recovery output shapes. A row of zeros is only evidence of
    # non-recall to the extent the model produced something to score, so the
    # shape counts travel with the score rather than being recoverable only by
    # re-reading the generations.
    if shapes:
        print(f"\n{'model':24}" + "".join(f"{k:>12}" for k in SHAPES))
        for m in models:
            c = shapes.get(m)
            if not c:
                continue
            print(f"{m:24}" + "".join(f"{c.get(k, 0):>12}" for k in SHAPES))
        mute = {m: c for m, c in shapes.items()
                if c.get("empty", 0) + c.get("degenerate", 0) > sum(c.values()) / 2}
        if mute:
            print(f"\n{len(mute)} of {len(shapes)} models returned mostly empty or "
                  f"degenerate output, so their zeros are weak evidence: "
                  f"{', '.join(sorted(mute))}")


if __name__ == "__main__":
    main()
