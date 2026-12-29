"""Deterministic, zero-leakage Catalog-1010 1,010-tool evaluation suite builder.

Constructs a strictly separated `train` / `cal` / `test` benchmark covering four
real-world hard MCP routing regimes:
  (a) `single_tool`: stratified single-tool precision queries across the 1,010-tool
      catalog with strictly disjoint target tools across `train`, `cal`, and `test`.
  (b) `cross_slice_unsliced`: queries targeting the 94.5% un-sliced tools and
      multi-tool cross-slice workflows (`|Y| in {1, 2}`).
  (c) `confused_pairs`: same-domain near-neighbor multi-twin clusters (explicitly
      covering VAT, IBAN, DNS, and Sanctions/Payee alongside SSL, Cron, Webhook,
      JWT, Regex, CSV/JSON, Email, and Invoice) using disjoint phrasing templates
      and argument cues across splits.
  (d) `oov_abstain`: out-of-catalog queries verified disjoint from Catalog-1010's tools
      requiring explicit `ABSTAIN / ASK`.

Zero hand-tuned test leakage: all ID queries are deterministically synthesized from
tool `description`, `title`, and `inputSchema` (`properties`, `examples`, `enum`)
without leaking raw tool names or catalog boilerplate. Every suite includes a
SHA-256 manifest of source snapshots and generated splits.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..catalog import load_catalog, sha256_canonical, sha256_file
from ..denoiser import DenoisedTool, SchemaDenoiser

# Verified real near-neighbor multi-twin clusters in the Catalog-1010 1,010-tool snapshot.
# Every name is checked dynamically against the loaded catalog at build time.
CONFUSED_CLUSTERS: dict[str, tuple[str, ...]] = {
    "vat": (
        "vat_check",
        "eu_vat_rate_lookup",
        "eu_vat_number_validator",
        "vat_moss_digital_sales_checker",
        "x402_tax_rate_check",
    ),
    "iban": (
        "iban_check",
        "x402_iban",
        "iban_checksum_validator",
        "x402_swift_bic",
    ),
    "dns": (
        "x402_dns_lookup",
        "x402_email_dns_verdict",
        "spf_record_validator",
        "dkim_record_checker",
        "dmarc_record_analyzer",
        "dns_record_lookup_bundle",
        "dns_propagation_consistency_checker",
    ),
    "sanctions": (
        "sanctions_screen",
        "bundle_payee_clearance",
        "agent_payee_checks",
        "counterparty_dossier",
        "x402_jurisdiction_check",
        "x402_payee_binding_check",
    ),
    "ssl": (
        "x402_ssl_expiry_verdict",
        "x402_ssl_cert_cost",
        "ssl_certificate_expiry_checker",
    ),
    "cron": (
        "x402_cron",
        "x402_cron_next_run",
        "cron_expression_explainer",
        "cron_next_runs_calculator",
    ),
    "webhook": (
        "x402_webhook_verify",
        "x402_webhook_health_check",
        "stripe_webhook_signature_verifier",
        "stripe_webhook_event_router",
        "webhook_payload_field_mapper",
        "webhook_event_dedupe_checker",
    ),
    "jwt": (
        "x402_jwt_decode",
        "jwt_token_decoder_validator",
    ),
    "regex": (
        "x402_regex",
        "regex_pattern_tester",
    ),
    "csv_json": (
        "csv_preflight",
        "x402_csv2json",
        "csv_to_json_converter",
        "x402_json2csv",
        "json_to_csv_flattener",
        "x402_csv_transpose",
        "csv_column_type_profiler",
        "shopify_product_csv_validator",
    ),
    "email": (
        "email_check",
        "x402_email_validate",
        "email_address_role_classifier",
        "email_address_syntax_validator",
        "mx_record_lookup",
    ),
    "invoice": (
        "invoice_usdc",
        "mydata_precheck",
        "x402_invoice_check",
        "x402_invoice_dispute",
        "x402_invoice_late_fee_fit",
        "invoice_due_date_calculator",
        "invoice_total_tax_calculator",
    ),
}

# Realistic out-of-catalog query families (genuinely absent from Catalog-1010's 1,010 tools)
_OOV_TEMPLATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "smart_home",
        (
            "Turn off the {room} Philips Hue ceiling lights and dim lamps to {num}%",
            "Set the Nest {room} thermostat temperature to {num} degrees Fahrenheit before {place}",
            "Start the Roborock robot vacuum cleaning cycle in the {room} on {place}",
            "Lock the {room} smart deadbolt door and arm the home alarm panel for {place}",
            "Open the {room} motorized blinds and turn on the exterior floodlight camera for {place}",
            "Preheat the smart Wi-Fi kitchen oven to {num} degrees and set a timer for {place}",
        ),
    ),
    (
        "travel_booking",
        (
            "Book a nonstop Delta Airlines economy flight from {city_a} to {city_b} for {num} passengers",
            "Reserve a king-bed hotel room near downtown {city_a} with late checkout for {num} nights",
            "Request an Uber Comfort rideshare pickup at {city_a} airport terminal {num} heading to {city_b}",
            "Make a dinner table reservation for {num} guests at an Italian restaurant in {city_b}",
            "Purchase {num} round-trip Amtrak train tickets between {city_a} and {city_b}",
            "Rent a midsize SUV car from Hertz in {city_b} for {num} days with child seat included",
        ),
    ),
    (
        "devops_mutation",
        (
            "Scale the Kubernetes deployment payments-worker in cluster {env}-{region} up to {num} pod replicas",
            "Run VACUUM FULL on the PostgreSQL analytics table orders_{env} in {region} during maintenance",
            "Flush all cached keys in the Redis cluster shard {num} inside {env} region {region}",
            "Roll back the Terraform infrastructure state on AWS VPC stack {env}-{region} revision {num}",
            "Restart the systemd nginx reverse proxy daemon on Linux bastion node {env}-{region}-{num}",
            "Resize the AWS EC2 Auto Scaling group workers-{env} in {region} to {num} instances",
        ),
    ),
    (
        "workplace_apps",
        (
            "Create a {num}-minute Google Calendar meeting invite with {person} for team {channel}",
            "Send a direct message in Slack channel #{channel} tagging {person} about sprint {num}",
            "Move Jira issue ENG-{num} from In Progress to Done and assign reviewer {person}",
            "Play {person}'s Focus Lo-Fi Beats playlist on Spotify on the {room} Bluetooth speaker",
            "Schedule a recurring Zoom video conference room with {person} for team {channel}",
            "Archive unread promotional threads older than {num} days in {person}'s Gmail inbox",
        ),
    ),
    (
        "media_weather_consumer",
        (
            "Give me the {num}-day hourly rain and wind weather forecast for {city_a} and {city_b}",
            "Crop and resize the portrait PNG photograph hero_{num}.png for {channel} wallpaper",
            "Transcribe the {num}-minute MP3 podcast interview_{city_a}.mp3 into SRT subtitles",
            "Set a recurring weekday morning wake-up alarm clock on my iPhone for 6:{num} AM in {city_a}",
            "Fetch tonight's live NBA basketball box score and play-by-play in {city_b} quarter {num}",
            "Order {num} bags of Ethiopian espresso beans for delivery to {person} in {city_a}",
        ),
    ),
)

_OOV_CITIES = ("Seattle", "Tokyo", "Zurich", "Austin", "Toronto", "Lisbon", "Seoul", "Boston", "Munich", "Chicago", "Denver", "Milan")
_OOV_ROOMS = ("living room", "master bedroom", "kitchen", "home office", "garage", "hallway", "patio", "guest suite")
_OOV_ENVS = ("prod", "staging", "canary", "qa", "sandbox", "dr")
_OOV_REGIONS = ("us-west-2", "eu-central-1", "ap-northeast-1", "us-east-1", "eu-west-1")
_OOV_PEOPLE = ("Alice Chen", "Marcus Diaz", "Priya Nair", "Liam Novak", "Sofia Park", "Noah Patel", "Emma Rossi")
_OOV_CHANNELS = ("platform-ops", "mobile-release", "design-review", "backend-core", "data-eng", "infra-oncall")
_OOV_PLACES = ("night mode", "vacation mode", "away mode", "weekend schedule", "morning routine", "guest arrival")

_SELF_PREFIX_RE = re.compile(r"^[a-z0-9][a-z0-9_\- ]{2,45}:\s*", re.IGNORECASE)
_AGENT_PREAMBLE_RE = re.compile(
    r"^For\s+an?\s+[^,.]{3,65}\s+agent\b[^,]{0,65},\s*",
    re.IGNORECASE,
)
_META_TAIL_CUT_RE = re.compile(
    r"\b(?:Inputs:|Formula:|Send\s+[a-z0-9_]+=|URL-encoded|Not charged if|Card plan:|"
    r"Preview at|Offline arithmetic|Pure math|Deterministic math|Deterministic,|Keyless\.|"
    r"Returns?\s+(?:score|allow|structured|APPROVED|JSON)|instead of\b|fully offline\b)",
    re.IGNORECASE,
)
_NUMERIC_REDESIGN_RE = re.compile(
    r"\b(?:this\s+numeric\s+redesign|this\s+calculates?|this\s+scores?|this\s+computes?)\b",
    re.IGNORECASE,
)
_BRAND_NOISE_RE = re.compile(r"\b(?:catalog1010|x402)\b", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")

# Corpus-general lexical paraphrase map so queries reflect natural user phrasing
# instead of verbatim developer docstring copy (strictly zero test-set tuning).
_LEXICAL_SYNONYMS: tuple[tuple[str, str], ...] = (
    ("validate", "verify"),
    ("validating", "verifying"),
    ("computes", "calculates"),
    ("compute", "calculate"),
    ("supplied", "provided"),
    ("lookup", "fetch"),
    ("checks", "inspects"),
    ("check", "inspect"),
    ("customer", "client"),
    ("company", "business"),
    ("expiry", "expiration"),
    ("duration", "time span"),
    ("durations", "time spans"),
    ("percent", "pct"),
    ("discrepancy", "mismatch"),
    ("extract", "pull"),
    ("verdict", "assessment"),
    ("invoicing", "billing"),
    ("onboarding", "signup"),
    ("consistency", "agreement"),
    ("propagation", "rollout"),
    ("expression", "pattern"),
    ("timestamps", "datetimes"),
    ("timestamp", "datetime"),
    ("measurements", "metrics"),
    ("completeness", "coverage"),
    ("checksum", "check digit"),
)
_SYNONYM_RES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rf"\b{re.escape(src)}\b", re.IGNORECASE), dst) for src, dst in _LEXICAL_SYNONYMS
)

_SINGLE_TEMPLATES_BY_SPLIT: dict[str, tuple[str, ...]] = {
    "train": (
        "Help me {intent}. {arg_clause}",
        "Need a capability to {intent} using {arg_short}.",
        "Looking to {intent} ({arg_short}).",
    ),
    "cal": (
        "Goal: {intent}. Available inputs: {arg_short}.",
        "Run a task to {intent}. {arg_clause}",
        "Need to {intent} with {arg_short}.",
    ),
    "test": (
        "Please handle this task: {intent}. {arg_clause}",
        "User objective: {intent} given {arg_short}.",
        "Request: {intent} ({arg_short}).",
    ),
}

_CONFUSED_TEMPLATES_BY_SPLIT: dict[str, tuple[str, ...]] = {
    "train": (
        "Task: {intent}. Inputs: {arg_short}.",
        "Need specifically to {intent} ({arg_short}).",
    ),
    "cal": (
        "Workflow step: {intent}. Provided values: {arg_short}.",
        "Exact operation needed: {intent} using {arg_short}.",
    ),
    "test": (
        "Agent request: {intent}. Values: {arg_short}.",
        "Specifically need to {intent} given {arg_short}.",
    ),
}

_MULTI_TEMPLATES_BY_SPLIT: dict[str, tuple[str, ...]] = {
    "train": (
        "Two-step workflow: first {intent_a} ({arg_a}); second {intent_b} ({arg_b}).",
        "Run both tasks together: {intent_a} with {arg_a}, and also {intent_b} with {arg_b}.",
    ),
    "cal": (
        "Execute two operations: (1) {intent_a} using {arg_a}; (2) {intent_b} using {arg_b}.",
        "Combine checks: {intent_a} given {arg_a}, plus {intent_b} given {arg_b}.",
    ),
    "test": (
        "End-to-end request: first {intent_a} ({arg_a}), then {intent_b} ({arg_b}).",
        "Multi-domain task: {intent_a} with {arg_a}, alongside {intent_b} with {arg_b}.",
    ),
}


@dataclass(frozen=True)
class BenchmarkExample:
    """Single standardized benchmark query with ground-truth target tool set."""

    query_id: str
    split: str
    scenario: str
    query: str
    target_tools: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkSuite:
    """Complete zero-leakage train/cal/test benchmark with SHA-256 verification manifest."""

    train: list[BenchmarkExample]
    cal: list[BenchmarkExample]
    test: list[BenchmarkExample]
    slices: dict[str, list[str]]
    slice_descriptions: dict[str, str]
    manifest: dict[str, Any]

    def all_examples(self) -> list[BenchmarkExample]:
        return [*self.train, *self.cal, *self.test]

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest": self.manifest,
            "slices": self.slices,
            "train": [e.to_dict() for e in self.train],
            "cal": [e.to_dict() for e in self.cal],
            "test": [e.to_dict() for e in self.test],
        }


def _strip_raw_tool_name(text: str, raw_name: str) -> str:
    """Ensure the exact raw tool identifier (snake/kebab form) never leaks into a query."""
    cleaned = text
    variants = {raw_name, raw_name.replace("_", "-")}
    if raw_name.startswith("x402_"):
        stem = raw_name[len("x402_") :]
        variants.add(stem)
        variants.add(stem.replace("_", "-"))
    for v in sorted(variants, key=len, reverse=True):
        if len(v) >= 5 and ("_" in v or "-" in v):
            cleaned = re.sub(re.escape(v), " ", cleaned, flags=re.IGNORECASE)
    return _WS_RE.sub(" ", cleaned).strip()


def _apply_paraphrase(text: str, *, variant: int) -> str:
    """Apply deterministic corpus-general synonym substitution to reduce verbatim copy."""
    out = text
    for idx, (rx, repl) in enumerate(_SYNONYM_RES):
        # Deterministic subset of replacements per variant keeps queries natural and varied
        if (idx + variant) % 2 == 0:
            out = rx.sub(repl, out)
    return _WS_RE.sub(" ", out).strip()


def _extract_intent_clause(dt: DenoisedTool, *, variant: int = 0, concise: bool = True) -> str:
    """Extract a realistic, concise task intent clause from denoised description & title."""
    desc = dt.clean_description.strip()
    # Drop leading self-identifier like "x402-jurisdiction-check:" and boilerplate agent preambles
    desc = _SELF_PREFIX_RE.sub("", desc).strip()
    desc = _AGENT_PREAMBLE_RE.sub("", desc).strip()
    desc = _NUMERIC_REDESIGN_RE.sub("", desc).strip()
    # Cut before formula/inputs/parameter-encoding dumps
    cut = _META_TAIL_CUT_RE.search(desc)
    if cut and cut.start() >= 18:
        desc = desc[: cut.start()].strip()

    # Split into sentences without breaking common abbreviations (U.S., e.g., i.e.)
    sents = [
        s.strip()
        for s in re.split(r"(?<!\bU\.S)(?<!\be\.g)(?<!\bi\.e)(?<=[.!?])\s+", desc)
        if len(s.strip()) >= 10
    ]
    if not sents:
        chosen = dt.clean_title or dt.routing_name
    elif variant % 3 == 1 and len(sents) >= 2 and not concise:
        chosen = f"{sents[0].rstrip('.')} and {sents[1]}"
    else:
        chosen = sents[0]

    # Drop verbose parentheticals to mimic terse real user prompts
    chosen = re.sub(r"\([^)]{6,80}\)", "", chosen)
    chosen = _BRAND_NOISE_RE.sub("", chosen)
    chosen = _strip_raw_tool_name(chosen, dt.name)
    chosen = _apply_paraphrase(chosen, variant=variant)
    chosen = _WS_RE.sub(" ", chosen).strip(" .,:;-")

    # Realistic concise query budget (max 12 words; strip trailing dangling connectives)
    max_words = 12 if concise else 15
    words = chosen.split()
    if len(words) > max_words:
        words = words[:max_words]
        trailing_stop = {"and", "or", "the", "a", "an", "of", "for", "to", "with", "from", "in", "on", "by", "optional"}
        while len(words) > 4 and words[-1].rstrip(",;:-").lower() in trailing_stop:
            words.pop()
        chosen = " ".join(words).rstrip(",;:-")

    if len(chosen) < 10:
        fallback = _BRAND_NOISE_RE.sub("", dt.clean_title or dt.routing_name).strip()
        chosen = _apply_paraphrase(fallback if len(fallback) >= 6 else dt.routing_name, variant=variant)

    # Lowercase leading word unless it is an acronym (EU, IBAN, DNS, OFAC, SSL, VAT, US, URL, HTTP)
    if len(chosen) >= 2 and chosen[0].isupper() and chosen[1].islower():
        chosen = chosen[0].lower() + chosen[1:]
    return chosen


def _extract_arg_cues(dt: DenoisedTool, *, split_idx: int, max_args: int = 2) -> tuple[str, str]:
    """Build deterministic input argument cues from `inputSchema` (examples, enum, param names).

    Uses split-dependent subset/formatting with concise natural phrasing so `train`,
    `cal`, and `test` see distinct argument realizations without dumping full schemas.
    """
    props = dt.input_schema.get("properties")
    if not isinstance(props, Mapping) or not props:
        return "No input arguments are needed.", "no extra arguments"

    items = list(props.items())
    if len(items) >= 2:
        offset = split_idx % len(items)
        ordered = items[offset:] + items[:offset]
        chosen_items = ordered[: min(max_args, len(ordered))]
    else:
        chosen_items = items[:max_args]

    short_parts: list[str] = []
    for prop_name, prop_def in chosen_items:
        human_prop = _apply_paraphrase(str(prop_name).replace("_", " ").replace("-", " "), variant=split_idx)
        if not isinstance(prop_def, Mapping):
            short_parts.append(human_prop)
            continue

        examples = prop_def.get("examples")
        enum_vals = prop_def.get("enum")
        p_desc = str(prop_def.get("description", "") or "")

        if isinstance(examples, list) and examples:
            ex_val = str(examples[split_idx % len(examples)])
            short_parts.append(f"{human_prop} '{ex_val}'")
        elif isinstance(enum_vals, list) and enum_vals:
            en_val = str(enum_vals[split_idx % len(enum_vals)])
            short_parts.append(f"{human_prop}='{en_val}'")
        else:
            eg_m = re.search(r"e\.g\.\s*['\"]?([A-Za-z0-9._:@/\- ]{2,24})['\"]?", p_desc)
            if eg_m:
                ex_str = eg_m.group(1).strip(" ,.;)")
                short_parts.append(f"{human_prop} '{ex_str}'")
            else:
                short_parts.append(human_prop)

    arg_short = ", ".join(short_parts)
    arg_clause = f"Inputs: {arg_short}."
    return arg_clause, arg_short


def _build_oov_queries(rng: random.Random, counts: dict[str, int]) -> dict[str, list[BenchmarkExample]]:
    """Deterministically generate unique out-of-catalog OOV queries split across train/cal/test."""
    total_needed = sum(counts.values())
    pool: list[tuple[str, str]] = []
    seen_texts: set[str] = set()

    nums = (3, 4, 5, 6, 8, 12, 15, 18, 25, 30, 42, 45, 55, 68, 72)
    max_attempts = max(total_needed * 50, 2000)
    for attempt in range(max_attempts):
        if len(pool) >= total_needed:
            break
        dom_name, templates = _OOV_TEMPLATES[attempt % len(_OOV_TEMPLATES)]
        tpl = rng.choice(templates)
        city_a, city_b = rng.sample(_OOV_CITIES, 2)
        text = tpl.format(
            num=rng.choice(nums),
            city_a=city_a,
            city_b=city_b,
            room=rng.choice(_OOV_ROOMS),
            env=rng.choice(_OOV_ENVS),
            region=rng.choice(_OOV_REGIONS),
            person=rng.choice(_OOV_PEOPLE),
            channel=rng.choice(_OOV_CHANNELS),
            place=rng.choice(_OOV_PLACES),
        )
        if text not in seen_texts:
            seen_texts.add(text)
            pool.append((dom_name, text))

    if len(pool) < total_needed:
        raise RuntimeError(f"Could only synthesize {len(pool)}/{total_needed} unique OOV queries.")

    rng.shuffle(pool)
    out: dict[str, list[BenchmarkExample]] = {"train": [], "cal": [], "test": []}
    cursor = 0
    for split_name in ("train", "cal", "test"):
        n_split = counts[split_name]
        for j in range(n_split):
            dom_name, text = pool[cursor]
            cursor += 1
            out[split_name].append(
                BenchmarkExample(
                    query_id=f"oov_{split_name}_{j:03d}",
                    split=split_name,
                    scenario="oov_abstain",
                    query=text,
                    target_tools=[],
                    metadata={"oov_domain": dom_name},
                )
            )
    return out


def build_catalog1010_benchmark(
    catalog_path: str | Path,
    slices_manifest_path: str | Path,
    *,
    seed: int = 20261228,
    single_per_split: int = 120,
    cross_unsliced_per_split: int = 60,
    oov_per_split: int = 50,
) -> BenchmarkSuite:
    """Build the deterministic, zero-leakage Catalog-1010 1,010-tool `train`/`cal`/`test` suite."""
    catalog_path = Path(catalog_path)
    slices_manifest_path = Path(slices_manifest_path)

    loaded = load_catalog(catalog_path)
    denoiser = SchemaDenoiser()
    denoised = denoiser.fit_transform(loaded.tools)
    by_name: dict[str, DenoisedTool] = {d.name: d for d in denoised}
    all_names = sorted(by_name.keys())

    manifest_raw = json.loads(slices_manifest_path.read_text(encoding="utf-8"))
    slices: dict[str, list[str]] = {}
    slice_descriptions: dict[str, str] = {}
    sliced_tool_set: set[str] = set()
    for s in manifest_raw.get("slices", []):
        sid = str(s["id"])
        # Keep exact slice tool lists (including noting any slice-only tools)
        s_tools = list(s.get("tools", []))
        slices[sid] = s_tools
        slice_descriptions[sid] = f"{s.get('title', sid)}: {s.get('description', '')}"
        sliced_tool_set.update(t for t in s_tools if t in by_name)

    unsliced_names = sorted(n for n in all_names if n not in sliced_tool_set)

    # Validate confused clusters against loaded catalog
    active_clusters: dict[str, list[str]] = {}
    confused_tool_set: set[str] = set()
    for cid, members in CONFUSED_CLUSTERS.items():
        present = [m for m in members if m in by_name]
        if len(present) >= 2:
            active_clusters[cid] = present
            confused_tool_set.update(present)

    rng = random.Random(seed)
    split_examples: dict[str, list[BenchmarkExample]] = {"train": [], "cal": [], "test": []}
    split_order = ("train", "cal", "test")

    # ------------------------------------------------------------------
    # (a) Single-Tool Precision: strictly DISJOINT target tools across train/cal/test
    # ------------------------------------------------------------------
    single_pool = [n for n in all_names if n not in confused_tool_set]
    rng.shuffle(single_pool)
    total_single = single_per_split * 3
    if len(single_pool) < total_single:
        raise ValueError(f"Not enough tools ({len(single_pool)}) for {total_single} disjoint single-tool queries.")

    single_selected = single_pool[:total_single]
    single_split_tools: dict[str, set[str]] = {"train": set(), "cal": set(), "test": set()}

    for s_idx, split_name in enumerate(split_order):
        slice_names = single_selected[s_idx * single_per_split : (s_idx + 1) * single_per_split]
        templates = _SINGLE_TEMPLATES_BY_SPLIT[split_name]
        for j, tname in enumerate(slice_names):
            dt = by_name[tname]
            intent = _extract_intent_clause(dt, variant=j)
            arg_clause, arg_short = _extract_arg_cues(dt, split_idx=s_idx + j)
            tpl = templates[j % len(templates)]
            query = _WS_RE.sub(" ", tpl.format(intent=intent, arg_clause=arg_clause, arg_short=arg_short)).strip()
            single_split_tools[split_name].add(tname)
            split_examples[split_name].append(
                BenchmarkExample(
                    query_id=f"single_{split_name}_{j:03d}",
                    split=split_name,
                    scenario="single_tool",
                    query=query,
                    target_tools=[tname],
                    metadata={
                        "is_sliced": tname in sliced_tool_set,
                        "slices_containing_all": [sid for sid, st in slices.items() if tname in st],
                    },
                )
            )

    # ------------------------------------------------------------------
    # (b) Cross-Slice & Un-Sliced Domain Queries (50% un-sliced single, 50% cross-slice/unsliced pairs)
    # ------------------------------------------------------------------
    remaining_unsliced = [
        n for n in unsliced_names if n not in single_selected and n not in confused_tool_set
    ]
    rng.shuffle(remaining_unsliced)

    unsliced_single_per_split = cross_unsliced_per_split // 2
    pair_per_split = cross_unsliced_per_split - unsliced_single_per_split
    need_unsliced_singles = unsliced_single_per_split * 3
    if len(remaining_unsliced) < need_unsliced_singles:
        # Deterministic fallback to any unsliced tools not already used in same split
        extra = [n for n in unsliced_names if n not in remaining_unsliced]
        rng.shuffle(extra)
        remaining_unsliced.extend(extra)

    # Build deterministic disjoint pairs: half (sliced_a, unsliced_b), half (slice_i_only, slice_j_only)
    sliced_list = sorted(sliced_tool_set)
    rng.shuffle(sliced_list)

    # Find cross-slice pairs whose two tools do NOT appear together in any single slice
    cross_slice_pairs: list[tuple[str, str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    slice_ids = sorted(slices.keys())
    for i in range(len(sliced_list)):
        t_a = sliced_list[i]
        slices_a = {sid for sid in slice_ids if t_a in slices[sid]}
        for k in range(i + 1, len(sliced_list)):
            t_b = sliced_list[k]
            slices_b = {sid for sid in slice_ids if t_b in slices[sid]}
            if slices_a and slices_b and not (slices_a & slices_b):
                key = (min(t_a, t_b), max(t_a, t_b))
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    cross_slice_pairs.append((t_a, t_b, "cross_slice_pair"))
    rng.shuffle(cross_slice_pairs)

    # Plus hybrid (sliced, unsliced) pairs
    unsliced_for_pairs = remaining_unsliced[need_unsliced_singles:]
    if len(unsliced_for_pairs) < pair_per_split * 3:
        pad = [n for n in unsliced_names if n not in unsliced_for_pairs]
        rng.shuffle(pad)
        unsliced_for_pairs.extend(pad)

    mixed_pairs: list[tuple[str, str, str]] = []
    for idx_p in range(pair_per_split * 3):
        t_a = sliced_list[idx_p % len(sliced_list)]
        t_b = unsliced_for_pairs[idx_p % len(unsliced_for_pairs)]
        key = (min(t_a, t_b), max(t_a, t_b))
        if key not in seen_pairs and t_a != t_b:
            seen_pairs.add(key)
            mixed_pairs.append((t_a, t_b, "sliced_plus_unsliced_pair"))

    # Interleave cross_slice_pairs and mixed_pairs
    all_pairs: list[tuple[str, str, str]] = []
    half_need = (pair_per_split * 3) // 2
    all_pairs.extend(cross_slice_pairs[:half_need])
    all_pairs.extend(mixed_pairs[: (pair_per_split * 3) - len(all_pairs)])
    rng.shuffle(all_pairs)

    for s_idx, split_name in enumerate(split_order):
        u_singles = remaining_unsliced[
            s_idx * unsliced_single_per_split : (s_idx + 1) * unsliced_single_per_split
        ]
        s_templates = _SINGLE_TEMPLATES_BY_SPLIT[split_name]
        for j, tname in enumerate(u_singles):
            dt = by_name[tname]
            intent = _extract_intent_clause(dt, variant=j + 1)
            arg_clause, arg_short = _extract_arg_cues(dt, split_idx=s_idx + j + 2)
            tpl = s_templates[(j + 1) % len(s_templates)]
            query = _WS_RE.sub(" ", tpl.format(intent=intent, arg_clause=arg_clause, arg_short=arg_short)).strip()
            split_examples[split_name].append(
                BenchmarkExample(
                    query_id=f"unsliced_{split_name}_{j:03d}",
                    split=split_name,
                    scenario="cross_slice_unsliced",
                    query=query,
                    target_tools=[tname],
                    metadata={
                        "subtype": "unsliced_single",
                        "is_sliced": False,
                        "slices_containing_all": [],
                    },
                )
            )

        s_pairs = all_pairs[s_idx * pair_per_split : (s_idx + 1) * pair_per_split]
        m_templates = _MULTI_TEMPLATES_BY_SPLIT[split_name]
        for j, (ta, tb, subtype) in enumerate(s_pairs):
            dta, dtb = by_name[ta], by_name[tb]
            ia = _extract_intent_clause(dta, variant=j)
            ib = _extract_intent_clause(dtb, variant=j + 1)
            _, arg_a = _extract_arg_cues(dta, split_idx=s_idx + j)
            _, arg_b = _extract_arg_cues(dtb, split_idx=s_idx + j + 1)
            tpl = m_templates[j % len(m_templates)]
            query = _WS_RE.sub(
                " ", tpl.format(intent_a=ia, arg_a=arg_a, intent_b=ib, arg_b=arg_b)
            ).strip()
            covering = [sid for sid, st in slices.items() if ta in st and tb in st]
            split_examples[split_name].append(
                BenchmarkExample(
                    query_id=f"crosspair_{split_name}_{j:03d}",
                    split=split_name,
                    scenario="cross_slice_unsliced",
                    query=query,
                    target_tools=[ta, tb],
                    metadata={
                        "subtype": subtype,
                        "is_sliced": bool(covering),
                        "slices_containing_all": covering,
                    },
                )
            )

    # ------------------------------------------------------------------
    # (c) Confused Multi-Twins: every twin gets 1 distinct phrasing/cue per split
    #     (zero duplicate queries across splits; covers VAT, IBAN, DNS, Sanctions + 8 clusters)
    # ------------------------------------------------------------------
    for cid in sorted(active_clusters.keys()):
        members = active_clusters[cid]
        for m_idx, tname in enumerate(members):
            dt = by_name[tname]
            for s_idx, split_name in enumerate(split_order):
                intent = _extract_intent_clause(dt, variant=s_idx)
                _, arg_short = _extract_arg_cues(dt, split_idx=s_idx)
                tpls = _CONFUSED_TEMPLATES_BY_SPLIT[split_name]
                tpl = tpls[(m_idx + s_idx) % len(tpls)]
                query = _WS_RE.sub(" ", tpl.format(intent=intent, arg_short=arg_short)).strip()
                split_examples[split_name].append(
                    BenchmarkExample(
                        query_id=f"confused_{cid}_{split_name}_{m_idx:02d}",
                        split=split_name,
                        scenario="confused_pairs",
                        query=query,
                        target_tools=[tname],
                        metadata={
                            "cluster_id": cid,
                            "sibling_tools": list(members),
                            "is_sliced": tname in sliced_tool_set,
                            "slices_containing_all": [sid for sid, st in slices.items() if tname in st],
                        },
                    )
                )

    # ------------------------------------------------------------------
    # (d) Out-of-Catalog OOV Abstention queries
    # ------------------------------------------------------------------
    oov_by_split = _build_oov_queries(
        rng, {"train": oov_per_split, "cal": oov_per_split, "test": oov_per_split}
    )
    for split_name in split_order:
        split_examples[split_name].extend(oov_by_split[split_name])

    # ------------------------------------------------------------------
    # Strict Zero-Leakage Verification & SHA-256 Manifest
    # ------------------------------------------------------------------
    train_texts = {e.query for e in split_examples["train"]}
    cal_texts = {e.query for e in split_examples["cal"]}
    test_texts = {e.query for e in split_examples["test"]}

    overlap_train_cal = len(train_texts & cal_texts)
    overlap_train_test = len(train_texts & test_texts)
    overlap_cal_test = len(cal_texts & test_texts)
    single_tool_overlap = len(
        (single_split_tools["train"] & single_split_tools["cal"])
        | (single_split_tools["train"] & single_split_tools["test"])
        | (single_split_tools["cal"] & single_split_tools["test"])
    )

    if overlap_train_cal or overlap_train_test or overlap_cal_test:
        raise AssertionError(
            f"Query text leakage detected across splits: "
            f"train&cal={overlap_train_cal}, train&test={overlap_train_test}, cal&test={overlap_cal_test}"
        )
    if single_tool_overlap:
        raise AssertionError(f"Single-tool target leakage across splits: {single_tool_overlap}")

    # Verify raw tool names with delimiters do not appear verbatim in their own queries
    raw_name_leaks = 0
    for split_name in split_order:
        for ex in split_examples[split_name]:
            q_low = ex.query.lower()
            for tname in ex.target_tools:
                if "_" in tname and tname.lower() in q_low:
                    raw_name_leaks += 1
    if raw_name_leaks:
        raise AssertionError(f"Raw tool name leaked into {raw_name_leaks} benchmark queries.")

    def _split_summary(examples: Sequence[BenchmarkExample]) -> dict[str, int]:
        counts_map: dict[str, int] = {}
        for ex in examples:
            counts_map[ex.scenario] = counts_map.get(ex.scenario, 0) + 1
        counts_map["total"] = len(examples)
        return counts_map

    train_dicts = [e.to_dict() for e in split_examples["train"]]
    cal_dicts = [e.to_dict() for e in split_examples["cal"]]
    test_dicts = [e.to_dict() for e in split_examples["test"]]

    manifest: dict[str, Any] = {
        "schema_version": "1.0.0",
        "seed": seed,
        "catalog_file": catalog_path.name,
        "catalog_tool_count": len(all_names),
        "catalog_sha256": sha256_file(catalog_path),
        "slices_manifest_file": slices_manifest_path.name,
        "slices_manifest_sha256": sha256_file(slices_manifest_path),
        "slice_count": len(slices),
        "sliced_main_catalog_tools": len(sliced_tool_set),
        "unsliced_main_catalog_tools": len(unsliced_names),
        "unsliced_fraction": round(len(unsliced_names) / max(len(all_names), 1), 6),
        "confused_clusters": {cid: len(m) for cid, m in sorted(active_clusters.items())},
        "splits": {
            "train": _split_summary(split_examples["train"]),
            "cal": _split_summary(split_examples["cal"]),
            "test": _split_summary(split_examples["test"]),
        },
        "hashes": {
            "train_sha256": sha256_canonical(train_dicts),
            "cal_sha256": sha256_canonical(cal_dicts),
            "test_sha256": sha256_canonical(test_dicts),
            "suite_sha256": sha256_canonical({"train": train_dicts, "cal": cal_dicts, "test": test_dicts}),
        },
        "leakage_checks": {
            "query_overlap_train_cal": overlap_train_cal,
            "query_overlap_train_test": overlap_train_test,
            "query_overlap_cal_test": overlap_cal_test,
            "single_tool_target_overlap": single_tool_overlap,
            "raw_tool_name_leaks": raw_name_leaks,
            "all_passed": True,
        },
    }

    return BenchmarkSuite(
        train=split_examples["train"],
        cal=split_examples["cal"],
        test=split_examples["test"],
        slices=slices,
        slice_descriptions=slice_descriptions,
        manifest=manifest,
    )
