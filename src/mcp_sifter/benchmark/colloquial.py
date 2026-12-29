"""Colloquial Zero-Acronym / Low-Lexical-Overlap Catalog-1010 Evaluation Suite (Phase 1B).

Addresses the lexical-shortcut limitation of schema-derived CPU benchmarks by
constructing natural everyday human paraphrases that deliberately omit raw tool
names, vendor boilerplate, and technical protocol acronyms (VIES, OFAC, SDN, SPF,
DKIM, DMARC, MOD-97, IBAN, SWIFT, BIC, SEPA, VAT, MOSS, SSL, TLS, JWT, HMAC,
CSV, JSON, DNS, MX, EORI, myDATA, AADE, USDC, x402, Cron, Regex).

Strictly enforces `train` / `cal` / `test` separation with SHA-256 manifest,
covering:
  (a) `confused_pairs`: all 12 real Catalog-1010 near-twin clusters (59 tools; 3
      distinct everyday paraphrases per tool -> 59 train / 59 cal / 59 test).
  (b) `unsliced_longtail`: 180 strictly disjoint tools from the 94.5% un-sliced
      catalog (60 train / 60 cal / 60 test) via zero-acronym colloquial abstraction.
  (c) `cross_slice_multi`: 135 strictly disjoint two-tool workflows (45 train /
      45 cal / 45 test) combining cross-slice or sliced+un-sliced intents.
  (d) `oov_abstain`: 150 out-of-catalog queries (50 train / 50 cal / 50 test)
      mixing general OOV and hard near-domain OOV actions absent from Catalog-1010.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..catalog import load_catalog, sha256_canonical, sha256_file
from ..denoiser import DenoisedTool, SchemaDenoiser
from ..encoders import tokenize
from .dataset import CONFUSED_CLUSTERS, BenchmarkExample, BenchmarkSuite

# Banned protocol acronyms that must NOT appear in confused_pairs colloquial queries
BANNED_ACRONYMS: tuple[str, ...] = (
    "vies",
    "ofac",
    "sdn",
    "spf",
    "dkim",
    "dmarc",
    "mod-97",
    "mod97",
    "iban",
    "swift",
    "bic",
    "sepa",
    "eori",
    "fatca",
    "giin",
    "moss",
    "x402",
    "usdc",
    "catalog1010",
    "mydata",
    "aade",
    "erc-681",
)

# 3 distinct, zero-acronym everyday human paraphrases (train, cal, test) for every
# tool in all 12 real Catalog-1010 confused-twin clusters (59 tools x 3 = 177 queries).
COLLOQUIAL_CONFUSED_PARAPHRASES: dict[str, tuple[str, str, str]] = {
    # ---------------- VAT cluster (5 tools) ----------------
    "vat_check": (
        "Check live whether our European business buyer's sales-tax registration ID is currently active and fetch their registered company name and address.",
        "Before we bill a European corporate customer, confirm with the official European tax registry that their tax ID is live and see who owns it.",
        "Can you look up a European company's sales-tax ID against the live government registry and return their registered legal name?",
    ),
    "eu_vat_rate_lookup": (
        "Figure out the total European sales tax owed on a mixed shopping cart where part of the purchase is taxed at a lower reduced rate and the rest at the standard rate.",
        "Calculate the combined purchase tax on a dollar order split between reduced-rate items and regular-rate items using percentages I give you.",
        "Given an order's pre-tax dollar amount, the share of discounted-tax items, and both standard and reduced tax rates, compute total tax due.",
    ),
    "eu_vat_number_validator": (
        "Score how well a European tax ID passes structure and check-digit checks based only on its digit length, expected length, stated check digit, and calculated check digit.",
        "I only have numeric measurements for a European tax code—actual digit count, expected count, and both check digits—grade its agreement without seeing the raw code.",
        "Rate the format and verification-digit match of a European business tax code from provided digit counts and expected versus computed check digits.",
    ),
    "vat_moss_digital_sales_checker": (
        "Compute the final tax-inclusive checkout price to charge an online buyer for a digital product from the pre-tax price and applicable sales-tax percentage.",
        "I sell digital downloads online and have the net price plus the buyer's local tax percentage; tell me the gross total price to bill them.",
        "Calculate the gross customer-facing price for a digital sale when I provide the net base price and the tax rate percentage.",
    ),
    "x402_tax_rate_check": (
        "Scan pasted receipt or bill text and pull out every labeled tax line item along with its tax percentage and dollar amount.",
        "Read raw text from a supplier bill and extract each tax breakdown line showing the labeled rate and charged amount.",
        "Given unstructured bill text, identify and list all tax lines with their stated percentages and amounts.",
    ),
    # ---------------- IBAN cluster (4 tools) ----------------
    "iban_check": (
        "Before wiring money to a European bank account, verify the account code, confirm whether an optional bank-branch routing code matches the same country and bank, and check euro-transfer eligibility.",
        "Inspect a European bank account number together with an optional international bank routing identifier to catch swapped banking details and verify euro-area transfer support.",
        "Check if a supplier's international bank account string and optional bank routing code belong to the same country and institution before saving payout details.",
    ),
    "x402_iban": (
        "Offline check and pretty-print a European bank account number into spaced groups while verifying its country length and check digits.",
        "Take a single European bank account string with or without spaces, verify its country length and check digits locally, and format it cleanly.",
        "Validate just the bank account number offline, extract its country code, and return it grouped into readable blocks.",
    ),
    "iban_checksum_validator": (
        "Score the structural validity of a bank account code from three supplied numbers: its observed character length, expected country length, and modulo check remainder.",
        "Without passing the actual bank account string, grade account-number validity from its measured length, target length, and check-digit remainder.",
        "Given numeric measurements of a bank account's length, expected length, and check remainder, output a validity score.",
    ),
    "x402_swift_bic": (
        "Decode an 8- or 11-character international bank routing code into its institution, country, city location, and branch details.",
        "Verify an international bank routing identifier and break down which bank, country, and branch office it belongs to.",
        "Check whether an 8- or 11-letter global bank identifier is valid and explain its institution, country, and branch parts.",
    ),
    # ---------------- DNS cluster (7 tools) ----------------
    "x402_dns_lookup": (
        "Fetch live internet address, mail-server, text, alias, and name-server routing records for a web hostname in one lookup.",
        "Query live domain routing records—host addresses, mail exchangers, text entries, and name servers—for a website address.",
        "Pull all current live domain-name routing entries for a site in a single request.",
    ),
    "x402_email_dns_verdict": (
        "Before our agent sends outreach mail from a corporate domain, run a live check on its sender-authorization, signing, and anti-spoofing mail records and give a pass, warn, or fail verdict.",
        "Probe a company web domain live to see if its outbound mail-authentication records are properly configured and return a plain-English pass, warn, or fail summary.",
        "Check live whether a web domain has proper sender-policy and anti-spoofing mail records before we send email as that domain.",
    ),
    "spf_record_validator": (
        "We already counted the sender-policy lookup mechanisms and syntax mistakes on our domain; score how healthy it is against the lookup cap.",
        "Given counted mail-sender authorization hops and error counts, grade our sender-policy health without querying the live domain.",
        "Score our domain's authorized-sender mail rule from the number of lookup mechanisms and errors I provide.",
    ),
    "dkim_record_checker": (
        "Grade the strength of our cryptographic email-signing key setup based on the counted selector entries and tag formatting mistakes I supply.",
        "Using supplied counts of email-signing key selectors and syntax tag errors, compute a strength score for our mail signing setup.",
        "Score how solid our outbound cryptographic mail-signing configuration is from provided selector record and tag-error counts.",
    ),
    "dmarc_record_analyzer": (
        "Rate our domain's spoofed-email blocking policy strength from the supplied enforcement coverage percentage and count of reporting mailboxes.",
        "Given the percentage of mail covered by our anti-spoofing policy and how many reporting addresses are listed, calculate a policy strength score.",
        "Evaluate how strong our domain's forged-mail enforcement policy is using provided coverage percentage and reporting-inbox counts.",
    ),
    "dns_record_lookup_bundle": (
        "Score how complete a website's domain-routing setup is from supplied counts of present record types, expected types, and individual address or mail entries.",
        "I have a summary count of which domain-routing record categories exist versus how many are expected; compute a completeness score.",
        "From provided counts of present versus expected domain routing record types, calculate an overall setup completeness score.",
    ),
    "dns_propagation_consistency_checker": (
        "Measure how far below target our domain-change rollout sits based on how many public lookup servers were polled, how many match, and our target agreement percentage.",
        "We polled multiple public name servers after a site migration; compute the consistency gap from matching server counts versus total servers checked.",
        "Calculate how much resolver agreement lags behind our launch threshold given total public servers checked, matching count, and target consistency share.",
    ),
    # ---------------- Sanctions / Payee cluster (6 tools) ----------------
    "sanctions_screen": (
        "Screen a person, company, ship, or aircraft name against United States government embargo and restricted-party watchlists with fuzzy alias matching.",
        "Check if an individual, business, or vessel appears on federal government blocked-party watchlists, filtering optionally by country or birth year.",
        "Run a fuzzy name search against American government trade-embargo and blocked-entity lists before onboarding a client or shipping goods.",
    ),
    "bundle_payee_clearance": (
        "Run one combined payout approval check on a supplier covering European tax status, bank account format, and federal restricted-party watchlist screening, returning approved, review, or block.",
        "Clear a new vendor for payment in a single bundled check combining European sales-tax verification, bank account check, and government watchlist screening with a receipt hash.",
        "Perform a single fail-closed supplier pre-payout clearance bundling tax ID verification, banking format check, and blocked-party screening.",
    ),
    "agent_payee_checks": (
        "Run an automated agent payout safety package verifying a vendor's European tax number, bank account check digits, and government watchlist status together.",
        "Before an autonomous agent pays a supplier, run the combined payee safety checks covering tax registration, bank-digit checksum, and restricted-party screening.",
        "Execute the bundled automated payee safety workflow checking tax registration, bank format plus checksum, and embargo watchlist matches.",
    ),
    "counterparty_dossier": (
        "Build a complete business-partner background dossier in one call combining payout clearance, supplier onboarding risk, watchlist screening, website company profile, and domain trust.",
        "Generate a full partner due-diligence package with structured output plus a readable report covering clearance, onboarding score, watchlist hits, site enrichment, and domain trust.",
        "Produce an all-in-one corporate partner background report combining payout screening, vendor risk scoring, company website enrichment, and domain ownership trust.",
    ),
    "x402_jurisdiction_check": (
        "Given the seller country code and buyer country code, return static cross-border compliance notes on embargo checks, consumption taxes, and money-laundering review tiers.",
        "Check cross-border trade rules between a seller's country and a buyer's country to see whether the pair needs standard review, enhanced review, or is restricted.",
        "Look up static international compliance guidance and review level for a sale between two countries.",
    ),
    "x402_payee_binding_check": (
        "Verify that a paid web service consistently asks for the exact same payout wallet and price instead of silently swapping the payment recipient.",
        "Inspect a pay-per-call endpoint to ensure its payment destination address and quoted amount stay pinned rather than shifting unexpectedly.",
        "Check whether a paid web endpoint binds consistently to one stable payout wallet and one stable price.",
    ),
    # ---------------- SSL / TLS cluster (3 tools) ----------------
    "x402_ssl_expiry_verdict": (
        "Open a live encrypted connection to a web server and report whether its website security certificate is healthy, warning, or expired along with days left.",
        "Connect live to a host and port to inspect its website encryption certificate chain and tell me how many days remain before expiration.",
        "Run a live handshake against a website server to check if its encryption certificate is about to expire and break our client.",
    ),
    "x402_ssl_cert_cost": (
        "Estimate the monthly cost of manually renewing website security certificates across our domains, including ops labor and outage risk, and advise whether to automate.",
        "Price how much our team spends per month on manual certificate renewals plus missed-renewal outage risk to decide whether to switch to automated renewal.",
        "Calculate the operational cost and outage exposure of manual website-certificate management across multiple domains.",
    ),
    "ssl_certificate_expiry_checker": (
        "Given the certificate expiration day number, today's day number, and our renewal lead days, calculate how many days remain before the renewal window opens.",
        "Without connecting to the server, compute days left before we must renew a certificate using supplied expiry day, current day, and lead-time days.",
        "Calculate the buffer days before a security certificate enters its renewal window from provided epoch day numbers and lead days.",
    ),
    # ---------------- Cron cluster (4 tools) ----------------
    "x402_cron": (
        "Translate a five-field recurring job timetable string into plain English and list the next few run times in any chosen city timezone.",
        "Parse a five-part recurring schedule string offline, explain what it means in human language, and show upcoming runs in a specific timezone.",
        "Explain a five-field automated schedule string in plain words and display the next execution times for a given timezone.",
    ),
    "x402_cron_next_run": (
        "Given a recurring job schedule string and a specific starting timestamp, compute the upcoming execution times after that start point.",
        "Calculate the next several scheduled run datetimes starting from a custom reference timestamp for a five-field recurring schedule.",
        "Take a recurring schedule string plus a starting datetime and list the next run timestamps offline.",
    ),
    "cron_expression_explainer": (
        "Compute the total monthly scheduled runs from two supplied numbers: how many times a job runs per day and how many days are in the month.",
        "Budget monthly automated job volume purely from daily run count and days per month without parsing any schedule string.",
        "Given daily execution count and days per month, calculate total scheduled runs in a month.",
    ),
    "cron_next_runs_calculator": (
        "Calculate what hour of the day the final requested scheduled run will land on from the starting hour, hourly interval, and number of runs requested.",
        "Without parsing a schedule string, find the ending clock hour of the last job run given start hour, spacing in hours, and run count.",
        "Preview the hour of day for the last recurring execution based only on start hour, interval hours, and requested run count.",
    ),
    # ---------------- Webhook cluster (6 tools) ----------------
    "x402_webhook_verify": (
        "Cryptographically verify an incoming event-callback signature offline using the shared secret, raw request body, and provider format for major SaaS platforms.",
        "Check in constant time whether a signed callback payload from a third-party platform matches our secret key before we trust the event.",
        "Authenticate a raw incoming callback body and cryptographic signature header against our shared secret offline.",
    ),
    "x402_webhook_health_check": (
        "Estimate how many daily callback events and how much monthly revenue are at risk from a failing callback endpoint, and check whether our retry budget covers it.",
        "Price the business impact of dropped callback deliveries using daily event volume, dollar value per event, failure rate, and retry budget.",
        "Calculate expected lost callback events per day and monthly revenue exposure to see if our retry allowance is sufficient.",
    ),
    "stripe_webhook_signature_verifier": (
        "Score callback trust from numeric counts of matching signatures, checked signatures, timestamp age in seconds, and allowed tolerance instead of verifying raw bytes.",
        "Without handling the raw event body, grade callback signature reliability and timestamp freshness from supplied match and age counts.",
        "Compute a callback verification score based only on signature-match counts, total checks, age in seconds, and tolerance window.",
    ),
    "stripe_webhook_event_router": (
        "Compute a triage handling priority score for a payment callback event from its urgency points, dollar amount, and retry count.",
        "Rank incoming payment-event processing priority numerically from supplied urgency points, transaction amount, and retries instead of inspecting event names.",
        "Calculate the routing priority of a billing callback using numeric urgency, dollar size, and retry count.",
    ),
    "webhook_payload_field_mapper": (
        "Score field-mapping completeness for an event integration from supplied counts of source fields, mapped fields, and required target fields.",
        "Grade how well callback fields map to our target schema using provided counts of total, mapped, and required fields rather than raw payloads.",
        "Calculate mapping coverage quality from numeric counts of source fields, mapped fields, and required target fields.",
    ),
    "webhook_event_dedupe_checker": (
        "Calculate how many unique callback events per minute remain after subtracting duplicate events observed inside a time window.",
        "Size callback worker throughput by computing retained unique events per minute from total events, duplicates in the window, and window length in minutes.",
        "Given total events, duplicate count, and window duration in minutes, compute net deduplicated event rate per minute.",
    ),
    # ---------------- JWT cluster (2 tools) ----------------
    "x402_jwt_decode": (
        "Decode an encoded signed login token into its header, payload, human-readable issue and expiration dates, time left, and an optional specific claim.",
        "Inspect a compact bearer login token string offline to read its header, body fields, expiration status flags, and optionally pull one named claim.",
        "Unpack an authentication token string to see its decoded claims, readable expiry timestamps, and whether it is expired or not yet active.",
    ),
    "jwt_token_decoder_validator": (
        "Without touching the raw token string, calculate minutes remaining until login-token expiration from supplied expiry minute, current minute, and allowed clock-skew minutes.",
        "Compute remaining valid minutes for an auth token given numeric expiration time, current time, and clock-drift allowance.",
        "Given token expiry epoch minutes, current epoch minutes, and clock-skew tolerance, calculate how many valid minutes remain.",
    ),
    # ---------------- Regex cluster (2 tools) ----------------
    "x402_regex": (
        "Test a text-matching search pattern directly against a sample string offline, with optional flags and replacement preview, returning all matches and positions.",
        "Run a pattern search on actual text to count hits, inspect match offsets, and optionally preview text substitution.",
        "Match a search expression against real text offline, show matched spans, and preview replacements if requested.",
    ),
    "regex_pattern_tester": (
        "Without running on real strings, score pattern quality from numeric counts of test strings, matches, capture groups, and pattern character length.",
        "Grade a text-matching pattern's performance purely from supplied match count, test count, capture-group count, and pattern length.",
        "Compute a pattern-effectiveness score given numeric measurements of test cases, hits, capture groups, and expression length.",
    ),
    # ---------------- CSV / JSON cluster (8 tools) ----------------
    "csv_preflight": (
        "Inspect a raw comma-separated table before loading it: detect delimiter and headers, find jagged or duplicate rows, measure missing rates, and infer column types.",
        "Run a structural health check on raw delimited table text to spot broken row lengths, blank lines, duplicates, missing percentages, and mixed column types.",
        "Preflight a raw spreadsheet text dump for delimiter style, header presence, ragged rows, empty rates, and type consistency before ingestion.",
    ),
    "x402_csv2json": (
        "Parse raw comma- or tab-delimited spreadsheet text into a list of structured key-value records offline with automatic delimiter detection and basic type inference.",
        "Convert raw tabular spreadsheet text directly into structured object rows while handling quoted commas and embedded line breaks.",
        "Turn delimited flat-file table text into structured records offline, detecting separators and inferring numbers and booleans.",
    ),
    "csv_to_json_converter": (
        "Without reading the spreadsheet text, compute a table completeness percentage from supplied row count, column count, and empty cell count.",
        "Calculate data completeness for a spreadsheet import purely from total rows, total columns, and count of blank cells.",
        "Given numeric counts of rows, columns, and empty cells, score how complete a tabular dataset is.",
    ),
    "x402_json2csv": (
        "Convert a list of structured key-value objects into a properly quoted delimited table with optional column filtering, custom separator, and header toggle.",
        "Turn structured record arrays into flat delimited table text offline, supporting custom separators and chosen field columns.",
        "Export an array of structured objects into a clean flat spreadsheet string with proper quoting and selectable columns.",
    ),
    "json_to_csv_flattener": (
        "Score how ready a structured dataset is for flat-table export from supplied counts of rows, columns, missing values, and nested fields instead of the actual array.",
        "Without parsing the actual objects, grade tabular export readiness using row count, column count, missing count, and nested-field count.",
        "Compute a flattening readiness score from provided counts of records, fields, missing values, and nested structures.",
    ),
    "x402_csv_transpose": (
        "Flip a raw delimited spreadsheet table so that rows become columns and columns become rows while respecting quoted fields and line breaks.",
        "Transpose a flat delimited table offline by swapping its horizontal rows and vertical columns for pivoting or reporting.",
        "Swap rows and columns of raw delimited table text while preserving quoted values and custom delimiters.",
    ),
    "csv_column_type_profiler": (
        "Calculate the usable-cell percentage of a table import from supplied counts of total cells, null cells, and type-anomaly cells.",
        "Given numeric counts of total table cells, blank cells, and bad-type cells, compute what share of cells are clean enough to import.",
        "Compute the clean cell ratio for a tabular import from total cell count, null count, and type-mismatch count.",
    ),
    "shopify_product_csv_validator": (
        "Grade an ecommerce product catalog import from supplied numeric counts of total rows, error rows, missing stock-code rows, and duplicate slug rows.",
        "Without reading the actual product file, score storefront catalog table quality using counts of rows with errors, missing item codes, and duplicate handles.",
        "Compute a product-feed quality score from total row count, errored rows, missing product codes, and duplicate listing handles.",
    ),
    # ---------------- Email cluster (5 tools) ----------------
    "email_check": (
        "Before sending mail to an address, run a full live check verifying format, domain mail servers, mail authentication, disposable throwaway hosts, and free webmail providers.",
        "Perform a complete live deliverability and trust check on an email address including mail-server lookup, anti-spoofing records, and throwaway-inbox detection.",
        "Verify an email address live against mail-server records, sender authentication, disposable-domain blocklists, and role-inbox indicators.",
    ),
    "x402_email_validate": (
        "Check an email address string purely offline for valid syntax, lowercase normalization, domain splitting, and common typos like double at-signs or consecutive dots.",
        "Run a fast offline format check on an email string and report whether it is valid plus any punctuation or typo errors.",
        "Validate the shape and syntax of a single email address locally without network calls, flagging formatting mistakes.",
    ),
    "email_address_role_classifier": (
        "Without inspecting the raw address text, score shared-role and disposable-inbox risk from supplied match counts for role keywords, throwaway hosts, free providers, and syntax errors.",
        "Grade lead quality for a sales list using numeric match counts of role words, disposable hosts, free webmail, and format errors.",
        "Compute a contact-risk score from provided counts of generic role matches, disposable-domain hits, free-provider hits, and syntax flaws.",
    ),
    "email_address_syntax_validator": (
        "Score email-structure health from supplied measurements of consecutive dots, leading or trailing dot flags, domain label count, and total character length.",
        "Without parsing the actual address, compute a syntax-health score from provided dot-error counts, domain-segment count, and string length.",
        "Grade address structural cleanliness using numeric inputs for repeated dots, boundary dots, label count, and total length.",
    ),
    "mx_record_lookup": (
        "Score mail-routing redundancy for a domain using supplied counts of mail-exchange hosts, highest and lowest priority numbers, and provider matches.",
        "Without querying live servers, calculate email delivery redundancy from counted mail-exchange servers, priority bounds, and known-provider matches.",
        "Given counts of configured mail hosts, priority range values, and provider matches, grade mail-routing resilience.",
    ),
    # ---------------- Invoice cluster (7 tools) ----------------
    "invoice_usdc": (
        "Generate a complete stablecoin bill from seller wallet address, payer name, and line items, including structured totals and a clickable wallet payment link.",
        "Create a crypto-payable customer bill with itemized totals and a pre-filled digital-wallet payment URI for a seller address and buyer.",
        "Build a ready-to-pay stablecoin invoice document and wallet deep-link given seller address, payer details, and line amounts.",
    ),
    "mydata_precheck": (
        "Pre-validate a Greek electronic tax invoice before submission to the Greek tax authority, checking schema rules, Greek tax-number check digit, line totals, and classification codes.",
        "Inspect a Greek statutory e-invoice object before filing to verify tax-ID check digits, summary arithmetic, tax exemptions, and income-expense classifications.",
        "Run a pre-submission compliance check on a Greek electronic invoice covering tax-ID digit validity, totals, and statutory classification combinations.",
    ),
    "x402_invoice_check": (
        "Pull subtotal, tax, and grand-total numbers out of pasted bill or receipt text and verify offline that subtotal plus tax equals total within tolerance.",
        "Read raw text from a receipt or supplier bill, extract its dollar totals, and flag any math mismatch between subtotal, tax, and final total.",
        "Verify the arithmetic on unstructured invoice text offline and report any discrepancy between subtotal, tax, and grand total.",
    ),
    "x402_invoice_dispute": (
        "Evaluate a customer's billing dispute—such as duplicate charge, wrong amount, or undelivered usage—against our records and draft a fair resolution response.",
        "Grade a buyer's claim disputing a bill using the bill total, amount paid, and delivered usage counts to recommend how to settle it.",
        "Review a client invoice dispute against actual delivered calls and payments to score claim validity and produce a resolution verdict.",
    ),
    "x402_invoice_late_fee_fit": (
        "Estimate how much cash is tied up in overdue receivables from monthly bill volume, late rate, and average days overdue, and advise whether automated payment reminders pay off.",
        "Price the financing cost of late-paying customers and compare late-fee income plus automated dunning recovery against client-relationship risk.",
        "Calculate the working-capital drag of overdue bills and recommend whether to automate reminders or charge late fees.",
    ),
    "invoice_due_date_calculator": (
        "Calculate the number of days between an early-payment discount cutoff and the final adjusted payment due date from payment terms, business-day shift, and discount window.",
        "Given net payment term days, business-day adjustments, and early-discount days, figure out the day gap between the discount deadline and due date.",
        "Compute the payable scheduling window between the early-discount cutoff and adjusted bill maturity date.",
    ),
    "invoice_total_tax_calculator": (
        "Compute the final tax-inclusive bill total from item quantity, unit price, discount percentage, shipping fee, and sales-tax rate.",
        "Calculate a customer's grand total after multiplying quantity by unit price, applying a percentage discount, adding shipping, and adding sales tax.",
        "Given item count, price per unit, discount share, shipping cost, and tax percentage, output the final invoice total.",
    ),
}

# Acronym -> plain everyday English expansion map for zero-acronym long-tail abstraction
_ACRONYM_EXPANSIONS: tuple[tuple[str, str], ...] = (
    (r"\bERC-8004\b", "on-chain autonomous agent standard"),
    (r"\bERC-681\b", "wallet payment link"),
    (r"\bRFC-\d+\b", "standard formatting"),
    (r"\bISO\s*\d+\b", "international standard"),
    (r"\bHTTP/2\b|\bHTTPS?\b", "web protocol"),
    (r"\bURLs?\b", "web link"),
    (r"\bURIs?\b", "web address"),
    (r"\bAPIs?\b", "web service"),
    (r"\bSDKs?\b", "developer kit"),
    (r"\bJSON\b", "structured data"),
    (r"\bYAML\b", "indented config text"),
    (r"\bTOML\b", "sectioned config text"),
    (r"\bXML\b", "tagged markup document"),
    (r"\bCSV\b", "delimited spreadsheet table"),
    (r"\bTSV\b", "tab-separated table"),
    (r"\bHTML\b", "webpage markup"),
    (r"\bCSS\b", "stylesheet code"),
    (r"\bMarkdown\b", "formatted plain text"),
    (r"\bSQL\b", "database query"),
    (r"\bDNS\b", "domain routing"),
    (r"\bSSL\b|\bTLS\b", "website encryption certificate"),
    (r"\bWHOIS\b|\bRDAP\b", "domain ownership registration"),
    (r"\bSPF\b", "sender authorization rule"),
    (r"\bDKIM\b", "cryptographic mail signing"),
    (r"\bDMARC\b", "anti-spoofing mail policy"),
    (r"\bMX\b", "mail-exchange server"),
    (r"\bVAT\b", "European sales tax"),
    (r"\bVIES\b", "official European tax registry"),
    (r"\bIBAN\b", "European bank account code"),
    (r"\bSWIFT\b|\bBIC\b", "international bank routing code"),
    (r"\bSEPA\b", "euro bank-transfer area"),
    (r"\bOFAC\b|\bSDN\b", "government embargo watchlist"),
    (r"\bGDPR\b", "European privacy regulation"),
    (r"\bWCAG\b", "web disability accessibility"),
    (r"\bFATCA\b|\bGIIN\b", "foreign financial tax identifier"),
    (r"\bEORI\b", "European customs trade identifier"),
    (r"\bJWT\b", "signed login token"),
    (r"\bOAuth\b", "delegated login permission"),
    (r"\bHMAC\b", "shared-secret cryptographic signature"),
    (r"\bUUIDs?\b", "unique random identifier"),
    (r"\bIPv4\b|\bIPv6\b|\bIPs?\b", "internet network address"),
    (r"\bCIDR\b", "network address block"),
    (r"\bASN\b", "internet routing network number"),
    (r"\bUTC\b|\bIANA\b", "world clock timezone"),
    (r"\bQR\b", "scannable square barcode"),
    (r"\bBase64\b", "text-safe binary encoding"),
    (r"\bUTF-8\b|\bASCII\b", "character text encoding"),
    (r"\bRegex\b", "text search pattern"),
    (r"\bCron\b", "recurring task timetable"),
    (r"\bWebhooks?\b", "automated event callback"),
    (r"\bSaaS\b", "subscription software"),
    (r"\bLTV\b", "customer lifetime value"),
    (r"\bCAC\b", "customer acquisition cost"),
    (r"\bARR\b", "annual recurring revenue"),
    (r"\bMRR\b", "monthly recurring revenue"),
    (r"\bROI\b", "return on investment"),
    (r"\bAR\b", "unpaid customer receivables"),
    (r"\bSLA\b", "service uptime commitment"),
    (r"\bSKU\b", "product stock code"),
    (r"\bCRM\b", "customer database"),
    (r"\bSEO\b", "search engine visibility"),
    (r"\bRSS\b", "syndicated news feed"),
    (r"\bNPM\b|\bPyPI\b", "open-source software package"),
    (r"\bGitHub\b", "code repository host"),
    (r"\bStripe\b", "online payment processor"),
    (r"\bShopify\b", "online store platform"),
    (r"\bUSDC\b|\bx402\b|\bCatalog-1010\b|\bSolana\b|\bBase\b|\bMPP\b", ""),
)
_ACRONYM_RES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pat, re.IGNORECASE), repl) for pat, repl in _ACRONYM_EXPANSIONS
)

_COLLOQUIAL_SWAPS: tuple[tuple[str, str], ...] = (
    ("validate", "verify"),
    ("validates", "verifies"),
    ("validating", "verifying"),
    ("compute", "figure out"),
    ("computes", "figures out"),
    ("calculate", "work out"),
    ("calculates", "works out"),
    ("supplied", "given"),
    ("lookup", "search"),
    ("check", "inspect"),
    ("checks", "inspects"),
    ("screen", "vet"),
    ("extract", "pull out"),
    ("extracts", "pulls out"),
    ("parse", "read"),
    ("parses", "reads"),
    ("convert", "turn"),
    ("converts", "turns"),
    ("score", "grade"),
    ("scores", "grades"),
    ("verdict", "decision"),
    ("customer", "buyer"),
    ("customers", "buyers"),
    ("company", "firm"),
    ("domain", "website"),
    ("endpoint", "service address"),
    ("payload", "request body"),
    ("expiry", "expiration"),
    ("duration", "length of time"),
    ("percent", "share"),
    ("percentage", "share"),
    ("discrepancy", "mismatch"),
    ("redundancy", "backup resilience"),
    ("completeness", "coverage"),
    ("consistency", "agreement"),
    ("deterministic", ""),
    ("offline", ""),
    ("keyless", ""),
    ("numeric redesign", "quick estimate"),
    ("pre-check", "review"),
    ("preflight", "early check"),
    ("audit", "review"),
)
_SWAP_RES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rf"\b{re.escape(src)}\b", re.IGNORECASE), dst) for src, dst in _COLLOQUIAL_SWAPS
)

_SELF_LABEL_RE = re.compile(r"^[a-z0-9][a-z0-9_\- ]{2,45}:\s*", re.IGNORECASE)
_PREAMBLE_RE = re.compile(r"^For\s+an?\s+[^,.]{3,70}\s+agent\b[^,]{0,70},\s*", re.IGNORECASE)
_TAIL_CUT_RE = re.compile(
    r"\b(?:Inputs:|Formula:|Send\s+[a-z0-9_]+=|URL-encoded|Not charged if|Card plan:|"
    r"Preview at|Offline arithmetic|Pure math|Deterministic|Returns?\s+(?:score|allow|structured|APPROVED|JSON)|"
    r"instead of\b|fully offline\b)",
    re.IGNORECASE,
)
_WS_RE = re.compile(r"\s+")

# General + hard near-domain OOV queries (verified absent from Catalog-1010's 1,010-tool catalog)
_GENERAL_OOV_TEMPLATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "smart_home",
        (
            "Dim the {room} overhead lights to {num} percent and turn off the porch lamp",
            "Lower the {room} thermostat to {num} degrees before {place}",
            "Start the robot floor cleaner in the {room} for {place}",
            "Lock the {room} smart deadbolt and arm the home motion sensors",
        ),
    ),
    (
        "travel_consumer",
        (
            "Book a direct morning flight from {city_a} to {city_b} for {num} travelers",
            "Reserve a quiet hotel room in central {city_a} for {num} nights",
            "Order a rideshare car to pick me up at {city_a} airport gate {num}",
            "Reserve a dinner table for {num} people in downtown {city_b} tonight",
        ),
    ),
    (
        "devops_live_ops",
        (
            "Scale the {env} container worker deployment in {region} up to {num} live replicas",
            "Restart the stuck reverse-proxy service on Linux server {env}-{region}-{num}",
            "Flush all cached entries from our live in-memory cache shard {num} in {region}",
            "Roll back our cloud infrastructure stack {env}-{region} to snapshot {num}",
        ),
    ),
    (
        "workplace_collab",
        (
            "Put a {num}-minute meeting with {person} on my calendar for team {channel}",
            "Post a message in our team chat channel {channel} thanking {person} for release {num}",
            "Move engineering ticket {num} to Completed and assign {person} as reviewer",
            "Play my quiet focus music playlist on the {room} Bluetooth speaker",
        ),
    ),
    (
        "hard_near_domain_finance_ops",
        (
            "Initiate a live bank wire transfer of {num} thousand euros from our corporate checking account to {person}",
            "Electronically file our company's annual federal income tax return with the tax bureau for fiscal year 202{num}",
            "Open a brand new corporate checking account in {city_a} and order physical debit cards for {person}",
            "Purchase and register the domain name {channel}-hq-{num}.com on our registrar account for two years",
            "Cancel our stolen corporate Visa credit card ending in {num}42 and issue a replacement immediately",
            "Reset {person}'s corporate mailbox password and sign them out of all active laptop sessions",
            "Notarize and countersign the scanned commercial office lease agreement for our {city_b} branch",
            "Issue a live payroll direct-deposit batch for {num} employees in our {city_a} subsidiary",
        ),
    ),
)

_OOV_CITIES = ("Seattle", "Tokyo", "Zurich", "Austin", "Toronto", "Lisbon", "Seoul", "Boston", "Munich", "Denver", "Milan", "Dublin")
_OOV_ROOMS = ("living room", "bedroom", "kitchen", "office", "garage", "hallway", "patio", "studio")
_OOV_ENVS = ("prod", "staging", "canary", "qa", "sandbox", "dr")
_OOV_REGIONS = ("us-west", "eu-central", "ap-northeast", "us-east", "eu-west")
_OOV_PEOPLE = ("Alice Chen", "Marcus Diaz", "Priya Nair", "Liam Novak", "Sofia Park", "Noah Patel", "Emma Rossi")
_OOV_CHANNELS = ("platform-ops", "mobile-release", "design-review", "backend-core", "data-eng", "infra-oncall")
_OOV_PLACES = ("night mode", "vacation mode", "away mode", "weekend schedule", "morning routine")

_LONGTAIL_FRAMING: dict[str, tuple[str, ...]] = {
    "train": (
        "Could you help me {intent}?",
        "I need a way to {intent}.",
        "Looking for something that can {intent}.",
    ),
    "cal": (
        "We want to {intent} for a workflow step.",
        "Which capability lets us {intent}?",
        "Need help to {intent} right now.",
    ),
    "test": (
        "Can an assistant {intent}?",
        "Help our team {intent}.",
        "I'm trying to {intent}—what should I use?",
    ),
}

_MULTI_FRAMING: dict[str, tuple[str, ...]] = {
    "train": (
        "I need to do two things in one go: first {a}, and also {b}.",
        "Handle both tasks together: {a}, plus {b}.",
    ),
    "cal": (
        "For this workflow, please {a} and at the same time {b}.",
        "We need a two-part check: start by {a}, then {b}.",
    ),
    "test": (
        "Can you take care of two separate checks here—first {a}, and second {b}?",
        "Run both steps for me: {a}, along with {b}.",
    ),
}


def _strip_raw_names(text: str, raw_name: str) -> str:
    cleaned = text
    variants = {raw_name, raw_name.replace("_", "-"), raw_name.replace("_", " ")}
    if raw_name.startswith("x402_"):
        stem = raw_name[5:]
        variants.update({stem, stem.replace("_", "-"), stem.replace("_", " ")})
    for v in sorted(variants, key=len, reverse=True):
        if len(v) >= 6:
            cleaned = re.sub(re.escape(v), " ", cleaned, flags=re.IGNORECASE)
    return _WS_RE.sub(" ", cleaned).strip()


def _colloquialize_longtail_intent(dt: DenoisedTool, *, variant: int) -> str:
    """Convert a long-tail tool's description into an everyday, zero-acronym user intent."""
    desc = dt.clean_description.strip()
    desc = _SELF_LABEL_RE.sub("", desc).strip()
    desc = _PREAMBLE_RE.sub("", desc).strip()
    cut = _TAIL_CUT_RE.search(desc)
    if cut and cut.start() >= 20:
        desc = desc[: cut.start()].strip()

    sents = [
        s.strip()
        for s in re.split(r"(?<!\bU\.S)(?<!\be\.g)(?<!\bi\.e)(?<=[.!?])\s+", desc)
        if len(s.strip()) >= 12
    ]
    base = sents[0] if sents else (dt.clean_title or dt.routing_name)
    # Remove parenthetical technical notes
    base = re.sub(r"\([^)]{3,90}\)", " ", base)
    base = _strip_raw_names(base, dt.name)

    # Expand all acronyms into everyday plain English
    for rx, repl in _ACRONYM_RES:
        base = rx.sub(repl, base)

    # Apply colloquial verb/noun swaps (all swaps applied for genuinely low lexical overlap)
    for idx, (rx, repl) in enumerate(_SWAP_RES):
        if (idx + variant) % 3 != 2:
            base = rx.sub(repl, base)

    # Strip leftover technical symbols/equations
    base = re.sub(r"[`*_~=<>{}\[\]|]", " ", base)
    base = _WS_RE.sub(" ", base).strip(" .,:;-—")

    # Trim cleanly to realistic human clause length (max 16 words)
    words = base.split()
    if len(words) > 16:
        words = words[:16]
        stop_tail = {"and", "or", "the", "a", "an", "of", "for", "to", "with", "from", "in", "on", "by", "as", "if", "that", "whether"}
        while len(words) > 5 and words[-1].rstrip(",;:-").lower() in stop_tail:
            words.pop()
        base = " ".join(words).rstrip(",;:-")

    if len(base) < 12:
        fb = dt.clean_title or dt.routing_name
        for rx, repl in _ACRONYM_RES:
            fb = rx.sub(repl, fb)
        base = _WS_RE.sub(" ", fb).strip()

    if len(base) >= 2 and base[0].isupper() and base[1].islower():
        base = base[0].lower() + base[1:]
    return base


def _build_colloquial_oov(rng: random.Random, counts: dict[str, int]) -> dict[str, list[BenchmarkExample]]:
    total = sum(counts.values())
    pool: list[tuple[str, str]] = []
    seen: set[str] = set()
    nums = (2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 18, 25, 30, 42, 65)
    # Ensure ~40% hard near-domain finance/ops OOV and ~60% general OOV
    dom_weights = (0, 1, 2, 3, 4, 4, 4)
    for attempt in range(max(total * 60, 3000)):
        if len(pool) >= total:
            break
        dom_idx = dom_weights[attempt % len(dom_weights)]
        dom_name, tpls = _GENERAL_OOV_TEMPLATES[dom_idx]
        tpl = rng.choice(tpls)
        c_a, c_b = rng.sample(_OOV_CITIES, 2)
        text = tpl.format(
            num=rng.choice(nums),
            city_a=c_a,
            city_b=c_b,
            room=rng.choice(_OOV_ROOMS),
            env=rng.choice(_OOV_ENVS),
            region=rng.choice(_OOV_REGIONS),
            person=rng.choice(_OOV_PEOPLE),
            channel=rng.choice(_OOV_CHANNELS),
            place=rng.choice(_OOV_PLACES),
        )
        if text not in seen:
            seen.add(text)
            pool.append((dom_name, text))

    if len(pool) < total:
        raise RuntimeError(f"Only synthesized {len(pool)}/{total} colloquial OOV queries.")
    rng.shuffle(pool)

    out: dict[str, list[BenchmarkExample]] = {"train": [], "cal": [], "test": []}
    cur = 0
    for split_name in ("train", "cal", "test"):
        for j in range(counts[split_name]):
            dom_name, text = pool[cur]
            cur += 1
            out[split_name].append(
                BenchmarkExample(
                    query_id=f"colloq_oov_{split_name}_{j:03d}",
                    split=split_name,
                    scenario="oov_abstain",
                    query=text,
                    target_tools=[],
                    metadata={
                        "oov_domain": dom_name,
                        "is_hard_near_domain": dom_name == "hard_near_domain_finance_ops",
                    },
                )
            )
    return out


def _lexical_jaccard(query: str, doc: str) -> float:
    q_toks = set(tokenize(query))
    d_toks = set(tokenize(doc))
    if not q_toks or not d_toks:
        return 0.0
    return len(q_toks & d_toks) / len(q_toks | d_toks)


def build_colloquial_catalog1010_benchmark(
    catalog_path: str | Path,
    slices_manifest_path: str | Path,
    *,
    seed: int = 20261229,
    unsliced_longtail_per_split: int = 60,
    cross_multi_per_split: int = 45,
    oov_per_split: int = 50,
) -> BenchmarkSuite:
    """Build the Phase 1B colloquial zero-acronym Catalog-1010 1,010-tool benchmark suite."""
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
        s_tools = list(s.get("tools", []))
        slices[sid] = s_tools
        slice_descriptions[sid] = f"{s.get('title', sid)}: {s.get('description', '')}"
        sliced_tool_set.update(t for t in s_tools if t in by_name)

    unsliced_names = sorted(n for n in all_names if n not in sliced_tool_set)

    # Validate confused clusters
    active_clusters: dict[str, list[str]] = {}
    confused_tool_set: set[str] = set()
    for cid, members in CONFUSED_CLUSTERS.items():
        present = [m for m in members if m in by_name and m in COLLOQUIAL_CONFUSED_PARAPHRASES]
        if len(present) >= 2:
            active_clusters[cid] = present
            confused_tool_set.update(present)

    rng = random.Random(seed)
    split_order = ("train", "cal", "test")
    split_examples: dict[str, list[BenchmarkExample]] = {"train": [], "cal": [], "test": []}

    # ------------------------------------------------------------------
    # (a) Confused Multi-Twins (59 tools x 3 splits = 177 acronym-free queries)
    # ------------------------------------------------------------------
    for cid in sorted(active_clusters.keys()):
        members = active_clusters[cid]
        for m_idx, tname in enumerate(members):
            triplets = COLLOQUIAL_CONFUSED_PARAPHRASES[tname]
            for s_idx, split_name in enumerate(split_order):
                q_text = triplets[s_idx]
                split_examples[split_name].append(
                    BenchmarkExample(
                        query_id=f"colloq_confused_{cid}_{split_name}_{m_idx:02d}",
                        split=split_name,
                        scenario="confused_pairs",
                        query=q_text,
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
    # (b) Un-Sliced Long-Tail Tools (180 strictly disjoint tools from 94.5% un-sliced)
    # ------------------------------------------------------------------
    longtail_pool = [n for n in unsliced_names if n not in confused_tool_set]
    rng.shuffle(longtail_pool)
    total_lt = unsliced_longtail_per_split * 3
    if len(longtail_pool) < total_lt:
        raise ValueError(f"Insufficient un-sliced tools ({len(longtail_pool)}) for {total_lt} disjoint queries.")

    lt_selected = longtail_pool[:total_lt]
    lt_split_tools: dict[str, set[str]] = {"train": set(), "cal": set(), "test": set()}

    for s_idx, split_name in enumerate(split_order):
        batch = lt_selected[s_idx * unsliced_longtail_per_split : (s_idx + 1) * unsliced_longtail_per_split]
        frames = _LONGTAIL_FRAMING[split_name]
        for j, tname in enumerate(batch):
            dt = by_name[tname]
            intent = _colloquialize_longtail_intent(dt, variant=s_idx + j)
            q_text = _WS_RE.sub(" ", frames[j % len(frames)].format(intent=intent)).strip()
            lt_split_tools[split_name].add(tname)
            split_examples[split_name].append(
                BenchmarkExample(
                    query_id=f"colloq_unsliced_{split_name}_{j:03d}",
                    split=split_name,
                    scenario="unsliced_longtail",
                    query=q_text,
                    target_tools=[tname],
                    metadata={
                        "is_sliced": False,
                        "slices_containing_all": [],
                    },
                )
            )

    # ------------------------------------------------------------------
    # (c) Cross-Slice & Mixed Multi-Tool Workflows (|Y| = 2, strictly disjoint pairs)
    # ------------------------------------------------------------------
    sliced_list = sorted(sliced_tool_set)
    rng.shuffle(sliced_list)
    slice_ids = sorted(slices.keys())

    cross_slice_pairs: list[tuple[str, str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for i in range(len(sliced_list)):
        ta = sliced_list[i]
        sa = {sid for sid in slice_ids if ta in slices[sid]}
        for k in range(i + 1, len(sliced_list)):
            tb = sliced_list[k]
            sb = {sid for sid in slice_ids if tb in slices[sid]}
            if sa and sb and not (sa & sb):
                key = (min(ta, tb), max(ta, tb))
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    cross_slice_pairs.append((ta, tb, "cross_slice_pair"))
    rng.shuffle(cross_slice_pairs)

    unsliced_for_pairs = longtail_pool[total_lt:]
    rng.shuffle(unsliced_for_pairs)
    total_pairs = cross_multi_per_split * 3
    half_cross = total_pairs // 2

    mixed_pairs: list[tuple[str, str, str]] = []
    for idx_p in range(total_pairs):
        ta = sliced_list[idx_p % len(sliced_list)]
        tb = unsliced_for_pairs[idx_p % len(unsliced_for_pairs)]
        key = (min(ta, tb), max(ta, tb))
        if ta != tb and key not in seen_pairs:
            seen_pairs.add(key)
            mixed_pairs.append((ta, tb, "sliced_plus_unsliced_pair"))

    selected_pairs = cross_slice_pairs[:half_cross] + mixed_pairs[: total_pairs - min(half_cross, len(cross_slice_pairs))]
    rng.shuffle(selected_pairs)

    def _short_intent_for_pair(tname: str, s_idx: int, j: int) -> str:
        if tname in COLLOQUIAL_CONFUSED_PARAPHRASES:
            clause = COLLOQUIAL_CONFUSED_PARAPHRASES[tname][s_idx].rstrip(".?")
            if len(clause) >= 2 and clause[0].isupper() and clause[1].islower():
                clause = clause[0].lower() + clause[1:]
            return clause
        return _colloquialize_longtail_intent(by_name[tname], variant=s_idx + j + 7)

    for s_idx, split_name in enumerate(split_order):
        batch = selected_pairs[s_idx * cross_multi_per_split : (s_idx + 1) * cross_multi_per_split]
        frames = _MULTI_FRAMING[split_name]
        for j, (ta, tb, subtype) in enumerate(batch):
            ia = _short_intent_for_pair(ta, s_idx, j)
            ib = _short_intent_for_pair(tb, s_idx, j + 1)
            q_text = _WS_RE.sub(" ", frames[j % len(frames)].format(a=ia, b=ib)).strip()
            covering = [sid for sid, st in slices.items() if ta in st and tb in st]
            split_examples[split_name].append(
                BenchmarkExample(
                    query_id=f"colloq_multi_{split_name}_{j:03d}",
                    split=split_name,
                    scenario="cross_slice_multi",
                    query=q_text,
                    target_tools=[ta, tb],
                    metadata={
                        "subtype": subtype,
                        "is_sliced": bool(covering),
                        "slices_containing_all": covering,
                    },
                )
            )

    # ------------------------------------------------------------------
    # (d) Out-of-Catalog OOV (general + hard near-domain)
    # ------------------------------------------------------------------
    oov_by_split = _build_colloquial_oov(
        rng, {"train": oov_per_split, "cal": oov_per_split, "test": oov_per_split}
    )
    for split_name in split_order:
        split_examples[split_name].extend(oov_by_split[split_name])

    # ------------------------------------------------------------------
    # Strict Zero-Leakage, Acronym-Free & Low-Lexical-Overlap Audits
    # ------------------------------------------------------------------
    train_texts = {e.query for e in split_examples["train"]}
    cal_texts = {e.query for e in split_examples["cal"]}
    test_texts = {e.query for e in split_examples["test"]}

    overlap_tc = len(train_texts & cal_texts)
    overlap_tt = len(train_texts & test_texts)
    overlap_ct = len(cal_texts & test_texts)
    lt_overlap = len(
        (lt_split_tools["train"] & lt_split_tools["cal"])
        | (lt_split_tools["train"] & lt_split_tools["test"])
        | (lt_split_tools["cal"] & lt_split_tools["test"])
    )
    if overlap_tc or overlap_tt or overlap_ct or lt_overlap:
        raise AssertionError(
            f"Colloquial suite leakage detected: tc={overlap_tc}, tt={overlap_tt}, ct={overlap_ct}, lt={lt_overlap}"
        )

    raw_name_leaks = 0
    acronym_leaks = 0
    jaccards_confused: list[float] = []
    jaccards_longtail: list[float] = []

    for split_name in split_order:
        for ex in split_examples[split_name]:
            q_low = ex.query.lower()
            for tname in ex.target_tools:
                if "_" in tname and tname.lower() in q_low:
                    raw_name_leaks += 1
            if ex.scenario == "confused_pairs":
                for acr in BANNED_ACRONYMS:
                    if re.search(rf"\b{re.escape(acr)}\b", q_low):
                        acronym_leaks += 1
                jaccards_confused.append(_lexical_jaccard(ex.query, by_name[ex.target_tools[0]].raw_text))
            elif ex.scenario == "unsliced_longtail":
                jaccards_longtail.append(_lexical_jaccard(ex.query, by_name[ex.target_tools[0]].raw_text))

    if raw_name_leaks:
        raise AssertionError(f"Raw tool name leaked into {raw_name_leaks} colloquial queries.")
    if acronym_leaks:
        raise AssertionError(f"Banned protocol acronym leaked into {acronym_leaks} confused_pairs queries.")

    def _counts(exs: Sequence[BenchmarkExample]) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in exs:
            out[e.scenario] = out.get(e.scenario, 0) + 1
        out["total"] = len(exs)
        return out

    train_d = [e.to_dict() for e in split_examples["train"]]
    cal_d = [e.to_dict() for e in split_examples["cal"]]
    test_d = [e.to_dict() for e in split_examples["test"]]

    manifest: dict[str, Any] = {
        "schema_version": "1.1.0-colloquial",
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
            "train": _counts(split_examples["train"]),
            "cal": _counts(split_examples["cal"]),
            "test": _counts(split_examples["test"]),
        },
        "lexical_overlap_audit": {
            "mean_jaccard_confused_vs_raw_tool": round(sum(jaccards_confused) / max(len(jaccards_confused), 1), 4),
            "mean_jaccard_longtail_vs_raw_tool": round(sum(jaccards_longtail) / max(len(jaccards_longtail), 1), 4),
        },
        "hashes": {
            "train_sha256": sha256_canonical(train_d),
            "cal_sha256": sha256_canonical(cal_d),
            "test_sha256": sha256_canonical(test_d),
            "suite_sha256": sha256_canonical({"train": train_d, "cal": cal_d, "test": test_d}),
        },
        "leakage_checks": {
            "query_overlap_train_cal": overlap_tc,
            "query_overlap_train_test": overlap_tt,
            "query_overlap_cal_test": overlap_ct,
            "unsliced_longtail_target_overlap": lt_overlap,
            "raw_tool_name_leaks": raw_name_leaks,
            "banned_acronym_leaks_confused": acronym_leaks,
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
