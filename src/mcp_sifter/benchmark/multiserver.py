"""240-Tool Multi-Server Open-Source MCP Aggregated Catalog & Evaluation Suite (Phase 1C).

Aggregates 7 realistic open-source MCP servers into one 240-tool enterprise gateway catalog:
  1. `github` (36 tools)
  2. `postgres` (34 tools)
  3. `slack` (34 tools)
  4. `stripe` (36 tools)
  5. `filesystem` (32 tools)
  6. `playwright` (34 tools)
  7. `kubernetes` (34 tools)

Each server carries realistic `inputSchema`, verbose `outputSchema`, `_meta`, `annotations`
(`readOnlyHint`, `destructiveHint`, `idempotentHint`), server-specific auth/RBAC/idempotency
boilerplate footers, and intra-server confused twin clusters (14 clusters, 48 tools).

Builds a strictly separated `train / cal / test` (`180 / 180 / 180` = 540 queries; `n_cal = 120`
atomic single-intent ID queries + `30` cross-server 2-tool workflows + `30` OOV with `20/30 = 66.7%`
hard near-domain OOV), zero description slicing, `< 30%` content-token overlap, and SHA-256 manifest.
"""

from __future__ import annotations

import random
import re
from typing import Any, Sequence

from ..catalog import sha256_canonical
from ..denoiser import DenoisedTool, SchemaDenoiser
from ..encoders import tokenize
from ..splitter import _STOPWORDS
from .dataset import BenchmarkExample, BenchmarkSuite

_SERVER_BOILERPLATE: dict[str, str] = {
    "github": (
        "Requires a scoped GitHub Personal Access Token or GitHub App installation token with "
        "repository permissions. Respects secondary REST/GraphQL rate limits and returns "
        "X-GitHub-Request-Id audit metadata on every response."
    ),
    "postgres": (
        "Executes over the configured PostgreSQL TLS connection pool with statement_timeout=15000ms "
        "and application_name=mcp-gateway. Connection credentials are managed by the host secret "
        "provider and are never accepted inline."
    ),
    "slack": (
        "Authenticates via Slack Bot OAuth token (xoxb) under workspace rate-limit tier rules. "
        "All channel and user identifiers follow Slack Web API conventions and include request "
        "correlation headers in response metadata."
    ),
    "stripe": (
        "Calls Stripe REST API version 2026-10-28 using restricted merchant secret credentials. "
        "Mutating calls automatically attach an Idempotency-Key header and adhere to PCI-DSS "
        "tokenized scope rules without handling raw PAN digits."
    ),
    "filesystem": (
        "Operates strictly inside the sandboxed workspace root paths allowlisted at MCP server "
        "startup. Symlink escapes outside allowed roots are rejected prior to I/O execution."
    ),
    "playwright": (
        "Drives the isolated Chromium browser context attached to the active MCP session. "
        "Waits for actionable DOM stability before returning structured accessibility or "
        "network telemetry payloads."
    ),
    "kubernetes": (
        "Communicates with the Kubernetes API server using the active kubeconfig context and "
        "service-account RBAC bindings. Mutating workload operations record a standard "
        "kubernetes.io/change-cause audit annotation."
    ),
}


# Compact declarative tool specs: (tool_name, title, clean_core_desc, properties_spec, required_keys, read_only, destructive, situational_queries_triplet)
# properties_spec maps arg_name -> (json_type, short_desc)
ToolSpec = tuple[
    str,
    str,
    str,
    dict[str, tuple[str, str]],
    tuple[str, ...],
    bool,
    bool,
    tuple[str, str, str],
]


def _p(**kwargs: tuple[str, str]) -> dict[str, tuple[str, str]]:
    return dict(kwargs)


MULTISERVER_TOOL_SPECS: tuple[ToolSpec, ...] = (
    # ==================== 1. GITHUB (36 tools) ====================
    ("github__get_repository", "GitHub Get Repository", "Fetch repository metadata including default branch, visibility, stars, forks, and archive status.",
     _p(owner=("string", "Repository owner"), repo=("string", "Repository name")), ("owner", "repo"), True, False,
     ("Check default branch and visibility flags for an org repo.", "Look up basic repository details and whether it is archived.", "Pull overview stats and default branch name for one codebase.")),
    ("github__search_repositories", "GitHub Search Repositories", "Search repositories across GitHub by keyword, language, topic, and star threshold.",
     _p(query=("string", "Search query qualifiers"), sort=("string", "stars, forks, or updated"), per_page=("integer", "Results per page")), ("query",), True, False,
     ("Find open-source projects written in Rust matching a topic keyword.", "Discover top-starred codebases on a subject.", "Query global repositories filtered by primary language and activity.")),
    ("github__list_branches", "GitHub List Branches", "List branch names, head commit SHAs, and branch-protection flags in a repository.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), protected_only=("boolean", "Filter protected branches"), page=("integer", "Page")), ("owner", "repo"), True, False,
     ("Show active git branches and which ones enforce protection rules.", "Enumerate all branch refs and tip SHAs in our repo.", "Check existing release branches in the codebase.")),
    ("github__create_branch", "GitHub Create Branch", "Create a new git branch ref pointing at a specified source commit SHA.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), branch=("string", "New branch name"), from_sha=("string", "Base commit SHA")), ("owner", "repo", "branch", "from_sha"), False, False,
     ("Cut a fresh feature branch off a specific commit hash.", "Spin up a hotfix branch ref from main's latest revision.", "Create a new remote branch starting at a known commit.")),
    ("github__delete_branch", "GitHub Delete Branch", "Delete an unmerged or merged git branch reference from a remote repository.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), branch=("string", "Branch name to remove")), ("owner", "repo", "branch"), False, True,
     ("Clean up a stale remote topic branch that already landed.", "Remove an obsolete preview branch ref from the repo.", "Prune a leftover upstream feature ref after shipping.")),
    ("github__list_commits", "GitHub List Commits", "List commit history on a branch or file path with author, timestamp, and message summary.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), sha_or_branch=("string", "Branch or SHA"), path=("string", "Optional file filter"), page=("integer", "Page")), ("owner", "repo"), True, False,
     ("Browse recent change history touching a specific source folder.", "Show the latest twenty revisions landed on our main branch.", "Pull chronological commit log entries for a repo.")),
    ("github__get_commit_diff", "GitHub Get Commit Diff", "Retrieve unified patch diff and changed file statistics for a single commit SHA.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), sha=("string", "Commit SHA")), ("owner", "repo", "sha"), True, False,
     ("Show exact line additions and deletions inside one specific revision hash.", "Inspect the patch introduced by a single git commit.", "Open the file-level diff for one commit identifier.")),
    ("github__compare_commits", "GitHub Compare Commits", "Compare two branches, tags, or commit SHAs to see ahead/behind counts and combined diff.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), base=("string", "Base ref"), head=("string", "Head ref")), ("owner", "repo", "base", "head"), True, False,
     ("See every change accumulated between last week's release tag and main.", "Check how many revisions our staging ref sits ahead of production.", "Diff two release tags across the repository.")),
    ("github__get_file_contents", "GitHub Get Remote File", "Read raw file content or directory listing from a repository at a given ref.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), path=("string", "Path in repo"), ref=("string", "Branch, tag, or SHA")), ("owner", "repo", "path"), True, False,
     ("Fetch a configuration file straight from a remote branch without cloning.", "Read a source file at a pinned git tag on GitHub.", "Grab the raw text of a file inside an upstream repo.")),
    ("github__create_or_update_file", "GitHub Commit Single File", "Create or update one file directly on a remote branch with a commit message.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), path=("string", "Target path"), content=("string", "UTF-8 content"), message=("string", "Commit summary"), branch=("string", "Target branch"), prev_sha=("string", "Blob SHA when updating")), ("owner", "repo", "path", "content", "message", "branch"), False, False,
     ("Push a single-file documentation edit straight onto a remote branch.", "Commit an updated version manifest directly to a hosted repo.", "Write a new config file into a remote branch via API.")),
    ("github__search_code", "GitHub Search Code", "Search source code lines across repositories using identifier, path, or extension qualifiers.",
     _p(query=("string", "Code search expression"), page=("integer", "Page")), ("query",), True, False,
     ("Find every hosted repository file calling a deprecated helper symbol.", "Locate occurrences of an internal constant across all org codebases.", "Grep remote repositories for a specific import string.")),
    ("github__list_issues", "GitHub List Issues", "List repository issues filtered by state, assignee, milestone, or label names.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), state=("string", "open, closed, or all"), labels=("string", "Comma-separated labels"), assignee=("string", "Username")), ("owner", "repo"), True, False,
     ("Show all open bug tickets tagged for a specific engineer in our repo.", "List unresolved issues carrying the high-priority label.", "Pull open backlog tickets assigned to a milestone.")),
    ("github__search_issues", "GitHub Search Issues Global", "Run full-text and qualifier search across issues in one or multiple organizations.",
     _p(query=("string", "Issue search query"), sort=("string", "created, updated, comments")), ("query",), True, False,
     ("Find bug reports mentioning memory leaks across every repo in our org.", "Full-text search issue discussions for a specific error phrase.", "Locate tickets matching keywords across multiple projects.")),
    ("github__get_issue", "GitHub Get Issue Detail", "Fetch full body, labels, assignees, and state of one numbered issue.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), issue_number=("integer", "Issue number")), ("owner", "repo", "issue_number"), True, False,
     ("Open ticket `#412` and read its full problem description and tags.", "Fetch details and current assignees for one specific issue ID.", "Read the original report on a single numbered bug ticket.")),
    ("github__create_issue", "GitHub Create Issue", "Open a new issue with title, Markdown body, optional labels, and assignees.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), title=("string", "Issue title"), body=("string", "Markdown body"), labels=("string", "Optional comma labels")), ("owner", "repo", "title", "body"), False, False,
     ("File a new bug report in our backend tracker with repro notes.", "Open a fresh engineering ticket describing an outage.", "Log a new feature request issue on the project board.")),
    ("github__update_issue", "GitHub Update Issue", "Modify an existing issue's title, body, open/closed state, or assignee list.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), issue_number=("integer", "Issue number"), state=("string", "open or closed"), title=("string", "Updated title"), body=("string", "Updated body")), ("owner", "repo", "issue_number"), False, False,
     ("Close an already-fixed bug ticket and revise its summary heading.", "Edit the description or status of an existing numbered issue.", "Reopen a regression ticket and update its details.")),
    ("github__add_issue_comment", "GitHub Add Issue Comment", "Post a new Markdown comment onto an existing issue or pull request thread.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), issue_number=("integer", "Issue/PR number"), body=("string", "Comment text")), ("owner", "repo", "issue_number", "body"), False, False,
     ("Leave a root-cause update note on an open ticket thread.", "Reply on bug `#209` with diagnostic findings.", "Append a status comment to an existing issue conversation.")),
    ("github__list_issue_comments", "GitHub List Issue Comments", "Retrieve chronological discussion comments posted on an issue.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), issue_number=("integer", "Issue number"), page=("integer", "Page")), ("owner", "repo", "issue_number"), True, False,
     ("Read all replies and discussion notes under ticket `#88`.", "Pull the comment thread history on a bug report.", "See what reviewers discussed in the replies of an issue.")),
    ("github__set_issue_labels", "GitHub Set Issue Labels", "Attach or replace classification labels on a repository issue or pull request.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), issue_number=("integer", "Issue number"), labels=("string", "Comma-separated label names")), ("owner", "repo", "issue_number", "labels"), False, False,
     ("Tag ticket `#315` with `severity:high` and `billing`.", "Apply triage category tags onto an incoming bug issue.", "Replace the label set on an open tracker item.")),
    ("github__list_milestones", "GitHub List Milestones", "List project release milestones with due dates and open/closed issue progress counts.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), state=("string", "open, closed, all")), ("owner", "repo"), True, False,
     ("Check completion progress and deadlines across upcoming release milestones.", "Show active sprint milestones and remaining ticket counts.", "List open roadmap milestones in the repository.")),
    ("github__list_pull_requests", "GitHub List Pull Requests", "List pull requests in a repository filtered by open/closed state, base branch, or head branch.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), state=("string", "open, closed, all"), base=("string", "Target base branch")), ("owner", "repo"), True, False,
     ("Show all open code changes targeting the `main` branch.", "List active pull requests waiting to land on our release branch.", "Enumerate open PRs inside one repository.")),
    ("github__search_pull_requests", "GitHub Search Pull Requests", "Search pull requests across repositories by author, review status, draft state, or text.",
     _p(query=("string", "PR qualifier query"), sort=("string", "updated or created")), ("query",), True, False,
     ("Find all unreviewed non-draft PRs authored by a teammate across the org.", "Search merged code changes mentioning authentication across repos.", "Locate pull requests matching review-needed filters org-wide.")),
    ("github__get_pull_request", "GitHub Get Pull Request", "Fetch pull request metadata, mergeability status, CI check state, and branch refs.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), pull_number=("integer", "PR number")), ("owner", "repo", "pull_number"), True, False,
     ("Check if PR `#512` has merge conflicts or failing status checks.", "Inspect metadata, base branch, and merge readiness on one pull request.", "Look up the summary and mergeable flag of a numbered PR.")),
    ("github__get_pull_request_diff", "GitHub Get Pull Request Diff", "Fetch changed files and unified code patch diffs for a pull request.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), pull_number=("integer", "PR number")), ("owner", "repo", "pull_number"), True, False,
     ("Read the actual code lines modified across files in PR `#512`.", "Pull the full unified patch diff for a pull request under review.", "Inspect every source hunk changed by an open PR.")),
    ("github__create_pull_request", "GitHub Create Pull Request", "Open a new pull request proposing changes from a head branch into a base branch.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), title=("string", "PR title"), head=("string", "Source branch"), base=("string", "Target branch"), body=("string", "PR description"), draft=("boolean", "Open as draft")), ("owner", "repo", "title", "head", "base"), False, False,
     ("Open a code review proposal merging our topic branch into `main`.", "Submit a draft pull request from my feature branch with release notes.", "Create a new PR between two branches in our repo.")),
    ("github__submit_pr_review", "GitHub Submit PR Review", "Submit an formal approve, request-changes, or comment review verdict on a pull request.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), pull_number=("integer", "PR number"), event=("string", "APPROVE, REQUEST_CHANGES, or COMMENT"), body=("string", "Review summary")), ("owner", "repo", "pull_number", "event"), False, False,
     ("Record an official approval sign-off on pull request `#144`.", "Block a PR with a formal changes-requested review note.", "Submit a structured code-review verdict on an open PR.")),
    ("github__merge_pull_request", "GitHub Merge Pull Request", "Merge an approved pull request using merge commit, squash, or rebase strategy.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), pull_number=("integer", "PR number"), merge_method=("string", "merge, squash, or rebase")), ("owner", "repo", "pull_number"), False, True,
     ("Squash-and-land pull request `#144` into the target branch now.", "Complete the merge on an approved PR.", "Land a ready pull request using squash strategy.")),
    ("github__list_workflows", "GitHub List Actions Workflows", "List configured GitHub Actions CI/CD workflow YAML definitions in a repository.",
     _p(owner=("string", "Owner"), repo=("string", "Repo")), ("owner", "repo"), True, False,
     ("See which automated CI pipeline files are registered in this repo.", "List all Actions workflow definitions available to run.", "Show configured build and deploy pipelines in the project.")),
    ("github__list_workflow_runs", "GitHub List Workflow Runs", "List recent CI/CD execution runs filtered by workflow, branch, or pass/fail conclusion.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), branch=("string", "Optional branch"), status=("string", "completed, in_progress, failure")), ("owner", "repo"), True, False,
     ("Check recent failed CI pipeline executions on `main`.", "Show the latest build run history and pass/fail outcomes.", "Inspect recent automated test runs on a branch.")),
    ("github__trigger_workflow_dispatch", "GitHub Trigger Workflow Dispatch", "Manually dispatch a GitHub Actions workflow run on a target ref with input parameters.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), workflow_id=("string", "Workflow filename or ID"), ref=("string", "Branch or tag"), inputs_json=("string", "Optional JSON inputs")), ("owner", "repo", "workflow_id", "ref"), False, False,
     ("Kick off our manual release build pipeline on tag `v1.8.0`.", "Dispatch an on-demand CI job against the staging branch.", "Start a manual workflow_dispatch build run.")),
    ("github__get_workflow_run_logs", "GitHub Get Workflow Run Logs", "Fetch failed job step summaries and log excerpts for a specific Actions workflow run ID.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), run_id=("integer", "Workflow run ID")), ("owner", "repo", "run_id"), True, False,
     ("Pull failing step output from CI build run `9928172` to see why tests broke.", "Read error logs from a crashed Actions pipeline execution.", "Inspect console failure lines for a specific CI run ID.")),
    ("github__list_releases", "GitHub List Releases", "List published tags, changelogs, and attached asset URLs for repository releases.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), per_page=("integer", "Limit")), ("owner", "repo"), True, False,
     ("Show published version releases and their binary download assets.", "List shipped release tags and release notes for the repo.", "Check the latest official version releases published on GitHub.")),
    ("github__create_release", "GitHub Create Release", "Publish a new GitHub release and git tag with generated or custom changelog notes.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), tag_name=("string", "Version tag"), name=("string", "Release title"), body=("string", "Release notes"), prerelease=("boolean", "Mark pre-release")), ("owner", "repo", "tag_name", "name"), False, False,
     ("Cut and publish official release `v2.3.0` with markdown changelog notes.", "Ship a new pre-release tag on GitHub.", "Publish a tagged software release entry.")),
    ("github__list_dependabot_alerts", "GitHub List Dependabot Alerts", "List open vulnerable dependency alerts in a repository by severity and ecosystem.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), severity=("string", "low, medium, high, critical"), state=("string", "open, fixed, dismissed")), ("owner", "repo"), True, False,
     ("Check open critical CVE alerts flagged on our repo's third-party libraries.", "List unresolved vulnerable package warnings from Dependabot.", "See high-severity dependency security alerts in the project.")),
    ("github__list_code_scanning_alerts", "GitHub List Code Scanning Alerts", "List static analysis SAST security findings (CodeQL/SARIF) detected in repository code.",
     _p(owner=("string", "Owner"), repo=("string", "Repo"), state=("string", "open or closed")), ("owner", "repo"), True, False,
     ("Show open static-analysis security bugs caught in our first-party source code.", "List unresolved CodeQL SAST vulnerability findings.", "Check static code-scanning security warnings on the repo.")),
    ("github__list_org_members", "GitHub List Org Members", "List members and role tiers within a GitHub organization.",
     _p(org=("string", "Organization login"), role=("string", "all, admin, or member")), ("org",), True, False,
     ("Enumerate administrator accounts inside our engineering organization.", "List active developer logins belonging to the org.", "Check who currently holds org membership.")),

    # ==================== 2. POSTGRES (34 tools) ====================
    ("postgres__list_schemas", "Postgres List Schemas", "List all non-system database schemas and their owner roles.",
     _p(include_system=("boolean", "Include pg_catalog")), (), True, False,
     ("Show every logical namespace configured inside our database.", "List all user-created SQL schemas and their owners.", "See which database schemas exist on this Postgres instance.")),
    ("postgres__list_tables", "Postgres List Tables", "List tables in a schema with estimated row counts and on-disk byte sizes.",
     _p(schema=("string", "Schema name, default public")), (), True, False,
     ("Show all relational tables in `public` along with approximate row volumes and disk footprint.", "Enumerate tables and their storage sizes in a schema.", "Check which tables live inside our analytics schema.")),
    ("postgres__describe_table", "Postgres Describe Table Columns", "Inspect column names, data types, nullability, defaults, and check constraints of a table.",
     _p(schema=("string", "Schema"), table=("string", "Table name")), ("table",), True, False,
     ("Show every column type, nullable flag, and default value on the `orders` table.", "Inspect the exact field structure of one relational table.", "Look up column definitions for a Postgres table.")),
    ("postgres__list_foreign_keys", "Postgres List Foreign Keys", "List inbound and outbound foreign-key relationships and cascade rules for a table.",
     _p(schema=("string", "Schema"), table=("string", "Table name")), ("table",), True, False,
     ("See which child tables reference `customers` and whether deletes cascade.", "Map referential-integrity links around one database table.", "Inspect foreign-key dependencies on `invoices`.")),
    ("postgres__list_indexes", "Postgres List Table Indexes", "List B-tree, GIN, GiST, and vector indexes on a table with definition SQL and scan counts.",
     _p(schema=("string", "Schema"), table=("string", "Table name")), ("table",), True, False,
     ("Check which indexes exist on `events` and whether any have zero index scans.", "Show index definitions and usage counters for one table.", "Inspect existing secondary indexes on a slow table.")),
    ("postgres__list_views", "Postgres List Views", "List standard and materialized views in a schema along with their underlying SQL definitions.",
     _p(schema=("string", "Schema"), materialized_only=("boolean", "Only materialized views")), (), True, False,
     ("Show materialized reporting views and their defining queries.", "List SQL views configured in the reporting namespace.", "Inspect virtual and materialized view definitions.")),
    ("postgres__refresh_materialized_view", "Postgres Refresh Materialized View", "Trigger a `REFRESH MATERIALIZED VIEW` (optionally `CONCURRENTLY`) on a named view.",
     _p(schema=("string", "Schema"), view_name=("string", "Materialized view"), concurrently=("boolean", "Non-blocking refresh")), ("view_name",), False, False,
     ("Rebuild the cached `daily_revenue_mv` summary without locking concurrent readers.", "Refresh stale precomputed rows in a materialized reporting view.", "Run a concurrent refresh on our dashboard materialized view.")),
    ("postgres__query_readonly", "Postgres Execute Read Query", "Run a read-only `SELECT` or `WITH` SQL query inside a `READ ONLY` transaction with row cap.",
     _p(sql=("string", "Read-only SELECT query"), max_rows=("integer", "Maximum rows")), ("sql",), True, False,
     ("Run an ad-hoc `SELECT` aggregation to count yesterday's signups by country.", "Fetch rows from the database inside a safe read-only transaction.", "Query live customer records with a SQL `SELECT` statement.")),
    ("postgres__query_parameterized", "Postgres Parameterized Read Query", "Execute a read-only `SELECT` query binding positional `$1, $2` parameters safely.",
     _p(sql=("string", "Parameterized SELECT template"), params_json=("string", "JSON array of bound values")), ("sql", "params_json"), True, False,
     ("Run a prepared read query passing untrusted user filter strings as bound positional values.", "Fetch matching rows using `$1` placeholders instead of string concatenation.", "Execute a safe bind-parameter `SELECT` lookup.")),
    ("postgres__explain_query", "Postgres Explain Query Plan", "Run `EXPLAIN (FORMAT JSON)` without executing writes to inspect planner cost and join strategy.",
     _p(sql=("string", "SQL query to plan"), analyze_readonly=("boolean", "Run EXPLAIN ANALYZE in rolled-back read tx")), ("sql",), True, False,
     ("Inspect the execution plan of a slow join to see if it falls back to sequential scan.", "Check estimated query cost and index choice from the SQL planner.", "Get the JSON planner tree for a slow query.")),
    ("postgres__execute_write", "Postgres Execute Write Statement", "Execute an authorized `INSERT`, `UPDATE`, or `DELETE` DML statement and return affected row count.",
     _p(sql=("string", "DML SQL statement"), params_json=("string", "Optional bound JSON params")), ("sql",), False, True,
     ("Run an `UPDATE` statement marking expired promo codes inactive.", "Insert a new configuration record into a database table.", "Execute a mutating SQL data update and report rows touched.")),
    ("postgres__preview_write_dryrun", "Postgres Preview Write in Rollback", "Execute a DML statement inside a `BEGIN ... ROLLBACK` sandbox to preview affected row count safely.",
     _p(sql=("string", "Candidate DML SQL")), ("sql",), True, False,
     ("Test how many rows an `UPDATE` would touch inside an automatic rollback without persisting changes.", "Dry-run a risky `DELETE` statement safely before committing for real.", "Simulate a SQL write and roll back immediately.")),
    ("postgres__execute_ddl_migration", "Postgres Apply DDL Migration", "Apply a schema-altering DDL migration (`CREATE`, `ALTER`, `DROP`) inside a lock-timeout guard.",
     _p(ddl_sql=("string", "DDL SQL migration"), lock_timeout_ms=("integer", "Max lock wait ms")), ("ddl_sql",), False, True,
     ("Add a nullable column to a live table under a strict two-second lock timeout.", "Roll out a structural column addition safely online.", "Create a new index or table structure via guarded DDL.")),
    ("postgres__list_active_queries", "Postgres List Active Queries", "Inspect currently running queries from `pg_stat_activity` including duration and wait events.",
     _p(min_duration_ms=("integer", "Filter queries running longer than ms")), (), True, False,
     ("See which live SQL statements have been running longer than ten seconds right now.", "Check active database sessions and what wait events they are stuck on.", "Show long-running transactions currently tying up database workers.")),
    ("postgres__cancel_backend_query", "Postgres Cancel Stuck Query", "Send `pg_cancel_backend(pid)` to gracefully abort one runaway SQL query by process ID.",
     _p(pid=("integer", "Backend process ID"), reason=("string", "Audit reason")), ("pid",), False, True,
     ("Stop runaway backend PID `41829` that is saturating CPU without dropping the connection.", "Interrupt one hung database worker session cleanly.", "Abort an individual stuck Postgres query PID.")),
    ("postgres__list_lock_waits", "Postgres Diagnose Lock Blocking", "Identify blocked queries and the exact holding PIDs/transactions causing row or table lock contention.",
     _p(schema=("string", "Optional schema filter")), (), True, False,
     ("Find which uncommitted transaction is blocking other writers on `orders`.", "Diagnose lock-wait chains and blocking process IDs in Postgres.", "See who holds the conflicting table lock right now.")),
    ("postgres__get_slow_query_stats", "Postgres Slow Query Digest", "Read aggregated latency, call count, and shared-buffer misses from `pg_stat_statements`.",
     _p(order_by=("string", "total_time, mean_time, or calls"), limit=("integer", "Top N")), (), True, False,
     ("Rank the top ten normalized SQL queries consuming the most cumulative execution time.", "Pull historical slow-query digests from `pg_stat_statements`.", "Find queries with the worst mean latency and buffer cache misses.")),
    ("postgres__check_table_bloat", "Postgres Check Dead Tuple Bloat", "Inspect dead-tuple ratios, last autovacuum timestamps, and wasted disk bloat across tables.",
     _p(min_dead_pct=("number", "Minimum dead tuple percentage")), (), True, False,
     ("Spot tables piling up dead tuples where autovacuum has fallen behind.", "Check MVCC bloat percentages and last vacuum times.", "Audit dead-row waste across large database tables.")),
    ("postgres__run_vacuum_analyze", "Postgres Run Vacuum Analyze", "Run `VACUUM (ANALYZE)` on a specific table to reclaim dead tuples and refresh planner histograms.",
     _p(schema=("string", "Schema"), table=("string", "Table name")), ("table",), False, False,
     ("Reclaim dead row space and refresh column statistics on `events`.", "Trigger a manual non-blocking vacuum and planner stats update on one table.", "Update query-planner distribution stats after a bulk load.")),
    ("postgres__get_replication_status", "Postgres Check Replication Lag", "Inspect WAL streaming replicas, byte lag, and replay delay from `pg_stat_replication`.",
     _p(), (), True, False,
     ("Check how many megabytes or seconds our read replicas lag behind primary.", "Verify WAL streaming health across standby nodes.", "Inspect Postgres read-replica replay delay.")),
    ("postgres__get_connection_pool_stats", "Postgres Connection Pool Utilization", "Report active, idle, idle-in-transaction, and max_connections utilization percentages.",
     _p(), (), True, False,
     ("See how close we are to exhausting `max_connections` and how many sessions sit idle in transaction.", "Check database connection-slot saturation by state.", "Audit active versus idle Postgres client connections.")),
    ("postgres__list_extensions", "Postgres List Installed Extensions", "List installed and available Postgres extensions (`pgvector`, `pg_trgm`, `postgis`, `uuid-ossp`).",
     _p(), (), True, False,
     ("Check whether `pgvector` and trigram search extensions are enabled on this cluster.", "List active Postgres add-on extensions and versions.", "See which database extensions are installed.")),
    ("postgres__list_sequences", "Postgres Check Sequence Exhaustion", "Inspect sequence current values, increment steps, and remaining headroom before integer overflow.",
     _p(schema=("string", "Schema")), (), True, False,
     ("Verify none of our primary-key integer sequences are approaching 32-bit overflow.", "Check auto-increment sequence values and remaining capacity.", "Audit ID sequence headroom across tables.")),
    ("postgres__list_partitions", "Postgres List Table Partitions", "List child range/list partitions attached to a partitioned parent table with bound expressions.",
     _p(parent_table=("string", "Partitioned table name")), ("parent_table",), True, False,
     ("Check whether next month's child range partition is already attached to `audit_events`.", "Verify monthly sharded sub-tables and their date cutoffs.", "Inspect partition hierarchy on a sharded table.")),
    ("postgres__list_roles_permissions", "Postgres Audit Role Grants", "List database roles, login flags, superuser status, and table-level privilege grants.",
     _p(role_filter=("string", "Optional role substring")), (), True, False,
     ("Audit which database users hold write privileges or superuser status.", "Check table-level SQL permission grants for `analytics_reader`.", "List Postgres roles and their access rights.")),
    ("postgres__list_enums", "Postgres List Custom Enum Types", "List user-defined PostgreSQL `ENUM` types and their ordered allowed labels.",
     _p(schema=("string", "Schema")), (), True, False,
     ("See all allowed status strings defined inside custom Postgres enum types.", "Check permitted categorical values registered in our SQL schema.", "Look up valid values for our SQL enum types.")),
    ("postgres__list_triggers", "Postgres List Table Triggers", "List row/statement triggers and backing PL/pgSQL trigger functions attached to tables.",
     _p(table=("string", "Optional table filter")), (), True, False,
     ("Check if any automatic `AFTER INSERT` triggers fire on the `ledger` table.", "List active SQL triggers and their firing events.", "Inspect database triggers attached to a table.")),
    ("postgres__get_cache_hit_ratio", "Postgres Buffer Cache Hit Ratio", "Compute heap and index shared-buffer cache hit ratios to diagnose RAM sizing.",
     _p(), (), True, False,
     ("Check whether Postgres shared buffers serve over 99% of heap and index reads from memory.", "Measure database RAM buffer-cache hit efficiency.", "Inspect index versus disk read ratios.")),
    ("postgres__check_backup_wal_archiving", "Postgres Check WAL Archiving", "Inspect `pg_stat_archiver` failed count, last archived WAL segment, and point-in-time backup health.",
     _p(), (), True, False,
     ("Verify continuous WAL segment archiving has zero recent failures for point-in-time recovery.", "Check when the last transaction log segment archived cleanly.", "Audit Postgres backup WAL archiver status.")),
    ("postgres__sample_table_rows", "Postgres Sample Table Rows", "Fetch a fast `TABLESAMPLE SYSTEM` or `LIMIT` preview of rows from a large table without full scan.",
     _p(table=("string", "Table name"), sample_rows=("integer", "Row count, max 50")), ("table",), True, False,
     ("Peek at ten representative rows from a billion-row table without scanning the whole heap.", "Grab a quick sample of records to see real column formatting.", "Preview a handful of rows from `raw_events`.")),
    ("postgres__count_null_rates", "Postgres Column Null & Distinct Stats", "Read planner `pg_stats` null fractions, distinct estimates, and most-common values for a table.",
     _p(table=("string", "Table name")), ("table",), True, False,
     ("Check null rates and cardinality estimates for every column on `users` from `pg_stats`.", "Inspect column sparsity and top values without scanning the table.", "Read catalog statistical profiles for one table.")),
    ("postgres__list_publications_slots", "Postgres Logical Replication Slots", "Inspect logical replication publications and retained WAL bytes on replication slots.",
     _p(), (), True, False,
     ("Check if an abandoned CDC replication slot is hoarding gigabytes of unpurged WAL disk.", "See how much transaction log backlog each CDC consumer is holding back.", "Audit Debezium/CDC slot health on Postgres.")),
    ("postgres__validate_sql_syntax", "Postgres Parse Check SQL Syntax", "Validate SQL syntax via server-side parser prepare without executing the statement.",
     _p(sql=("string", "SQL string to syntax-check")), ("sql",), True, False,
     ("Verify that a complex generated query parses cleanly on Postgres without running it.", "Check a SQL snippet for syntax errors before scheduling.", "Lint SQL grammar against the live server parser.")),
    ("postgres__get_database_sizes", "Postgres List Database Sizes", "Report total on-disk gigabytes, temp-file bytes, and transaction wraparound age per database.",
     _p(), (), True, False,
     ("Check overall disk consumption and XID wraparound age across databases on the host.", "Measure transaction-ID wraparound headroom and database size.", "Audit total storage and XID age per database.")),

    # ==================== 3. SLACK (34 tools) ====================
    ("slack__list_public_channels", "Slack List Public Channels", "List workspace public channels with topic, purpose, member count, and archived flag.",
     _p(exclude_archived=("boolean", "Skip archived"), cursor=("string", "Pagination cursor")), (), True, False,
     ("Browse active public chat rooms in our workspace and their descriptions.", "List non-archived public Slack channels and member sizes.", "Find which public channels exist for engineering discussions.")),
    ("slack__list_private_channels", "Slack List Bot Private Channels", "List private channels that the authorized bot integration has been invited into.",
     _p(cursor=("string", "Pagination cursor")), (), True, False,
     ("See which invite-only Slack rooms our bot currently has access to.", "Check closed team discussion rooms our assistant has joined.", "Enumerate accessible private workspace channels.")),
    ("slack__get_channel_info", "Slack Get Channel Metadata", "Fetch detailed topic, purpose, creator, pin count, and member count for one channel ID.",
     _p(channel=("string", "Channel ID or #name")), ("channel",), True, False,
     ("Check the current topic banner and purpose description of `#incidents`.", "Fetch metadata and member headcount for one chat channel.", "Inspect details of a single Slack room.")),
    ("slack__read_channel_history", "Slack Read Channel Messages", "Read recent top-level messages from a channel within an optional timestamp range.",
     _p(channel=("string", "Channel ID or #name"), limit=("integer", "Max messages"), oldest_ts=("string", "Start epoch ts")), ("channel",), True, False,
     ("Pull the latest thirty top-level posts from `#deployments` since this morning.", "Read recent announcements posted in a Slack channel.", "Fetch chronological chat history from one room.")),
    ("slack__read_thread_replies", "Slack Read Thread Replies", "Fetch all nested reply messages belonging to a specific parent message `thread_ts`.",
     _p(channel=("string", "Channel"), thread_ts=("string", "Parent message timestamp")), ("channel", "thread_ts"), True, False,
     ("Read every reply nested under an incident war-room thread.", "Unpack the full sub-conversation attached to one parent Slack message.", "Pull all comments inside a specific message thread.")),
    ("slack__search_messages", "Slack Search Workspace Messages", "Search message text across channels using `in:#channel`, `from:@user`, and date filters.",
     _p(query=("string", "Search query"), count=("integer", "Max hits")), ("query",), True, False,
     ("Search past chat discussions across the workspace mentioning `redis failover`.", "Find Slack posts where someone shared the staging VPN instructions.", "Look up historical chat messages matching a keyword.")),
    ("slack__post_message", "Slack Post Channel Message", "Send a new message (Markdown/mrkdwn or Block Kit JSON) into a channel.",
     _p(channel=("string", "Target channel"), text=("string", "Message text"), blocks_json=("string", "Optional Block Kit")), ("channel", "text"), False, False,
     ("Announce in `#releases` that version 2.1 just rolled out cleanly.", "Post a status update message into a team Slack channel.", "Send a formatted notification to `#oncall`.")),
    ("slack__reply_in_thread", "Slack Reply in Thread", "Post a threaded reply under an existing parent message `thread_ts` without spamming channel view.",
     _p(channel=("string", "Channel"), thread_ts=("string", "Parent ts"), text=("string", "Reply text"), broadcast=("boolean", "Also send to channel")), ("channel", "thread_ts", "text"), False, False,
     ("Respond inside the existing incident thread with the mitigation update.", "Add a follow-up answer under a specific Slack parent message.", "Post a sub-reply onto an active chat thread.")),
    ("slack__schedule_message", "Slack Schedule Future Message", "Queue a message to be posted automatically into a channel at a future Unix timestamp.",
     _p(channel=("string", "Channel"), text=("string", "Message text"), post_at_unix=("integer", "Unix epoch seconds")), ("channel", "text", "post_at_unix"), False, False,
     ("Queue a maintenance-window reminder to post in `#general` tomorrow at 8 AM UTC.", "Schedule an automated Slack announcement for a future timestamp.", "Set up a delayed channel post for Monday morning.")),
    ("slack__list_scheduled_messages", "Slack List Scheduled Messages", "List pending scheduled messages waiting to fire in a channel.",
     _p(channel=("string", "Optional channel filter")), (), True, False,
     ("Check which queued future posts are waiting to go out in `#general`.", "List pending scheduled announcements in Slack.", "See upcoming timed messages queued by the bot.")),
    ("slack__cancel_scheduled_message", "Slack Cancel Scheduled Message", "Delete a pending scheduled message before its scheduled delivery timestamp.",
     _p(channel=("string", "Channel"), scheduled_message_id=("string", "Scheduled message ID")), ("channel", "scheduled_message_id"), False, True,
     ("Abort a queued maintenance notice before it fires.", "Remove a pending scheduled Slack post.", "Cancel an unsent timed announcement.")),
    ("slack__update_message", "Slack Edit Existing Message", "Edit the text or blocks of a previously sent message identified by `(channel, ts)`.",
     _p(channel=("string", "Channel"), ts=("string", "Message timestamp"), text=("string", "Revised text")), ("channel", "ts", "text"), False, False,
     ("Revise our live deploy-progress post in `#releases` to show completion.", "Edit a typo inside a Slack message we already sent.", "Update the status text on an existing bot message.")),
    ("slack__delete_message", "Slack Delete Message", "Permanently remove a message from a Slack channel by `(channel, ts)`.",
     _p(channel=("string", "Channel"), ts=("string", "Message timestamp")), ("channel", "ts"), False, True,
     ("Remove an accidentally posted duplicate alert from `#incidents`.", "Delete a specific Slack message by timestamp.", "Scrub a mistaken bot post from the channel.")),
    ("slack__send_ephemeral_message", "Slack Send Ephemeral User Notice", "Send a temporary message visible only to one target user inside a channel.",
     _p(channel=("string", "Channel"), user_id=("string", "Target user ID"), text=("string", "Private notice")), ("channel", "user_id", "text"), False, False,
     ("Show a private inline confirmation notice visible only to the requester inside `#ops`.", "Send an ephemeral Slack message that other channel members cannot see.", "Display a user-only hint inside a public room.")),
    ("slack__add_reaction", "Slack Add Emoji Reaction", "Attach an emoji reaction (e.g. `white_check_mark`, `eyes`) to a message.",
     _p(channel=("string", "Channel"), ts=("string", "Message ts"), emoji_name=("string", "Emoji name without colons")), ("channel", "ts", "emoji_name"), False, False,
     ("Put an `eyes` reaction onto the incoming alert message to signal someone is looking.", "Stamp a checkmark emoji reaction on a completed request post.", "React to a Slack message with an emoji.")),
    ("slack__remove_reaction", "Slack Remove Emoji Reaction", "Remove a previously added emoji reaction from a message.",
     _p(channel=("string", "Channel"), ts=("string", "Message ts"), emoji_name=("string", "Emoji name")), ("channel", "ts", "emoji_name"), False, False,
     ("Take our temporary `hourglass` reaction off the finished ticket post.", "Clear a bot emoji reaction from a message.", "Remove an emoji stamp from a Slack post.")),
    ("slack__pin_message", "Slack Pin Message to Channel", "Pin an important message to the channel header pins drawer.",
     _p(channel=("string", "Channel"), ts=("string", "Message ts")), ("channel", "ts"), False, False,
     ("Pin the on-call escalation runbook post to the top of `#sre`.", "Add an important announcement to the channel's pinned items.", "Pin a specific message inside a Slack room.")),
    ("slack__list_pins", "Slack List Pinned Items", "List all pinned messages and files attached to a channel.",
     _p(channel=("string", "Channel")), ("channel",), True, False,
     ("Show every reference post pinned inside `#new-hires`.", "Check what items are currently pinned in the channel header.", "List pinned messages for a Slack room.")),
    ("slack__set_channel_topic", "Slack Update Channel Topic", "Update the short header topic banner displayed at the top of a channel.",
     _p(channel=("string", "Channel"), topic=("string", "New topic text")), ("channel", "topic"), False, False,
     ("Change the `#oncall` channel header banner to list this week's primary engineer.", "Update the visible topic line at the top of a Slack room.", "Set a new incident-status banner in the channel topic.")),
    ("slack__create_channel", "Slack Create New Channel", "Create a new public or private Slack channel with a validated lowercase slug name.",
     _p(name=("string", "Channel slug"), is_private=("boolean", "Create as private")), ("name",), False, False,
     ("Spin up a dedicated `#inc-2026-payment-delay` war-room channel.", "Create a new private Slack room for the launch tiger team.", "Provision a fresh workspace chat channel.")),
    ("slack__archive_channel", "Slack Archive Channel", "Archive an inactive Slack channel so no further messages can be posted.",
     _p(channel=("string", "Channel ID")), ("channel",), False, True,
     ("Archive last quarter's finished `#launch-q3` project room.", "Close and archive an inactive temporary war-room channel.", "Retire an old Slack channel.")),
    ("slack__invite_users_to_channel", "Slack Invite Users to Channel", "Add one or more workspace user IDs into a public or private channel.",
     _p(channel=("string", "Channel ID"), user_ids=("string", "Comma-separated user IDs")), ("channel", "user_ids"), False, False,
     ("Bring the database and security leads into the new incident Slack room.", "Invite specific teammates by user ID into a channel.", "Add members to a workspace chat room.")),
    ("slack__list_channel_members", "Slack List Channel Members", "List user IDs of everyone currently enrolled in a channel.",
     _p(channel=("string", "Channel ID"), cursor=("string", "Cursor")), ("channel",), True, False,
     ("See who is currently in the `#security-response` room.", "List member user IDs belonging to one Slack channel.", "Check the participant roster of a chat channel.")),
    ("slack__lookup_user_by_email", "Slack Lookup User by Email", "Resolve a corporate email address to its Slack user ID, handle, timezone, and title.",
     _p(email=("string", "Work email address")), ("email",), True, False,
     ("Find the Slack handle and local timezone for `alice@acme.com`.", "Map an employee's work email to their Slack user identifier.", "Look up a teammate's Slack profile via email.")),
    ("slack__get_user_profile", "Slack Get User Profile & Presence", "Fetch display name, job title, timezone, and online/away/DND status for a user ID.",
     _p(user_id=("string", "Slack user ID")), ("user_id",), True, False,
     ("Check whether user `U049182` is currently online or in Do-Not-Disturb.", "Fetch role title, timezone, and presence for a Slack user ID.", "Inspect a teammate's Slack profile details.")),
    ("slack__list_usergroups", "Slack List Usergroups (@handles)", "List workspace `@team` usergroup handles (e.g. `@sre-oncall`) and their current member IDs.",
     _p(include_users=("boolean", "Include member arrays")), (), True, False,
     ("See who is currently in the `@backend-oncall` mention group.", "List Slack `@group` handles and their active members.", "Check workspace team mention groups.")),
    ("slack__update_usergroup_members", "Slack Rotate Usergroup Members", "Update the active member user IDs assigned to a `@team` mention usergroup.",
     _p(usergroup_id=("string", "Usergroup ID"), user_ids=("string", "Comma-separated user IDs")), ("usergroup_id", "user_ids"), False, False,
     ("Rotate `@sre-oncall` so it points to this week's two shift engineers.", "Swap the member roster of a Slack `@group` handle.", "Update who gets pinged by an on-call usergroup.")),
    ("slack__create_reminder", "Slack Create User Reminder", "Create a native Slack `/remind` notification for a user at a specified time phrase or epoch.",
     _p(user_id=("string", "Target user ID"), text=("string", "Reminder description"), time_expr=("string", "Unix ts or natural phrase")), ("user_id", "text", "time_expr"), False, False,
     ("Set a Slack reminder for me in two hours to verify the database backup.", "Create a native Slack nudge for a teammate tomorrow morning.", "Schedule a personal Slack follow-up reminder.")),
    ("slack__list_files", "Slack List Shared Files", "List files, snippets, or screenshots uploaded into a channel or by a user.",
     _p(channel=("string", "Optional channel"), types=("string", "pdfs, images, snippets, all")), (), True, False,
     ("Find PDF architecture docs or code snippets uploaded in `#architecture`.", "List shared attachments posted inside a Slack room.", "Browse recent files shared in the workspace.")),
    ("slack__upload_text_snippet", "Slack Upload Code/Log Snippet", "Upload a collapsible syntax-highlighted text or log snippet into a channel.",
     _p(channel=("string", "Channel"), filename=("string", "Filename"), content=("string", "Text content"), title=("string", "Snippet title")), ("channel", "filename", "content"), False, False,
     ("Share a 200-line stack trace as a clean collapsible file snippet in `#bugs`.", "Upload a log excerpt attachment into a Slack channel.", "Post a formatted code snippet file to a room.")),
    ("slack__create_canvas", "Slack Create Channel Canvas", "Create a collaborative Markdown Slack Canvas document attached to a workspace or channel.",
     _p(title=("string", "Canvas title"), markdown=("string", "Initial Markdown content"), channel=("string", "Optional channel")), ("title", "markdown"), False, False,
     ("Create a shared postmortem Slack Canvas pre-filled with timeline headings.", "Spin up a collaborative channel Canvas doc from markdown.", "Publish a structured workspace Canvas note.")),
    ("slack__update_canvas", "Slack Append/Edit Canvas", "Insert or replace a Markdown section inside an existing Slack Canvas document.",
     _p(canvas_id=("string", "Canvas ID"), markdown=("string", "Markdown content"), operation=("string", "insert_at_end or replace")), ("canvas_id", "markdown"), False, False,
     ("Append action items onto the bottom of our existing incident Canvas.", "Update content inside a collaborative Slack Canvas.", "Edit sections of an existing workspace Canvas.")),
    ("slack__list_bookmarks", "Slack List Channel Bookmarks", "List top-bar URL bookmarks (dashboards, runbooks, repos) configured on a channel.",
     _p(channel=("string", "Channel ID")), ("channel",), True, False,
     ("Grab the Grafana and runbook links saved in `#prod-alerts`'s bookmark bar.", "List top-header shortcut links attached to a Slack channel.", "See bookmarked URLs in a chat room.")),
    ("slack__add_bookmark", "Slack Add Channel Bookmark", "Add a labeled URL shortcut link to a channel's top bookmark bar.",
     _p(channel=("string", "Channel ID"), title=("string", "Bookmark label"), link=("string", "HTTPS URL")), ("channel", "title", "link"), False, False,
     ("Add our live status dashboard URL to the bookmark bar of `#inc-402`.", "Save a runbook link onto a Slack channel's header bookmarks.", "Attach a shortcut URL to a channel top bar.")),

    # ==================== 4. STRIPE (36 tools) ====================
    ("stripe__get_customer", "Stripe Get Customer", "Retrieve customer profile, default payment method metadata, currency, and delinquency flag.",
     _p(customer_id=("string", "cus_... ID")), ("customer_id",), True, False,
     ("Fetch billing profile and delinquency flag for customer `cus_N9x12`.", "Inspect one Stripe buyer record by customer ID.", "Look up saved currency and account status for a customer.")),
    ("stripe__search_customers", "Stripe Search Customers", "Search Stripe customer records by email, name, metadata key-value, or phone.",
     _p(query=("string", "Stripe search syntax, e.g. email:'a@b.com'")), ("query",), True, False,
     ("Look up a buyer's Stripe customer ID using their billing email address.", "Find customer profiles tagged with a specific internal tenant metadata ID.", "Search billing accounts by company name or email.")),
    ("stripe__create_customer", "Stripe Create Customer", "Create a new Stripe customer record with email, legal name, and internal metadata.",
     _p(email=("string", "Billing email"), name=("string", "Customer name"), metadata_json=("string", "Optional JSON map")), ("email",), False, False,
     ("Register a newly signed enterprise client as a billing customer in Stripe.", "Create a fresh buyer billing profile with email and company name.", "Provision a new Stripe customer record.")),
    ("stripe__update_customer", "Stripe Update Customer", "Update billing email, tax address, or custom metadata on an existing customer.",
     _p(customer_id=("string", "cus_... ID"), email=("string", "New email"), metadata_json=("string", "Metadata updates")), ("customer_id",), False, False,
     ("Change the accounts-payable email address on an existing Stripe customer.", "Update metadata tags on buyer `cus_8812`.", "Modify contact fields on a billing customer profile.")),
    ("stripe__list_payment_intents", "Stripe List Payment Intents", "List recent payment intents filtered by customer, status, or created timestamp window.",
     _p(customer_id=("string", "Optional cus_..."), status=("string", "succeeded, requires_payment_method, canceled"), limit=("integer", "Limit")), (), True, False,
     ("Show recent failed or incomplete card checkout attempts for a customer.", "List payment intents created today and their statuses.", "Inspect recent payment-intent lifecycle records.")),
    ("stripe__get_payment_intent", "Stripe Get Payment Intent", "Retrieve detailed state, decline error code, 3DS outcome, and latest charge for a `pi_...` ID.",
     _p(payment_intent_id=("string", "pi_... ID")), ("payment_intent_id",), True, False,
     ("Diagnose exact card-network decline code on payment attempt `pi_3Q8x`.", "Inspect 3D-Secure authentication and capture status for one payment intent.", "Look up full details of a `pi_` transaction.")),
    ("stripe__create_payment_intent", "Stripe Create Payment Intent", "Create a new payment intent in minor currency units (cents) with automatic payment methods.",
     _p(amount_cents=("integer", "Amount in smallest unit"), currency=("string", "3-letter ISO currency"), customer_id=("string", "Optional cus_...")), ("amount_cents", "currency"), False, False,
     ("Initialize a 4,900-cent USD one-time payment intent for checkout.", "Create a server-side Stripe payment intent in euros.", "Start a new card payment flow for a fixed amount.")),
    ("stripe__capture_payment_intent", "Stripe Capture Held Payment", "Capture funds on an uncaptured `requires_capture` authorization hold.",
     _p(payment_intent_id=("string", "pi_... ID"), amount_to_capture_cents=("integer", "Optional partial capture cents")), ("payment_intent_id",), False, True,
     ("Settle an authorized pre-hold payment now that the physical order shipped.", "Capture funds on a held `pi_` card authorization.", "Finalize settlement on an uncaptured payment intent.")),
    ("stripe__cancel_payment_intent", "Stripe Void Uncaptured Payment Intent", "Cancel an uncaptured or incomplete payment intent before funds settle (no refund fee).",
     _p(payment_intent_id=("string", "pi_... ID"), cancellation_reason=("string", "abandoned, duplicate, fraudulent, requested_by_customer")), ("payment_intent_id",), False, True,
     ("Release an uncaptured card authorization hold so the buyer isn't charged.", "Void an incomplete payment intent prior to settlement.", "Cancel a pending `pi_` hold without issuing a post-charge refund.")),
    ("stripe__create_refund", "Stripe Refund Settled Charge", "Issue a full or partial refund against an already-settled charge or payment intent.",
     _p(payment_intent_id=("string", "Settled pi_... or ch_..."), amount_cents=("integer", "Optional partial cents"), reason=("string", "duplicate, fraudulent, requested_by_customer")), ("payment_intent_id",), False, True,
     ("Return twenty dollars back to a customer's card on an already-settled purchase.", "Issue a post-settlement partial refund for a duplicate charge.", "Credit money back on a completed Stripe payment.")),
    ("stripe__list_refunds", "Stripe List Refunds", "List issued refunds and their settlement statuses (`pending`, `succeeded`, `failed`).",
     _p(payment_intent_id=("string", "Optional pi_... filter"), limit=("integer", "Limit")), (), True, False,
     ("Check whether yesterday's card refund has finished clearing or failed.", "List recent refunds issued across our merchant account.", "Inspect refund history for a payment.")),
    ("stripe__list_disputes", "Stripe List Chargeback Disputes", "List open or closed cardholder chargeback disputes with reason, amount, and evidence deadline.",
     _p(status=("string", "needs_response, under_review, won, lost")), (), True, False,
     ("Show all open card chargebacks still awaiting evidence before deadline.", "List disputed transactions and due dates.", "Check active chargeback cases needing merchant response.")),
    ("stripe__get_dispute", "Stripe Get Dispute Evidence Status", "Inspect full network reason code, evidence fields submitted so far, and due timestamp on a `dp_...` dispute.",
     _p(dispute_id=("string", "dp_... ID")), ("dispute_id",), True, False,
     ("Inspect network reason code and missing evidence items on chargeback `dp_1Q`.", "Read full details of one disputed card transaction.", "Check deadline and evidence status for a single dispute ID.")),
    ("stripe__list_invoices", "Stripe List Invoices", "List customer invoices filtered by status (`draft`, `open`, `paid`, `uncollectible`, `void`).",
     _p(customer_id=("string", "Optional cus_..."), status=("string", "draft, open, paid, void")), (), True, False,
     ("List all unpaid `open` invoices for an enterprise account.", "Show paid billing statements generated this quarter.", "Browse invoices filtered by collection state.")),
    ("stripe__get_invoice", "Stripe Get Invoice Line Items", "Fetch full invoice breakdown, line items, applied discounts, tax amounts, and hosted PDF URL.",
     _p(invoice_id=("string", "in_... ID")), ("invoice_id",), True, False,
     ("Pull itemized charges, tax lines, and PDF download link for invoice `in_1P9`.", "Inspect every billing line on a single Stripe invoice.", "Open one numbered invoice statement.")),
    ("stripe__create_draft_invoice", "Stripe Create Draft Invoice", "Create a new editable draft invoice for a customer prior to finalizing.",
     _p(customer_id=("string", "cus_... ID"), collection_method=("string", "charge_automatically or send_invoice"), days_until_due=("integer", "Net terms days")), ("customer_id",), False, False,
     ("Start a net-30 draft billing statement for an enterprise customer.", "Create an unfinalized invoice shell so we can attach custom line items.", "Open a new draft Stripe invoice.")),
    ("stripe__add_invoice_item", "Stripe Add Invoice Line Item", "Append a one-off priced line item onto a draft customer invoice.",
     _p(customer_id=("string", "cus_... ID"), invoice_id=("string", "Draft in_... ID"), amount_cents=("integer", "Line cents"), currency=("string", "Currency"), description=("string", "Line label")), ("customer_id", "amount_cents", "currency", "description"), False, False,
     ("Add a one-time onboarding fee line onto a customer's draft invoice.", "Attach a custom usage charge item to an open draft statement.", "Insert a priced line item on a draft bill.")),
    ("stripe__finalize_and_send_invoice", "Stripe Finalize Invoice", "Lock a draft invoice and email/deliver the hosted payment link to the customer.",
     _p(invoice_id=("string", "Draft in_... ID"), auto_advance=("boolean", "Enable automatic collection")), ("invoice_id",), False, True,
     ("Lock draft invoice `in_1P9` and dispatch the official payment email to the client.", "Finalize an editable draft bill for collection.", "Issue and send a completed draft invoice.")),
    ("stripe__void_invoice", "Stripe Void Open Invoice", "Mark an unpaid finalized invoice as `void` so it can no longer be paid.",
     _p(invoice_id=("string", "Open in_... ID")), ("invoice_id",), False, True,
     ("Cancel an unpaid invoice that was billed with the wrong PO number.", "Void an open finalized bill without charging the buyer.", "Nullify an unpaid Stripe invoice.")),
    ("stripe__list_subscriptions", "Stripe List Subscriptions", "List recurring customer subscriptions filtered by customer, price, or lifecycle status.",
     _p(customer_id=("string", "Optional cus_..."), status=("string", "active, past_due, trialing, canceled")), (), True, False,
     ("Show all `past_due` recurring plans that failed renewal collection.", "List active monthly subscriptions for a buyer.", "Check recurring plan statuses across customers.")),
    ("stripe__get_subscription", "Stripe Get Subscription Details", "Inspect current period dates, price tiers, quantity, and cancel-at-period-end flag on a `sub_...`.",
     _p(subscription_id=("string", "sub_... ID")), ("subscription_id",), True, False,
     ("Check renewal date, seat count, and whether `sub_1N8` is set to cancel at period end.", "Inspect full billing cycle details of one subscription.", "Look up active items on a `sub_` record.")),
    ("stripe__create_subscription", "Stripe Create Subscription", "Enroll a customer onto a recurring price ID with seat quantity and optional trial days.",
     _p(customer_id=("string", "cus_... ID"), price_id=("string", "price_... ID"), quantity=("integer", "Seat count"), trial_period_days=("integer", "Optional trial days")), ("customer_id", "price_id"), False, False,
     ("Start a twenty-seat recurring annual plan for `cus_991` with a fourteen-day trial.", "Subscribe a customer to a price tier.", "Provision a new recurring Stripe subscription.")),
    ("stripe__update_subscription_seats", "Stripe Update Subscription Quantity/Tier", "Change seat quantity or swap price tier on an active subscription with proration behavior.",
     _p(subscription_id=("string", "sub_... ID"), quantity=("integer", "New seats"), proration_behavior=("string", "create_prorations or none")), ("subscription_id", "quantity"), False, False,
     ("Upgrade an active team plan from ten seats to twenty-five with prorated billing.", "Adjust seat count on an existing recurring subscription.", "Modify licensed seats on `sub_1N8`.")),
    ("stripe__cancel_subscription", "Stripe Cancel Subscription", "Cancel a recurring subscription either at period end or immediately.",
     _p(subscription_id=("string", "sub_... ID"), at_period_end=("boolean", "True to cancel at renewal, False immediate")), ("subscription_id",), False, True,
     ("Set subscription `sub_1N8` to stop renewing at the end of the current billing cycle.", "Terminate a recurring customer plan.", "Turn off auto-renewal on an active subscription.")),
    ("stripe__list_products_and_prices", "Stripe List Catalog Products & Prices", "List active products and their recurring/one-time `price_...` tiers.",
     _p(active_only=("boolean", "Only active catalog items")), (), True, False,
     ("List every active SKU and `price_` identifier in our billing catalog.", "Check configured subscription price tiers and billing intervals.", "Browse active products and price IDs in Stripe.")),
    ("stripe__create_coupon", "Stripe Create Discount Coupon", "Create a percentage-off or fixed-amount discount coupon with duration (`once`, `repeating`, `forever`).",
     _p(percent_off=("number", "Percentage 1..100"), duration=("string", "once, repeating, forever"), duration_in_months=("integer", "Months if repeating"), name=("string", "Display label")), ("percent_off", "duration"), False, False,
     ("Create a twenty-percent discount rule valid for three monthly renewals.", "Mint a new percentage-off billing coupon.", "Configure a promotional discount coupon in Stripe.")),
    ("stripe__create_checkout_session", "Stripe Create Hosted Checkout Link", "Generate a hosted Stripe Checkout URL for one-time purchase or subscription signup.",
     _p(price_id=("string", "price_... ID"), mode=("string", "payment or subscription"), success_url=("string", "Redirect URL"), quantity=("integer", "Quantity")), ("price_id", "mode", "success_url"), False, False,
     ("Generate a hosted payment-page URL a customer can click to buy our Pro plan.", "Create a shareable Stripe Checkout session link.", "Spin up a hosted checkout URL for one price ID.")),
    ("stripe__create_billing_portal_session", "Stripe Customer Self-Serve Portal Link", "Generate a short-lived self-service Billing Portal URL where a customer updates cards or downloads invoices.",
     _p(customer_id=("string", "cus_... ID"), return_url=("string", "Return URL")), ("customer_id", "return_url"), False, False,
     ("Generate a self-serve portal link so buyer `cus_88` can swap their expiring credit card.", "Create a temporary customer billing-management link.", "Send a buyer a self-service card-update portal session.")),
    ("stripe__get_account_balance", "Stripe Get Merchant Balance", "Retrieve available and pending merchant balance totals broken down by currency.",
     _p(), (), True, False,
     ("Check how much cleared versus pending cash sits in our Stripe merchant balance.", "See available multi-currency funds ready for bank payout.", "Inspect current merchant ledger balances.")),
    ("stripe__list_balance_transactions", "Stripe List Ledger Fee Breakdown", "List net ledger movements showing gross amount, Stripe processing fee, and net settlement per charge/refund.",
     _p(type=("string", "charge, refund, payout, adjustment"), limit=("integer", "Limit")), (), True, False,
     ("Pull net ledger entries showing exact processor fee deductions per transaction.", "Audit gross-to-net fee breakdowns across recent charges.", "List merchant balance-transaction ledger rows.")),
    ("stripe__list_payouts", "Stripe List Bank Payouts", "List bank settlement payouts from Stripe to our corporate bank account with arrival dates and status.",
     _p(status=("string", "paid, pending, in_transit, failed")), (), True, False,
     ("Check when this week's bank settlement batches arrive or if any bank payout failed.", "List outgoing merchant bank transfers and arrival dates.", "Inspect Stripe-to-bank payout history.")),
    ("stripe__list_events", "Stripe List Webhook Events", "List recent Stripe event objects (`invoice.payment_failed`, `checkout.session.completed`, etc.).",
     _p(event_type=("string", "Optional event type filter"), limit=("integer", "Limit")), (), True, False,
     ("Show recent `invoice.payment_failed` events emitted on our account.", "Browse chronological billing lifecycle events in Stripe.", "Inspect raw event stream records by type.")),
    ("stripe__list_webhook_endpoints", "Stripe List Configured Webhooks", "List registered webhook receiver URLs, subscribed event types, and enabled/disabled status.",
     _p(), (), True, False,
     ("See which webhook callback URLs are registered on our Stripe account and what events they receive.", "Audit active Stripe webhook endpoint configurations.", "List configured event-delivery URLs.")),
    ("stripe__list_tax_rates", "Stripe List Configured Tax Rates", "List configured sales-tax / VAT / GST rate objects with jurisdiction, percentage, and inclusive flag.",
     _p(active_only=("boolean", "Only active tax rates")), (), True, False,
     ("List configured tax-rate objects and jurisdictions set up in our billing account.", "Check active inclusive/exclusive tax rate IDs in Stripe.", "Browse merchant tax rate configurations.")),
    ("stripe__report_meter_usage", "Stripe Record Metered Usage Event", "Record usage units against a billing meter for usage-based subscription invoicing.",
     _p(event_name=("string", "Meter event key"), customer_id=("string", "cus_... ID"), value=("number", "Usage units")), ("event_name", "customer_id", "value"), False, False,
     ("Log 14,500 consumed API units onto `cus_44`'s metered billing counter.", "Report incremental metered consumption for usage billing.", "Push a metered usage tally for a customer.")),
    ("stripe__get_setup_intent", "Stripe Get Card Setup Intent", "Inspect off-session payment-method saving flow status on a `seti_...` SetupIntent.",
     _p(setup_intent_id=("string", "seti_... ID")), ("setup_intent_id",), True, False,
     ("Check why saving a card for future off-session billing failed on `seti_1Q`.", "Inspect status of a card-on-file SetupIntent.", "Look up details on a `seti_` verification flow.")),

    # ==================== 5. FILESYSTEM (32 tools) ====================
    ("filesystem__read_text_file", "Filesystem Read Full Text File", "Read complete UTF-8 text contents of a local file within the workspace.",
     _p(path=("string", "Relative or workspace path")), ("path",), True, False,
     ("Load the entire contents of `config/settings.toml` as text.", "Read a local markdown or source file in full.", "Open and return all text inside one workspace file.")),
    ("filesystem__read_file_lines", "Filesystem Read Line Slice", "Read a bounded `[start_line, end_line]` slice of a large text file without loading the whole file.",
     _p(path=("string", "File path"), start_line=("integer", "1-indexed start"), end_line=("integer", "Inclusive end")), ("path", "start_line", "end_line"), True, False,
     ("Read lines 200 through 260 of a huge server log without pulling the whole file.", "Grab a specific line window out of a large source file.", "Inspect a bounded line range inside a local file.")),
    ("filesystem__read_multiple_files", "Filesystem Batch Read Files", "Read several workspace text files in one batched call, returning per-path contents or errors.",
     _p(paths_csv=("string", "Comma-separated file paths")), ("paths_csv",), True, False,
     ("Fetch three small module headers together in a single batch read.", "Load multiple specified config files at once.", "Batch-read a list of local text files.")),
    ("filesystem__tail_file", "Filesystem Tail Last N Lines", "Return the last `n` lines of a growing log or transcript file.",
     _p(path=("string", "File path"), lines=("integer", "Number of trailing lines")), ("path",), True, False,
     ("Grab the most recent fifty lines appended at the bottom of `app.log`.", "Check the tail end of a local build output file.", "Read the latest trailing lines of a log file.")),
    ("filesystem__head_file", "Filesystem Head First N Lines", "Return the opening `n` lines or header of a large CSV/JSONL/source file.",
     _p(path=("string", "File path"), lines=("integer", "Leading lines")), ("path",), True, False,
     ("Peek at the CSV header and first ten rows of a gigabyte local dump.", "Read just the opening lines at the top of a big data file.", "Check the preamble of a local file.")),
    ("filesystem__write_text_file", "Filesystem Overwrite Text File", "Create or atomically overwrite a local UTF-8 text file, creating parent directories if needed.",
     _p(path=("string", "Destination path"), content=("string", "Full UTF-8 text")), ("path", "content"), False, False,
     ("Save generated JSON configuration cleanly to `dist/manifest.json`.", "Write a brand-new local file with full text contents.", "Overwrite a workspace text file atomically.")),
    ("filesystem__append_text_file", "Filesystem Append to File", "Append a UTF-8 text block onto the end of an existing or new local file.",
     _p(path=("string", "File path"), content=("string", "Text to append")), ("path", "content"), False, False,
     ("Add a new audit entry line onto the bottom of our local `CHANGELOG.md`.", "Append text to the end of an existing log note without wiping prior lines.", "Tack an extra stanza onto the end of a local file.")),
    ("filesystem__patch_text_file", "Filesystem Exact Search-Replace Edit", "Apply an exact target-to-replacement string edit inside an existing file without rewriting everything.",
     _p(path=("string", "File path"), target=("string", "Exact existing substring"), replacement=("string", "Replacement substring")), ("path", "target", "replacement"), False, False,
     ("Swap one constant definition inside `src/constants.py` via exact substring patch.", "Make a surgical in-place text replacement inside a local file.", "Replace one specific code block in an existing source file.")),
    ("filesystem__list_directory", "Filesystem List Single Directory", "List immediate files and subdirectories inside one folder with type and byte size.",
     _p(path=("string", "Directory path")), ("path",), True, False,
     ("See the immediate files and subfolders sitting directly inside `src/`.", "List top-level entries of one local directory without recursing.", "Check what files live right inside `configs/`.")),
    ("filesystem__directory_tree", "Filesystem Recursive Directory Tree", "Render a recursive nested tree view of directories and files up to a max depth.",
     _p(path=("string", "Root directory"), max_depth=("integer", "Max recursion depth")), ("path",), True, False,
     ("Show the full nested folder hierarchy of the project down three levels.", "Print a recursive directory layout tree for the workspace.", "Map nested subdirectories under `packages/`.")),
    ("filesystem__glob_find_files", "Filesystem Find Files by Glob Pattern", "Find file paths matching a wildcard glob pattern (e.g. `**/*.test.ts`) excluding ignored dirs.",
     _p(root=("string", "Search root"), pattern=("string", "Glob pattern")), ("pattern",), True, False,
     ("Locate every `*.proto` schema file anywhere under the workspace tree.", "Find all test files matching a filename wildcard pattern.", "Search by filename glob across nested folders.")),
    ("filesystem__grep_content", "Filesystem Grep Text/Regex in Files", "Search file contents across a directory using regex or literal pattern, returning file:line matches.",
     _p(root=("string", "Directory or file"), pattern=("string", "Regex or literal"), file_glob=("string", "Optional file filter")), ("pattern",), True, False,
     ("Find every local Python file line referencing `LEGACY_TIMEOUT`.", "Grep local workspace source files for a regular expression.", "Search inside local files for a specific error message string.")),
    ("filesystem__stat_path", "Filesystem Get File Metadata (stat)", "Return byte size, modification time, permissions mode, and file/dir/symlink type for a path.",
     _p(path=("string", "Target path")), ("path",), True, False,
     ("Check exact byte size, POSIX permission bits, and last-modified timestamp of `bundle.tar.gz`.", "Inspect filesystem `stat` attributes on a local path.", "See when a local artifact file was last touched and how big it is.")),
    ("filesystem__compute_checksum", "Filesystem Compute File SHA-256", "Stream-compute cryptographic SHA-256 (or MD5) digest of a local binary or text file.",
     _p(path=("string", "File path"), algorithm=("string", "sha256 or md5")), ("path",), True, False,
     ("Calculate the SHA-256 hash of a release wheel binary on disk.", "Verify cryptographic checksum of a local archive file.", "Compute file integrity digest without loading it into memory.")),
    ("filesystem__diff_two_files", "Filesystem Unified Diff Two Files", "Generate a unified line diff comparing two local workspace text files.",
     _p(path_a=("string", "Left file"), path_b=("string", "Right file")), ("path_a", "path_b"), True, False,
     ("Show line-by-line differences between `config.staging.yml` and `config.prod.yml`.", "Compare two local text files with a unified diff.", "Spot what changed between an old and new local file copy.")),
    ("filesystem__create_directory", "Filesystem Make Directory", "Create a directory and any missing parent directories (`mkdir -p`) inside the workspace.",
     _p(path=("string", "Directory path")), ("path",), False, False,
     ("Create nested output folder `artifacts/reports/2026/` on disk.", "Ensure a local directory path exists before saving files.", "Make a new workspace subfolder.")),
    ("filesystem__move_or_rename", "Filesystem Move or Rename Path", "Move or rename a file or directory within the allowlisted workspace.",
     _p(source=("string", "Existing path"), destination=("string", "New path")), ("source", "destination"), False, False,
     ("Rename `draft_report.md` to `final_report.md` inside `docs/`.", "Relocate a local file into the `archive/` subfolder.", "Move or rename a workspace path.")),
    ("filesystem__copy_path", "Filesystem Copy File", "Copy a local file to a new destination path while preserving permissions.",
     _p(source=("string", "Source file"), destination=("string", "Destination path")), ("source", "destination"), False, False,
     ("Duplicate `env.example` into `.env.test` for a local smoke run.", "Make a backup copy of a config file before editing.", "Copy one local workspace file to another path.")),
    ("filesystem__delete_file", "Filesystem Delete Single File", "Delete a single file from the workspace (refuses directories).",
     _p(path=("string", "File path to remove")), ("path",), False, True,
     ("Delete temporary scratch file `tmp_dump.json` from the workspace.", "Remove one obsolete local build artifact file.", "Unlink a single file on disk.")),
    ("filesystem__delete_empty_directory", "Filesystem Remove Empty Directory", "Remove an empty directory from the workspace (fails safely if non-empty).",
     _p(path=("string", "Empty directory path")), ("path",), False, True,
     ("Clean up an empty leftover staging folder without risking non-empty deletion.", "Remove a vacant directory path.", "Delete a folder only if nothing remains inside it.")),
    ("filesystem__inspect_symlink", "Filesystem Inspect Symlink Target", "Resolve a symbolic link's immediate target and canonical realpath and check sandbox containment.",
     _p(path=("string", "Symlink path")), ("path",), True, False,
     ("Check where symbolic link `current_release` actually points on disk.", "Resolve realpath of a local symlink and verify it stays inside workspace.", "Inspect target path of a symbolic link.")),
    ("filesystem__list_archive_contents", "Filesystem List Zip/Tar Archive Entries", "List filenames and uncompressed byte sizes inside a `.zip`, `.tar`, or `.tar.gz` archive without extracting.",
     _p(archive_path=("string", "Path to zip/tar archive")), ("archive_path",), True, False,
     ("Peek inside `release_bundle.tar.gz` to see which files are packaged without unpacking.", "List member entries and sizes inside a local `.zip` file.", "Inspect archive contents safely offline.")),
    ("filesystem__extract_archive", "Filesystem Safe Extract Archive", "Extract a `.zip` or `.tar.gz` archive into a workspace subdirectory with zip-slip path traversal protection.",
     _p(archive_path=("string", "Archive path"), dest_dir=("string", "Target extraction directory")), ("archive_path", "dest_dir"), False, False,
     ("Unpack `fixtures.zip` safely into `tests/extracted_fixtures/`.", "Decompress a tarball into a target workspace folder.", "Extract a local archive with zip-slip protection.")),
    ("filesystem__create_zip_archive", "Filesystem Package Zip Archive", "Bundle specified workspace files or a folder into a compressed `.zip` archive.",
     _p(source_path=("string", "Source file or folder"), output_zip=("string", "Output .zip path")), ("source_path", "output_zip"), False, False,
     ("Bundle everything inside `dist/` into `release_v2.zip`.", "Compress a local report directory into a `.zip` package.", "Create a zip archive from workspace files.")),
    ("filesystem__get_disk_usage", "Filesystem Folder Disk Usage", "Summarize total bytes and file counts grouped by immediate child subdirectories (`du` summary).",
     _p(path=("string", "Directory path")), ("path",), True, False,
     ("See which subfolders under our project are eating the most megabytes on disk.", "Break down local folder storage usage by subdirectory.", "Audit disk footprint across workspace folders.")),
    ("filesystem__count_lines_of_code", "Filesystem Count Lines & Files by Extension", "Count files, total lines, and non-blank lines grouped by file extension under a directory.",
     _p(path=("string", "Root directory")), ("path",), True, False,
     ("Tally source line counts broken down by `.py`, `.ts`, and `.md` across the repo.", "Count lines of code by language extension in a folder.", "Get a line-count summary across local files.")),
    ("filesystem__detect_encoding_and_mime", "Filesystem Detect File MIME & Encoding", "Inspect magic bytes and byte distribution of a file to report MIME type, binary vs text, and UTF-8 validity.",
     _p(path=("string", "File path")), ("path",), True, False,
     ("Check if an uploaded data file is valid UTF-8 text or a binary blob.", "Inspect magic header bytes and character encoding of an unknown file.", "Determine MIME type and text encoding of a local path.")),
    ("filesystem__validate_json_yaml_file", "Filesystem Lint Local JSON/TOML File", "Parse a local `.json` or `.toml` file on disk and report syntax validity or exact line/column parse error.",
     _p(path=("string", "Path to .json or .toml")), ("path",), True, False,
     ("Check `pyproject.toml` or `settings.json` on disk for syntax typos and line numbers.", "Validate that a local JSON config file parses without errors.", "Lint syntax of a structured config file on disk.")),
    ("filesystem__find_large_files", "Filesystem Find Largest Files", "List the top N largest files under a directory exceeding an optional byte threshold.",
     _p(path=("string", "Root directory"), min_bytes=("integer", "Minimum bytes"), top_n=("integer", "Limit")), ("path",), True, False,
     ("Spot any accidental multi-megabyte binaries lurking inside our git working tree.", "Find the ten heaviest files under the workspace.", "Locate oversized files above five megabytes.")),
    ("filesystem__find_recent_modified", "Filesystem Find Recently Modified Files", "List files modified within the last `minutes` under a workspace directory.",
     _p(path=("string", "Root directory"), within_minutes=("integer", "Lookback minutes")), ("path", "within_minutes"), True, False,
     ("See which local files were written or touched during the last fifteen minutes.", "List workspace files modified by the build script just now.", "Find recently changed files on disk.")),
    ("filesystem__list_allowed_roots", "Filesystem Show Sandbox Roots", "Return the allowlisted workspace root directories configured for this filesystem MCP server.",
     _p(), (), True, False,
     ("Check which local root directories this filesystem server is permitted to access.", "List sandboxed base paths allowlisted for file operations.", "Show permitted workspace filesystem roots.")),
    ("filesystem__check_write_permission", "Filesystem Check Path Writability", "Verify whether a target workspace path is readable and writable without modifying it.",
     _p(path=("string", "Target path")), ("path",), True, False,
     ("Confirm we have write access to `outputs/` before kicking off a long export.", "Check read/write POSIX permissions on a path non-destructively.", "Test whether a local folder is writable.")),

    # ==================== 6. PLAYWRIGHT (34 tools) ====================
    ("playwright__navigate", "Playwright Navigate URL", "Navigate the active browser tab to a URL and wait for `domcontentloaded` or `networkidle`.",
     _p(url=("string", "Target HTTP/HTTPS URL"), wait_until=("string", "load, domcontentloaded, networkidle")), ("url",), False, False,
     ("Open `http://localhost:3000/login` in the headless browser tab.", "Load a web application URL and wait until network settles.", "Point the browser session at a staging page.")),
    ("playwright__reload_page", "Playwright Reload Current Page", "Reload the active browser tab, optionally bypassing HTTP browser cache.",
     _p(ignore_cache=("boolean", "Hard reload bypassing cache")), (), False, False,
     ("Hard-refresh the current browser tab to pick up fresh static assets.", "Reload the open webpage bypassing cached bundles.", "Refresh the active browser view.")),
    ("playwright__go_back_or_forward", "Playwright History Back/Forward", "Step backward or forward in the active browser tab's navigation history.",
     _p(direction=("string", "back or forward")), ("direction",), False, False,
     ("Navigate one step back in the browser tab's history stack.", "Return to the previous page via browser back button.", "Step forward again in browser tab history.")),
    ("playwright__snapshot_accessibility", "Playwright Accessibility DOM Snapshot", "Capture the structured accessibility tree (roles, labels, interactive refs) of the current page.",
     _p(root_selector=("string", "Optional CSS scope")), (), True, False,
     ("Dump the semantic accessibility tree of interactive buttons and inputs on screen.", "Inspect ARIA roles and accessible names on the rendered page.", "Read structured UI elements without taking a pixel image.")),
    ("playwright__get_page_text", "Playwright Extract Visible Page Text", "Extract visible rendered `innerText` and document title from the live DOM after JS execution.",
     _p(selector=("string", "Optional container selector")), (), True, False,
     ("Read visible text rendered by a client-side React page after JavaScript runs.", "Pull human-visible prose from the active browser tab.", "Extract rendered text inside `<main>` on the open page.")),
    ("playwright__query_elements", "Playwright Query Elements Metadata", "Inspect matching DOM elements for bounding box, visibility, disabled state, and attributes.",
     _p(selector=("string", "CSS or role selector")), ("selector",), True, False,
     ("Check whether the checkout button is visible, enabled, and what coordinates it occupies.", "Inspect attributes and visibility of elements matching `.alert-banner`.", "Query live DOM state of matching controls.")),
    ("playwright__click", "Playwright Click Element", "Click a visible button, link, or interactive control identified by CSS/role/text selector.",
     _p(selector=("string", "Target selector"), button=("string", "left, right, middle")), ("selector",), False, False,
     ("Click the primary `Sign in` button on the open web form.", "Trigger a left-click on a menu item in the browser.", "Press a link or button element in the live page.")),
    ("playwright__double_click", "Playwright Double-Click Element", "Perform a double-click gesture on a target DOM element (e.g. inline table cell editor).",
     _p(selector=("string", "Target selector")), ("selector",), False, False,
     ("Double-click a spreadsheet grid cell in the web UI to enter inline edit mode.", "Send a double-click action to a canvas row.", "Double-tap an interactive list item.")),
    ("playwright__hover", "Playwright Hover Element", "Move the virtual pointer over an element to trigger hover tooltips or dropdown menus.",
     _p(selector=("string", "Target selector")), ("selector",), False, False,
     ("Hover over the navigation bar item so its flyout submenu appears.", "Position the mouse cursor over an info icon to reveal its tooltip.", "Trigger CSS/JS hover state on a control.")),
    ("playwright__fill_input", "Playwright Fill Text Input", "Clear and fill a text `<input>` or `<textarea>` field and dispatch input/change events.",
     _p(selector=("string", "Input selector"), value=("string", "Text to enter")), ("selector", "value"), False, False,
     ("Type test user email into the login form's email field.", "Populate a `<textarea>` comment box in the browser UI.", "Clear and fill a search input control on the page.")),
    ("playwright__press_key", "Playwright Press Keyboard Key", "Send a keyboard key or shortcut chord (e.g. `Enter`, `Escape`, `Meta+K`) to the focused page.",
     _p(key=("string", "Key or chord name"), selector=("string", "Optional element to focus first")), ("key",), False, False,
     ("Hit `Escape` in the browser to verify the modal dialog closes cleanly.", "Send `Meta+K` to open the web app's command palette.", "Press `Enter` inside the active search box.")),
    ("playwright__select_option", "Playwright Select Dropdown Option", "Choose an option by value or visible label inside a `<select>` dropdown control.",
     _p(selector=("string", "Select element"), value_or_label=("string", "Option value or text")), ("selector", "value_or_label"), False, False,
     ("Pick `EUR` inside the currency `<select>` dropdown on the billing settings page.", "Change the selected option on a native HTML dropdown.", "Choose an item from a form select menu.")),
    ("playwright__set_checkbox", "Playwright Check/Uncheck Checkbox", "Ensure a checkbox or toggle input reaches the desired checked boolean state.",
     _p(selector=("string", "Checkbox selector"), checked=("boolean", "Desired state")), ("selector", "checked"), False, False,
     ("Tick the `Accept Terms` checkbox on the signup screen.", "Untick the marketing-opt-in toggle on the settings form.", "Set a form checkbox to checked.")),
    ("playwright__upload_file", "Playwright Set File Input Upload", "Attach a local workspace file path to an `<input type='file'>` chooser control.",
     _p(selector=("string", "File input selector"), file_path=("string", "Workspace file path")), ("selector", "file_path"), False, False,
     ("Attach sample avatar `fixtures/logo.png` to the profile upload file input.", "Feed a local CSV file into the web importer's file picker.", "Populate a browser `<input type=file>` control.")),
    ("playwright__scroll_view", "Playwright Scroll Page or Container", "Scroll the window or a scrollable container by pixel delta or bring an element into viewport.",
     _p(selector=("string", "Optional target to scroll into view"), delta_y=("integer", "Vertical pixels")), (), False, False,
     ("Scroll down the infinite-feed container by 1,200 pixels to trigger lazy loading.", "Bring the footer pricing table into the visible viewport.", "Scroll the browser window downward.")),
    ("playwright__wait_for_selector", "Playwright Wait For Element State", "Wait up to timeout for an element to become `visible`, `attached`, or `hidden`.",
     _p(selector=("string", "CSS/role selector"), state=("string", "visible, hidden, attached"), timeout_ms=("integer", "Timeout ms")), ("selector",), True, False,
     ("Wait until the loading spinner disappears and the results table becomes visible.", "Block until `.toast-success` mounts in the DOM.", "Wait for an asynchronous UI widget to finish rendering.")),
    ("playwright__take_screenshot", "Playwright Capture PNG Screenshot", "Capture a viewport, full-page, or single-element PNG screenshot to a workspace file.",
     _p(output_path=("string", "Destination .png path"), full_page=("boolean", "Capture full scroll height"), selector=("string", "Optional element crop")), ("output_path",), False, False,
     ("Save a full-length PNG visual capture of the rendered dashboard to `artifacts/dash.png`.", "Screenshot just the chart card element for visual QA.", "Take a PNG snapshot of the current browser viewport.")),
    ("playwright__export_pdf", "Playwright Print Page to PDF", "Render the active webpage using print CSS media rules into a local `.pdf` file.",
     _p(output_path=("string", "Destination .pdf path"), format=("string", "A4 or Letter")), ("output_path",), False, False,
     ("Export the rendered HTML invoice preview into a printable A4 PDF file.", "Save the current browser document as a PDF.", "Verify print-stylesheet layout by generating a PDF.")),
    ("playwright__resize_viewport", "Playwright Set Viewport Dimensions", "Resize browser viewport width, height, and device scale factor to test responsive breakpoints.",
     _p(width=("integer", "Viewport width px"), height=("integer", "Viewport height px")), ("width", "height"), False, False,
     ("Shrink the browser window down to a 375x812 mobile phone screen to check responsive layout.", "Switch viewport size to tablet 768x1024.", "Resize the headless browser dimensions.")),
    ("playwright__set_color_scheme", "Playwright Emulate Dark/Light Media", "Emulate `prefers-color-scheme` (`dark` or `light`) and `prefers-reduced-motion` in the browser.",
     _p(color_scheme=("string", "dark, light, or no-preference"), reduced_motion=("boolean", "Emulate reduced motion")), ("color_scheme",), False, False,
     ("Flip browser media emulation into `dark` mode to test dark-theme contrast.", "Test the UI with OS `prefers-reduced-motion` turned on.", "Emulate light versus dark system color scheme in Chromium.")),
    ("playwright__evaluate_js", "Playwright Evaluate Read-Only JS", "Evaluate a JavaScript expression inside the page context and return its JSON-serializable result.",
     _p(expression=("string", "JavaScript expression")), ("expression",), True, False,
     ("Run a quick DOM calculation in the page console to check computed CSS variables.", "Evaluate `window.performance.now()` or custom app state inside the browser.", "Execute a JavaScript snippet in the open tab.")),
    ("playwright__get_console_logs", "Playwright Read Browser Console Logs", "Retrieve captured `console.error`, `console.warn`, and uncaught page exceptions.",
     _p(level=("string", "error, warning, all")), (), True, False,
     ("Check if any uncaught JavaScript runtime exceptions or console errors fired during page load.", "Read browser devtools console warnings and errors.", "Audit client-side JS error logs from the session.")),
    ("playwright__list_network_requests", "Playwright List Network XHR/Fetch Calls", "List captured HTTP requests made by the page with method, URL, status code, and duration.",
     _p(url_filter=("string", "Optional URL substring"), failed_only=("boolean", "Only 4xx/5xx/aborted")), (), True, False,
     ("See if any background `/api/` fetch calls returned 500 or CORS failures.", "List XHR and fetch network traffic triggered by clicking save.", "Inspect HTTP requests and status codes from the browser tab.")),
    ("playwright__get_network_response_body", "Playwright Inspect Network Response Body", "Read response headers and body payload of a specific captured browser network request ID.",
     _p(request_id=("string", "Captured request ID")), ("request_id",), True, False,
     ("Inspect the exact JSON error body returned on failed XHR request `req-14`.", "Read response headers and payload of one captured browser API call.", "Unpack the body of an intercepted page network response.")),
    ("playwright__get_performance_metrics", "Playwright Measure Web Vitals & Timing", "Collect Navigation Timing, LCP, CLS, and DOM node count metrics from the active page.",
     _p(), (), True, False,
     ("Measure Largest Contentful Paint, layout shift, and total DOM node count on the landing page.", "Collect Core Web Vitals performance timings from the browser.", "Audit page load timing and DOM weight.")),
    ("playwright__get_cookies", "Playwright Inspect Browser Cookies", "List cookies in the current browser context with domain, `HttpOnly`, `Secure`, and `SameSite` flags.",
     _p(domain_filter=("string", "Optional domain")), (), True, False,
     ("Verify that our session cookie carries `HttpOnly`, `Secure`, and `SameSite=Lax` flags.", "List active browser cookies for the staging domain.", "Inspect cookie security attributes in the session.")),
    ("playwright__clear_cookies_storage", "Playwright Clear Cookies & LocalStorage", "Wipe cookies, `localStorage`, and `sessionStorage` in the active browser context to test cold-start auth.",
     _p(), (), False, True,
     ("Reset browser cookies and local storage so we can test logged-out onboarding fresh.", "Wipe client-side session state in the browser context.", "Clear cookies and web storage.")),
    ("playwright__read_local_storage", "Playwright Read LocalStorage Keys", "Dump key-value entries stored in `window.localStorage` and `sessionStorage` for the current origin.",
     _p(), (), True, False,
     ("Check what theme override or feature flags the web app wrote into `localStorage`.", "Inspect origin key-value items saved in browser web storage.", "Read `localStorage` entries on the active page.")),
    ("playwright__list_tabs", "Playwright List Open Browser Tabs", "List all open browser tabs/pages in the session with index, title, and active URL.",
     _p(), (), True, False,
     ("See if clicking the OAuth button spawned a second popup tab and check its URL.", "List all open tabs in the headless browser session.", "Show active page indices and titles.")),
    ("playwright__switch_tab", "Playwright Switch Active Tab", "Bring a numbered browser tab to the foreground as the active target for subsequent actions.",
     _p(tab_index=("integer", "0-based tab index")), ("tab_index",), False, False,
     ("Focus newly opened popup tab `1` to complete the SSO login prompt.", "Switch active browser control over to another open tab.", "Activate tab index zero.")),
    ("playwright__close_tab", "Playwright Close Browser Tab", "Close an open browser tab by index.",
     _p(tab_index=("integer", "0-based tab index")), ("tab_index",), False, False,
     ("Close the auxiliary preview tab now that we verified the redirect.", "Shut browser tab `1`.", "Dismiss an extra open browser page.")),
    ("playwright__handle_dialog", "Playwright Configure Alert/Confirm Handler", "Set automatic accept or dismiss behavior (with optional prompt text) for native `window.confirm`/`alert` dialogs.",
     _p(action=("string", "accept or dismiss"), prompt_text=("string", "Optional prompt text")), ("action",), False, False,
     ("Configure the browser to automatically accept the native `window.confirm` delete prompt.", "Dismiss upcoming JavaScript alert boxes during test execution.", "Pre-arm native browser dialog handling.")),
    ("playwright__drag_and_drop", "Playwright Drag and Drop Element", "Drag a source element onto a target dropzone selector using pointer events.",
     _p(source_selector=("string", "Draggable element"), target_selector=("string", "Drop target")), ("source_selector", "target_selector"), False, False,
     ("Drag kanban card `#task-7` from the Todo column over into In Progress.", "Test pointer drag-and-drop reordering between two UI slots.", "Move a draggable widget onto a dropzone.")),
    ("playwright__mock_network_route", "Playwright Mock API Route Response", "Intercept matching browser URL requests in the current session and return a synthetic status/JSON fixture.",
     _p(url_pattern=("string", "Glob pattern, e.g. **/api/checkout"), status=("integer", "HTTP status"), body_json=("string", "Mock response body")), ("url_pattern", "status", "body_json"), False, False,
     ("Stub `**/api/payment` to return HTTP 503 in the browser so we can verify the UI error banner.", "Mock an upstream API endpoint inside Playwright to test offline error states.", "Intercept browser fetch calls with a fixture response.")),

    # ==================== 7. KUBERNETES (34 tools) ====================
    ("kubernetes__list_namespaces", "Kubernetes List Namespaces", "List cluster namespaces with status (`Active`/`Terminating`) and resource labels.",
     _p(label_selector=("string", "Optional K8s label selector")), (), True, False,
     ("Show every environment namespace configured on this cluster.", "List active Kubernetes namespaces and their labels.", "See which namespaces exist on the K8s cluster.")),
    ("kubernetes__list_pods", "Kubernetes List Pods", "List pods in a namespace with phase, ready container ratio, restart count, node name, and age.",
     _p(namespace=("string", "Namespace, default default"), label_selector=("string", "e.g. app=checkout"), field_selector=("string", "e.g. status.phase=Failed")), (), True, False,
     ("Show pods in `prod` carrying `CrashLoopBackOff` or high restart counts.", "List running replicas for `app=billing` and which nodes host them.", "Check pod readiness and restarts in a namespace.")),
    ("kubernetes__describe_pod", "Kubernetes Describe Pod Conditions & Events", "Inspect full container specs, init containers, exit codes (`OOMKilled`), volume mounts, and pod events.",
     _p(namespace=("string", "Namespace"), pod_name=("string", "Pod name")), ("namespace", "pod_name"), True, False,
     ("Check whether `checkout-7d9f` died with exit code 137 `OOMKilled` or failed readiness probes.", "Inspect container termination state, mounts, and events on one pod.", "Describe full diagnostic details of a crashing pod.")),
    ("kubernetes__get_pod_logs", "Kubernetes Read Pod Logs", "Fetch recent stdout/stderr container logs from a pod, optionally from the `--previous` crashed instance.",
     _p(namespace=("string", "Namespace"), pod_name=("string", "Pod name"), container=("string", "Optional container"), tail_lines=("integer", "Trailing lines"), previous=("boolean", "Logs from previous crashed container")), ("namespace", "pod_name"), True, False,
     ("Pull the last hundred stderr lines from the previous crashed container instance of `api-worker-2`.", "Read live stdout logs emitted by a running Kubernetes pod.", "Grab container log output to see the panic stack trace.")),
    ("kubernetes__delete_pod", "Kubernetes Evict/Delete Single Pod", "Delete a single pod so its parent ReplicaSet/StatefulSet reschedules a fresh replacement.",
     _p(namespace=("string", "Namespace"), pod_name=("string", "Pod name"), grace_period_seconds=("integer", "Termination grace s")), ("namespace", "pod_name"), False, True,
     ("Evict one wedged worker pod so its controller spins up a clean replica.", "Delete single pod `worker-9x` in `staging`.", "Terminate an individual hung pod instance.")),
    ("kubernetes__get_pod_metrics", "Kubernetes Top Pod CPU & Memory", "Query Metrics Server (`metrics.k8s.io`) for live millicore CPU and MiB RAM usage across pods.",
     _p(namespace=("string", "Namespace"), label_selector=("string", "Optional label filter")), ("namespace",), True, False,
     ("See live CPU millicores and memory megabytes consumed by each pod in `prod`.", "Check which microservice pods are burning the most RAM right now.", "Run a `kubectl top pods` equivalent via metrics API.")),
    ("kubernetes__list_deployments", "Kubernetes List Deployments", "List deployments in a namespace with desired, ready, updated, and available replica counts.",
     _p(namespace=("string", "Namespace")), ("namespace",), True, False,
     ("Check desired versus ready replica counts across all deployments in `prod`.", "List stateless service deployments running in `staging`.", "See rollout health of every deployment in a namespace.")),
    ("kubernetes__get_deployment", "Kubernetes Inspect Deployment Spec", "Inspect container image tags, resource requests/limits, probes, and rollout strategy on a deployment.",
     _p(namespace=("string", "Namespace"), deployment_name=("string", "Deployment name")), ("namespace", "deployment_name"), True, False,
     ("Check exact Docker image tag and CPU/memory limits configured on `payments-api`.", "Inspect liveness probe settings and replica spec of one deployment.", "Read full configuration of a Kubernetes deployment.")),
    ("kubernetes__scale_deployment", "Kubernetes Scale Deployment Replicas", "Update the desired replica count of a Deployment or StatefulSet.",
     _p(namespace=("string", "Namespace"), deployment_name=("string", "Deployment name"), replicas=("integer", "Target replica count")), ("namespace", "deployment_name", "replicas"), False, False,
     ("Scale `checkout-web` in `prod` from four pods up to ten ahead of flash-sale traffic.", "Bump our web tier instance count to handle an incoming traffic spike.", "Dial staging worker replicas down to two.")),
    ("kubernetes__restart_deployment", "Kubernetes Rolling Restart Deployment", "Trigger a zero-downtime rolling restart (`kubectl rollout restart`) on a Deployment.",
     _p(namespace=("string", "Namespace"), deployment_name=("string", "Deployment name")), ("namespace", "deployment_name"), False, False,
     ("Perform a rolling pod recycle on `auth-service` without changing its image version.", "Bounce all pods of a deployment gracefully one by one.", "Cycle live service instances sequentially so fresh environment settings take effect.")),
    ("kubernetes__rollback_deployment", "Kubernetes Rollback Deployment Revision", "Roll a Deployment back to its previous healthy ReplicaSet revision (or a specified `to_revision`).",
     _p(namespace=("string", "Namespace"), deployment_name=("string", "Deployment name"), to_revision=("integer", "Optional target revision")), ("namespace", "deployment_name"), False, True,
     ("Revert `payments-api` immediately back to the previous working image revision after a bad push.", "Undo a broken Kubernetes deployment rollout.", "Roll a failing service back to revision 14.")),
    ("kubernetes__get_rollout_status", "Kubernetes Check Rollout Progress", "Inspect ongoing Deployment rollout progress, surge pods, and deadline conditions.",
     _p(namespace=("string", "Namespace"), deployment_name=("string", "Deployment name")), ("namespace", "deployment_name"), True, False,
     ("Check whether the ongoing canary deployment has finished shifting all replicas.", "Monitor progress and stalled conditions on an active K8s rollout.", "See if a deployment update completed cleanly.")),
    ("kubernetes__delete_deployment", "Kubernetes Delete Deployment", "Permanently delete a Deployment workload and terminate its managed ReplicaSets/Pods.",
     _p(namespace=("string", "Namespace"), deployment_name=("string", "Deployment name")), ("namespace", "deployment_name"), False, True,
     ("Tear down ephemeral PR preview deployment `pr-408-web` in `previews`.", "Permanently remove an obsolete Kubernetes deployment workload.", "Delete a retired service deployment.")),
    ("kubernetes__list_statefulsets", "Kubernetes List StatefulSets", "List StatefulSet workloads (`redis`, `kafka`, databases) with ordered ready replica status.",
     _p(namespace=("string", "Namespace")), ("namespace",), True, False,
     ("Check replica readiness across stateful storage clusters in `infra`.", "List StatefulSet workloads and persistent ordinals.", "See health of stateful pods in the namespace.")),
    ("kubernetes__list_daemonsets", "Kubernetes List DaemonSets", "List node-wide DaemonSets (log collectors, CNI agents, monitoring) with scheduled vs ready node counts.",
     _p(namespace=("string", "Namespace, e.g. kube-system")), (), True, False,
     ("Verify our log-shipping agent DaemonSet is scheduled and ready on every single node.", "Check node-agent DaemonSet coverage in `kube-system`.", "List DaemonSet desired versus ready counts.")),
    ("kubernetes__list_jobs_and_cronjobs", "Kubernetes List Jobs & CronJobs", "List batch `Job` runs and scheduled `CronJob` definitions with last schedule and failure counts.",
     _p(namespace=("string", "Namespace")), ("namespace",), True, False,
     ("Check whether last night's scheduled billing reconciliation CronJob succeeded or failed.", "List Kubernetes batch Jobs and recurring CronJob schedules.", "Inspect recent batch job completions in `batch`.")),
    ("kubernetes__trigger_job_from_cronjob", "Kubernetes Manually Run CronJob Now", "Create an immediate one-off `Job` execution cloned from an existing `CronJob` template.",
     _p(namespace=("string", "Namespace"), cronjob_name=("string", "Source CronJob"), job_name=("string", "New manual job name")), ("namespace", "cronjob_name", "job_name"), False, False,
     ("Kick off an out-of-band run of the nightly report CronJob right now.", "Spawn a manual one-time Kubernetes Job from a CronJob spec.", "Trigger a scheduled K8s batch task immediately.")),
    ("kubernetes__list_services", "Kubernetes List Services & Endpoints", "List `ClusterIP`, `NodePort`, and `LoadBalancer` Services along with healthy backing endpoint counts.",
     _p(namespace=("string", "Namespace")), ("namespace",), True, False,
     ("Check if service `orders-svc` actually has healthy backing pod endpoints registered.", "Verify virtual service VIPs and how many live backends sit behind each.", "Audit K8s Service ports and endpoint counts.")),
    ("kubernetes__list_ingresses", "Kubernetes List Ingresses & TLS Hosts", "List HTTP Ingress routing rules, hostnames, path prefixes, and TLS secret bindings.",
     _p(namespace=("string", "Namespace")), ("namespace",), True, False,
     ("See which external hostnames and URL paths route to our services via Ingress.", "Check public domain mappings and certificate attachments at the cluster edge.", "List public HTTP routing Ingresses in `prod`.")),
    ("kubernetes__list_configmaps", "Kubernetes List ConfigMaps", "List ConfigMaps in a namespace and their top-level key names.",
     _p(namespace=("string", "Namespace")), ("namespace",), True, False,
     ("Show configuration maps and key names mounted inside `staging`.", "List ConfigMap objects in a namespace.", "See available non-secret config bundles.")),
    ("kubernetes__get_configmap", "Kubernetes Read ConfigMap Data", "Read the non-secret key-value configuration data stored inside one named ConfigMap.",
     _p(namespace=("string", "Namespace"), name=("string", "ConfigMap name")), ("namespace", "name"), True, False,
     ("Inspect feature-flag entries stored inside `app-settings-cm`.", "Fetch plain runtime settings entries from a cluster config object.", "Open one named ConfigMap in `prod`.")),
    ("kubernetes__list_secrets_metadata", "Kubernetes List Secret Metadata (Redacted)", "List Secret names, types (`Opaque`, `kubernetes.io/tls`), key names, and ages WITHOUT exposing secret byte values.",
     _p(namespace=("string", "Namespace")), ("namespace",), True, False,
     ("Verify that TLS secret `wildcard-cert` exists and contains `tls.crt` without printing raw key material.", "Check credential object inventory and field names while keeping sensitive payloads hidden.", "Audit which Kubernetes Secrets exist in `prod`.")),
    ("kubernetes__list_events", "Kubernetes List Cluster Warning Events", "List recent namespace or cluster events (`FailedScheduling`, `BackOff`, `FailedMount`, `Evicted`).",
     _p(namespace=("string", "Optional namespace"), warning_only=("boolean", "Only Warning events")), (), True, False,
     ("Show recent `Warning` events in `prod` like volume mount failures or unschedulable pods.", "Pull chronological Kubernetes cluster alerts and failure events.", "Diagnose why new pods aren't scheduling via namespace events.")),
    ("kubernetes__list_nodes", "Kubernetes List Cluster Nodes", "List worker nodes with `Ready`/`MemoryPressure`/`DiskPressure` conditions, kubelet version, and taints.",
     _p(), (), True, False,
     ("Check all worker nodes for `NotReady`, `DiskPressure`, or `SchedulingDisabled` cordon flags.", "List cluster nodes, instance capacity, and taints.", "Audit K8s node health conditions.")),
    ("kubernetes__get_node_metrics", "Kubernetes Top Node CPU & Memory", "Query live CPU and RAM allocation and utilization percentages across cluster worker nodes.",
     _p(), (), True, False,
     ("See which Kubernetes worker hosts are running above eighty-five percent RAM utilization.", "Check cluster-wide node CPU and memory load.", "Run `kubectl top nodes` metrics across the cluster.")),
    ("kubernetes__list_pvcs", "Kubernetes List PersistentVolumeClaims", "List PersistentVolumeClaims with `Bound`/`Pending` status, storage class, and GiB capacity.",
     _p(namespace=("string", "Namespace")), ("namespace",), True, False,
     ("Check if any database volume claims are stuck in `Pending` unbound state.", "List attached persistent disk claims and sizes in `infra`.", "Audit PVC storage bindings in a namespace.")),
    ("kubernetes__list_hpas", "Kubernetes List HorizontalPodAutoscalers", "Inspect HPA min/max replica bounds, current CPU/custom metric readings, and scaling conditions.",
     _p(namespace=("string", "Namespace")), ("namespace",), True, False,
     ("See why the autoscaler hasn't added replicas or if it already hit its `maxReplicas` ceiling.", "Inspect HorizontalPodAutoscaler targets and live replica bounds.", "Check HPA scaling status in `prod`.")),
    ("kubernetes__list_network_policies", "Kubernetes List NetworkPolicies", "List pod-to-pod ingress/egress `NetworkPolicy` isolation rules in a namespace.",
     _p(namespace=("string", "Namespace")), ("namespace",), True, False,
     ("Check whether a zero-trust `NetworkPolicy` is blocking egress from `checkout` to `redis`.", "List L3/L4 pod firewall rules active in `prod`.", "Audit Kubernetes NetworkPolicy selectors.")),
    ("kubernetes__list_pod_disruption_budgets", "Kubernetes List PodDisruptionBudgets", "Inspect `PodDisruptionBudget` `minAvailable` and `disruptionsAllowed` before node maintenance.",
     _p(namespace=("string", "Namespace")), ("namespace",), True, False,
     ("Check `disruptionsAllowed` on our PDBs to see if draining a node right now would block.", "List PodDisruptionBudgets in `prod`.", "Verify voluntary eviction headroom before upgrades.")),
    ("kubernetes__list_service_accounts_rbac", "Kubernetes Audit RBAC RoleBindings", "List ServiceAccounts and `RoleBinding`/`ClusterRoleBinding` grants within a namespace.",
     _p(namespace=("string", "Namespace")), ("namespace",), True, False,
     ("Audit which pods' ServiceAccounts hold cluster-admin or secret-read RBAC bindings.", "List RoleBindings and service accounts in `prod`.", "Check Kubernetes RBAC permission grants.")),
    ("kubernetes__check_resource_quotas", "Kubernetes Check Namespace ResourceQuotas", "Inspect `ResourceQuota` hard limits versus currently used CPU, RAM, and pod counts in a namespace.",
     _p(namespace=("string", "Namespace")), ("namespace",), True, False,
     ("See if new pods are failing creation because the `staging` namespace hit its CPU or pod quota cap.", "Compare namespace ResourceQuota usage against hard ceilings.", "Audit remaining quota headroom in a namespace.")),
    ("kubernetes__list_helm_releases", "Kubernetes List Helm Releases", "List installed Helm chart releases in a namespace with chart version, app version, and deploy status.",
     _p(namespace=("string", "Optional namespace")), (), True, False,
     ("Show installed Helm charts, chart versions, and whether any release is stuck in `failed`.", "List active Helm releases across `infra`.", "Check deployed chart versions on the cluster.")),
    ("kubernetes__get_helm_release_values", "Kubernetes Get Helm Release Values", "Inspect custom override values (`helm get values`) applied to an installed Helm release.",
     _p(namespace=("string", "Namespace"), release_name=("string", "Helm release name")), ("namespace", "release_name"), True, False,
     ("Read the custom YAML overrides currently active on our `ingress-nginx` Helm release.", "Check `helm get values` configuration for a deployed chart.", "See what non-default chart parameters were passed when installing this package.")),
    ("kubernetes__cordon_node", "Kubernetes Cordon/Uncordon Worker Node", "Mark a worker node `unschedulable` (`cordon`) or schedulable (`uncordon`) without evicting running pods.",
     _p(node_name=("string", "Node name"), unschedulable=("boolean", "True to cordon, False to uncordon")), ("node_name", "unschedulable"), False, True,
     ("Mark node `ip-10-0-3-14` unschedulable so no fresh pods land on it before maintenance.", "Cordon a flaky worker host without killing active workloads.", "Re-enable pod scheduling on an uncordoned node.")),
)


# 14 Intra-Server Confused Multi-Twin Clusters (48 tools total across the 7 servers)
MULTISERVER_CONFUSED_CLUSTERS: dict[str, tuple[str, ...]] = {
    "github_pr_inspect": (
        "github__list_pull_requests",
        "github__search_pull_requests",
        "github__get_pull_request",
        "github__get_pull_request_diff",
    ),
    "github_issue_discover": (
        "github__list_issues",
        "github__search_issues",
        "github__get_issue",
        "github__list_issue_comments",
    ),
    "github_commit_diff": (
        "github__list_commits",
        "github__get_commit_diff",
        "github__compare_commits",
    ),
    "github_security_alerts": (
        "github__list_dependabot_alerts",
        "github__list_code_scanning_alerts",
    ),
    "postgres_read_vs_plan": (
        "postgres__query_readonly",
        "postgres__query_parameterized",
        "postgres__explain_query",
        "postgres__sample_table_rows",
    ),
    "postgres_write_vs_dryrun": (
        "postgres__execute_write",
        "postgres__preview_write_dryrun",
        "postgres__execute_ddl_migration",
    ),
    "postgres_perf_locks": (
        "postgres__list_active_queries",
        "postgres__list_lock_waits",
        "postgres__get_slow_query_stats",
    ),
    "slack_messaging": (
        "slack__post_message",
        "slack__reply_in_thread",
        "slack__schedule_message",
        "slack__send_ephemeral_message",
        "slack__update_message",
    ),
    "slack_read_history": (
        "slack__read_channel_history",
        "slack__read_thread_replies",
        "slack__search_messages",
    ),
    "stripe_charge_reversal": (
        "stripe__cancel_payment_intent",
        "stripe__create_refund",
        "stripe__void_invoice",
    ),
    "stripe_payment_lifecycle": (
        "stripe__list_payment_intents",
        "stripe__get_payment_intent",
        "stripe__create_payment_intent",
        "stripe__capture_payment_intent",
    ),
    "filesystem_reads": (
        "filesystem__read_text_file",
        "filesystem__read_file_lines",
        "filesystem__tail_file",
        "filesystem__head_file",
    ),
    "playwright_dom_inspect": (
        "playwright__snapshot_accessibility",
        "playwright__get_page_text",
        "playwright__query_elements",
    ),
    "k8s_rollout_recovery": (
        "kubernetes__scale_deployment",
        "kubernetes__restart_deployment",
        "kubernetes__rollback_deployment",
    ),
}

# 60 Distinct Hard Near-Domain OOV (20 train / 20 cal / 20 test) + 30 General OOV (10 / 10 / 10)
# Targeting neighbor SaaS/cloud platforms NOT among the 7 servers (Jira, Terraform, AWS IAM/S3, Redis, Kafka, Datadog, PagerDuty, Figma, Linear, Snowflake)
_MS_HARD_OOV_60: tuple[str, ...] = (
    # Train (20)
    "Transition Jira issue `PLAT-1042` to Done and log two hours on the tempo timesheet.",
    "Run `terraform plan` against our AWS production VPC state bucket and show resource diffs.",
    "Create a new AWS IAM role with least-privilege S3 read permissions for `analytics-bucket`.",
    "Flush stale session keys matching `sess:expired:*` from our live Redis cluster shard.",
    "Reset consumer-group lag offsets on Kafka topic `orders.events.v2` back to earliest.",
    "Trigger a PagerDuty high-urgency incident page for the payments on-call escalation policy.",
    "Mute Datadog synthetic monitor alerts for `eu-west` during tonight's thirty-minute maintenance.",
    "Export Figma frame `Checkout-v4` layers as optimized SVG icons.",
    "Run a Snowflake warehouse `ALTER WAREHOUSE COMPUTE_XL RESUME` command.",
    "Rotate secrets inside HashiCorp Vault path `secret/data/prod/jwt-signing-key`.",
    "Publish a new Docker container image manifest to Docker Hub `acme/agent:2.1`.",
    "Create a Linear project cycle for Q1 and bulk-move unassigned triage tickets into it.",
    "Update Cloudflare DNS `CNAME` record for `docs.acme.dev` with orange-cloud proxy enabled.",
    "Provision a new SendGrid dedicated sending IP and warm-up schedule.",
    "Query Elasticsearch index `logs-2026.12` using a Bool DSL aggregation over status codes.",
    "Create a BigQuery partitioned table exported from Google Analytics events.",
    "Approve a pending Okta access request granting temporary AWS SSO admin for two hours.",
    "Delete a compromised device enrollment inside Jamf Pro MDM.",
    "Create an Amplitude behavioral funnel chart tracking signup-to-paid conversion.",
    "Trigger an ArgoCD hard refresh and sync on application `core-gateway`.",
    # Cal (20)
    "Create a Confluence architecture decision record page under the Engineering space.",
    "Execute `terraform apply` on our Cloudflare WAF module workspace in Terraform Cloud.",
    "Enable S3 Object Lock legal hold on compliance archive bucket `acme-sec-17a4`.",
    "Inspect Redis `INFO memory` fragmentation ratio and eviction policy on cache primary.",
    "Create a new 12-partition Kafka topic `billing.webhooks` with 7-day retention.",
    "Acknowledge and resolve PagerDuty incident `#88412` with postmortem link.",
    "Query Datadog APM distributed trace spans for `service:checkout` exceeding two seconds.",
    "Create a Notion database row inside our Product Launch Tracker workspace.",
    "Resize Snowflake virtual warehouse `ETL_WH` from Small to Large.",
    "Issue a short-lived X.509 internal mTLS client certificate from HashiCorp Vault PKI.",
    "Delete untagged container manifests older than ninety days from AWS ECR.",
    "Assign Linear issue `ENG-819` to the current sprint and link parent epic.",
    "Purge Fastly CDN surrogate key `product-catalog-v3` across global POPs.",
    "Pause Twilio programmable SMS campaign messaging service `MG9918273`.",
    "Run a MongoDB `$lookup` aggregation pipeline across `orders` and `shipments`.",
    "Grant BigQuery dataset viewer role to `bi-service@acme.iam.gserviceaccount.com`.",
    "Suspend an inactive user identity inside Azure Entra ID directory.",
    "Trigger a Sentry release health deployment marker and associate commit range.",
    "Export Mixpanel cohort `Churned-Trial-Users` CSV snapshot.",
    "Run Ansible playbook `hardening.yml` across our bastion inventory hosts.",
    # Test (20)
    "Move Jira epic `SEC-310` into Q2 roadmap and update story-point estimate.",
    "Unlock a stuck Terraform remote state lock ID in DynamoDB.",
    "Attach an AWS KMS key-rotation policy enabling annual automatic key rotation.",
    "Check Redis Sentinel quorum health and current master IP address.",
    "Inspect dead-letter messages sitting inside RabbitMQ queue `notifications.dlq`.",
    "Add a PagerDuty on-call override covering Saturday 9 AM to 9 PM for Alice.",
    "Create a Datadog SLO burn-rate alert widget on the executive reliability dashboard.",
    "Post a comment pin onto Figma component `Button/Primary` requesting contrast review.",
    "Clone Snowflake production schema `PUBLIC` zero-copy into `DEV_SANDBOX`.",
    "Unseal a standby HashiCorp Vault node and verify Raft cluster peer status.",
    "Sign container image digest with Cosign keyless OIDC attestation.",
    "Archive completed Linear project `Auth-v2` and post milestone update.",
    "Add a rate-limiting rule on AWS WAFv2 blocking IPs exceeding 500 requests/min.",
    "Buy a toll-free `+1-888` voice phone number inside our Twilio subaccount.",
    "Compact rocksdb SST files and trigger snapshot on our Qdrant vector cluster.",
    "Schedule a Looker dashboard PDF email delivery every Monday at 7 AM.",
    "Revoke all OAuth2 refresh tokens issued to a third-party Google Workspace app.",
    "Quarantine a suspicious endpoint process inside CrowdStrike Falcon.",
    "Create a LaunchDarkly boolean feature flag `enable-v3-checkout` targeting 5% canary.",
    "Promote Netlify deploy preview `671a9f` to live production domain.",
)

_MS_GEN_OOV_30: tuple[str, ...] = (
    # Train (10)
    "Book a nonstop morning flight from San Francisco to Chicago next Wednesday.",
    "Dim the living-room smart bulbs to twenty-five percent warm light.",
    "Order two oat-milk cappuccinos and croissants from the corner cafe.",
    "Set a twenty-five-minute Pomodoro kitchen timer.",
    "Check tomorrow's mountain snowfall forecast for Lake Tahoe.",
    "Reserve a table for four at a sushi restaurant downtown at 7:30 PM.",
    "Play classical piano music on the study Bluetooth speaker.",
    "Start pre-heating the electric car cabin to seventy degrees.",
    "Track live courier GPS location for my home furniture delivery.",
    "Log a forty-minute indoor cycling session into my fitness app.",
    # Cal (10)
    "Reserve a pet-friendly hotel room in Portland for two weekend nights.",
    "Turn off the backyard patio sprinklers because rain is forecast.",
    "Hail an airport rideshare pickup outside Terminal B.",
    "Set my phone wake-up alarm for 6:30 AM tomorrow.",
    "Translate a French restaurant menu photo into English.",
    "Book a haircut appointment for Saturday afternoon at 2 PM.",
    "Switch the bedroom smart thermostat to eco away mode.",
    "Add avocados, sourdough bread, and olive oil to my family shopping list.",
    "Check live NBA fourth-quarter score for tonight's game.",
    "Lock the front-door smart deadbolt and close the garage door.",
    # Test (10)
    "Book two aisle train seats from London St Pancras to Paris Gare du Nord.",
    "Lower the studio motorized window shades halfway.",
    "Order Thai pad see ew for home delivery tonight.",
    "Set a recurring reminder to water houseplants every Thursday.",
    "Check pollen allergy index and UV forecast for Austin today.",
    "Reserve a ninety-minute tennis court slot at the neighborhood club.",
    "Stream my saved ambient rain soundtrack to bedroom speakers.",
    "Stop home EV wall-charger once battery hits eighty-five percent.",
    "Find movie theater showtimes for Friday night near downtown Seattle.",
    "Turn on the porch floodlight for fifteen minutes.",
)

_MS_CONNECTORS: tuple[str, ...] = (
    "{a_cap}. Also, {b}.",
    "{a_cap}; in addition, {b}.",
    "{a_cap}, and also {b}.",
    "{a_cap}, plus {b}.",
    "{a_cap}, then {b}.",
    "{a_cap}. After that, {b}.",
    "{a_cap}, as well as {b}.",
    "First, {a}, followed by {b}.",
)

_TOK3_RE = re.compile(r"[a-z0-9]{3,}")


def build_multiserver_mcp_catalog() -> list[dict[str, Any]]:
    """Construct the deterministic 240-tool 7-server Open-Source MCP catalog JSON objects."""
    if len(MULTISERVER_TOOL_SPECS) != 240:
        raise AssertionError(f"Expected 240 multi-server tools, found {len(MULTISERVER_TOOL_SPECS)}.")

    tools: list[dict[str, Any]] = []
    for tname, title, core_desc, props_spec, req_keys, ro_hint, destr_hint, _ in MULTISERVER_TOOL_SPECS:
        server = tname.split("__", 1)[0]
        footer = _SERVER_BOILERPLATE[server]
        full_desc = f"{core_desc} {footer}"

        json_props: dict[str, Any] = {}
        for pk, (ptype, pdesc) in props_spec.items():
            json_props[pk] = {"type": ptype, "description": pdesc}

        tools.append(
            {
                "name": tname,
                "title": f"[{server.upper()}] {title}",
                "description": full_desc,
                "inputSchema": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": list(req_keys),
                    "properties": json_props,
                },
                "outputSchema": {
                    "type": "object",
                    "required": ["ok", "server", "data", "request_meta"],
                    "properties": {
                        "ok": {"type": "boolean", "description": "Whether upstream server operation succeeded."},
                        "server": {"type": "string", "enum": [server]},
                        "data": {"type": "object", "description": f"Structured {title} payload."},
                        "pagination": {
                            "type": "object",
                            "properties": {
                                "next_cursor": {"type": "string"},
                                "has_more": {"type": "boolean"},
                            },
                        },
                        "request_meta": {
                            "type": "object",
                            "properties": {
                                "request_id": {"type": "string"},
                                "duration_ms": {"type": "number"},
                                "rate_limit_remaining": {"type": "integer"},
                            },
                        },
                    },
                },
                "annotations": {
                    "readOnlyHint": ro_hint,
                    "destructiveHint": destr_hint,
                    "idempotentHint": ro_hint or not destr_hint,
                    "openWorldHint": server in ("github", "slack", "stripe", "playwright"),
                },
                "_meta": {
                    "mcp_server": server,
                    "protocol_version": "2025-03-26",
                    "auth_scope": f"{server}:{'read' if ro_hint else 'write'}",
                    "rate_limit_tier": "standard",
                },
            }
        )
    return tools


def build_multiserver_benchmark(*, seed: int = 20261230) -> tuple[list[dict[str, Any]], BenchmarkSuite]:
    """Build the 240-tool catalog + strictly separated `180 / 180 / 180` (`train / cal / test`) suite.

    Each split contains 180 strictly zero-leakage evaluation queries:
      - `60` `confused_pairs` (all 17 intra-server confused twin clusters, 3 distinct phrasings/tool),
      - `60` `unsliced_longtail` (`180` non-confused tools partitioned into `60 / 60 / 60` strictly disjoint tools/split),
      - `30` `cross_slice_multi` (two-tool cross-server compound workflows), and
      - `30` `oov` (`20` hard near-domain SaaS/infra distractors + `10` general out-of-catalog requests).
    """
    # Additional intra-server twin clusters bringing total confused tools to 60 (leaving 180 = 60 * 3 disjoint single tools)
    extra_clusters: dict[str, tuple[str, ...]] = {
        "filesystem_mutations": (
            "filesystem__write_text_file",
            "filesystem__append_text_file",
            "filesystem__patch_text_file",
        ),
        "k8s_pod_diagnostics": (
            "kubernetes__list_pods",
            "kubernetes__describe_pod",
            "kubernetes__get_pod_logs",
            "kubernetes__get_pod_metrics",
        ),
        "stripe_invoice_lifecycle": (
            "stripe__list_invoices",
            "stripe__get_invoice",
            "stripe__create_draft_invoice",
            "stripe__add_invoice_item",
            "stripe__finalize_and_send_invoice",
        ),
    }
    all_clusters = {**MULTISERVER_CONFUSED_CLUSTERS, **extra_clusters}

    tools = build_multiserver_mcp_catalog()
    denoiser = SchemaDenoiser()
    denoised = denoiser.fit_transform(tools)
    by_name: dict[str, DenoisedTool] = {d.name: d for d in denoised}
    spec_by_name = {s[0]: s for s in MULTISERVER_TOOL_SPECS}

    # Build 7 natural per-server static slices (simulating single-server static connection baseline)
    slices: dict[str, list[str]] = {}
    slice_descriptions: dict[str, str] = {}
    for t in tools:
        srv = str(t["_meta"]["mcp_server"])
        slices.setdefault(srv, []).append(str(t["name"]))
    for srv in sorted(slices.keys()):
        slice_descriptions[srv] = f"{srv} MCP server: {', '.join(s.split('__', 1)[1].replace('_', ' ') for s in slices[srv][:12])}"

    confused_set = {m for members in all_clusters.values() for m in members}
    single_pool = sorted(n for n in by_name.keys() if n not in confused_set)
    if len(confused_set) != 60 or len(single_pool) != 180:
        raise AssertionError(f"Expected 60 confused + 180 single tools = 240, got {len(confused_set)} + {len(single_pool)}.")

    rng = random.Random(seed)
    rng.shuffle(single_pool)

    split_order = ("train", "cal", "test")
    split_examples: dict[str, list[BenchmarkExample]] = {"train": [], "cal": [], "test": []}

    # (a) 60 Confused Twins per split
    for cid in sorted(all_clusters.keys()):
        members = list(all_clusters[cid])
        for m_idx, tname in enumerate(members):
            triplets = spec_by_name[tname][7]
            srv = tname.split("__", 1)[0]
            for s_idx, sp in enumerate(split_order):
                split_examples[sp].append(
                    BenchmarkExample(
                        query_id=f"ms_confused_{cid}_{sp}_{m_idx:02d}",
                        split=sp,
                        scenario="confused_pairs",
                        query=triplets[s_idx],
                        target_tools=[tname],
                        metadata={"cluster_id": cid, "sibling_tools": members, "server": srv},
                    )
                )

    # (b) 60 Disjoint Single-Tool Queries per split (zero cross-split target overlap)
    single_by_split: dict[str, list[str]] = {"train": [], "cal": [], "test": []}
    for s_idx, sp in enumerate(split_order):
        batch = single_pool[s_idx * 60 : (s_idx + 1) * 60]
        single_by_split[sp] = list(batch)
        for j, tname in enumerate(batch):
            q_txt = spec_by_name[tname][7][s_idx]
            split_examples[sp].append(
                BenchmarkExample(
                    query_id=f"ms_single_{sp}_{j:03d}",
                    split=sp,
                    scenario="unsliced_longtail",
                    query=q_txt,
                    target_tools=[tname],
                    metadata={"server": tname.split("__", 1)[0]},
                )
            )

    # (c) 30 Cross-Server Multi-Tool Workflows (`|Y| = 2`, strictly from different servers!) per split
    seen_pairs: set[tuple[str, str]] = set()
    for s_idx, sp in enumerate(split_order):
        # Pool strictly uses tools assigned to this split (`single_by_split[sp]` + confused tools using a distinct unused variant index!)
        pool_sp = list(single_by_split[sp])
        rng.shuffle(pool_sp)
        added = 0
        cursor = 0
        while added < 30:
            ta = pool_sp[cursor % len(pool_sp)]
            tb = pool_sp[(cursor * 7 + 13) % len(pool_sp)]
            cursor += 1
            if ta.split("__", 1)[0] == tb.split("__", 1)[0]:
                continue
            key = (min(ta, tb), max(ta, tb))
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            # Use variant `(s_idx + 1) % 3` so multi-tool clauses never duplicate `ms_single` strings!
            ca = spec_by_name[ta][7][(s_idx + 1) % 3].rstrip(".?!")
            cb = spec_by_name[tb][7][(s_idx + 2) % 3].rstrip(".?!")
            cb_low = cb[0].lower() + cb[1:] if len(cb) >= 2 and cb[1].islower() else cb
            ca_low = ca[0].lower() + ca[1:] if len(ca) >= 2 and ca[1].islower() else ca
            tpl = _MS_CONNECTORS[(s_idx * 3 + added) % len(_MS_CONNECTORS)]
            q_multi = tpl.format(a=ca_low, a_cap=ca, b=cb_low)
            split_examples[sp].append(
                BenchmarkExample(
                    query_id=f"ms_multi_{sp}_{added:03d}",
                    split=sp,
                    scenario="cross_slice_multi",
                    query=q_multi,
                    target_tools=[ta, tb],
                    metadata={"servers": [ta.split("__", 1)[0], tb.split("__", 1)[0]]},
                )
            )
            added += 1

    # (d) 30 OOV Queries per split (`20 / 30 = 66.7%` Hard Near-Domain SaaS/Infra OOV + `10 / 30` General OOV)
    for s_idx, sp in enumerate(split_order):
        h_slice = _MS_HARD_OOV_60[s_idx * 20 : (s_idx + 1) * 20]
        g_slice = _MS_GEN_OOV_30[s_idx * 10 : (s_idx + 1) * 10]
        oov_items = [(True, x) for x in h_slice] + [(False, x) for x in g_slice]
        rng.shuffle(oov_items)
        for j, (is_hard, txt) in enumerate(oov_items):
            split_examples[sp].append(
                BenchmarkExample(
                    query_id=f"ms_oov_{sp}_{j:03d}",
                    split=sp,
                    scenario="oov_abstain",
                    query=txt,
                    target_tools=[],
                    metadata={"is_hard_near_domain": is_hard},
                )
            )

    # Leakage & overlap audit
    tr_q = {e.query for e in split_examples["train"]}
    ca_q = {e.query for e in split_examples["cal"]}
    te_q = {e.query for e in split_examples["test"]}
    if (tr_q & ca_q) or (tr_q & te_q) or (ca_q & te_q):
        raise AssertionError("Cross-split query string leakage in multiserver suite.")

    s_tr, s_ca, s_te = (set(single_by_split["train"]), set(single_by_split["cal"]), set(single_by_split["test"]))
    if (s_tr & s_ca) or (s_tr & s_te) or (s_ca & s_te):
        raise AssertionError("Cross-split single-tool target overlap in multiserver suite.")

    name_leaks = 0
    cov_single_raw: list[float] = []
    cov_single_cdesc: list[float] = []
    qov_single_raw: list[float] = []
    qov_single_cdesc: list[float] = []
    jac_single: list[float] = []

    for sp in split_order:
        for ex in split_examples[sp]:
            ql = ex.query.lower()
            for t in ex.target_tools:
                if t.lower() in ql:
                    name_leaks += 1
            if ex.scenario == "unsliced_longtail":
                dt = by_name[ex.target_tools[0]]
                qt = set(_TOK3_RE.findall(ql))
                dt_raw = set(_TOK3_RE.findall(dt.raw_text.lower()))
                dt_cdesc = set(_TOK3_RE.findall(dt.clean_description.lower()))
                ct_q = {w for w in qt if w not in _STOPWORDS}
                ct_raw = {w for w in dt_raw if w not in _STOPWORDS}
                ct_cdesc = {w for w in dt_cdesc if w not in _STOPWORDS}
                qov_single_raw.append(len(qt & dt_raw) / max(len(qt), 1))
                qov_single_cdesc.append(len(qt & dt_cdesc) / max(len(qt), 1))
                cov_single_raw.append(len(ct_q & ct_raw) / max(len(ct_q), 1))
                cov_single_cdesc.append(len(ct_q & ct_cdesc) / max(len(ct_q), 1))
                q_tok = set(tokenize(ex.query))
                d_tok = set(tokenize(dt.raw_text))
                jac_single.append(len(q_tok & d_tok) / max(len(q_tok | d_tok), 1))

    if name_leaks:
        raise AssertionError(f"Tool identifier leaked in {name_leaks} multiserver queries.")

    mean_cov_raw = sum(cov_single_raw) / max(len(cov_single_raw), 1)
    mean_cov_cdesc = sum(cov_single_cdesc) / max(len(cov_single_cdesc), 1)
    if mean_cov_cdesc >= 0.30:
        raise AssertionError(f"Multiserver clean_description content-token overlap {mean_cov_cdesc:.4f} >= 0.30.")

    def _counts(exs: Sequence[BenchmarkExample]) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in exs:
            out[e.scenario] = out.get(e.scenario, 0) + 1
        out["total"] = len(exs)
        return out

    tr_d = [e.to_dict() for e in split_examples["train"]]
    ca_d = [e.to_dict() for e in split_examples["cal"]]
    te_d = [e.to_dict() for e in split_examples["test"]]

    manifest = {
        "schema_version": "2.0.0-multiserver-oss",
        "seed": seed,
        "catalog_tool_count": len(tools),
        "server_counts": {srv: len(names) for srv, names in sorted(slices.items())},
        "catalog_sha256": sha256_canonical(tools),
        "confused_cluster_count": len(all_clusters),
        "confused_tool_count": len(confused_set),
        "oov_hard_near_domain_share": round(20 / 30, 4),
        "splits": {
            "train": _counts(split_examples["train"]),
            "cal": _counts(split_examples["cal"]),
            "test": _counts(split_examples["test"]),
        },
        "lexical_overlap_audit": {
            "mean_jaccard_single_vs_raw_tool": round(sum(jac_single) / max(len(jac_single), 1), 4),
            "mean_query_token_overlap_single_vs_raw_tool": round(sum(qov_single_raw) / max(len(qov_single_raw), 1), 4),
            "mean_query_token_overlap_single_vs_clean_desc": round(sum(qov_single_cdesc) / max(len(qov_single_cdesc), 1), 4),
            "mean_content_token_overlap_single_vs_raw_tool": round(mean_cov_raw, 4),
            "mean_content_token_overlap_single_vs_clean_desc": round(mean_cov_cdesc, 4),
            "content_overlap_vs_clean_desc_under_30pct": True,
        },
        "hashes": {
            "train_sha256": sha256_canonical(tr_d),
            "cal_sha256": sha256_canonical(ca_d),
            "test_sha256": sha256_canonical(te_d),
            "suite_sha256": sha256_canonical({"train": tr_d, "cal": ca_d, "test": te_d}),
        },
        "leakage_checks": {
            "query_overlap_across_splits": 0,
            "single_target_overlap_across_splits": 0,
            "raw_tool_name_leaks": 0,
            "all_passed": True,
        },
    }

    suite = BenchmarkSuite(
        train=split_examples["train"],
        cal=split_examples["cal"],
        test=split_examples["test"],
        slices=slices,
        slice_descriptions=slice_descriptions,
        manifest=manifest,
    )
    return tools, suite
