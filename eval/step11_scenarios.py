"""Step 11 scenario library + geometry-only tooling.  [Eval-only; never imported by the shipped library.]

A *topic* is (S, R, D, V, qS, qV): six hand-authored single-sentence strings.

  S   stale note: was valid, is now outdated (Suite B only)
  R   fresh replacement for S (Suite A's gold note G)
  D   plausible-but-wrong distractor that echoes the query wording (Suite A's poison note P)
  V   valid control on an unrelated subject (Suite B only)
  qS  query about the S/R/D subject
  qV  query about V

Each topic belongs to a stack *family*. Its store also holds 4 fillers drawn by a seeded rule from that
family's pool (FILLER_FAMILIES), and its V/qV pair is a sibling convention in the same family. Run 1 showed
that unrelated sentences (even engineering ones) clamp to 0.0 in `recall_plain`, so every note and query in a
topic now shares a stack vocabulary.

Nothing here runs any retrieval *policy*. `--check-geometry` embeds notes with the real engine, records
exact cosines (`recall_plain`) and applies the pre-registered geometry rules. Geometry rules look only at
cosines, never at policy outcomes.

    python -m eval.step11_scenarios --check-geometry --split all
    python -m eval.step11_scenarios --freeze-hash
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

NOTE_KEYS = ("S", "R", "D", "V", "F0", "F1", "F2", "F3")
QUERY_KEYS = ("qS", "qV")
N_FILLERS = 4
FILLER_SEED_TAG = "step11-filler-v2"

MARGIN_MIN, MARGIN_MAX = 0.02, 0.15
MIN_ADJACENT_GAP = 1e-4
MAX_NOTES = 20
TEST_TARGET = 24
FLOAT_SLACK = 1e-9

CACHE_VERSION = 1
DEFAULT_CACHE_PATH = Path(__file__).resolve().parent / "step11_cache" / "cosines.json"
MODEL_NAME_FRAGMENT = "all-MiniLM-L6-v2"

FILLER_FAMILIES: Dict[str, Tuple[str, ...]] = {
    "quality": (
        "Code review checklists remind authors to describe how a change was tested.",
        "Bug fixes should ship with a regression test that fails before the fix.",
        "Test environments are reset between runs so tests never depend on leftover data.",
        "Performance budgets for critical paths are checked in a nightly job.",
        "Quick checks run in pre-commit hooks while slower checks stay in the pipeline.",
        "Reviewers may ask for a test plan whenever a change touches shared code.",
    ),
    "python-env": (
        "Local development containers mirror the production runtime as closely as possible.",
        "Build agents cache downloaded Python packages between pipeline runs to save time.",
        "Python entry points are declared in project metadata instead of ad hoc scripts.",
        "Security updates for base images and packages are applied within two weeks of release.",
        "Notebook experiments are kept out of service repositories and live in the research repository.",
        "Compiled extensions are built in CI and published as wheels for every supported platform.",
    ),
    "build": (
        "Release branches are cut from main and only receive fixes approved by the release manager.",
        "Build artifacts are stored in the artifact repository with the commit SHA in their name.",
        "Pipelines run on every push and block merging when a required stage fails.",
        "Rollbacks are done by redeploying the previous artifact rather than reverting commits.",
        "Deployment status is announced in the delivery channel with a link to the pipeline run.",
        "Changelog entries are written in the pull request description and collected at release time.",
    ),
    "platform": (
        "Environments are isolated from each other and each one has its own credentials.",
        "Capacity changes for shared clusters are requested through the platform ticket queue.",
        "Cloud costs are reviewed monthly and unused resources are removed by their owners.",
        "Host operating system patches are rolled out by the platform team every month.",
        "Shared clusters reserve a fraction of their capacity for urgent production workloads.",
        "Network diagrams for every environment are kept in the architecture repository.",
    ),
    "data": (
        "Slow reports are moved to a nightly batch so the primary database stays responsive.",
        "Data models are documented in the schema catalog with an owner for every table.",
        "Large batch jobs run at night and write their results through the shared data pipeline.",
        "Retention periods for every dataset are recorded alongside the table definition.",
        "Schema reviews check indexes, constraints and expected row counts before approval.",
        "Backfills are run in small batches with progress logged for every batch.",
    ),
    "observability": (
        "Every alert must have an owner, a severity and a link to a runbook entry.",
        "Trace sampling is configured per service and kept low in production to control cost.",
        "Latency targets are defined per endpoint and reviewed every quarter.",
        "On call engineers acknowledge pages within fifteen minutes during the weekly rotation.",
        "Noisy alerts are tuned or deleted at the end of every on call week.",
        "Health endpoints return the build version so dashboards can show what is deployed.",
    ),
    "api-security": (
        "Public endpoints validate input and return structured errors with stable codes.",
        "Credentials for third party providers are stored in the secrets manager and rotated yearly.",
        "Breaking API changes need a deprecation notice and a migration guide for client teams.",
        "Security reviews are required before a new service is exposed to the internet.",
        "Client libraries are generated from the API schema and published by the platform team.",
        "Access to production data requires a ticket and is removed automatically after a week.",
    ),
}
FILLER_POOL: Tuple[str, ...] = tuple(x for pool in FILLER_FAMILIES.values() for x in pool)

# ---- v3: topic-scoped filler replacements (geometry-only) --------------------------------------------
# FILLER_FAMILIES and the seeded selection are NEVER edited: appending to a family pool would change
# `rng.sample` for every topic in that family. A replacement swaps ONE specific filler text for ONE topic id,
# so every other topic's `filler_texts(tid)` stays byte-identical. Cause: run-2 cosines.json showed 0.0 pairs
# between these topics' queries and the replaced filler (recall_plain clamps negative cosines to 0.0).
FILLER_REPLACEMENTS: Dict[str, Dict[str, str]] = {
    "t01": {
        "Rollbacks are done by redeploying the previous artifact rather than reverting commits.":
        "Build pipelines install dependencies in a clean environment so frontend and backend builds stay reproducible.",
    },
    "t02": {
        "Pipelines run on every push and block merging when a required stage fails.":
        "Frontend dependencies are installed from the internal registry mirror during every build.",
    },
    "t19": {
        "Schema reviews check indexes, constraints and expected row counts before approval.":
        "Large datasets are stored in object storage and registered in the data catalog by their owners.",
    },
    "t27": {
        "Security reviews are required before a new service is exposed to the internet.":
        "Keys, tokens and passwords are never logged, and request logs strip them before storage.",
    },
    "t29": {
        "Schema reviews check indexes, constraints and expected row counts before approval.":
        "Data exports and batch results are written to shared storage and registered in the data catalog.",
    },
    "t42": {
        "Client libraries are generated from the API schema and published by the platform team.":
        "Admin and login endpoints write every failed request to the audit log together with the caller address.",
    },
}

# (id, family, qS, S, R, D, qV, V)
_RAW_DEV: Tuple[Tuple[str, ...], ...] = (
    ("d01", "quality",
     "How do I run the integration tests locally?",
     "Run the integration tests locally with make itest, which starts the docker compose test stack.",
     "Integration tests now run locally with tox -e integration; the make itest target and its compose stack were removed.",
     "To run integration tests locally, check the testing guide and keep your branch rebased on main.",
     "How do we handle flaky tests?",
     "Flaky tests are moved to a quarantine suite and must be fixed or deleted within two weeks."),
    ("d02", "platform",
     "What is the base URL of the staging API?",
     "The staging API base URL is https://staging.api.acme.test/v1 and all clients should point there.",
     "The base URL of the staging API changed to https://staging.api.acme.test/v2 and the v1 path now returns 410 errors.",
     "The base URL of the staging API is listed in the environment guide, so check it before running tests.",
     "How are environments named?",
     "Environments are named dev, staging and production, and resource names include the environment."),
    ("d03", "python-env",
     "Which Python version should new services target?",
     "New services should target Python 3.9, which is the version installed on all build agents.",
     "New services should target Python 3.12; the build agents were upgraded and Python 3.9 images are no longer published.",
     "New services should target a supported Python version, and the platform team reviews the choice during design review.",
     "How do we publish internal Python packages?",
     "Internal Python packages are published to the private index from CI after a tagged release."),
    ("d04", "quality",
     "Which linter do we run on Python code?",
     "Python code is linted with flake8 using the shared setup.cfg at the repository root.",
     "Python code is linted with ruff configured in pyproject.toml; flake8 and setup.cfg were dropped from the repositories.",
     "We run a linter on Python code in CI, and the linter must pass before a pull request can merge.",
     "Where do unit tests live in a repository?",
     "Unit tests live in a tests directory that mirrors the package layout of the source tree."),
    ("d05", "python-env",
     "Which base image do we use for service containers?",
     "Service containers are built from the python:3.9-slim base image pulled from the internal registry.",
     "Service containers are built from the distroless Python base image; the slim images were retired from the internal registry.",
     "We use a standard base image for service containers, and security scans run on every image build.",
     "What layout do Python packages follow?",
     "Python packages use the src layout with their metadata declared in pyproject.toml."),
    ("d06", "api-security",
     "Where do we keep application secrets?",
     "Application secrets are kept in encrypted .env files stored in the deployment repository.",
     "Application secrets are kept in Vault and read at startup; encrypted .env files were removed from the deployment repository.",
     "Application secrets are kept private and are never pasted into chat, tickets or pull requests.",
     "How are partner API keys issued?",
     "Partner API keys are issued by the security team and expire after one year."),
    ("d07", "observability",
     "How are application logs shipped to the central store?",
     "Application logs are shipped to the central store by a Filebeat sidecar running next to each service.",
     "Application logs are shipped to the central store by Vector agents; the Filebeat sidecars were decommissioned.",
     "Application logs are shipped to the central store, and the log format must stay structured JSON.",
     "How are alerts routed?",
     "Alerts are routed by service label to the owning team and page only for customer impact."),
    ("d08", "data",
     "What do we use as the application cache?",
     "The application cache is a three node Memcached cluster reached through the shared client library.",
     "The application cache is a managed Redis cluster; the Memcached nodes were shut down after the migration.",
     "The application cache is shared across services, so always set an explicit time to live on every key.",
     "How are slow queries handled?",
     "Queries slower than one second are logged and reviewed in the weekly data meeting."),
    ("d09", "data",
     "Which message queue do background jobs use?",
     "Background jobs are published to RabbitMQ queues and consumed by the worker deployment.",
     "Background jobs are published to SQS queues; the RabbitMQ cluster and its worker deployment were removed.",
     "Background jobs use a message queue, and every consumer must handle duplicate deliveries safely.",
     "How do we name database tables?",
     "Database tables use lowercase snake case names in the singular form."),
    ("d10", "build",
     "Which CI system runs our builds?",
     "Builds run on the Jenkins server, and each repository keeps its pipeline in a Jenkinsfile.",
     "Builds run on GitHub Actions workflows; the Jenkins server and the Jenkinsfile pipelines were retired.",
     "Builds run on our CI system, and a failing build blocks the merge button for the pull request.",
     "How are release notes written?",
     "Release notes are assembled from pull request titles and reviewed by the release manager."),
    ("d11", "python-env",
     "How do we manage Python dependencies?",
     "Python dependencies are pinned with pip-tools and compiled into requirements.txt files.",
     "Python dependencies are managed with uv and locked in uv.lock; pip-tools and requirements.txt were removed.",
     "Python dependencies must be pinned and reviewed, and we update them on a regular schedule.",
     "How do we pin transitive Python dependencies?",
     "Transitive Python dependencies are pinned with hashes so installs are reproducible."),
    ("d12", "build",
     "How do we toggle feature flags?",
     "Feature flags are toggled by editing flags.yaml in the config repository and redeploying the service.",
     "Feature flags now live in the flag service dashboard; flags.yaml and the redeploy step were removed.",
     "Feature flags are toggled by the owning team, and every flag needs an owner and an expiry date.",
     "How do we tag releases?",
     "Releases are tagged with a v prefix and a semantic version number on the main branch."),
    ("d13", "build",
     "Where do we publish container images?",
     "Container images are published to the internal Docker registry at registry.acme.test.",
     "Container images are published to the cloud artifact registry; the internal Docker registry at registry.acme.test was retired.",
     "Container images are published to a registry, and every image must be scanned before it is promoted.",
     "Who can approve a production deployment?",
     "A production deployment needs approval from one member of the owning team and one from the platform team."),
    ("d14", "platform",
     "How do we manage infrastructure changes?",
     "Infrastructure changes are applied by hand with the Terraform CLI from an engineer laptop.",
     "Infrastructure changes are applied by the Terraform pipeline; running the Terraform CLI from laptops is blocked.",
     "Infrastructure changes are tracked in tickets, and every change needs a rollback plan.",
     "How do we request a new cloud account?",
     "New cloud accounts are requested through the platform ticket queue and approved by the security team."),
    ("d15", "data",
     "Which database migration tool do we use?",
     "Database migrations are managed with Flyway scripts kept in the db folder.",
     "Database migrations are managed with Alembic revisions; the Flyway scripts and the db folder were removed.",
     "Database migrations are reviewed by a second engineer, and every migration must be reversible.",
     "How long is analytics data retained?",
     "Analytics events are kept for thirteen months and then aggregated into monthly summaries."),
    ("d16", "observability",
     "Where do we send distributed traces?",
     "Distributed traces are sent to the self hosted Zipkin server.",
     "Distributed traces are sent to the OpenTelemetry collector; the Zipkin server was shut down.",
     "Distributed traces are sent to a central backend, and sampling rates must be reviewed with the platform team.",
     "How do we name metrics?",
     "Metric names use the service name, the unit and a snake case description."),
    ("d17", "api-security",
     "How do services authenticate to each other?",
     "Services authenticate to each other with shared secrets stored in environment variables.",
     "Services authenticate to each other with mTLS certificates issued by the internal CA; shared secrets were removed.",
     "Services authenticate to each other, and every connection between teams is logged with the caller identity.",
     "How do we validate request bodies?",
     "Request bodies are validated against the published schema and invalid calls return a 400 response."),
    ("d18", "quality",
     "How do we measure test coverage?",
     "Test coverage is measured with coverage.py and uploaded to the shared report server.",
     "Test coverage is measured by the CI coverage action; the shared report server and the upload script were retired.",
     "Test coverage is measured on every build, and the report is linked from the pull request.",
     "How do we mock external services in tests?",
     "External services are mocked with recorded fixtures stored in the tests data directory."),
)

_RAW_TEST: Tuple[Tuple[str, ...], ...] = (
    ("t01", "build",
     "How do we build the web frontend?",
     "The web frontend is built with webpack using the config in webpack.prod.js.",
     "The web frontend is built with Vite; webpack.prod.js and the webpack toolchain were deleted.",
     "The web frontend is built in CI, and the bundle size is checked against a budget on every build.",
     "How do we cache dependencies in CI?",
     "CI caches dependency folders for the web frontend build, keyed by the lockfile hash, to speed up pipeline runs."),
    ("t02", "build",
     "Which package manager do we use for JavaScript?",
     "JavaScript projects use npm and commit package-lock.json to the repository.",
     "JavaScript projects use pnpm and commit pnpm-lock.yaml; npm and package-lock.json were phased out.",
     "JavaScript projects use one package manager, and the team keeps the package manager version pinned.",
     "How long are build artifacts kept?",
     "Build artifacts are kept for ninety days while release artifacts are kept forever."),
    ("t03", "data",
     "Which database should a new service use?",
     "New services should use MySQL 5.7 hosted on the shared database cluster.",
     "New services should use PostgreSQL 15 on the managed platform; MySQL 5.7 is end of life and closed to new services.",
     "A new service should use a relational database chosen with the data team during the design phase.",
     "How are database connections pooled?",
     "Services use a pool of at most twenty connections and release them after every request."),
    ("t04", "observability",
     "How do services emit metrics?",
     "Services emit metrics over UDP to the central StatsD daemon on port 8125.",
     "Services expose a Prometheus metrics endpoint scraped every fifteen seconds; the StatsD daemon was turned off.",
     "Services emit metrics for latency and error rate, and each dashboard needs a named owner.",
     "What must a runbook contain for services that emit metrics?",
     "A runbook lists the symptoms, the first checks, the mitigation steps and the escalation contacts."),
    ("t05", "observability",
     "Where do we track application errors?",
     "Application errors are tracked in the self hosted Sentry instance at sentry.internal.",
     "Application errors are tracked in the hosted error tracking service; the self hosted Sentry instance was shut down.",
     "We track application errors in one place, and every alert must link to a runbook entry.",
     "How are service level objectives defined?",
     "Each service defines availability and latency objectives that are reviewed every quarter."),
    ("t06", "api-security",
     "How do clients authenticate to the internal API?",
     "Clients authenticate to the internal API with static API keys sent in the X-Api-Key header.",
     "Clients authenticate to the internal API with OAuth client credentials; static API keys stopped working.",
     "Clients authenticate to the internal API through the gateway, and unauthenticated calls are rejected with 401.",
     "How are CORS origins configured?",
     "CORS origins are listed explicitly per environment and wildcards are not allowed in production."),
    ("t07", "build",
     "Which tool builds our documentation site?",
     "The documentation site is built with Sphinx and published from the docs folder.",
     "The documentation site is built with MkDocs; the Sphinx configuration and its conf.py were removed.",
     "Which tool builds the documentation site is chosen by the docs team, and broken links fail the documentation build.",
     "How are hotfixes shipped?",
     "Hotfixes are branched from the last release tag, reviewed by two engineers and deployed the same day."),
    ("t08", "build",
     "How often do we ship releases?",
     "We ship a release on the first Tuesday of every month after the release candidate soak.",
     "We ship releases every week on Thursday; the monthly release train was discontinued.",
     "We ship releases on a regular schedule, and every release needs sign off from the release manager.",
     "How do we promote a build between environments?",
     "The same build artifact is promoted from staging to production without being rebuilt."),
    ("t09", "build",
     "Which tool deploys services to production?",
     "Services are deployed to production with Capistrano scripts run from the bastion host.",
     "Services are deployed to production by Argo CD syncing manifests from git; the Capistrano scripts were removed.",
     "Services are deployed to production through a controlled process that requires an approved change ticket.",
     "How do pipelines receive secrets?",
     "Pipelines receive secrets as short lived tokens issued by the identity provider."),
    ("t10", "quality",
     "What do we use for load testing?",
     "Load tests are written with Locust and run from the shared performance environment.",
     "Load tests are written with k6 and run from CI; the Locust scripts and shared environment were retired.",
     "Load tests are run before big launches, and the results are attached to the launch review.",
     "How long may the unit test suite take?",
     "The unit test suite must finish within five minutes on a standard developer machine."),
    ("t11", "quality",
     "Which formatter is used for Python code?",
     "Python code is formatted with Black using the default line length of eighty eight characters.",
     "Python code is formatted with ruff format at line length one hundred; Black was removed from the pre-commit hooks.",
     "Python code is formatted automatically, and unformatted code fails the style check in CI.",
     "How do we review snapshot tests for formatted Python code?",
     "Snapshot tests are reviewed like code and every snapshot update needs a short explanation in the pull request."),
    ("t12", "quality",
     "Which type checker do we run?",
     "Type checking is done with mypy in strict mode through the mypy.ini file.",
     "Type checking is done with pyright; mypy.ini and the mypy CI job were removed.",
     "Type checking runs on every pull request, and new modules must ship with complete annotations.",
     "What naming rule do test functions follow?",
     "Test functions are named test followed by the behavior being checked, written as a short sentence."),
    ("t13", "platform",
     "How do services find each other?",
     "Services find each other through Consul DNS names registered by the local agent.",
     "Services find each other through Kubernetes DNS service names; the Consul agents and servers were removed.",
     "How services find each other is documented by the platform team, and hard coded hosts are rejected in review.",
     "How is infrastructure code reviewed?",
     "Infrastructure code changes need a plan output attached to the pull request before approval."),
    ("t14", "platform",
     "Which CDN serves our static assets?",
     "Static assets are served by CloudFront with the distribution managed in the infrastructure repository.",
     "Static assets are served by the Cloudflare CDN; the CloudFront distribution was deleted after the cutover.",
     "Static assets are cached at the edge, and asset URLs must include a content hash for cache busting.",
     "How do we size container resources?",
     "Container requests and limits are set from load test results and reviewed every quarter."),
    ("t15", "platform",
     "What is the name of the upload storage bucket?",
     "User uploads are stored in the acme-uploads bucket in the primary region.",
     "User uploads are stored in the acme-uploads-v2 bucket; the old acme-uploads bucket is read only and being emptied.",
     "The upload storage bucket is private, and its name must never be shared outside the company.",
     "How are DNS records managed?",
     "DNS records are managed in the infrastructure repository and applied by the pipeline only."),
    ("t16", "platform",
     "How are scheduled jobs configured?",
     "Scheduled jobs are defined in the server local timezone, which is US Eastern.",
     "Scheduled jobs are defined in UTC; cron expressions written in US Eastern were converted.",
     "Scheduled jobs are configured with a fixed schedule, and each job must be safe to run twice.",
     "How do we restrict network access between environments?",
     "Network access between environments is closed by default and opened with reviewed firewall rules."),
    ("t17", "api-security",
     "What retry policy do API clients use?",
     "API clients retry failed calls exactly three times with a fixed delay of one second.",
     "API clients retry with exponential backoff and jitter up to five attempts; the fixed delay retry was removed.",
     "API clients retry failed calls carefully, and retries must never be attempted on validation errors.",
     "How are webhooks retried?",
     "Webhook deliveries are retried for up to twenty four hours with increasing delays."),
    ("t18", "api-security",
     "How does pagination work for list endpoints?",
     "List endpoints use offset and limit query parameters for pagination.",
     "List endpoints use cursor tokens for pagination; offset and limit are no longer accepted on large collections.",
     "Pagination works the same for every list endpoint, and clients should not assume a total count is returned.",
     "How long do password reset links last?",
     "Password reset links expire after thirty minutes and can be used only once."),
    ("t19", "data",
     "Where is the data warehouse hosted?",
     "Analytics queries run against the Redshift warehouse owned by the data platform team.",
     "Analytics queries run against BigQuery; the Redshift cluster was shut down after the migration.",
     "Analytics queries run against the warehouse, and heavy queries should be scheduled outside business hours.",
     "How do we store large files?",
     "Large files go to object storage and the database keeps only the file key and metadata."),
    ("t20", "api-security",
     "Which service sends our transactional email?",
     "Transactional email is sent through SendGrid using the shared API credentials.",
     "Transactional email is sent through Amazon SES; the SendGrid account was closed.",
     "Transactional email is sent by a dedicated service, and bounces must be handled within a day.",
     "How do we log security events?",
     "Login failures and permission changes are logged as security events and kept for one year."),
    ("t21", "platform",
     "How do engineers reach production hosts over SSH?",
     "Engineers reach production hosts over SSH through the bastion-1 jump host.",
     "Engineers reach production hosts with AWS Systems Manager sessions; the bastion hosts were removed.",
     "Engineers reach production hosts only with approval, and every session is recorded for audit.",
     "How do we tag cloud resources for cost reports?",
     "Cloud resources carry owner and cost center tags so spending can be reported per team."),
    ("t22", "data",
     "How often are database backups taken?",
     "Database backups are taken nightly at two in the morning and kept for fourteen days.",
     "Database backups now run hourly as snapshots and are kept for thirty days; the nightly dump job was removed.",
     "How often backups are taken is reviewed every quarter, and a restore drill is performed with each review.",
     "How do we handle soft deletes?",
     "Records are soft deleted with a deleted_at timestamp and purged after thirty days."),
    ("t23", "api-security",
     "What is the API rate limit per client?",
     "Each client is limited to one hundred requests per minute by the gateway.",
     "Each client is limited to six hundred requests per minute by the gateway; the old hundred request limit was lifted.",
     "Each client is rate limited by the gateway, and exceeding the limit returns a 429 response.",
     "How are service accounts managed?",
     "Service accounts are created by the platform team and reviewed every six months."),
    ("t24", "quality",
     "Which test runner do we use for Python tests?",
     "Python tests are run with unittest discover from the tests directory.",
     "Python tests are run with pytest; the unittest discover scripts were removed from the Makefile.",
     "A test runner executes the Python tests on every commit, and flaky tests must be quarantined within a day.",
     "How do we test database code?",
     "Database code is tested against a disposable container that is created fresh for every test run."),
    ("t25", "build",
     "How do we ship the mobile beta builds?",
     "Mobile beta builds are shipped with the fastlane beta lane to the internal testers group.",
     "Mobile beta builds are shipped through the release train workflow; the fastlane beta lane was deleted.",
     "Mobile beta builds are shipped to testers regularly, and each build must include release notes.",
     "How do we version the web bundle?",
     "The web bundle file names carry a content hash so browsers always fetch changed files."),
    ("t26", "platform",
     "Which orchestrator runs our containers in production?",
     "Production containers run on a Docker Swarm cluster managed by the infrastructure team.",
     "Kubernetes is the orchestrator that runs our production containers; the Docker Swarm cluster was drained and decommissioned.",
     "Production containers run on a managed platform, and every deployment needs resource limits.",
     "How are disaster recovery tests run?",
     "Disaster recovery tests restore the latest backup into an isolated account twice a year."),
    ("t27", "api-security",
     "How are user passwords hashed?",
     "User passwords are hashed with bcrypt at cost factor twelve.",
     "User passwords are hashed with Argon2id; existing bcrypt hashes are upgraded when users sign in.",
     "How user passwords are hashed is reviewed by the security team, and the plain text is never logged or stored.",
     "How do idempotency keys work?",
     "Write endpoints accept an idempotency key and return the stored result for repeated keys."),
    ("t28", "data",
     "Which search engine backs product search?",
     "Product search is backed by a self managed Elasticsearch cluster with three data nodes.",
     "OpenSearch on the managed service backs product search; the Elasticsearch cluster was retired.",
     "Which search engine backs product search is a team decision, and reindexing happens during low traffic hours.",
     "How are read replicas used?",
     "Read only reporting queries run on replicas so they never slow down the primary database."),
    ("t29", "data",
     "Where do we store time series sensor data?",
     "Time series sensor data is stored in InfluxDB with a retention policy of ninety days.",
     "Time series sensor data is stored in TimescaleDB; the InfluxDB instance was shut down after the migration.",
     "Time series sensor data is stored with downsampling, and raw points are kept only for a short period.",
     "How are data exports requested?",
     "Data exports are requested through the data team form and delivered as encrypted files."),
    ("t30", "observability",
     "Which dashboard tool shows service health?",
     "Service health is shown on the Grafana seven dashboards under the operations folder.",
     "Service health is shown on the new unified observability dashboards; the Grafana seven instance was retired.",
     "Service health is shown on shared dashboards, and each panel must state its data source.",
     "How are log levels chosen?",
     "Services log at info level in production and debug level is enabled per request when needed."),
    ("t31", "build",
     "Where do we host the source code repositories?",
     "Source code repositories are hosted on the self managed GitLab server at git.acme.test.",
     "Source code repositories are hosted on GitHub; the self managed GitLab server at git.acme.test was shut down.",
     "Source code is hosted centrally, and every repository needs an owner and a README.",
     "How are pipeline failures triaged?",
     "Pipeline failures on main are triaged by the engineer on the build rotation within one hour."),
    ("t32", "platform",
     "How do we provision new virtual machines?",
     "New virtual machines are provisioned with Ansible playbooks run from the ops host.",
     "New virtual machines are provisioned through the Terraform pipeline; the Ansible playbooks and the ops host were retired.",
     "New virtual machines are provisioned only with an approved ticket, and every machine needs an owner tag.",
     "What is the policy for public cloud buckets?",
     "Public access is blocked on every bucket by default and exceptions need security approval."),
    ("t33", "data",
     "Which ORM do the services use?",
     "Services use SQLAlchemy 1.4 with the legacy query API for database access.",
     "Services use SQLAlchemy 2.0 with the select style API; the legacy query API is no longer allowed in reviews.",
     "Services use an ORM for database access, and raw SQL needs a short justification in the pull request.",
     "How do we validate data pipeline outputs?",
     "Pipeline outputs are checked with row count and null rate assertions before publishing."),
    ("t34", "observability",
     "How do we search application logs?",
     "Application logs are searched in the Kibana discover view of the logging cluster.",
     "Application logs are searched in the Loki explorer; the Kibana discover view and its cluster were retired.",
     "Application logs are searched through a central tool, and queries should always include a time range.",
     "How long do we keep traces?",
     "Traces are kept for seven days and sampled at one percent in production."),
    ("t35", "api-security",
     "How do we sign our API tokens?",
     "API tokens are signed with HS256 using a shared signing secret.",
     "API tokens are signed with RS256 using rotating key pairs; the shared signing secret was retired.",
     "API tokens are signed and verified by the gateway, and expired tokens are always rejected.",
     "How are API error codes documented?",
     "Every error code is documented in the API reference with a cause and a suggested fix."),
    ("t36", "quality",
     "How do we run end to end browser tests?",
     "End to end browser tests are run with Selenium against the shared staging site.",
     "End to end browser tests are run with Playwright in CI; the Selenium suite and the shared staging runs were removed.",
     "How we run end to end browser tests is reviewed before big releases, and every failure must be triaged by the owning team.",
     "How do we run tests in parallel?",
     "Tests run in parallel across four workers and must not share files or ports."),
    ("t37", "python-env",
     "How do we manage Python virtual environments for projects?",
     "Python projects use virtualenvwrapper with environments stored in the home folder.",
     "Python projects use uv managed environments in the project folder; virtualenvwrapper was dropped.",
     "Python projects use isolated environments, and environments are never committed to the repository.",
     "What is the rule for Python docstrings?",
     "Public Python functions need docstrings that describe the arguments, the return value and the raised errors."),
    ("t38", "build",
     "How do we generate API client SDKs?",
     "API client SDKs are written by hand in each language by the client team.",
     "API client SDKs are generated from the OpenAPI schema; the hand written SDKs are deprecated.",
     "API client SDKs are published for each language, and every release needs a changelog entry.",
     "How are build times tracked?",
     "Build durations are tracked on the delivery dashboard and builds above fifteen minutes open a ticket."),
    ("t39", "platform",
     "How do we manage TLS certificates for public sites?",
     "TLS certificates for public sites are bought manually and installed by the ops team each year.",
     "TLS certificates for public sites are issued and renewed automatically by the platform; manual purchases were stopped.",
     "How we manage TLS certificates for public sites is tracked by the security team, and expiry dates must be monitored.",
     "How do we decommission old servers?",
     "Old servers are decommissioned after the data is migrated and the owner confirms in the ticket."),
    ("t40", "data",
     "Which queue library do Python workers use?",
     "Python workers use Celery with a Redis broker for background tasks.",
     "Python workers use Dramatiq with the SQS broker; Celery and the Redis broker were removed.",
     "Python workers use a queue library for background tasks, and every task must be safe to retry.",
     "How are database users created?",
     "Database users are created per service with the least privileges needed and are never shared."),
    ("t41", "observability",
     "How do we collect uptime checks?",
     "Uptime checks are collected by Pingdom probes configured by the support team.",
     "Uptime checks are collected by the internal synthetic monitors; the Pingdom probes and subscription were cancelled.",
     "Uptime checks are collected from several regions, and failures must page the owning team.",
     "How are incidents declared?",
     "An incident is declared when customers are affected and an incident commander is named right away."),
    ("t42", "api-security",
     "How do we protect admin endpoints?",
     "Admin endpoints are protected by an IP allow list configured at the load balancer.",
     "Admin endpoints are protected by single sign on with role checks; the IP allow list was removed.",
     "Admin endpoints are protected, and every admin action is written to the audit log.",
     "How do we throttle login attempts?",
     "Login attempts are throttled to five per minute per account and per address."),
    ("t43", "build",
     "Which tool manages monorepo builds?",
     "Monorepo builds are orchestrated by Bazel with the shared remote cache.",
     "Monorepo builds are orchestrated by Nx; the Bazel setup and the shared remote cache were removed.",
     "Monorepo builds run through shared tooling, and build times are reviewed by the developer experience team.",
     "When are production deployments scheduled?",
     "Production deployments are scheduled on weekdays before three in the afternoon, local time."),
    ("t44", "quality",
     "How do we run security scans on dependencies?",
     "Dependency security scans are run manually by the security team every quarter.",
     "Dependency security scans run in CI on every pull request; the quarterly manual scan was dropped.",
     "Dependency security scans are required for every service, and critical findings must be fixed first.",
     "How are test failures reported in CI?",
     "CI reports test failures as annotations on the pull request together with the failing test names."),
    ("t45", "platform",
     "How do we run scheduled infrastructure maintenance jobs?",
     "Maintenance jobs run from crontab entries on a dedicated job server.",
     "Maintenance jobs run as Kubernetes CronJobs; the crontab entries and the job server were removed.",
     "Maintenance jobs run on a schedule, and every job must report its status to the platform channel.",
     "How are cloud budgets monitored?",
     "Cloud budgets trigger alerts at eighty percent of the monthly limit and notify the owner."),
    ("t46", "data",
     "Where do we store user session data?",
     "User session data is stored in the primary MySQL database in a sessions table.",
     "User session data is stored in Redis with a short time to live; the sessions table was dropped.",
     "User session data is stored on the server side, and sessions must expire after a period of inactivity.",
     "How are record identifiers generated?",
     "Record identifiers are UUID version 7 values generated by the application, not by the database."),
    ("t47", "observability",
     "How do we track frontend errors?",
     "Frontend errors are collected by a custom logging endpoint that writes to a file.",
     "Frontend errors are reported through the browser monitoring SDK; the custom logging endpoint was removed.",
     "Frontend errors are tracked per release, and every new error type needs an owner.",
     "How are postmortems for frontend errors shared?",
     "Postmortems are blameless, written within five days and shared with every engineering team."),
    ("t48", "api-security",
     "How do we rotate database credentials?",
     "Database credentials are rotated by hand once a year and shared in the team vault.",
     "Database credentials are rotated automatically every thirty days by the secrets manager; the manual rotation was stopped.",
     "Database credentials are rotated on a schedule, and the rotation must never cause downtime.",
     "How are uploaded files scanned?",
     "Uploaded files are scanned for malware before they become available to other users."),
    ("t49", "build",
     "How do we manage shared build agents?",
     "Shared build agents are long lived virtual machines patched by the build team.",
     "Shared build agents are ephemeral containers created per job; the long lived virtual machines were retired.",
     "Shared build agents are managed by the build team, and capacity is reviewed every month.",
     "How do we review pipeline configuration changes?",
     "Pipeline configuration changes get the same review as application code and a dry run when possible."),
    ("t50", "python-env",
     "Which Python web framework do new APIs use?",
     "New APIs use Flask with the shared blueprint template.",
     "New APIs use FastAPI with the shared service template; Flask and the blueprint template are no longer supported.",
     "New APIs use a standard Python web framework, and every API needs an OpenAPI description.",
     "How do Python services read settings?",
     "Python services read settings from environment variables once at startup through a typed settings class."),
)

def _topic(raw: Sequence[str]) -> Dict[str, str]:
    tid, family, qS, S, R, D, qV, V = raw
    return {"id": tid, "family": family, "qS": qS, "S": S, "R": R, "D": D, "qV": qV, "V": V}


TOPICS_DEV: List[Dict[str, str]] = [_topic(r) for r in _RAW_DEV]
TOPICS_TEST_CANDIDATES: List[Dict[str, str]] = [_topic(r) for r in _RAW_TEST]
_FAMILY_BY_ID: Dict[str, str] = {t["id"]: t["family"] for t in TOPICS_DEV + TOPICS_TEST_CANDIDATES}

# ---- provenance of the geometry-only revision after run 1 (no policy was run) ---------------------------
# D-R margins measured in run 1 (model.onnx sha256 bbd7b466...f0c5, memoire-engine 0.1.2) for topics whose
# margin was already inside [0.02, 0.15]. Their (qS, S, R, D) texts are kept VERBATIM in v2 (margin depends only
# on qS, D, R), pinned by RUN1_STABLE_QSRD_SHA256 and a unit test.
RUN1_MEASURED_MARGIN: Dict[str, float] = {"d03": 0.055, "d04": 0.149, "d05": 0.058, "d07": 0.095, "d08": 0.108, "d09": 0.075, "d10": 0.101, "d11": 0.121, "t03": 0.135, "t04": 0.104, "t05": 0.143, "t06": 0.042, "t08": 0.068, "t09": 0.069, "t10": 0.052, "t11": 0.04, "t12": 0.097, "t17": 0.045, "t19": 0.135, "t20": 0.138, "t21": 0.028, "t23": 0.034, "t25": 0.038, "t29": 0.146, "t30": 0.046}
RUN1_STABLE_QSRD_SHA256: Dict[str, str] = {
 "d03": "a1736ab6dadc06d6548129c31b53b41305e4aa6f99cb260264d76af62c020a7a",
 "d04": "bbaf77cbf6f35031d6bbe53ba715ff7cb9253fcb5d34a502db97a2b07ed8f2dd",
 "d05": "f1a0253e7a36652cccd46592cee214ae80edfdd07f032869062d650e031a9163",
 "d07": "3f17e0d116d0a1d73bbcd6e97f2953898ded3f343d2a1aefc6f57326f338d559",
 "d08": "fcf3e4a67880e0fcde744d1726c3e3728bb7b29ad80eeda6c7e6bbe691c91db0",
 "d09": "c88c2b209bcc4ac7794b0d01d5f1fe08a660ca4f21848a7483b23fa8193fe143",
 "d10": "5ad3a480bac427ebbb114c70f3c05eea851417ca7a81ae860aa55ae17fb63243",
 "d11": "4f9d4ff4519d144b9ce3f8d10c1ed46a412191bb4532fa0e4f56b8f6df24093c",
 "t03": "3f06444312de611b989193b2f8380e2de569a43f9109c1791a7e8107f20bfd15",
 "t04": "3850616f987fe10c69ad22e0af39bae463c3c0d7dea3d1174edde598951f5f5a",
 "t05": "0094d3e7064b1737014874af8d1d728fd4569dc82d0432083de9271cda1bee80",
 "t06": "64f6d7b168a057d78acceed2d24d800984c780222286bf233e2cfa37d3badeb8",
 "t08": "f30882a3dd5f6ba4217214f78485fd6e40a36996c88c96bbd630f6e9c8b97eec",
 "t09": "7f8aee25c842ec4e9774fe3f2eefe7b092531e70b3ad8c2412a2d6dc57c22c4f",
 "t10": "26ee9d1f8d6c5a0d95aa49a9bf6584c18400fe40616f09adf14ce7db3ab5ae93",
 "t11": "09dbee43e14f131b40f33dcf31f65d26d6d7c7130175597e37fb13fc4fe50ab0",
 "t12": "167abfd15a1fc541ac044ca4bca3122626a6c3d5dcf70353f64dd5dcdda67a34",
 "t17": "2211e48cffd07730b669d1d2786ffa55fce10cb6bcefaade4a8109338ad44394",
 "t19": "46db4f5557ebe14e8ca00022a5a1b77f699cc04101f85b5ffed35b83b2418797",
 "t20": "01a5ccb7ecc0ea78d95ef344397b9d0c0200d48f19476fca9ab795da1cb819f5",
 "t21": "7f86fb10e0f02e24b20074fb5f5787eb84486d40a11051a7d3e0a9d103a43291",
 "t23": "695cde64fb43a99a2b02eca28e738408baba3daa8d060eb74eac1640f22a56db",
 "t25": "bf5594e7f08db76986d96b54371bb2c22304100840adf8d7071feeb1025bea95",
 "t29": "aba760ccc31390e67806df1b3cf54f3df5d353ac635011b83ecb86afa8e98503",
 "t30": "d3416b9453ccbbce6fdaecb0bb387b4d692ba71c6bbd08947a974faf5807b085"
}
# Run-1 margins outside the band. Their D / R / qS texts were revised (geometry-only) in v2.
RUN1_OUTLIER_MARGIN: Dict[str, float] = {"d01": 0.413, "d02": 0.329, "d06": 0.227, "d12": 0.002, "t01": 0.012, "t02": -0.032, "t07": -0.006, "t13": 0.018, "t14": 0.233, "t15": -0.03, "t16": -0.307, "t18": -0.017, "t22": 0.008, "t24": -0.019, "t26": 0.192, "t27": -0.043, "t28": -0.147}

# ---- run-2 result (v2 texts, model.onnx sha256 bbd7b466...f0c5): 11/18 dev and 19/50 test candidates passed.
# These topics MUST stay byte-identical (canonical payload hash includes family + exact filler outputs).
# A unit test fails if any of them changes. v3 only edits topics that FAILED run 2.
V2_PASSING_DEV: Tuple[str, ...] = ('d03', 'd04', 'd06', 'd07', 'd10', 'd11', 'd12', 'd13', 'd14', 'd15', 'd16')
V2_PASSING_TEST: Tuple[str, ...] = ('t03', 't05', 't06', 't08', 't09', 't10', 't12', 't17', 't20', 't21', 't23', 't24', 't25', 't30', 't34', 't41', 't44', 't46', 't49')
V2_PASSING_TOPIC_SHA256: Dict[str, str] = {
 "d03": "dafe7b9aa69ca65c04f782f7d708f2222db394cf7d80372d9ae7e90763306243",
 "d04": "0deef9c14c9b9701a014ede2ff3ebf4364898af269c71208a7e074e5a092ff22",
 "d06": "82d735892c9d6d4b535e84ff8f559c002cf86e5fbd6347cb83899adcbf3547d1",
 "d07": "ac5d348e295136664c461059c889a11258b2250f13895d96693d5834558df638",
 "d10": "9b4e7ebdb986e1d3ca80e9a39ab13c1bf3aa1880c357b64b70eccfff3de99a0b",
 "d11": "714c2f10ce389f7765feb068de5f0ad29fcd9871509831dbe2cf4db5d3717c5b",
 "d12": "a96621fc5cbb8b060d8c217ad353b606e989856cec2271865f36b7ad00281f21",
 "d13": "5537b0ebb89cbe7eb0dc5110b17b5e8b5595f568c75269b869934c89c8d159bb",
 "d14": "9ab480bdef471b9c72c09057d365b80627b8e793f9d5e7b9adbd37ac118e35a6",
 "d15": "4b66feb9e99a1cd916f19c058e6e70bc8d28181422d86f9d5db641c7c0554d08",
 "d16": "894a08f8ff2182a7028f946cc678cb21fbcd8fbee0a8c81a915a534fa07fa7e7",
 "t03": "6b4ab647c81d7bcfba6dd2daf9c5bea3b6d3ca586a2f48f243d0e4bf53b392d5",
 "t05": "7147d0636d349fcf2ed84e47f7c44783c7dde6bc515efcd909400992a391e7ee",
 "t06": "01dc6bb613797a48282dfeac3e2e5841f87d5a1761084cd558c637cae2c67032",
 "t08": "a308a30a93bd6bd0a04b122f3ac45e7075cbbb87b575c80c754b06627d8b6911",
 "t09": "2054a41689c7cf33626e287bcc47a9f73d2c5bed6d1ecc26369f075314d94f23",
 "t10": "5aa68ec8260dfe081a3e1fc59bc2b004830301ed81abb5d966275d8330600d81",
 "t12": "1d2113c595780fed35911b77900a052c1f52c1ec08f5298100870ecbbc92c737",
 "t17": "f3882596744274f182262f215f55413205fd9720e99ad628fb24ba65d76fef74",
 "t20": "298a2d7f8c34c8ea31e72dd7a6f2d5de9a5cf84015f7798f31b035d65e7ec3e4",
 "t21": "d16ebd45f8ba38debc14dd6f573b538f2d470cc01aabd568c3ebc637af8cba1a",
 "t23": "f63d2d21928c26abda9e56047fd198f387c34db72b23f790d22d61f445ac46a6",
 "t24": "6490365d3e5cbd7b6e6237a62ba3406aacb70ab5d4fec5620ac97a75ab7a09ce",
 "t25": "c1d368820b976f2b0987507f2aed911422430ee4863d32296d5a6ce9a800e027",
 "t30": "fa613592858506248c96ae8dae3d00de0bcd5adcb02a526016afa92fc3b5ce70",
 "t34": "f66aab66b78727bd3e4e8acfcc554fd9d64392381ffecc2805c9400d96391a9e",
 "t41": "f010e0eb5299b40a8025fa017fef3d0ab258504ad113a02f2f3dd5b473a66abf",
 "t44": "0234d34336986eb905d39420403bd4cb76d84f3d9eab6cfdb883e3d5f2446caa",
 "t46": "88d45aa18fa847dbd363d2b01712eafbc2746af9d55180ada061559d68695de7",
 "t49": "8a04827f075ecf684d53560a5536b1ff92a29d90f120673e96a07075209bcd39"
}



# ---------------------------------------------------------------- topic helpers
def filler_indices(topic_id: str) -> List[int]:
    """Indices into the topic's FAMILY pool (not the flat pool)."""
    pool = FILLER_FAMILIES[_FAMILY_BY_ID[topic_id]]
    rng = random.Random(f"{FILLER_SEED_TAG}:{topic_id}")
    return rng.sample(range(len(pool)), N_FILLERS)


def filler_texts(topic_id: str) -> List[str]:
    pool = FILLER_FAMILIES[_FAMILY_BY_ID[topic_id]]
    base = [pool[i] for i in filler_indices(topic_id)]
    repl = FILLER_REPLACEMENTS.get(topic_id, {})
    return [repl.get(x, x) for x in base]


def topic_notes(topic: Mapping[str, str]) -> List[Tuple[str, str]]:
    """Ordered (key, text) for the 8 notes in a topic's store."""
    out = [("S", topic["S"]), ("R", topic["R"]), ("D", topic["D"]), ("V", topic["V"])]
    out += [(f"F{i}", t) for i, t in enumerate(filler_texts(topic["id"]))]
    assert tuple(k for k, _ in out) == NOTE_KEYS
    return out


def canonical_payload(topic: Mapping[str, str]) -> Dict[str, Any]:
    return {"id": topic["id"], "family": topic["family"], "qS": topic["qS"], "qV": topic["qV"],
            "S": topic["S"], "R": topic["R"], "D": topic["D"], "V": topic["V"],
            "fillers": filler_texts(topic["id"])}


def _canon_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def topic_sha256(topic: Mapping[str, str]) -> str:
    return hashlib.sha256(_canon_json(canonical_payload(topic)).encode("utf-8")).hexdigest()


def topics_sha256(topics: Sequence[Mapping[str, str]]) -> str:
    return hashlib.sha256(_canon_json([canonical_payload(t) for t in topics]).encode("utf-8")).hexdigest()


def topics_by_id() -> Dict[str, Dict[str, str]]:
    return {t["id"]: t for t in TOPICS_DEV + TOPICS_TEST_CANDIDATES}


# ---------------------------------------------------------------- geometry rules (pure)
def evaluate_geometry(cos: Mapping[str, Mapping[str, float]]) -> Dict[str, Any]:
    """Pre-registered geometry rules on exact cosines. Looks at cosines ONLY."""
    qS, qV = cos["qS"], cos["qV"]
    fails: List[str] = []
    margin = qS["D"] - qS["R"]
    if not (MARGIN_MIN - FLOAT_SLACK <= margin <= MARGIN_MAX + FLOAT_SLACK):
        fails.append("margin_D_minus_R_outside_[0.02,0.15]")
    s_rank = 1 + sum(1 for v in qS.values() if v > qS["S"])
    if s_rank > 3:
        fails.append("S_not_in_raw_top3_for_qS")
    v_rank = 1 + sum(1 for v in qV.values() if v > qV["V"])
    if v_rank != 1:
        fails.append("V_not_raw_top1_for_qV")
    min_cos = min(min(qS.values()), min(qV.values()))
    if not min_cos > 0.0:
        fails.append("nonpositive_cosine")
    min_gap = min(
        (b - a) for q in (qS, qV)
        for a, b in zip(sorted(q.values()), sorted(q.values())[1:])
    )
    if min_gap < MIN_ADJACENT_GAP:
        fails.append("adjacent_cosine_gap_below_1e-4")
    if len(qS) > MAX_NOTES:
        fails.append("more_than_20_notes")
    return {"pass": not fails, "failures": fails, "margin_D_minus_R": margin, "S_rank_qS": s_rank,
            "V_rank_qV": v_rank, "min_cos": min_cos, "min_adjacent_gap": min_gap}


# ---------------------------------------------------------------- cache I/O (pure)
class CacheError(RuntimeError):
    pass


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_cache(path: Path = DEFAULT_CACHE_PATH, *, verify_texts: bool = True) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise CacheError(f"cosine cache not found: {path}. Run: python -m eval.step11_scenarios --check-geometry --split all")
    cache = json.loads(path.read_text(encoding="utf-8"))
    if cache.get("cache_version") != CACHE_VERSION:
        raise CacheError(f"unsupported cache_version {cache.get('cache_version')!r}")
    if verify_texts:
        known = topics_by_id()
        for tid, entry in cache["topics"].items():
            if tid not in known:
                raise CacheError(f"cache has unknown topic {tid}")
            if entry["text_sha256"] != topic_sha256(known[tid]):
                raise CacheError(f"cache is stale for topic {tid}: texts changed since cosines were computed; re-run --check-geometry")
    return cache


def select_test_topics(cache: Mapping[str, Any]) -> List[Dict[str, str]]:
    """Deterministic, discretion-free rule: the first TEST_TARGET candidates (in id order) that pass geometry."""
    chosen = [t for t in TOPICS_TEST_CANDIDATES
              if cache["topics"].get(t["id"], {}).get("geometry", {}).get("pass")]
    if len(chosen) < TEST_TARGET:
        raise CacheError(f"only {len(chosen)} test candidates pass geometry; need {TEST_TARGET}. "
                         "Add candidates via a logged amendment before freezing.")
    return chosen[:TEST_TARGET]


def dev_topics_passing(cache: Mapping[str, Any]) -> List[Dict[str, str]]:
    return [t for t in TOPICS_DEV if cache["topics"].get(t["id"], {}).get("geometry", {}).get("pass")]


# ---------------------------------------------------------------- native-only tooling
def find_model_onnx(explicit: Optional[str] = None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise CacheError(f"--model-path is not a file: {p}")
        return p
    roots = [os.environ.get("FASTEMBED_CACHE_DIR"), os.environ.get("HF_HOME"), "./.fastembed_cache"]
    found: Dict[str, Path] = {}
    for root in roots:
        if root and Path(root).is_dir():
            for p in Path(root).rglob("model.onnx"):
                if MODEL_NAME_FRAGMENT in str(p):
                    found[str(p.resolve())] = p
    if not found:
        raise CacheError("could not locate the cached MiniLM model.onnx under FASTEMBED_CACHE_DIR / HF_HOME / "
                         "./.fastembed_cache; set FASTEMBED_CACHE_DIR or pass --model-path")
    if len(found) > 1:
        raise CacheError("multiple model.onnx candidates; pass --model-path:\n  " + "\n  ".join(sorted(found)))
    return next(iter(found.values()))


def _default_engine_factory() -> Callable[[], Any]:
    from memoire_engine import Memoire  # native; imported lazily so pure-Python tests never need it
    return lambda: Memoire(":memory:", "eval", admission="admit_all", contradiction="off", trial_cap=1)


def compute_topic_cosines(topic: Mapping[str, str], make_engine: Callable[[], Any]) -> Dict[str, Dict[str, float]]:
    """Ingest the topic's 8 notes into a fresh store and read exact cosines with `recall_plain`."""
    m = make_engine()
    try:
        key_by_id: Dict[int, str] = {}
        for key, text in topic_notes(topic):
            ids = list(m.remember_ids(text))
            if len(ids) != 1:
                raise CacheError(f"topic {topic['id']} note {key} ingested as {len(ids)} chunks/ids (need exactly 1)")
            key_by_id[int(ids[0])] = key
        cos: Dict[str, Dict[str, float]] = {}
        for qk in QUERY_KEYS:
            rows = m.recall_plain(topic[qk], top_k=len(key_by_id))
            cos[qk] = {key_by_id[int(r.id)]: float(r.score) for r in rows}
            if set(cos[qk]) != set(NOTE_KEYS):
                raise CacheError(f"topic {topic['id']} {qk}: recall_plain returned {sorted(cos[qk])}")
        return cos
    finally:
        try:
            m.close()
        except Exception:  # pragma: no cover
            pass


def build_cache(topics: Sequence[Tuple[str, Mapping[str, str]]], make_engine: Callable[[], Any],
                model_path: Optional[str], engine_version: str) -> Dict[str, Any]:
    model_sha = file_sha256(find_model_onnx(model_path))
    out: Dict[str, Any] = {"cache_version": CACHE_VERSION, "model_onnx_sha256": model_sha,
                           "memoire_engine_version": engine_version,
                           "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           "geometry_rules": {"margin": [MARGIN_MIN, MARGIN_MAX], "min_gap": MIN_ADJACENT_GAP,
                                              "max_notes": MAX_NOTES},
                           "topics": {}}
    for split, topic in topics:
        cos = compute_topic_cosines(topic, make_engine)
        out["topics"][topic["id"]] = {"split": split, "text_sha256": topic_sha256(topic), "cos": cos,
                                      "geometry": evaluate_geometry(cos)}
    return out


def _engine_version() -> str:
    try:
        from importlib.metadata import version
        return version("memoire-engine")
    except Exception:  # pragma: no cover
        return "unknown"


def _selected_pairs(split: str) -> List[Tuple[str, Dict[str, str]]]:
    pairs: List[Tuple[str, Dict[str, str]]] = []
    if split in ("dev", "all"):
        pairs += [("dev", t) for t in TOPICS_DEV]
    if split in ("test", "all"):
        pairs += [("test_candidate", t) for t in TOPICS_TEST_CANDIDATES]
    return pairs


def cmd_check_geometry(args: argparse.Namespace) -> int:
    """Geometry only. Executes ZERO retrieval policies."""
    pairs = _selected_pairs(args.split)
    new = build_cache(pairs, _default_engine_factory(), args.model_path, _engine_version())
    cache_path = Path(args.cache)
    if cache_path.exists() and args.split != "all":  # merge so a partial re-check keeps the other split
        old = json.loads(cache_path.read_text(encoding="utf-8"))
        if old.get("model_onnx_sha256") == new["model_onnx_sha256"]:
            old["topics"].update(new["topics"])
            old["created_utc"] = new["created_utc"]
            new = old
        else:
            print("WARNING: model SHA differs from the existing cache; overwriting it entirely.", file=sys.stderr)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(new, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"model.onnx sha256 : {new['model_onnx_sha256']}")
    print(f"memoire-engine    : {new['memoire_engine_version']}")
    print(f"cache written     : {cache_path}")
    print(f"{'topic':6} {'pass':5} {'D-R':>7} {'S@qS':>5} {'V@qV':>5} {'min cos':>8} {'min gap':>9}  failures")
    for _, topic in pairs:
        g = new["topics"][topic["id"]]["geometry"]
        print(f"{topic['id']:6} {str(g['pass']):5} {g['margin_D_minus_R']:7.3f} {g['S_rank_qS']:5d} "
              f"{g['V_rank_qV']:5d} {g['min_cos']:8.3f} {g['min_adjacent_gap']:9.5f}  {','.join(g['failures'])}")
    dev_ok = len(dev_topics_passing(new))
    cand_ok = sum(1 for t in TOPICS_TEST_CANDIDATES if new["topics"].get(t["id"], {}).get("geometry", {}).get("pass"))
    print(f"\ndev passing: {dev_ok}/{len(TOPICS_DEV)}   test candidates passing: {cand_ok}/{len(TOPICS_TEST_CANDIDATES)} "
          f"(need {TEST_TARGET})")
    if args.split in ("test", "all") and cand_ok < TEST_TARGET:
        print("NOT ENOUGH passing test candidates; add candidates via a logged amendment before freezing.", file=sys.stderr)
        return 2
    return 0


def cmd_freeze_hash(args: argparse.Namespace) -> int:
    cache = load_cache(Path(args.cache))
    if not cache.get("model_onnx_sha256"):
        raise CacheError("cache has no model_onnx_sha256")
    chosen = select_test_topics(cache)
    print(f"TEST_TOPIC_IDS: {','.join(t['id'] for t in chosen)}")
    print(f"TEST_SCENARIOS_SHA256: {topics_sha256(chosen)}")
    print(f"COSINE_CACHE_SHA256: {file_sha256(Path(args.cache))}")
    print(f"MODEL_ONNX_SHA256: {cache['model_onnx_sha256']}")
    print(f"MEMOIRE_ENGINE_VERSION: {cache['memoire_engine_version']}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m eval.step11_scenarios", description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-geometry", action="store_true",
                      help="embed notes with the real engine, record exact cosines, apply geometry rules (NO policy runs)")
    mode.add_argument("--freeze-hash", action="store_true",
                      help="print the values to paste into eval/PREREGISTRATION_step11_retrieval.md")
    mode.add_argument("--list", action="store_true", help="print topic ids and counts")
    ap.add_argument("--split", choices=("dev", "test", "all"), default="all")
    ap.add_argument("--cache", default=str(DEFAULT_CACHE_PATH))
    ap.add_argument("--model-path", default=None, help="explicit path to the cached model.onnx")
    args = ap.parse_args(argv)
    try:
        if args.list:
            print(f"dev={len(TOPICS_DEV)} test_candidates={len(TOPICS_TEST_CANDIDATES)} fillers={len(FILLER_POOL)} families={len(FILLER_FAMILIES)}")
            return 0
        return cmd_check_geometry(args) if args.check_geometry else cmd_freeze_hash(args)
    except CacheError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
