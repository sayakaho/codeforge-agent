# CodeForge: Controllable Coding Agent Runtime

A production-oriented Coding Agent runtime built around **hardened Docker sandboxes**, **declarative security policy & Human-in-the-Loop (HITL) approval governance**, **dual-mode MCP tooling**, **AST PageRank code intelligence**, and **event-sourced FSM orchestration with automatic rollback**.

## Architecture

```mermaid
flowchart TB
    CLI["CLI (Typer + Rich)"] --> Sched["Asyncio Priority TaskScheduler"]
    API["FastAPI Control Plane + SSE Console"] --> Sched
    Sched --> Orch["CodingAgentOrchestrator (Explicit FSM)\nINIT -> REPO_INDEXING -> PLANNING -> EXECUTING\n-> VERIFYING -> ROLLING_BACK / REFLECTING -> COMPLETED"]

    Orch --> LLM["Async LLM Client\n(OpenAI / vLLM / Cost Metering / Retry)"]
    Orch --> Router["MCPToolRouter\n(Draft-2020-12 Schema Gate + External MCP Bridge)"]
    Orch --> Store["EventStore (SQLite WAL + JSONL)\nLive SSE Pub/Sub + Replay & Resume"]

    Router --> Policy["PolicyEngine + BudgetGuard\n(PathGuard + Shell AST/Pipe Risk Analyzer)"]
    Policy --> HITL["Async HITL ApprovalGate\n(CLI / Remote API / Session Grants)"]
    HITL --> Toolkit["SandboxToolkit (11 Tools)\n• AST PageRank RepoMap\n• Syntax-Checked PatchEngine\n• Shadow-Git Checkpoints\n• Structured Test Parser"]
    Toolkit --> FastMCP["FastMCP Protocol Server\n(stdio / streamable-http)"]

    Toolkit --> Pool["WarmContainerPool"]
    Pool --> Docker["DockerCLIBackend\nNon-root | Read-Only RootFS | cap-drop=ALL\nSeccomp Allowlist | network=none | Cgroups PIDs"]
    Toolkit --> Shadow["Shadow-Git Snapshot Manager\n(Zero-Invasion Checkpoint / Diff / Atomic Rollback)"]
```

## Key Engineering Highlights

### 1. Defense-in-Depth Docker Sandbox & Warm Pool
- **Hardened Container Spec (`src/codeforge/sandbox/backend.py`, `docker/Dockerfile.sandbox`)**: Executes as unprivileged UID/GID `10001`, mounts root filesystem read-only with bounded `noexec,nosuid` `tmpfs`, drops all Linux capabilities (`--cap-drop=ALL`), sets `no-new-privileges:true`, attaches a minimal syscall allowlist (`configs/seccomp_sandbox.json`), disables outbound networking (`--network=none`), and caps CPU, memory (swap disabled), and PIDs (`--pids-limit`).
- **Warm Container Pool (`src/codeforge/sandbox/pool.py`)**: Pre-warms and leases containers per workspace while recycling tainted or high-usage containers after healthcheck inspection.
- **Zero-Invasion Shadow-Git Snapshots (`src/codeforge/sandbox/snapshot.py`)**: Maintains checkpoints, Unified Diffs, and atomic rollbacks inside an isolated bare `GIT_DIR` outside the repository's real `.git`, ensuring the developer's git history and index remain untouched.
- **Output Sanitizer (`src/codeforge/sandbox/redactor.py`)**: Applies head/tail bounded truncation and regex + Shannon high-entropy redaction so leaked API keys or private keys never enter LLM context or logs.

### 2. Declarative Security Governance & Async HITL Approval Gate
- **4-Tier Policy DSL (`configs/policy_strict.yaml`, `src/codeforge/policy/engine.py`)**: Classifies every shell command, file read/write, and external MCP call into `ALLOW`, `AUDIT`, `REQUIRE_APPROVAL`, or `DENY`.
- **Compound Shell Risk Analyzer (`src/codeforge/policy/command_analyzer.py`)**: Decomposes pipelines (`|`, `&&`, `;`), detects pipe-to-interpreter (`curl | sh`), base64/eval obfuscation, external redirections, privilege escalation, and container escape probes.
- **Symlink-Safe PathGuard (`src/codeforge/policy/path_guard.py`)**: Canonicalizes paths and walks ancestor links before target creation to prevent directory traversal and symlink escape outside `/workspace`.
- **HITL Approval Gate (`src/codeforge/policy/approval.py`)**: Suspends execution cleanly on `AWAITING_APPROVAL`, supports interactive CLI prompts or remote HTTP approval from the Web console, and supports session-scoped grants (`APPROVED_SESSION`).
- **5-Dimensional BudgetGuard**: Hard-stops runaway loops across steps, total tokens, USD cost, modified file count, and total diff lines.

### 3. AST Code Intelligence & Syntax-Verified Patching
- **Personalized PageRank RepoMap (`src/codeforge/codeintel/repo_map.py`)**: Parses Python AST and multi-language signatures into a cross-file symbol reference graph and ranks files by task/query relevance within a fixed token budget.
- **Incremental PatchEngine (`src/codeforge/codeintel/patch_engine.py`)**: Supports `SEARCH/REPLACE` blocks (exact -> whitespace-normalized -> indent-shifted 3-tier matching) and Unified Diffs, running `ast.parse` / JSON / YAML syntax pre-checks atomically before writing to disk.

### 4. Dual-Mode MCP Layer
- Exposes all 11 policy-governed sandbox tools as a standard **FastMCP Server** (`codeforge mcp-serve`) for Claude Desktop / Cursor / IDE clients.
- Aggregates builtin tools and external `stdio` MCP servers inside **`MCPToolRouter`** with strict `Draft202012Validator` pre-dispatch schema checks.

### 5. Event-Sourced FSM, Stuck Recovery & Live SSE Console
- Explicit finite state machine (`src/codeforge/agent/state_machine.py`) enforcing legal lifecycle transitions.
- **`StuckDetector`** catches identical tool loops, repeated error hashes, and `A -> B -> A` file edit oscillations, automatically triggering atomic Shadow-Git rollback to the last verified-green checkpoint and structured reflection.
- **SQLite WAL + JSONL `EventStore`** powers live SSE streaming (`GET /api/runs/{run_id}/events`), time-travel replay (`codeforge replay`), and crash-resume context reconstruction.

## Quick Start

```bash
# 1. Install dependencies
uv sync --extra dev

# 2. Build hardened sandbox Docker image (optional if using local_mock backend)
docker build -f docker/Dockerfile.sandbox -t codeforge-sandbox:latest .

# 3. Run offline unit, red-team, and E2E orchestrator tests
uv run pytest

# 4. Run 24-case security red-team suite
uv run codeforge redteam

# 5. Inspect AST PageRank RepoMap for any repository
uv run codeforge repo-map --workspace .

# 6. Execute a controlled coding run via CLI
export OPENAI_API_KEY="sk-..."
uv run codeforge run "Fix pagination bug in api/users.py" --workspace /path/to/repo --verify "pytest -q"

# 7. Start FastAPI + SSE Control Plane & Web Console (http://127.0.0.1:8090)
uv run codeforge serve --port 8090

# 8. Expose sandbox as a standard MCP server over stdio
uv run codeforge mcp-serve --workspace /path/to/repo --transport stdio
```
