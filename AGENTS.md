# AGENTS.md — Repository engineering contract

## Canonical owners

Read the relevant README, requirements, specifications, ADRs/decision records and runbooks to locate the owning contracts. Check applicable nested instructions when changing target paths. Authorized requirements and approved decisions establish intent; owning source/configuration establishes implementation; runtime observations establish behavior only under the conditions inspected; version-matched primary specifications establish external contracts. Report material discrepancies. Repeated code, examples, generated maps and passing tests alone do not establish approved intent. Do not normalize branch/worktree state or fetch, switch, stash, rebase or rewrite history merely to obtain a clean baseline.

## Architecture and implementation

- Establish the owning contract and affected consumers; for defects trace the first causal divergence, not just the visible symptom. Correct at the owner and reconcile affected producers, consumers, boundaries, tests, schemas, migrations and runtime. Replace an unsuitable mechanism when required: optimize total system complexity across implementation, operation and maintenance, not minimal diff size. Compare materially different viable approaches when the consequences warrant it.
- Give domain rules, invariants, permissions, entitlements, schemas, state transitions and external contracts authoritative owners. Derive shared representations; enforce hard invariants deterministically at trusted boundaries. Choose rule-based, workflow/state or contextual models by actual semantics rather than forcing keyword heuristics, AI or distributed patterns. Separate observations, interpretations, decisions and effects when their contracts differ.
- Trace legacy records, migration order, mixed versions, generated artifacts and recovery where affected. Remove replaced dead paths within scope unless compatibility requires retention; use canonical generation and registration.
- For workload-sensitive designs, evaluate representative volume, growth, algorithmic/resource cost, contention, I/O, fan-out and provider limits. Select bounded pagination, indexing, streaming, batching, caching, backpressure or async execution when justified. Account for correctness and operational cost.

## Security and reliability

- Enforce authorization, tenant/workspace isolation, privacy, quotas, entitlements and destructive operations at trusted owners, not UI/client state alone.
- Distinguish absence, invalid input, errors, stale data, partial completion and unknown outcome. Make failures diagnosable without exposing sensitive diagnostics. Return an empty/default result on failure only when the domain contract specifies an observable degraded state.
- For concurrent/distributed behavior, caching, background work and provider effects, establish applicable ownership, ordering, consistency, invalidation, idempotency, timeout, retry, cancellation, reconciliation and observability. Do not assume exactly-once delivery, stable ordering or single-instance execution. Exercise a committed operation with lost acknowledgement where relevant.
- Fallbacks, retries, suppression, compatibility branches and feature flags need an evidenced purpose, owner, bounded behavior, observable outcome and validation. Temporary mechanisms need exit conditions; do not conceal defects behind them.

## Artifact governance

Human-authored material (README, instructions, ADRs, runbooks, comments/docstrings, examples, TODOs, reports, scratch files) is write-by-need: change only when requested, required by an authorized workflow or permitted below. Tests, migrations and necessary generated outputs follow the implementation contract. Exclusions take precedence.

| Authorized work | README effect |
| --- | --- |
| Review, audit, plan, verification or draft | No write; return findings/draft. |
| Implementation with documentation excluded | No README write; report material drift. |
| Ordinary implementation | Narrow synchronization of directly changed facts in an existing affected README only. |
| Focused README edit | Edit requested facts; preserve unrelated sections. |
| Authorized full README creation or regeneration | Use `README-GEN.md` if supplied; write the identified README only. |

Narrow synchronization: correct a changed command, entry point, owner or supported behavior that would otherwise mislead. Add references only as necessary. Do not create a missing README, normalize unrelated sections, promote proposals into decisions or run full generation automatically. For generated content use the authorized canonical input/output process; never hand-edit protected regions.

A README edit alone does not authorize changes to code, instructions, design rules or decisions. Prefer names, types, structure and tests over comments; comments/docstrings express public contracts, non-obvious stable invariants or external constraints, not syntax narration or task history. Keep notes and temporary captures outside the repository unless authorized.

## Acceptance

- Validate the integrated contract with actual repository-native commands, focused checks before broader runs. Confirm selected cases actually ran; cover material boundaries, transitions, failure, recovery and compatibility. Classify failing checks as task-caused, pre-existing, environmental or invalid test assumptions before editing. Change assertions only when supported by the owning contract; never weaken product behavior or assertions to pass.
- On Git-backed edits review the complete affected diff and untracked files; run `git diff --check` and `git diff --cached --check` for their respective change sets. Reuse earlier checks only for unchanged relevant inputs/artifacts.
- When release is authorized, verify the target version and representative live behavior; local checks cannot certify deployment. Report omitted checks and material uncertainty rather than treating a skipped check as a pass.
