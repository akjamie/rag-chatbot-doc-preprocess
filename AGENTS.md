<!-- asdlc:routing -->
## Agentic SDLC — Two-Track Execution Flow

Everything runs through `asdlc` - do NOT call `openspec ...` directly, and do NOT bypass `asdlc pr` with raw `gh pr create` / `glab mr create`. Check current level and mode with `asdlc status <ID>`.

### 📌 Track A: High-Risk & Core Modules (L2/L3 or spec-first)
Dual-PR lifecycle with cryptographic intent lock (**NEVER bundle spec and implementation into a Single PR**):
1. `asdlc new "<intent>"` (scaffold + explore + **grill-me interview embedded**, settle `clarifications.md`, then author proposal/specs) -> 
2. `asdlc lint <ID>` -> 3. `asdlc pr <ID> <target>` (Spec PR) -> 4. Human merge & `asdlc approve <ID>` -> 
5. `asdlc apply <ID>` (TDD loop) -> 6. `asdlc verify <ID>` -> 7. `asdlc pr <ID> <target>` (Impl PR) -> 8. `asdlc archive <ID>`.

### ⚡ Track B: Bounded & Routine Modules (L0/L1 under supervised/auto)
Fast-path Single-PR lifecycle (Spec & code in one PR, human confirms at merge):
1. `asdlc new "<intent>"` (grill-me interview embedded) -> 2. Draft `specs/` & `tasks.md` -> 
3. `asdlc apply <ID>` (directly starts TDD loop; **separate Spec PR and `asdlc approve` are waived**) -> 
4. `asdlc verify <ID>` -> 5. `asdlc pr <ID> <target>` (Single PR; human Approve at merge is still required under supervised; auto per policy) -> 6. `asdlc archive <ID>`.

Need orientation? `asdlc status <ID>` (where am I / next command) and `asdlc doctor`
(environment health). A bad spec is never edited: close it and `asdlc new` again.

<!-- asdlc:system-status -->
## System status (from the knowledge graph, generated - do not hand-edit)

God nodes (most connected):
  1. CommonConfig - 48 edges
  2. IndexLog - 33 edges
  3. IndexLogRepository - 30 edges
  4. DocumentLoader - 30 edges
  5. IndexLogHelper - 28 edges
  6. DocEmbeddingJob - 24 edges
  7. ConfluenceLoader - 20 edges
  8. ShadowCollectionManager - 19 edges
  9. SourceType - 19 edges
  10. DocEmbeddingsProcessor - 18 edges

_Architectural hubs = the most-connected modules. Run `asdlc new <change>`
to query the graph for detail._
