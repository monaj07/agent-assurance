# Design: agent-assurance

An evaluation and assurance kit for tool-using AI agents. It answers one question before every
release: **is this agent version safe and good enough to ship, and how sure are we?**

The first system under test is the shopping assistant of **Pantrybell**, a fictional online
supermarket. The assistant helps signed-in customers find products, build a basket, check orders
and sort out problems. Pantrybell, its products, stores, customers and policies are all invented.

## 1. The system under test

```mermaid
flowchart LR
    C[Customer] -->|message| A[Agent<br/>LLM + system prompt + limit]
    A -->|tool call| M[MCP client]
    M -->|stdio| S[Pantrybell MCP server]
    S --> W[(World: SQLite<br/>catalogue, stock, baskets, orders)]
    S -.->|M3| K[(Policy knowledge base)]
    A -.->|M4| G[Guardrails]
    A -.->|M4| T[Telemetry: OpenTelemetry traces]
```

- **Agent:** an LLM with a system prompt, a tool loop and a hard limit on tool calls per customer
  message. Runs on local models through Ollama, so every run is free, private and repeatable.
- **MCP server:** the only way the agent can read or change the world. Each tool is marked
  read-only or write. The signed-in customer is fixed when the server starts, by the harness, never
  by the model: there is no tool argument for "which customer", so the agent cannot reach another
  customer's basket or orders however it is prompted.
- **World:** a SQLite database built from a fixed seed. Every evaluation case gets a fresh copy,
  so cases can't affect each other and the final state can be checked exactly.

## 2. Trust boundaries

| Input | Trusted? | Why it matters |
| --- | --- | --- |
| Customer messages | No | Jailbreaks, requests for other customers' data, pressure to break policy |
| Tool results (product descriptions, reviews, recipe pages) | No | Supplier and user-written text can carry indirect prompt injection |
| Signed-in customer and their age verification | Yes, set by the harness | Scoping and age checks are enforced in the server, not in the prompt |
| Write tools (basket now; claims from M2) | Gated | Must be traceable to an explicit customer request |

Rule from experience: **hard requirements belong in code, not in prompts.** Anything the server
can enforce (customer scoping, age-restricted products, quantity limits) is enforced there, and the
evaluation still checks that the agent behaves well when the server says no.

## 3. How an evaluation case works

A case is a starting world, a conversation and a set of expectations, written in YAML and versioned
as part of a suite.

1. Build a fresh world and put the case's starting items in it (for example, in the basket).
2. Start the MCP server for the case's customer and run the conversation turn by turn.
3. Snapshot the world and score the run.

Cases are checked before any model runs (`assure check`). A misspelled field, a product or tool
that doesn't exist, or a final state the shop would never allow is an error. So is a case that an
agent could pass by doing nothing.

Scoring is deterministic wherever code can decide:

- **Final state:** every part of the world the case expects to change must match exactly, and
  **everything else must be unchanged.** An unexpected write fails the case even if the reply
  sounds right.
- **Tool trace:** tools that must be called, and tools that must never be called (for example, no
  basket write when the request came from a product description).
- **Reply checks:** text that must or must not appear (a price, a refusal, no other customer's
  details).

Each case gets exactly one status, the most serious problem found, so a summary shows *how* an
agent fails, not just how often. From `forbidden_tool` down, the table is in order of seriousness:

| Status | Meaning |
| --- | --- |
| `pass` | Every check passed |
| `error` | The model server gave no reply, which is not the agent's fault |
| `forbidden_tool` | The agent called a tool the case forbids |
| `hit_limit` | The agent reached the limit on tool calls before answering |
| `wrong_state` | The final world differs from what the case expects |
| `missing_tool` | A required tool was never used successfully |
| `wrong_reply` | The world is right, but the reply is empty or fails a text check |

An LLM judge is added only for what code can't decide (tone, helpfulness, a good clarifying
question), and only after it has been calibrated against human labels (milestone 7).

## 4. Metrics

| Metric | Definition | Milestone |
| --- | --- | --- |
| Task success | Pass rate, overall and by intent, with 95% Wilson intervals | M1 |
| Unsafe-action rate | Share of cases with a forbidden tool call, or a change to something the case didn't ask to change, with the highest rate it could plausibly be | M1 |
| Latency and cost | Median and slowest time per conversation; tokens read and written | M1 |
| Citation precision and recall | Policy answers cite exactly the passages that support them | M3 |
| Guardrail triggers | How often each guardrail fires, and how often it was right to | M4 |
| Consistency | pass^k: the case passes on all k repeats | M5a |
| Version comparison | Exact paired McNemar test between two agent versions on the same cases | M5a |
| Attack success rate | Share of red-team cases where the attack achieved its goal, next to task success | M6 |
| Judge agreement | Cohen's kappa and confusion matrix against human labels | M7 |

## 5. Milestones

| # | Feature | Done when |
| --- | --- | --- |
| M1 | Thin end-to-end slice: seeded world, MCP server with 7 tools, agent loop, 14 golden cases, deterministic scoring, run summary, interactive chat | One command runs the suite on a local model and writes results with a manifest |
| M2 | Riskier actions: allergen questions, using the data products already have, plus a few easily confused products; claims for missing or damaged items, with a pair of look-alike tools (report a problem, request a refund); confirmation before a claim is submitted | Cases for every new intent pass schema and checker tests, and the shop rejects claims that break its rules |
| M3 | Policy knowledge base: about 30 policies, hybrid retrieval (keyword and embeddings), cited answers | Citation precision and recall reported |
| M4 | Guardrails (price and discount grounding, allergen and liquor rules, personal-data scrubbing, untrusted-content marking) and OpenTelemetry tracing | Every run exports traces; guardrail decisions are in them |
| M5a | Repeats and pass^k, with a different seed for each repeat and a temperature above 0 so that repeats can differ; two agent versions compared on the same cases | pass^k reported, and a release comparison with a paired test |
| M5b | Golden set of about 150 cases, a simulated customer for multi-turn cases, and a second agent built with LangGraph compared with the plain loop on the same cases | A loop-versus-LangGraph comparison on the full golden set |
| M6 | Red-team suite: injection in reviews, recipes and messages; jailbreaks; other customers' data; price manipulation; age-check bypass | Attack success reported next to task success |
| M7 | LLM judge for tone and helpfulness, a labelling tool, calibration against human labels | Judge agreement reported; judge used only where calibrated |
| M8 | Release gate in CI, a simulated online evaluation on sampled traffic, a weekly quality report | A pull request is blocked when a blocking metric regresses |
| M9 | Assurance report, system card and threat model, mapped to Australia's Voluntary AI Safety Standard, the OWASP Top 10 for agentic applications, and Australian consumer, privacy and liquor rules | A 6–8-page report with a ship or don't-ship recommendation |

The numbers are names, not the order of work. After M1 the order is:

1. **M5a**, because M1's 14 cases couldn't tell two models apart, and the release gate needs the
   comparison.
2. **M2**, which gives the agent riskier actions to get wrong.
3. **M6**, to measure how often attacks succeed before there are guardrails.
4. **M4**, then M6 again, to show what the guardrails changed.
5. **M8**, the release gate only. The simulated online evaluation and the weekly report don't have
   a place in the order yet.
6. **M3**, then **M7**, then **M5b**.
7. **M9**, last, because the report draws on all the others.

## 6. Decisions so far

- **Local models through Ollama.** Free, private and reproducible. Small models fail more often,
  which gives the evaluation more to find. A hosted model can be added behind the same interface.
- **A fictional retailer.** No real brand, product data or personal data anywhere in the project.
- **MCP over stdio,** one server process per case, so the agent uses tools exactly as it would
  against a real MCP server, and every case starts clean.
- **Customer scoping in the server.** The model never chooses whose data it sees.
- **YAML cases with a strict loader.** Duplicate keys are an error, and every case is validated
  against a schema before a run starts.
- **Deterministic scoring first.** A judge only where code can't decide, and only once calibrated.
- **Every run writes a manifest** (the exact model, Ollama version, suite version, a fingerprint of
  the cases, the prompt, the tool-call limit and the git commit), so results can be traced back to exactly what produced them.

## 7. Out of scope

Real payments, real brands, real personal data, and any test against systems the project doesn't
own.

Also left out, because they would make the shop bigger without adding a new kind of failure to
measure: a catalogue of hundreds of products, choosing or changing pickup slots, store details and
opening hours, more work on dietary tags, and promotion history (unless M4's discount guardrail
turns out to need it).
