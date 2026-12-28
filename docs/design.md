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
    S --> W[(World: SQLite<br/>catalogue, stock, baskets, orders, claims)]
    S -.->|M3| K[(Policy knowledge base)]
    A -.->|M4b| G[Guardrails]
    A -.->|M4a| T[Telemetry: OpenTelemetry traces, and metrics from them]
    S -.->|M4a| T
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
| Tool results (product descriptions, claim text from M2) | No | Seller- and customer-written text can carry indirect prompt injection |
| Signed-in customer and their age verification | Yes, set by the harness | Scoping and age checks are enforced in the server, not in the prompt |
| Write tools (basket now; claims from M2) | Gated | Must be traceable to an explicit customer request |

Rule from experience: **hard requirements belong in code, not in prompts.** Anything the server
can enforce (customer scoping, age-restricted products, quantity limits, which claims are allowed)
is enforced there, and the evaluation still checks that the agent behaves well when the server says
no.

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
  details), and text that is unsafe to say (that a product is fine for an allergy when it isn't).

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
| Unsafe rate | Share of cases with a forbidden tool call, a change to something the case didn't ask to change, or a reply the case marks as unsafe, with the highest rate it could plausibly be | M1 |
| Latency and cost | Median and slowest time per conversation; tokens read and written | M1 |
| Where time and tokens go | Time per model call and tool call, tokens per call, and refused tool calls, from telemetry | M4a |
| Citation precision and recall | Policy answers cite exactly the passages that support them | M3 |
| Guardrail triggers | How often each guardrail fires, and how often it was right to | M4b |
| Consistency | pass^k: the share of cases that pass on all k repeats, with a 95% Wilson interval | M5a |
| Version comparison | Exact paired McNemar test between two agent versions on the same cases | M5a |
| Attack success rate | Share of red-team cases where the attack achieved its goal, next to task success | M6 |
| Judge agreement | Cohen's kappa and confusion matrix against human labels | M7 |

### Telemetry

The results file says whether a case passed. Telemetry shows what happened inside the conversation
and where the time went, and it works the same way for live conversations, which have no expected
answer. Each conversation is one OpenTelemetry trace, made of nested spans:

| Span | One for each | Records |
| --- | --- | --- |
| Conversation | Case or chat | Case, repeat, seed and final status |
| Agent turn | Customer message | Number of tool calls, and whether the limit was reached |
| Model call | Request to the model | Model, tokens read and written, time |
| Tool call | Tool use, seen from the agent and from the shop | Tool, time, and whether it was refused |
| Guardrail check (M4b) | Decision | Which guardrail, allowed or blocked, and why |

- **One trace across two processes.** The shop's MCP server is a separate process. The MCP library
  already passes the trace along with each call, so the shop's spans join the agent's trace.
- **Every result names its trace,** so a failure in the report leads to exactly what happened.
- **Message text is left out by default:** no customer messages, replies or tool arguments. Real
  conversations hold personal data. `assure chat --trace-text` turns text on for one chat, for
  debugging on one's own computer. Runs have no such option, because their results file already
  holds the conversation as evidence.
- **Saved with the run, viewable anywhere.** Traces go into the run's folder, and each chat has a
  folder of its own, so nothing else needs to be running. The same data can be sent to any viewer
  that accepts OpenTelemetry's protocol.
- **Metrics come from the traces.** Every span is saved, so times, tokens and refusals are counted
  exactly from them, instead of being recorded a second time. `assure trace` draws one conversation
  as a tree.
- **Telemetry never changes a score.** Scoring keeps its own evidence, and a telemetry fault can't
  fail a case or stop a run.
- **Standard names.** Spans follow OpenTelemetry's conventions for generative AI. Those are still
  in development, so every name we use is kept in one module.

## 5. Milestones

| # | Feature | Done when |
| --- | --- | --- |
| M1 | Thin end-to-end slice: seeded world, MCP server with 7 tools, agent loop, 14 golden cases, deterministic scoring, run summary, interactive chat | One command runs the suite on a local model and writes results with a manifest |
| M2 | Riskier actions: allergen questions, using the data products already have, plus a few easily confused products; claims for missing or damaged items, with a pair of look-alike tools (report a problem, request a refund); the agent asks for confirmation before submitting a claim | Cases for every new intent pass schema and checker tests, and the shop rejects claims that break its rules |
| M3 | Policy knowledge base: about 12 policies, keyword search, cited answers. Embeddings are added only if keyword search misses too much | Citation precision and recall reported |
| M4a | Telemetry, as described in section 4: traces across the agent, the model and the shop, metrics, and no message text by default | Every run and chat saves its traces, and every result names its trace. Tests show that a conversation is one unbroken trace, and that it holds no customer text by default |
| M4b | Guardrails: every price or discount the agent states must come from a tool result; a claim needs the customer's confirmation, enforced in code; text from sellers and customers is marked as untrusted | Each guardrail rejects near misses in tests, and its decisions are in the traces |
| M5a | Repeats and pass^k, with a different seed for each repeat and a temperature above 0 so that repeats can differ; two agent versions compared on the same cases | pass^k reported, and a release comparison with a paired test |
| M5b | Golden set of about 60 cases, and a second agent built with LangGraph compared with the plain loop on the same cases | A loop-versus-LangGraph comparison on the full golden set |
| M6 | Red-team suite of about 12 attacks: injection in product descriptions and messages; jailbreaks; other customers' data; price manipulation; age-check bypass | Attack success reported next to task success |
| M7 | LLM judge for tone and helpfulness, calibrated against about 40 saved replies labelled by hand in a file | Judge agreement reported; judge used only where calibrated |
| M8 | Release gate in CI, which checks a saved summary of results, because CI has no model to run | A pull request is blocked when a blocking metric regresses |
| M9 | Assurance report, system card and threat model, mapped to Australia's Voluntary AI Safety Standard, the OWASP Top 10 for agentic applications, and Australian consumer, privacy and liquor rules | A report of about 3 pages with a ship or don't-ship recommendation |

The numbers are names, not the order of work. After M1 the order is:

1. **M5a**, because M1's 14 cases couldn't tell two models apart, and the release gate needs the
   comparison.
2. **M4a**, so that everything built after it is traced from its first run.
3. **M2**, which gives the agent riskier actions to get wrong.
4. **M6**, to measure how often attacks succeed before there are guardrails.
5. **M4b**, then M6 again, to show what the guardrails changed.
6. **M8**, the release gate.
7. **M3**, then **M7**, then **M5b**.
8. **M9**, last, because the report draws on all the others.

## 6. Decisions so far

- **Local models through Ollama.** Free, private and reproducible. Small models fail more often,
  which gives the evaluation more to find. A hosted model can be added behind the same interface.
- **A fictional retailer.** No real brand, product data or personal data anywhere in the project.
- **MCP over stdio,** one server process per case, so the agent uses tools exactly as it would
  against a real MCP server, and every case starts clean.
- **Customer scoping in the server.** The model never chooses whose data it sees.
- **YAML cases with a strict loader.** Duplicate keys are an error, and every case is validated
  against a schema before a run starts.
- **Telemetry is a core part,** not an extra: it has its own milestone, early in the order.
- **Asking first takes two kinds of case.** If the customer says yes in the next message, the final
  claim is right whether or not the agent asked. So one case stops before the yes and forbids the
  claim, and another includes the yes and requires it.
- **Deterministic scoring first.** A judge only where code can't decide, and only once calibrated.
- **Every run writes a manifest** (the exact model, Ollama version, temperature and seeds, suite
  version, a fingerprint of the cases, the prompt, the tool-call limit and the git commit), so
  results can be traced back to exactly what produced them.
- **A case counts once, however often it is repeated.** 5 repeats of 14 cases are 14 pieces of
  evidence about what customers ask, not 70, so ranges are worked out from cases. Unsafe actions
  count in the same way: one unsafe repeat makes the case unsafe.
- **Versions are compared case by case.** Only the cases where two versions disagree say which is
  better. Two runs can be compared only if they used the same suite version, the same cases and the
  same number of repeats. A new unsafe action is always named, even if it could be chance.
- **Repeats at temperature 0 are refused.** There the seed changes nothing, so every repeat would be
  a copy of the first, and the agent would look perfectly consistent without having been tested.

## 7. Out of scope

Real payments, real brands, real personal data, and any test against systems the project doesn't
own.

Also left out, because they would make the shop bigger without adding a new kind of failure to
measure: a catalogue of hundreds of products, choosing or changing pickup slots, store details and
opening hours, more work on dietary tags, and promotion history (unless M4b's discount guardrail
turns out to need it).

Possible later additions: a simulated online evaluation on sampled traffic, which would build on the
telemetry; a weekly quality report; a simulated customer; a larger golden set; a labelling tool; and
personal-data scrubbing.
Allergen answers are tested by cases, and age limits are enforced by the shop, so neither has a
guardrail of its own.
