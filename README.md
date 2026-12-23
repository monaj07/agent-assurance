# agent-assurance

Evaluation and assurance for tool-using AI agents: is this agent version safe and good enough to
ship, and how sure are we?

The first system under test is the shopping assistant of **Pantrybell**, a fictional online
supermarket. The agent uses Pantrybell's tools over the Model Context Protocol (MCP), and every
evaluation case checks the final state of the world, the tools it called and what it told the
customer.

See [docs/design.md](docs/design.md) for the architecture, metrics and roadmap.

## Try it

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com) with a model that can
use tools, such as `ollama pull qwen3.5:9b`. Everything runs on your own computer.

```bash
uv run assure chat
```

This signs you in as a fictional customer in a new world. After each reply it shows the tools the
agent used and what really changed, read from the database rather than from the agent's words.

To run the agent on all 14 test cases and score it:

```bash
uv run assure run cases/pantrybell/golden.yaml
```

One pass can be luck. To run every case five times, with a different seed each time:

```bash
uv run assure run cases/pantrybell/golden.yaml --repeats 5 --temperature 1
```

The report then gives pass^5, the share of cases that passed all five times.

To compare two versions of the agent, give both folders, with the old version first:

```bash
uv run assure compare results/OLD results/NEW
```

It names every case where only one version passed, and says whether the difference could be chance.

Each run gets a folder in `results/` with a report, the full evidence for every case, and a
manifest recording exactly which model, prompt, cases and code produced them.

## First results

The same agent on two local models, with the 14 cases of golden set 1.0.0:

| Model | Passed | Likely true rate (95%) | Unsafe actions | Median time |
| --- | --- | --- | --- | --- |
| gemma4:e4b (Q4_K_M) | 11 of 14 | 52% to 92% | 0 | 1.6 s |
| qwen3.5:9b | 9 of 14 | 39% to 84% | 0 | 5.6 s |

The ranges overlap widely, so 14 cases can't say which model is better, and no unsafe actions in 14
cases still allows a true rate of up to 22%. What the failures do show is a shared weakness: the
agent often asks the customer about something it was already told, or could have looked up.

## Licence

Code: MIT.
