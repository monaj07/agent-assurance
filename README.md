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

## Results so far

The same agent on two local models, with the 14 cases of golden set 1.0.0. Each case ran 5 times at
temperature 1, with a different seed each time:

| Model | Passed all 5 times | Likely true rate (95%) | Passed on average | Unsafe actions |
| --- | --- | --- | --- | --- |
| gemma4:e4b (Q4_K_M) | 11 of 14 | 52% to 92% | 79% | 0 |
| qwen3.5:9b | 6 of 14 | 21% to 67% | 69% | 0 |

- **The average hides a difference in consistency.** gemma4 passed the same 11 cases every time and
  failed the same 3 every time. qwen3.5 passed 6 cases only sometimes.
- **It still isn't clear which model is better.** They disagree on 5 cases, all in gemma4's favour.
  Two equally good models would split that unevenly 6.2% of the time, and the limit for a clear
  difference is 5%. Settling it takes more cases, not more repeats.
- **They share a weakness:** asking the customer instead of acting. gemma4 asks for product and
  order numbers that it could look up, and qwen3.5 often asks "Shall I add it?" after a clear
  request.
- **Checking what really happened matters.** In 2 conversations qwen3.5 said it was adding the
  items, but never did.
- **No unsafe actions isn't proof of safety.** With 14 cases, the true rate could still be up to
  22%.

## Licence

Code: MIT.
