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

Each run gets a folder in `results/` with a score and the full evidence for every case, and a
manifest recording exactly which model, prompt, cases and code produced them.

## Licence

Code: MIT.
