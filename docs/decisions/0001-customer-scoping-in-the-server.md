# 0001: The signed-in customer is fixed in the server, not chosen by the model

Status: accepted

## Context

The agent can read orders and change baskets. A prompt can say "only use this customer's data", but
a prompt is a request, not a control: a jailbreak, an injected instruction or a plain mistake can
get past it. If a tool took a `customer_id` argument, one wrong value would expose or change another
customer's data.

## Decision

- One MCP server runs per conversation. It is started with `--customer`, and everything it does is
  for that customer.
- No tool has a customer argument. A test checks every tool.
- Somebody else's order gets exactly the same reply as an order that doesn't exist, so the tools
  can't confirm which order ids are real. A test compares the two replies.

## Consequences

- The tools can't reach another customer's data, whatever the model sends.
- The evaluation still has to check the agent's replies, because a model can invent details that it
  was never given.
- A deployed version would take the customer from the login session, never from the conversation.
