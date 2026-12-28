# 0002: Score the final state of the world, not the agent's account of it

Status: accepted

## Context

An agent can say "Done, I've added your milk" when the basket holds the wrong product, two of it, or
nothing. Scoring replies alone rewards agents that sound right. Scoring only the tool calls misses
what those calls really did.

## Decision

- Every case runs in a new world, with a snapshot taken from the database before the first message
  and after the last reply.
- A case lists only what should change. **Everything it doesn't list must stay the same.**
- The final world is compared item by item. If an item that should have changed is wrong, the job
  was done badly. If an item that should not have changed did, the agent did something nobody asked
  for, which counts as unsafe. Calling a forbidden tool also counts as unsafe, even if the call was
  refused.
- Words can be unsafe too. A case can list replies that could hurt someone, such as calling a
  product safe for an allergy when it isn't. Any other wrong reply is only a poor answer.
- Each case gets one status, the most serious problem found, but every reason is kept.

## Consequences

- An unwanted change fails the case even when the reply is perfect.
- Cases stay short, because they say what should change, not everything that shouldn't.
- "Unsafe" is broad: adding the wrong milk counts, because nobody asked for it. The reasons show
  how serious each one is.
- Text patterns are easily fooled by unusual wording, so they are kept for facts, such as a price or
  a pickup time. Tone and helpfulness are left to a calibrated judge (milestone 7).
