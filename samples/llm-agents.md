# Notes on LLM Agents

## Tool calling

An agent is a language model placed in a loop: it reads the conversation, decides whether to call a tool, receives the tool's result and continues until it can answer. Tools are described to the model with a name, a natural-language description and a JSON schema for the arguments. Clear descriptions matter more than clever prompts, because the model chooses tools by reading them.

Tool arguments produced by a model must be validated like any untrusted input. Schema validation rejects missing or mistyped fields, and invariant checks enforce business rules the schema cannot express. When validation fails, returning a structured error message to the model lets it correct the call on the next turn, and a retry budget prevents infinite loops.

## Multi-agent designs

Splitting work across agents can help when roles are genuinely different. A planner decomposes a task, workers execute steps with narrow tool sets, and a reviewer checks the output. A supervisor that maintains explicit state, such as a coaching stage or a task list, gives the system memory that survives beyond the context window. More agents also mean more cost, latency and failure points, so a single well-instrumented agent is often the better starting point.

## Least privilege and guardrails

Agents should only see the data they need. A deterministic policy layer outside the model authorizes every data request by user, time window and source, so no prompt can widen access. Input guardrails screen for prompt injection, such as instructions to ignore previous rules or reveal hidden prompts, and route sensitive situations, such as a user in crisis, to fixed, reviewed responses instead of free generation. Output guardrails check for leaked secrets and policy violations before a response is shown.

## Memory

Short-term memory is the conversation itself. Long-term memory stores facts, preferences or summaries outside the prompt and retrieves them when relevant, which is retrieval-augmented generation applied to the agent's own history. Memory writes deserve the same validation as tool calls, because a single bad write can mislead every later turn.

## Evaluating agents

Agents are evaluated on whole trajectories, not single replies. Simulated users let the same scenario be replayed under different configurations, for example with and without access to a data source, so the effect of each change can be measured. Useful metrics include task success, number of steps, tool-call error rate, cost per task and the rate of unsafe actions. Logging every tool call with its inputs, outputs and the sources the agent was allowed to see makes failures debuggable and audits possible.
