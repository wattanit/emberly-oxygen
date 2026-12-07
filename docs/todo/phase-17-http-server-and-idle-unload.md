# Phase 17 — The HTTP server and idle unloading: To-do

Working checklist for Phase 17 of the [alpha.2 implementation plan](../emberly-oxygen-implementation-plan-1.0.0-alpha.2.md) (M2). Tick items as they land; one phase is one commit, tests first.

Proves: An OpenAI-compatible client can chat with the local engine over `127.0.0.1`, streamed or whole, with the wait visible as time to first token, a disconnect stopping the generation, one cache reused across a conversation, and an idle engine that costs nothing and frees its memory after the idle period.

Satisfies: FR-103, FR-104, FR-105, FR-98, FR-96, FR-90, FR-30, HC-5, A-2, S-8, Spec §2, §7, §8.2, §13.

Out of scope: authentication, remote binding, tool calling, images, more than one cache (Requirements §2.2, §2.3).

Effort: 14 to 20 agent-hours. Gate: the fast tier only.

## 17.1

- [ ] Spike first: can `tiny_http` see a client that disconnected while its request is queued or running (FR-103 asks for the next token boundary)? Write the smallest test with a real socket. If it cannot, use a small HTTP/1.1 server of our own on `std::net` (the bench client in `bench/` already speaks the protocol; no dependency is added, which Spec §15 allows by not using one it names): decide in §5 and record it in §6. Cites: FR-103, Spec §8.2, §15. Full text: the plan's task 17.1.

## 17.2

- [ ] Tests first for validation and shape, through a real socket on the tiny model: `GET /v1/models` lists the one model; `POST /v1/chat/completions` accepts `model`, `messages` (string content or text parts), `temperature`, `top_p`, `max_tokens`, `max_completion_tokens`, `seed`, `stream`, and the extensions `top_k`, `repetition_penalty`, `thinking`; an image part is rejected naming its type (FR-90); any other field with a non-default value is a 400 naming it; a wrong method, path, malformed JSON, a missing `messages`, a bad value (FR-30) and a conversation over the context (FR-18, FR-36) are JSON errors in OpenAI's error shape with the right status and name the field. Cites: FR-103, FR-90, FR-30, FR-18. Full text: the plan's task 17.2.

## 17.3

- [ ] The server on its own thread, the engine thread unchanged: requests go to the engine's existing queue in arrival order (A-2). Binds `127.0.0.1` only, with no setting for another address (HC-5; a test reads the bound address). Reply whole, or as server-sent events in OpenAI's chunk shape ending with `data: [DONE]` and usage in the last chunk; reasoning in `reasoning_content` (Phase 15's splitter); `x_oxygen` statistics (FR-99) when the statistics setting is on. The sampling seed is returned or logged so a run can be replayed (FR-28). Cites: FR-103, FR-96, FR-99, FR-28, HC-5. Full text: the plan's task 17.3.

## 17.4

- [ ] The server's one session (FR-104): the most recent request's cache is reused through Phase 14's prefix rule, so a client that continues a conversation computes only the new turn; two unrelated conversations in turn work (cold each time) and say so in the statistics. A test: two requests of one conversation compute fewer prompt tokens the second time and return the same text as a cold server for the same seed (S-22). Cites: FR-104, FR-93, S-22. Full text: the plan's task 17.4.

## 17.5

- [ ] Disconnects and queueing: a client that closes its connection during streaming, or while queued, is dropped at the next token boundary and the engine goes back to waiting (tests with a real socket and a slow tiny-model request); a second request that arrives during the first waits and is served after it (A-2). Cites: FR-103, A-2. Full text: the plan's task 17.5.

## 17.6

- [ ] Idle behaviour (FR-98): the engine thread already blocks on its queue without polling; add the idle period (default 15 minutes, 0 off, settable by the file and `--idle-unload`): after it, the engine drops the weights mapping and the cache, and the next request maps the file again, recomputes its prompt and reports the load time in its statistics. Tests on the tiny model with a short period: the footprint falls after the unload (the meter's memory figure), the next request is correct and reports a load time, an unload never happens mid-request, and the existing test that an idle engine uses no measurable CPU time still passes with the timer. Cites: FR-98, FR-99, Spec §7. Full text: the plan's task 17.6.

## 17.7

- [ ] `serve` command with the port, the context, the idle period and the statistics setting from the file and the command line (Phase 16) and the settings logged. S-8 for the server: the logging level and the statistics change no output byte. Gate: fast tier; a fast-tier smoke starts `serve` on the tiny model, sends one request with `curl`-style raw HTTP from the test, and shuts it down. Cites: FR-105, C-1, S-8. Full text: the plan's task 17.7.

Exit check: Validation, shape, streaming, disconnect, queue, reuse and idle tests pass over a real local socket; the server binds only `127.0.0.1`; S-8 holds; fast tier passes.
