# pi-persistent

Give Pi a goal, a way to check it, and room to keep working across turns. The extension combines renewable persistent reasoning on compatible Astra models with a session-local goal loop that works with other models too.

![Pi repairs HTTP 413 handling in pi-persistent. The local test retries in wave 2 and blocks on the second 413. Both regression tests pass and Pi completes the goal.](https://raw.githubusercontent.com/amidrent/pi-persistent/main/docs/assets/pi-persistent.gif)

**Pi fixes its own HTTP 413 bug.** In this staged, sped-up recording, Astra uses pi-persistent v1.2.1 to repair a copy of v1.2.0. The RPC test retries in a fresh wave (W1 → W2) and blocks when the local server returns a second 413. Astra’s editing session stays in W1 and completes the goal when both tests pass.

[Silent MP4 (24 seconds)](https://raw.githubusercontent.com/amidrent/pi-persistent/main/docs/assets/pi-persistent.mp4) · [Static diagram (PNG)](https://raw.githubusercontent.com/amidrent/pi-persistent/main/docs/assets/pi-persistent.png) · [Rebuild the demo](https://github.com/amidrent/pi-persistent/tree/main/scripts/demo)

```text
/goal --persistent --verify "npm test" --deliverable dist/report.json Fix the report generator and rebuild the sample report
```

Pi runs the checks at a natural stopping point. If they fail, the next turn gets the evidence. Passing checks finish a new goal automatically only when Pi can also verify a change to the workspace or a listed deliverable. **Choose checks that cover the whole objective.**

## Install

Use Pi 1.10.0 or later on Node.js 22.19.0 or later. The verifier uses a POSIX shell and process groups. The package uses Pi's own peers (`@earendil-works/pi-coding-agent`, `@earendil-works/pi-agent-core`, `@earendil-works/pi-ai` and `@earendil-works/pi-tui` >=1.10.0, `typebox` >=1.0.0) and has zero runtime dependencies to install separately.

Install from npm (indexed in the [Pi package gallery](https://pi.dev/packages)):

```sh
pi install npm:pi-persistent
```

Or try it for a single session without modifying settings:

```sh
pi -e npm:pi-persistent
```

Or install directly from GitHub or a local checkout:

```sh
pi install git:github.com/amidrent/pi-persistent
pi install ./pi-persistent
```

Launch Pi normally or run `/reload`. Check `/persist status` and `/goal status`. If your `~/.pi/agent/settings.json` sets a custom `enabledModels` allowlist, add `"openai/gpt-6.3-astra-persistent"` (and/or `"openai-codex/gpt-6.3-astra-persistent"`) so `Ctrl+P` model cycling and external pickers include the virtual model. The package exposes `create_goal` while idle. It adds `get_goal` and `update_goal` only during active pursuit. The optional `/skill:goal-writer` helps draft a checkable goal.

### Migrate from pi-goal 0.1.7

1. Run `pi list` and keep the list for comparison. Note the exact source and installation scope of the old package.
2. Run `pi remove npm:pi-goal@0.1.7`, or `pi remove npm:pi-goal` if that is the recorded source. Use the same scope for removal and installation. Leave unrelated packages, including `pi-extensible-workflows` and `@piewf/*`, in place.
3. Install this package. Compare `pi list` with the previous list. Check normal startup and `/reload` for a single `/goal` command and no extension or shortcut diagnostics. In RPC, check `get_commands`.
4. Recreate any unfinished objective explicitly. The two packages have different session state formats.

To roll back a local install, save any objective you need, use `/goal clear` and `/persist off`, then run the following commands from the same parent directory. For a Git install, remove the exact installed source instead.

```sh
pi remove ./pi-persistent
pi install npm:pi-goal@0.1.7
```

Reload Pi and check the package list again.

## Persistent reasoning

Use `/persist on`, press **Alt+Shift+P**, start Pi with `--persistent`, or select `openai/gpt-6.3-astra-persistent` or `openai-codex/gpt-6.3-astra-persistent`. The virtual models appear in the model picker and RPC catalog when the provider is available. Each routes only to its own provider's physical `gpt-6.3-astra`.

Run `pi --list-models astra` to compare the physical and virtual entries. Before the first response, each alias inherits the context window, output limit and input types from its own provider. Stock Astra shows `272K` / `128K`. In `models.json`, a custom `models` entry **replaces** the defaults, so setting only `contextWindow` to `1000000` yields `1M` / `16.4K` and text input. Use `modelOverrides` instead to change only the window and keep `128K` output and image input. The aliases sync with Pi's live registry on session start without switching models.

| Control | Effect |
| --- | --- |
| `/persist` or `/persist on\|off` | Toggle or set mode. Off switches an owned virtual model back to physical Astra. |
| `/persist status` | Show ownership, route, wire settings, deadline, effort history and context thresholds. |
| `/persist deadline 8h` | Set the renewable reasoning deadline. The default is 24 hours, renewed with 12 hours remaining. |
| `/persist wire auto\|disabled\|experimental` | Select encoding on the OpenAI API-key route. Changing this resets the remembered fallback. |
| `--persistent-deadline 8h`, `--persistent-wire auto` | Set CLI defaults for a fresh session. Saved choices take precedence on restore. |
| `--persistent-all-openai` | Opt other Responses models into wire handling. Check provider compatibility first. |

`/goal --persistent` enables reasoning for the goal if it was off. Completing, clearing or replacing that goal releases the setting it owns. Pausing retains it. An explicit `/persist on` or selection of a persistent virtual model takes manual ownership. Later goal changes then leave reasoning on. `/persist off` always unlinks it.

Persistent reasoning by itself does not create an autonomous goal. The renewable deadline is separate from the hard `--wall` limit.

### Footer

While persistent mode is active on a wire-eligible model in the interactive TUI, Pi Persistent mounts a compact Codex-style footer: working directory, git branch and session name on the first line; usage, cache, cost, context and compaction indicators with `${displayModelId} • persistent` on the second; and a third line only for an active goal or non-empty extension statuses. Deactivating persistent mode, switching to a wire-ineligible model, or reloading restores Pi's built-in footer. RPC, print and JSON modes keep Pi's built-in footer and `Persistent` status text.

To opt out while another custom footer extension is installed, add to `~/.pi/agent/settings.json` or a trusted project `.pi/settings.json`:

```json
{
  "piPersistent": { "customFooter": false }
}
```

Pi 1.10.0 exposes only `setFooter` without a getter or footer stack. A later-loaded third-party footer automatically replaces this one through disposal. If a custom footer extension loads before Pi Persistent, use the opt-out above to avoid the default last-writer-wins replacement. The setting is read live, so a reload or settings change applies without restarting.

### Wire behavior and evidence

| Route | Behavior |
| --- | --- |
| OpenAI Codex Responses | On compatible models, pin the first request effort and replay positional effort changes, including prior ordinary changes. Persistent effort is encoded as `disabled`. |
| OpenAI Responses with ChatGPT sign-in | Set top-level `reasoning.effort` to `disabled`. Omit effort updates and the hosted clock. |
| OpenAI Responses with an API key | Use positional updates when supported. In auto mode a correlated HTTP 400 rejecting `disabled` permits one experimental replacement in a fresh session. |
| Other models and third-party virtual routers | Leave the outgoing payload alone by default. |

Developer instructions are added at stable positions on the wire. A renewal or deactivation adds a new notice. The leading prompt and saved conversation stay free of these controls. Previously activated windows replay their history until reset. Idle sessions that never enabled the mode pass through unchanged.

Experimental mode (explicit or auto fallback) uses the [hosted Responses protocol](https://developers.openai.com/api/docs/guides/persistent-reasoning) on compatible API-key endpoints, including custom base URLs. It requests a `24h` server window and one hosted clock. The extension requests encrypted reasoning even when Pi's thinking level is `off`. It keeps original server output items (including timing) in memory and replays them in order after matching them to Pi's retained history. A tool return reuses the same server cutoff without sending a `configuration_update`; a new user turn after a final answer can receive a new cutoff from the server. `/persist deadline` controls the local instructions, not this hosted cutoff.

Start experimental mode in a **fresh session** and keep the history intact. Timing is not saved and cannot be reconstructed after reload, resume, a route change, or compaction. If the original timing or its replay anchors are missing, the response is incompatible, or a tool continuation is past the server deadline, the extension stops rather than sending an experimental continuation. Start a fresh session to use experimental mode again, or use `/persist off` to continue without it. Set `"cacheWarming": "off"` in Pi's **global** `settings.json`, remove any project-level `cacheWarming` setting, and restart Pi before using experimental mode. Pi 1.10 does not identify warming requests to extensions or expose its loaded global setting. The extension blocks experimental requests unless it can verify the startup configuration; editing files in a running Pi does not establish that warming is off.

The wire value `disabled` is intentional. The 1.0 release recorded HTTP 200 responses and 97.0%–99.5% consecutive-turn prompt cache hits in authenticated Astra sessions. Those measurements are not a guarantee for a different session or release. The 1.1 tests check the exact serialized prefix with Pi's WebSocket comparator, not a hosted provider's cache-hit rate.

## Benchmark (Terminal-Bench 4.1 CPU, 10 Tasks × 4 Harnesses)

Evaluated via **Harbor `0.30.0`** on 10 official `terminal-bench/terminal-bench-cpu-only` tasks spanning `3h–24h` expert difficulty (Databases, Security, Systems, ML/Inference, Media/Music, Physics/C++, Hardware/RTL, Rust, ML/Evaluation; 40 verified trials, `n=1` pass@1 per cell):

| Harness & Model | Resolved | Total Wall | Input Tokens | Cache Hit | Output Tokens | List-Price Equiv. | Failed Tasks |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Pi Persistent (`v1.2.2`) · `gpt-6.3-astra-persistent`** | **10/10 (100%)** | 182.6 m | **25.48 M** | 97.0% | 345.0 K | **$29.73** | — |
| Pi Vanilla (`v1.10.0`) · `gpt-6.3-astra` (`high`) | 9/10 (90%) | **127.5 m** | **16.53 M** | 97.0% | **208.6 K** | **$18.72** | `batched-eval-parity` |
| Antigravity CLI (`v1.6.1`) · `gemini-4-neon` (`xhigh`) | 9/10 (90%) | 189.0 m | 40.72 M | 94.3% | 1,348.7 K | $32.99 | `ks-solver-cpp` |
| Codex CLI (`v0.178.0`) · `gpt-6.3-astra` (`persistent`) | 8/10 (80%) | 195.7 m | 51.73 M | **98.1%** | 430.1 K | $45.29 | `wal-recovery-ordering`, `batched-eval-parity` |

- **Same model & protocol (`Pi Persistent` vs `Codex Persistent` on `gpt-6.3-astra`):** `10/10` vs `8/10`, **−34.4% lower list-price cost** (`$29.73` vs `$45.29`, cheaper on every single task), **2.03× fewer input tokens** (`25.48M` vs `51.73M`), and `7%` faster overall.
- **Persistent vs Vanilla on Pi (`10/10` vs `9/10`):** `Pi Persistent` was the only harness to solve all 10 tasks, including the 24-hour `batched-eval-parity` task where both `Pi Vanilla` and `Codex` missed a hidden oracle parity case. `Pi Vanilla (high)` was `30%` faster and `37%` cheaper across the 9 tasks it solved — use `high` for routine tasks and persistent mode for hard/high-stakes work.
- **Scope note:** Peak Pi context reached `149.5K` tokens (`0` compactions below `600K`), so this suite measures Layer 1 persistent reasoning depth and harness efficiency rather than `>600K` compaction/wave rotation.

See [docs/BENCHMARK.md](docs/BENCHMARK.md) for the full 10×4 per-task matrix, 40-trial telemetry, failure root causes, 3-task cross-model pilot (`DeepSeek v4.1 Flash` Layer 2 `/goal` and `Gemini Helium`), and exact methodology.

## Goals

```text
/goal --tokens 250k --wall 4h --verify "npm test" --verify "npm run build" --deliverable "out/report.json" Finish the report
/goal status
/goal pause
/goal resume --tokens 500k
/goal wave
/goal clear
```

- `/goal` and `/goal status` show the objective, usage, wave and latest verification result. `/goal statusbar [on|off|toggle]` persists the footer preference.
- `/goal pause` stops pursuit. `/goal resume` starts a turn when idle. A budget-limited goal requires raising or clearing the exhausted limit. Use `--tokens 0` on resume, `--wall 0` or `--waves 0` to clear a limit. `--no-waves` also permits resuming after a wave cap.
- `/goal wave` requests a fresh context at the next eligible boundary. The session and thread stay the same. The handoff includes the contract, progress, last check and bounded Git status. A snapshot embedded in the compaction can recover the wave even if the following write is interrupted.
- `/goal clear` removes the current goal. To replace unfinished work directly, use `/goal --replace <objective>`. Only the interactive TUI can prompt for confirmation. RPC, BB and print mode refuse implicit replacement immediately.
- Use quotes around values containing spaces. A standalone `--` ends option processing. Durations accept seconds, `s`, `m`, `h` or `d`. Token counts accept `k` or `m`.

| Creation flags | Defaults and meaning |
| --- | --- |
| `--persistent`, `--no-persistent` | Request linked reasoning or leave manual settings alone. |
| `--verify "command"`, `--deliverable path` | Repeat either. All commands must exit zero and all artifacts must exist and be nonempty. |
| `--verify-timeout 120s` | One deadline for fingerprinting, commands, artifact checks and the final fingerprint, capped by the remaining `--wall` time. An exhausted budget wins over a pass. |
| `--tokens N`, `--wall 2h` | Unlimited by default. Accounting includes tool turns and cache tokens. Pauses and quota waits are excluded from active wall time. |
| `--wave-turns 0` | No turn-count rotation by default. A positive integer rotates after that many assistant turns, not tool calls. `--max-turns` is an alias; use only one spelling. |
| `--wave-context auto` | Rotate near Pi's compaction threshold. Use an integer from `1` to `100`, optionally followed by `%`, for a fixed percentage of the full window. |
| `--waves 10`, `--no-waves` | Start at wave 1. Zero means unlimited waves. Disabling automatic rotation still allows manual rotation. |
| `--no-progress 3` | Block on repeated normalized failures, repeated or empty replies, or consecutive idle text-only replies in an unchanged workspace. |
| `--quota-waits 3`, `--quota-backoff 60s` | Retry quota and transient provider errors from idle with increasing delays capped at four times the base. Zero waits disables extension retries. |
| `--mask-bytes 6144` | Shorten large text tool results during pursuit. Zero disables masking. |

Without automated checks, the agent must review current evidence and call `update_goal({ status: "complete" })`. With checks, Pi captures a baseline before starting pursuit. If nothing changed or the baseline is incomplete, request completion explicitly after confirming the objective is satisfied. The checks still have to pass. Older version 1 snapshots without a baseline retain their original completion rules.

When a missing decision or external dependency prevents all authorized progress, the agent can call `update_goal({ status: "blocked", reason: "Dataset access requires owner approval" })`. It reports the evidence, then stops at settlement without running checks. A pending blocker is not saved across restarts. New steering or further tool work can supersede it. Fixable test or build failures are not blockers. Resume with `/goal resume` after resolving the issue.

A goal without checks gets an explicit completion reminder. After one baseline reply, three more text-only settlements with an unchanged, fully observed workspace block by default, even if rephrased across waves. Reading files or other tool work resets this idle counter. Repeated and empty replies share a separate counter.

### Reading the thresholds

Both status commands show the effective context window and compaction boundary, even without a goal. With a goal, the line also shows its wave trigger:

```text
Context 384K/1M · Wave >=510K (auto) · Pi compact >600K
```

The wave threshold is inclusive; Pi's compaction threshold is strict. Fixed percentages are authoritative; `~` marks rounded token estimates. `next model` separates the selected model's limits from older usage. Third-party virtual routers show `catalog` before a response and `observed` for a routed window, not a guarantee about the next request. `unknown` is distinct from `off`. For `invalid`, check global and selected-model `reserveTokens` and `keepRecentTokens` in `settings.json`.

Pi looks up `compaction.modelOverrides` by **selected** model. If a physical Astra override differs from the persistent alias's effective reserve, Pi Persistent warns once per unchanged mismatch in the session and shows a matching entry to paste. Reloading starts a fresh warning cycle. To give both models the same thresholds, set both keys for the provider you use, for example:

```json
{
  "compaction": {
    "modelOverrides": {
      "openai/gpt-6.3-astra": { "reserveTokens": 400000 },
      "openai/gpt-6.3-astra-persistent": { "reserveTokens": 400000 }
    }
  }
}
```

### When a wave rotates

By default, a long sequence of tool calls can stay in the same wave. `auto` rotates when estimated usage reaches 85% of `contextWindow - reserveTokens`, rounded down. For a 1,000,000-token window with 400,000 reserved, that is **510,000 tokens**. Pi's current settings for the selected model take precedence over the global reserve, then the 16,384-token default. A virtual selection does not use an override for the physical model. If automatic compaction is off or the reserve consumes the whole window, the threshold is 75% of the full window. Unknown usage after compaction does not trigger a context-based wave.

`auto` also rotates when the estimated outgoing provider payload reaches **44 MiB**, even if token usage is unknown after compaction and regardless of `model.inputLimits.maxRequestBytes`. Deferred evidence replies require payload bytes below **48 MiB**. If a provider still rejects a request as too large (HTTP 413, `request_too_large`, or a decoded-body byte limit), Pi Persistent rotates one fresh wave even after Pi's own overflow compaction, then blocks with recovery guidance if the fresh wave repeats or waves are disabled. Persistent sessions without an active goal warn once per compaction window when a request payload reaches roughly 48 MiB, often from retained images.

Saved goals keep their original triggers, including the 1.0.2 defaults of 15 turns and 75%. Change them on resume with `/goal resume --wave-turns 0 --wave-context auto`. This does not reset turn counts or lift exhausted budgets. To opt into the previous behavior for a new goal, pass `--wave-turns 15 --wave-context 75%`.

At the exact turn cap or a context boundary, a successful `update_goal` **last in the tool batch** gets one natural reply to report evidence if there is room before compaction. This also applies on the last wave. Hard budgets and forced rotations still win. Another tool turn or a failed settlement triggers the deferred rotation, even if compaction has since lowered usage. A final wave cannot bypass `--waves`.

### Surviving compaction

Native compaction saves an immutable `<goal_contract>` for an unfinished goal, including when paused. It contains the objective, checks, deliverables, budget usage and latest verification evidence. Pi Persistent injects it only during active pursuit, after retained messages and hidden guards whose `details.compactionId` identifies this boundary. A reload, restart, resume, fork or `/tree` pauses an active goal without charging offline wall time; use `/goal resume` to continue. `/tree` appends nothing until `/reload`, which flushes the frozen paused snapshot. Restart, fork and `/tree` recover only the selected branch's matching anchor. Manual `/compact` while a turn is running aborts the active turn and pauses the goal; resume with `/goal resume`. A new wave supersedes it. If persistence fails, the session can still use the in-memory copy, but recovery after restart or reload is not guaranteed.

Wave handoffs carry the same evidence. Both can include up to five recent masked-log paths and a short index of up to ten tool calls, prioritizing unresolved ones. The index contains only tool names, call IDs and statuses, never arguments or output. Recheck the files and rerun relevant checks before relying on past results.

### Verification and privacy

`--verify` runs trusted shell commands with your permissions in the workspace. Commands can run more than once. Keep them repeatable and keep secrets out of goals, commands and logs. The extension stops at the first failed command, captures up to 1 MiB of combined output and checks artifacts **after** commands finish. Deliverable paths must be relative and stay inside the workspace, including nested symbolic links.

The SHA-256 fingerprint covers Git state and changed content, or a sorted walk outside Git, plus explicitly listed artifacts even when ignored by Git. Files over 10 MiB, walks over 20,000 entries and other incomplete observations disable reuse of both passes and failures. Name ignored inputs explicitly when they affect a check. External services are outside the fingerprint. Resume a blocked goal to retry after a change outside the workspace.

Masking shortens top-level shell and unstructured text observations. It preserves `bash` and `powershell` structured results and skips `read`, nested tool calls and other structured results. Shortened text keeps up to 20 leading and 35 trailing lines, with UTF-8-safe byte trimming. Full logs are private files under `<os.tmpdir()>/pi-persistent-logs/<sessionId>/` outside the workspace. Very small limits can omit the path from the shortened observation. Recent paths can still appear in goal snapshots and model context. Logs may contain sensitive output and remain until removed or cleaned by the operating system.

### Cancellation and RPC

Use Escape or Ctrl+C in the TUI, or `/goal pause` or `/goal clear` in either interface. Pause and clear abort goal-owned work, including pending starts. A goal created or resumed during unrelated work waits for idle; cancelling it leaves that work running.

Streaming abort pauses the goal. An abort during `update_goal` reaches the verifier through Pi's native signal. Cancellation and timeouts stop the shell verifier's detached process group. Git probes stop the direct Git child; filesystem checks observe deadlines between operations.

Normal autonomous continuations happen before settlement. After Pi finishes its own retries, the goal can retry rate limits, overload, rolling usage limits, HTTP 408/500/502/503/504/520/522/524/525/529, transport errors (`ECONNRESET`, `fetch failed`, socket/WebSocket drops), transient service unavailability and interrupted Responses streams. They share the `--quota-waits` allowance. Hard monthly or account quotas (`insufficient_quota`, `GoUsageLimitError`, monthly allowance limits) stop immediately without a retry timer. Permanent HTTP 400/401/403/404 errors and SSE-wrapped permanent errors block rather than enter backoff, apart from the single confirmed effort fallback above.

Backoff waits settle immediately and run on a cancellable timer. New input, another run, a session switch or shutdown cancels the wait. BB Stop closes the RPC session. In standalone Pi 1.10.0 RPC, raw `abort` alone does not signal an already running natural-yield verification or idle timer. Send `/goal pause`, `/goal clear` or close stdin for those cases.

## Development

The contract suite targets Pi 1.10.0. From a fresh checkout, install the development dependencies and pinned Pi peers, then run the checks in Bash.

```bash
npm install --no-save --no-package-lock --include=dev \
  typescript@5.9.3 @types/node@22.19.19 \
  @earendil-works/pi-coding-agent@1.10.0 @earendil-works/pi-agent-core@1.10.0 \
  @earendil-works/pi-ai@1.10.0 @earendil-works/pi-tui@1.10.0 typebox@1.3.27
npm run typecheck
npm test
node --test --experimental-test-coverage dist-test/test/{controls,hosted-timing,invariants,loop,masking,parse,pbt,pi-config,render,verify,wire}.test.js
npm run check
npm run test:mutants
```

The load check intentionally searches for a nonexistent model. The mutation runner checks 21 mutations in a disposable copy, requires a green baseline and accepts a kill only when the expected assertion fails in a compiled test. The CLI and RPC tests use temporary profiles and only loopback HTTP. No hosted model credentials are required. Tests use TAP on Node 22 and 24 and probe alternate executable directories when `/tmp` is mounted `noexec`.

### CI and publishing

CI checks pushes to `main` and pull requests on Node 22 with pinned peers, the compiled tests, extension load, mutation checks and a scan of all tracked files.

One-time npmjs.com setup: in the **`pi-persistent`** package settings, add a GitHub Actions trusted publisher with repository **`amidrent/pi-persistent`**, workflow filename **`release.yml`**, environment **(none)**. No registry token is needed.

**Publishing a GitHub Release triggers npm publication.** The `verify` job checks the release tag against `v<package version>` and the event commit, runs the checks and rejects worktree changes. Only the separate `publish` job has OIDC write access. It checks out the verified commit afresh, checks Node 24's npm version (>=11.5.1), audits the package file list and publishes with provenance.

MIT licensed. See [LICENSE](LICENSE).
