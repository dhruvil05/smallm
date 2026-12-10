# smallm

Find the right small language model (SLM) for a task, based on given context.

`smallm` does a **live lookup against the HuggingFace public API** and runs a **rule-based scoring engine** (task match, size fit, context window, domain tag) to rank candidates — no embeddings, no local registry, no config files.

## Install

```bash
npm install smallm
```

Requires Node.js 18 or newer.

**Upgrading from 0.6?** v0.7.0 has no API breaks, but filters now use real context windows, parameter counts and quantization, so results can differ. See [Upgrading from 0.6](./CHANGELOG.md#upgrading-from-06).

**Upgrading from 0.5?** v0.6.0 is a security release with a few breaking changes (no more imports from inside `dist/`, two stricter CLI flag checks, length limits on `task`/`domain`, a new default cache location). See [Upgrading from 0.5](./CHANGELOG.md#upgrading-from-05).

## Usage

```ts
import { findModels } from "smallm";

const results = await findModels({
  task: "chat",           // "summarize" | "classify" | "extract" | "chat" | "code" | "translate" | string
  contextLength: 8192,    // required — hard filter, in tokens
  maxParamsB: 7,           // optional — hard filter, "under 7B"
  domain: "medical",       // optional — used in scoring only
  hardware: "gpu-low",     // optional — required (along with maxLatencyMs) to enforce latency
  maxLatencyMs: 2000,       // optional — v0.2: real hard filter when benchmark data exists
  scoringMode: "rule",       // optional — v0.3: "rule" (default) | "embedding" | "hybrid"
  limit: 5,                   // optional — defaults to 5
});

console.log(results);
// [
//   {
//     name: "org/some-7b-chat-model",
//     provider: "huggingface",
//     paramsB: 6.5,
//     contextWindow: 32768,         // null when unknown
//     reasonWhy: "Strong task match, sufficient context window, and comfortably within your parameter limit.",
//     score: 87,
//     scoringMode: "rule"
//   },
//   ...
// ]
```

### Multi-provider (v0.4)

```ts
// Query a locally running Ollama installation instead of (or alongside) HuggingFace.
await findModels({ task: "chat", contextLength: 4096, providers: ["ollama"] });
await findModels({ task: "chat", contextLength: 4096, providers: ["huggingface", "ollama"] });

// Structured hardware — widened, not replacing the original string enum.
await findModels({ task: "chat", contextLength: 4096, hardware: { type: "gpu", vramGB: 8 } });
await findModels({ task: "chat", contextLength: 4096, hardware: "gpu-low" }); // still works
```

**Prerequisite for `providers: ["ollama"]`:** Ollama must be running locally (`ollama serve`, or the desktop app) and reachable at `http://127.0.0.1:11434` (IPv4 loopback, Ollama's default bind address), or at the address in `OLLAMA_HOST` if you set it (read the same way the Ollama CLI reads it: `gpu-box`, `gpu-box:9000`, `https://ollama.example.com`; `0.0.0.0` means this machine). If it isn't, `smallm` doesn't throw or crash the whole call — it logs a warning and simply returns no Ollama candidates, so a mixed `["huggingface", "ollama"]` query still returns your HuggingFace results.

**Important:** `HardwareSpec.vramGB` filtering uses an **estimated** footprint (~2GB VRAM per 1B params at fp16, less when the model name, tags or Ollama quant level show quantization, e.g. ~0.56GB per 1B for 4-bit) — not a measured or authoritative figure. It's meant to rule out obviously-too-large models, not to guarantee something fits.

### Scoring modes (v0.3)

```ts
// Default — identical to v0.1/v0.2 behavior. Matches on exact task/pipeline_tag mapping.
await findModels({ task: "chat", contextLength: 4096, scoringMode: "rule" });

// Scores purely on text similarity between your task string and each model's
// available text (id, pipeline_tag, tags) — useful for free-text tasks that
// don't map neatly onto the fixed task enum.
await findModels({ task: "pull key dates and amounts from scanned invoices", contextLength: 4096, scoringMode: "embedding" });

// Blends both: hybridScore = ruleScore * 0.60 + embeddingScore * 0.40 (locked weights — rule score still dominates).
await findModels({ task: "chat", contextLength: 4096, scoringMode: "hybrid" });
```

### Multi-provider + structured hardware (v0.4)

```ts
// Query Ollama's locally installed models instead of (or alongside) HuggingFace.
// Requires a running local Ollama installation — see "Ollama prerequisite" below.
await findModels({ task: "chat", contextLength: 4096, providers: ["ollama"] });

await findModels({ task: "chat", contextLength: 4096, providers: ["huggingface", "ollama"] });

// Structured hardware spec — widens (doesn't replace) the original string enum.
await findModels({
  task: "chat",
  contextLength: 4096,
  hardware: { type: "gpu", vramGB: 8 }, // excludes models estimated to not fit
});

// Old string-enum form still works exactly as before:
await findModels({ task: "chat", contextLength: 4096, hardware: "gpu-low" });
```

**Ollama prerequisite:** `providers: ["ollama"]` (or including `"ollama"` in a multi-provider list) expects Ollama running at `http://127.0.0.1:11434`, or at `OLLAMA_HOST` when set. An invalid `OLLAMA_HOST` is reported with a warning and contributes no Ollama candidates. If it's not running or not installed, `smallm` doesn't throw or crash the whole query — it logs a warning and simply contributes zero Ollama candidates, so a mixed `["huggingface", "ollama"]` query still returns HuggingFace results normally. Ollama itself is never installed, started, or asked to download models by this package — it only queries what's already available locally.

**`vramGB` filtering is a heuristic, not a measured constraint.** There's no standard "how much VRAM does model X need" figure available from either provider's listing API, so `smallm` estimates the weight size from `paramsB` and the precision it can see: ~2GB per 1B parameters (fp16) by default, or bits-per-weight / 8 when the id, tags or Ollama quant level show quantization (`Q4_K_M`, `AWQ`, `GPTQ`, `4bit`, `FP8`, `INT8`, ...). A repo with `GGUF` in its name and no quant named is assumed to be downloaded at 4-bit (HuggingFace's `gguf` tag alone doesn't count: full-precision repos that include one .gguf file carry it too). The KV cache and runtime overhead are not counted, so a model estimated just under your budget may still not fit. Treat `vramGB` filtering as a rough guide, not a guarantee.

### Handling errors (v0.2)

```ts
import { findModels, ValidationError, RateLimitError, HFApiError } from "smallm";

try {
  await findModels({ task: "chat", contextLength: 4096 });
} catch (err) {
  if (err instanceof ValidationError) {
    // your query was malformed — fix it, retrying won't help
  } else if (err instanceof RateLimitError) {
    // HuggingFace rate-limited us — smallm already retried 3x with backoff before this threw
  } else if (err instanceof HFApiError) {
    // some other non-2xx from HuggingFace
  }
}
```

## API

### `findModels(query: ModelQuery): Promise<ModelMatch[]>`

The single public entry point. Validates the query, fetches live candidates from HuggingFace (cached, retrying transient failures), applies hard filters, scores and ranks the survivors, and returns the top N.

### `ModelQuery`

| Field | Type | Required | Notes |
|---|---|---|---|
| `task` | `"summarize" \| "classify" \| "extract" \| "chat" \| "code" \| "translate" \| string` | yes | Max 512 characters |
| `contextLength` | `number` | yes | Hard filter (tokens) |
| `hardware` | `"cpu" \| "gpu-low" \| "gpu-high" \| { type: "cpu" \| "gpu"; vramGB?: number }` | no | String enum: required alongside `maxLatencyMs` to enforce latency filtering (v0.2). Object form (v0.4): `vramGB` enables the estimated-footprint hard filter. |
| `domain` | `string` | no | Used in scoring, not filtering. Max 128 characters |
| `maxParamsB` | `number` | no | Hard filter, e.g. `7` = "under 7B" |
| `maxLatencyMs` | `number` | no | **v0.2:** real hard filter when a benchmark entry exists for the (model, string-enum `hardware`) pair. No entry = not enforced. |
| `scoringMode` | `"rule" \| "embedding" \| "hybrid"` | no | **v0.3:** which scoring strategy to use. Defaults to `"rule"`. |
| `providers` | `("huggingface" \| "ollama")[]` | no | **v0.4:** which registries to query. Defaults to `["huggingface"]`. Duplicates are ignored. |
| `licenses` | `string[]` | no | **v0.7:** allowed HuggingFace license ids, e.g. `["apache-2.0", "mit"]` (case-insensitive). Models with a known license outside the list are excluded; models with no license metadata are kept. |
| `limit` | `number` | no | Defaults to `5` |
| `cacheOptions` | `{ dir?: string; ttlMs?: number }` | no | **v0.2:** configure the file-based cache. Defaults: a per-user cache dir (`$XDG_CACHE_HOME/smallm`, `~/.cache/smallm`, `~/Library/Caches/smallm`, or `%LOCALAPPDATA%\smallm\cache`), 5-minute TTL. On Linux/macOS the dir must be owned by you and not world-writable. Windows UNC/network paths are rejected; ACLs of a custom Windows dir are not checked. TTLs above 7 days are clamped. If the default dir is unusable, an in-memory cache is used. Never pass untrusted input as `dir`. |

### `ModelMatch`

| Field | Type | Notes |
|---|---|---|
| `name` | `string` | Provider-specific model id |
| `provider` | `"huggingface" \| "ollama"` | **v0.4:** widened from the literal `"huggingface"` |
| `paramsB` | `number | null` | Size in billions, from the name or HuggingFace metadata; `null` if unknown |
| `contextWindow` | `number \| null` | Trained context length in tokens; `null` if unknown (see limitations) |
| `license` | `string \| null` | **v0.7:** license id from the model metadata (e.g. `apache-2.0`, `llama3.1`, `other`); `null` if unknown |
| `reasonWhy` | `string` | Generated from the scoring breakdown |
| `score` | `number` | 0–100 |
| `scoringMode` | `"rule" \| "embedding" \| "hybrid"` | **v0.3:** which mode produced this result's score |

### Errors (v0.2)

All thrown errors extend `SmallmError`:

- `ValidationError` — bad `ModelQuery` input. Never retried.
- `HFApiError` — non-2xx response from HuggingFace (base class; carries `.status`).
- `RateLimitError` — `HFApiError` subclass specifically for HTTP 429.

`findModels` retries transient HuggingFace failures (429 and any 5xx) up to 3 times with exponential backoff (500ms / 1000ms / 2000ms) before throwing.

## How scoring works

Hard filters run **before** any scoring — a model that fails a hard filter never gets scored, regardless of `scoringMode` or which `providers` it came from:

- `maxParamsB`, `contextLength`, `task` (MVP)
- `maxLatencyMs` when a benchmark entry exists for the (model, string-enum `hardware`) pair (v0.2)
- `hardware.vramGB` when an estimated footprint exceeds it (v0.4, heuristic — see "Known limitations")
- `licenses` when the model has a known license not in the list (v0.7)

Survivors are scored. In `"rule"` mode (the default) that's four weighted components:

- **Task match** — 50%
- **Context window fit** — 20%
- **Size fit** — 15%
- **Domain match** — 15%

`"embedding"` mode scores purely on text similarity instead; `"hybrid"` blends both 60/40 (rule/embedding). See "Scoring modes (v0.3)" above.

Unknown metadata (e.g. undetectable param count, no benchmark entry, unreachable Ollama) is never punished or excluded — it gets a neutral mid-range score for that component only, or is simply not filtered on.

## Known limitations

- **Embedding mode uses lexical, not semantic, similarity.** The v0.3 `"embedding"`/`"hybrid"` scoring modes are backed by a small, local, dependency-free character-trigram hashing scheme (see `src/embeddings.ts`) — not a downloaded neural embedding model. It's genuinely offline and free, but two phrases that are semantically close yet share few characters (e.g. "extract key-value pairs from invoices" vs. "structured data extraction") will score lower than a real embedding model would give them.
- **`vramGB` filtering is a heuristic, not a measured constraint.** Estimated from `paramsB` and the quantization visible in the id/tags (fp16 when none is shown), weights only: KV cache and overhead aren't counted. A quantized model with no marker in its name is still estimated at fp16. See "Multi-provider + structured hardware (v0.4)" above.
- **Benchmark data is only what has been measured.** `src/data/benchmarks.json` holds real latencies recorded with `npm run bench` (see Development), keyed by Ollama model name and hardware class. While it has no entry for a model, `maxLatencyMs` doesn't exclude that model; HuggingFace results are never matched.
- `contextWindow` comes from HuggingFace (GGUF metadata, or the model's `config.json`). It is the trained length: models that can be stretched further with RoPE/YaRN scaling show the smaller number, so the context filter errs on the strict side for them. Gated models (e.g. Meta Llama) and repos without a readable config stay `null`, and unknown never excludes a model. A cold HuggingFace query makes up to ~50 small extra requests for this, 8 at a time and within 8 seconds in total; models not reached in time stay `null`. Ollama models stay `null`: `/api/show` reports the model maximum, but Ollama runs with a smaller `num_ctx` unless you change it, so that number would mislead.
- The license filter trusts the repo's `license:` tag. Many models report `other` (custom terms), and Ollama models report no license at all (`null`, so they are **not** filtered out). For commercial use, read the license of whatever you pick.
- Ollama results are not cached: each query asks your Ollama server again, so a newly pulled model or a changed `OLLAMA_HOST` shows up at once. HuggingFace results are cached (5 minutes by default), except a list whose context-window lookups were rate-limited or ran out of time, so the next query fills the gaps.
- Ollama candidates never have a `pipeline_tag`, so the task hard filter always lets them through (same "unknown, don't exclude" rule as everywhere else) — task relevance for Ollama results relies entirely on scoring, not filtering.
- `paramsB` comes from the size in the model name (`7B`, `125M`) when there is one, so `maxParamsB: 7` still admits "7B" models that are really 7.6B. Otherwise it is the exact count from HuggingFace metadata (GGUF or safetensors). Quantized GPTQ/AWQ/4-bit repos store packed weights that would undercount, so their metadata count is ignored and only a size in the name is used. "-1M" in a name that has no B size is read as 1M parameters, though it sometimes means a 1M-token context. Mixture-of-experts labels such as `8x7B` and `-A2.7B` are not read as the size (they'd be several times too small); those models use the metadata count, or stay `null`.
- File-based cache only — no database engine. Cache entries are per-process-agnostic (survive restarts) but there's no cross-machine sharing.
- **On Windows, a custom cache directory's permissions aren't checked** (Node has no ACL API). Don't point `cacheOptions.dir` / `--cache-dir` at a folder other users can write to; the default under `%LOCALAPPDATA%` is per-user. On Linux/macOS, unsafe directories are refused.
- **Don't pass untrusted input as `cacheOptions`.** If you expose `findModels()` to end users (e.g. in a web service), build `cacheOptions` yourself rather than taking it from the request.

## CLI (v0.5, optional)

`smallm` is library-first, but ships an optional CLI as a thin wrapper around `findModels()`. Every flag maps 1:1 to a `ModelQuery` field — the CLI contains no scoring, filtering, or provider logic of its own; it only parses flags and formats output. If you can do it via `findModels()`, you can do it via the CLI, and nothing else.

```bash
npx smallm find --task summarize --context 4096
npx smallm find --task chat --context 8192 --max-params 7 --json
npx smallm find --task chat --context 4096 --providers huggingface,ollama --hardware-type gpu --hardware-vram 8
```

Default output is a table:

```
NAME                                       PROVIDER     PARAMS(B)  LICENSE      SCORE  MODE       REASON
------------------------------------------ ------------ ---------- ------------ ------ ---------- --------------------------------------------------
org/some-7b-chat-model                     huggingface  6.5        apache-2.0   87     rule       Strong task match, sufficient context window, and…
```

Pass `--json` for the raw `ModelMatch[]` instead — identical to what `findModels()` returns programmatically:

```bash
npx smallm find --task chat --context 4096 --json | jq '.[0].name'
```

### Flags

| Flag | Maps to | Notes |
|---|---|---|
| `--task <task>` | `task` | Required |
| `--context <tokens>` | `contextLength` | Required |
| `--max-params <billions>` | `maxParamsB` | |
| `--domain <domain>` | `domain` | |
| `--hardware <cpu\|gpu-low\|gpu-high>` | `hardware` (string form) | |
| `--hardware-type <cpu\|gpu>` + `--hardware-vram <gb>` | `hardware` (`HardwareSpec` form) | Takes precedence over `--hardware` if both given |
| `--max-latency <ms>` | `maxLatencyMs` | |
| `--scoring-mode <rule\|embedding\|hybrid>` | `scoringMode` | |
| `--providers <list>` | `providers` | Comma-separated, e.g. `huggingface,ollama` |
| `--license <list>` | `licenses` | Comma-separated, e.g. `apache-2.0,mit` |
| `--limit <n>` | `limit` | |
| `--cache-dir <path>` / `--cache-ttl <ms>` | `cacheOptions` | |
| `--json` | — (output mode only) | Not a `ModelQuery` field — controls formatting, not what's queried |

Run `npx smallm find --help` (or with no arguments) to see this from the terminal. Invalid input (a missing `--task`, a bad `--scoring-mode` value, etc.) isn't validated by the CLI itself — it's passed straight to `findModels()`, which throws the same typed errors (see "Handling errors" above) that the CLI then prints cleanly with a non-zero exit code.

## Development

```bash
npm install
npm run build   # compile TypeScript -> dist/ (also chmods dist/cli.js executable)
npm test         # run the unit + integration test suite
npm link          # optional: try the CLI locally as the `smallm` command
```

### CI and releases

Every push to `master` and every pull request runs type-check, tests, build and `npm pack --dry-run` on Linux, Windows and macOS (Node 24, plus Node 20 and 22 on Linux), and loads the built package on Node 18.

Pushing a version tag (`v0.7` or `v0.7.0`, matching `package.json`) publishes to npm from GitHub Actions with a [provenance statement](https://docs.npmjs.com/generating-provenance-statements). It uses npm trusted publishing, so no npm token is stored in GitHub. One-time setup on npmjs.com: the package's **Settings → Trusted publishing → GitHub Actions**, repository `dhruvil05/smallm`, workflow `release.yml`.

### Recording benchmark data

`maxLatencyMs` uses latencies measured on real machines. To add some, pull models in Ollama and run, once per machine class (`cpu`, `gpu-low` or `gpu-high`):

```bash
npm run bench -- --hardware gpu-low                          # every pulled model; prints entries
npm run bench -- --hardware gpu-low --models llama3.2:3b --write   # merge into src/data/benchmarks.json
```

Each model gets one untimed warm-up call (to load it), then `--runs` timed calls (default 3) with a ~500-token prompt and up to `--output-tokens` (default 256) generated. The recorded latency is Ollama's own prompt + generation time, averaged; load time is excluded. Use `--host` for a non-default Ollama address. Commit the updated JSON to ship it.

## Changelog

See [CHANGELOG.md](./CHANGELOG.md).

