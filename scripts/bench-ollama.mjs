#!/usr/bin/env node
// Measures real inference latency through a local Ollama and records it in
// src/data/benchmarks.json, the dataset behind the maxLatencyMs filter.
// Maintainer tool: not shipped in the npm package.
//
//   npm run bench -- --hardware gpu-low                  # every pulled model, print entries
//   npm run bench -- --hardware cpu --models llama3.2:3b --write
//
// Talks to OLLAMA_HOST (or the default 127.0.0.1:11434) unless --host is given.
// Entries are keyed by the Ollama model name, so they apply to results from
// the "ollama" provider. Run it once per machine class (cpu / gpu-low / gpu-high).
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";

const HARDWARE = ["cpu", "gpu-low", "gpu-high"];
const DATASET = fileURLToPath(new URL("../src/data/benchmarks.json", import.meta.url));
const REQUEST_TIMEOUT_MS = 10 * 60_000; // a CPU run of a large model can take minutes

const FILLER =
  "The committee reviewed the quarterly report, noting steady growth in the northern region, " +
  "delays in the shipping schedule, and a proposal to expand the support team before winter. ";

/** ~500-token prompt. The run number goes first so Ollama's prompt cache can't skip the prompt work. */
export function buildPrompt(run) {
  return `Run ${run}. Read these notes:\n${FILLER.repeat(17)}\nNow write a long, detailed story based on them.`;
}

async function generate(host, model, prompt, numPredict, fetchFn) {
  const res = await fetchFn(`${host}/api/generate`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ model, prompt, stream: false, options: { num_predict: numPredict, temperature: 0, seed: 1 } }),
    signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });
  if (!res.ok) throw new Error(`Ollama returned ${res.status} for ${model}`);
  const body = await res.json();
  for (const key of ["prompt_eval_count", "prompt_eval_duration", "eval_count", "eval_duration"]) {
    if (typeof body[key] !== "number" || !Number.isFinite(body[key]) || body[key] < 0) {
      throw new Error(`Ollama response for ${model} has no usable ${key}`);
    }
  }
  return body;
}

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;

/**
 * One warm-up call (loads the model; not timed), then `runs` timed calls.
 * Latency = prompt processing + generation, as Ollama reports them, so model
 * load time and HTTP overhead are left out.
 */
export async function benchModel({ host, model, hardware, runs, outputTokens, fetchFn = fetch, today = new Date() }) {
  await generate(host, model, buildPrompt(0), 1, fetchFn);
  const results = [];
  for (let run = 1; run <= runs; run++) {
    results.push(await generate(host, model, buildPrompt(run), outputTokens, fetchFn));
  }
  return {
    modelId: model,
    hardware,
    avgLatencyMs: Math.round(mean(results.map((r) => (r.prompt_eval_duration + r.eval_duration) / 1e6))),
    measuredAt: today.toISOString().slice(0, 10),
    // What was actually processed: a model can stop before outputTokens.
    promptTokens: Math.round(mean(results.map((r) => r.prompt_eval_count))),
    outputTokens: Math.round(mean(results.map((r) => r.eval_count))),
  };
}

/** New entries replace old ones for the same (model, hardware); sorted for clean diffs. */
export function mergeEntries(existing, added) {
  const key = (e) => `${e.modelId}::${e.hardware}`;
  const byKey = new Map(existing.map((e) => [key(e), e]));
  for (const e of added) byKey.set(key(e), e);
  return [...byKey.values()].sort((a, b) => key(a).localeCompare(key(b)));
}

export function parseArgs(argv) {
  const opts = { host: undefined, runs: 3, outputTokens: 256, models: undefined, hardware: undefined, write: false };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const value = () => {
      const v = argv[++i];
      if (v === undefined || v.startsWith("--")) throw new Error(`${arg} needs a value`);
      return v;
    };
    if (arg === "--hardware") opts.hardware = value();
    else if (arg === "--models") opts.models = value().split(",").map((s) => s.trim()).filter(Boolean);
    else if (arg === "--runs") opts.runs = Number(value());
    else if (arg === "--output-tokens") opts.outputTokens = Number(value());
    else if (arg === "--host") opts.host = value().replace(/\/+$/, "");
    else if (arg === "--write") opts.write = true;
    else throw new Error(`Unknown flag ${arg}`);
  }
  if (!HARDWARE.includes(opts.hardware)) throw new Error(`--hardware must be one of: ${HARDWARE.join(", ")}`);
  if (!Number.isInteger(opts.runs) || opts.runs < 1 || opts.runs > 20) throw new Error("--runs must be an integer from 1 to 20");
  if (!Number.isInteger(opts.outputTokens) || opts.outputTokens < 1 || opts.outputTokens > 4096) throw new Error("--output-tokens must be an integer from 1 to 4096");
  return opts;
}

async function main(argv) {
  const opts = parseArgs(argv);
  // Without --host, use the same address the package uses (OLLAMA_HOST or the default).
  // `npm run bench` builds dist/ first.
  if (!opts.host) {
    const ollama = await import(new URL("../dist/registry/ollama.js", import.meta.url).href);
    opts.host = ollama.default.ollamaBaseUrl();
  }
  let models = opts.models;
  if (!models) {
    const res = await fetch(`${opts.host}/api/tags`, { signal: AbortSignal.timeout(5000) });
    if (!res.ok) throw new Error(`Ollama /api/tags returned ${res.status}`);
    models = ((await res.json()).models ?? []).map((m) => m.name).filter((n) => typeof n === "string");
    if (models.length === 0) throw new Error("No models pulled in Ollama. Pull one first, e.g. `ollama pull llama3.2:3b`.");
  }

  const entries = [];
  for (const model of models) {
    process.stderr.write(`Benchmarking ${model} on ${opts.hardware} (${opts.runs} runs)... `);
    try {
      const entry = await benchModel({ ...opts, model });
      entries.push(entry);
      process.stderr.write(`${entry.avgLatencyMs} ms\n`);
    } catch (err) {
      process.stderr.write(`failed: ${err.message}\n`); // one bad model shouldn't lose the others
    }
  }

  if (opts.write) {
    const dataset = JSON.parse(readFileSync(DATASET, "utf8"));
    dataset.entries = mergeEntries(dataset.entries, entries);
    writeFileSync(DATASET, JSON.stringify(dataset, null, 2) + "\n");
    process.stderr.write(`Wrote ${entries.length} entries to ${DATASET}\n`);
  } else {
    process.stdout.write(JSON.stringify(entries, null, 2) + "\n");
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main(process.argv.slice(2)).catch((err) => {
    process.stderr.write(`bench-ollama: ${err.message}\n`);
    process.exit(1);
  });
}
