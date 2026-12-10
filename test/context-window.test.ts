import { describe, it, expect, vi, afterEach } from "vitest";
import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import { fetchCandidateModels, huggingfaceProvider, CONFIG_LOOKUP_BUDGET_MS } from "../src/registry/huggingface";
import { getOrFetchCached } from "../src/cache-file";
import { findModels } from "../src/index";

/** Routes the list URL to `list` and each config.json URL to `configs[id]` (404 when missing). */
function mockHF(list: unknown[], configs: Record<string, Response | (() => Response)> = {}) {
  global.fetch = vi.fn(async (input: unknown) => {
    const url = String(input);
    if (url.includes("/api/models?")) return new Response(JSON.stringify(list));
    const m = url.match(/^https:\/\/huggingface\.co\/(.+)\/resolve\/main\/config\.json$/);
    const entry = m ? configs[m[1]] : undefined;
    if (!entry) return new Response("not found", { status: 404 });
    return typeof entry === "function" ? entry() : entry;
  }) as never;
}
const json = (body: unknown) => new Response(JSON.stringify(body));
const configCalls = () => (global.fetch as any).mock.calls.map((c: unknown[]) => String(c[0])).filter((u: string) => u.endsWith("config.json"));

describe("HuggingFace context windows", () => {
  const originalFetch = global.fetch;
  afterEach(() => {
    global.fetch = originalFetch;
    vi.restoreAllMocks();
  });

  it("asks the list endpoint for gguf and maps gguf.context_length", async () => {
    mockHF([
      { id: "org/a-GGUF", pipeline_tag: "text-generation", gguf: { context_length: 32768 } },
      { id: "org/b-GGUF", pipeline_tag: "text-generation", gguf: { context_length: "big" } },
      { id: "org/c", pipeline_tag: "text-generation" },
    ]);
    const models = await fetchCandidateModels("chat");
    const url = String((global.fetch as any).mock.calls[0][0]);
    for (const field of ["gguf", "tags", "downloads", "pipeline_tag"]) expect(url).toContain(`expand%5B%5D=${field}`);
    expect(models.map((m) => m.contextWindow)).toEqual([32768, undefined, undefined]);
  });

  it("maps exact parameter counts from gguf/safetensors, skipping packed quantized totals", async () => {
    mockHF([
      { id: "org/gguf", gguf: { total: 8030261248 } },
      { id: "org/plain", safetensors: { total: 14768307200, parameters: { BF16: 14768307200 } } },
      { id: "org/awq", safetensors: { total: 1_200_000_000, parameters: { I32: 900_000_000, F16: 300_000_000 } } },
      { id: "org/no-dtypes", safetensors: { total: 5e9 } },
      { id: "org/junk", safetensors: { total: "lots", parameters: { BF16: 1 } } },
    ]);
    const models = await fetchCandidateModels("chat");
    expect(String((global.fetch as any).mock.calls[0][0])).toContain("expand%5B%5D=safetensors");
    expect(models.map((m) => [m.paramsB ?? null, m.paramsSource ?? null])).toEqual([
      [8.03, "config"],
      [14.768, "config"],
      [null, null],
      [null, null],
      [null, null],
    ]);
  });

  it("fills contextWindow from config.json (top level or text_config) and leaves failures unknown", async () => {
    mockHF(
      [
        { id: "org/gguf", gguf: { context_length: 4096 } },
        { id: "org/plain" },
        { id: "org/vision" },
        { id: "org/gated" },
        { id: "org/broken" },
        { id: "org/silly" },
      ],
      {
        "org/plain": json({ max_position_embeddings: 131072 }),
        "org/vision": json({ text_config: { max_position_embeddings: 8192 } }),
        "org/gated": new Response("", { status: 401 }),
        "org/broken": new Response("{not json"),
        "org/silly": json({ max_position_embeddings: -1, n_positions: 1.5, seq_length: 2048 }),
      }
    );
    const models = await huggingfaceProvider.listCandidates({ task: "chat", contextLength: 2048 });
    expect(Object.fromEntries(models.map((m) => [m.id, m.contextWindow ?? null]))).toEqual({
      "org/gguf": 4096,
      "org/plain": 131072,
      "org/vision": 8192,
      "org/gated": null,
      "org/broken": null,
      "org/silly": 2048,
    });
    expect(configCalls()).not.toContain("https://huggingface.co/org/gguf/resolve/main/config.json");
  });

  it("never builds a config URL from an id that could change the path", async () => {
    mockHF([{ id: "../etc" }, { id: "org/../x" }, { id: "single" }, { id: "a/b/c" }, { id: "org/.hidden" }]);
    await huggingfaceProvider.listCandidates({ task: "chat", contextLength: 2048 });
    expect(configCalls()).toEqual([]);
  });

  it("stops looking up configs after a 429 instead of failing the query", async () => {
    const list = Array.from({ length: 40 }, (_, i) => ({ id: `org/m${i}` }));
    const configs: Record<string, () => Response> = {};
    for (const { id } of list) configs[id] = () => new Response("", { status: 429 });
    mockHF(list, configs);
    const models = await huggingfaceProvider.listCandidates({ task: "chat", contextLength: 2048 });
    expect(models).toHaveLength(40);
    expect(models.every((m) => m.contextWindow == null)).toBe(true);
    expect(configCalls().length).toBeLessThanOrEqual(8); // only the lookups already in flight
  });

  it("findModels now drops a model whose known window is too small, keeps unknown ones", async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "smallm-ctx-test-"));
    try {
      mockHF(
        [
          { id: "org/short-7B", pipeline_tag: "text-generation" },
          { id: "org/long-7B", pipeline_tag: "text-generation" },
          { id: "org/unknown-7B", pipeline_tag: "text-generation" },
        ],
        { "org/short-7B": json({ max_position_embeddings: 4096 }), "org/long-7B": json({ max_position_embeddings: 131072 }) }
      );
      const results = await findModels({ task: "chat", contextLength: 32000, cacheOptions: { dir } });
      expect(results.map((r) => r.name).sort()).toEqual(["org/long-7B", "org/unknown-7B"]);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe("review fixes: lookup budget, partial lists, cache versioning", () => {
  const originalFetch = global.fetch;
  afterEach(() => {
    global.fetch = originalFetch;
    vi.restoreAllMocks();
  });

  it("stops config lookups when the shared time budget runs out, leaving the rest unknown", async () => {
    const budget = new AbortController();
    const realTimeout = AbortSignal.timeout.bind(AbortSignal);
    vi.spyOn(AbortSignal, "timeout").mockImplementation((ms: number) => (ms === CONFIG_LOOKUP_BUDGET_MS ? budget.signal : realTimeout(ms)));
    const list = Array.from({ length: 20 }, (_, i) => ({ id: `org/m${i}` }));
    let configCalls = 0;
    global.fetch = vi.fn(async (input: unknown, init?: { signal?: AbortSignal }) => {
      if (String(input).includes("/api/models?")) return new Response(JSON.stringify(list));
      configCalls++;
      // A config request that never answers until the budget aborts it.
      return new Promise<Response>((_, reject) => init?.signal?.addEventListener("abort", () => reject(new Error("aborted"))));
    }) as never;

    const pending = huggingfaceProvider.listCandidates({ task: "chat", contextLength: 2048 });
    setTimeout(() => budget.abort(), 20);
    const models = await pending;
    expect(models).toHaveLength(20);
    expect(models.every((m) => m.contextWindow == null)).toBe(true);
    expect(configCalls).toBe(8); // only the first wave started; none after the budget ran out
  });

  it("does not cache a list whose config lookups were rate-limited, so the next query retries", async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "smallm-ctx-test-"));
    try {
      let limited = true;
      mockHF([{ id: "org/a-7B", pipeline_tag: "text-generation" }], {
        "org/a-7B": () => (limited ? new Response("", { status: 429 }) : json({ max_position_embeddings: 4096 })),
      });
      const first = await findModels({ task: "chat", contextLength: 2048, cacheOptions: { dir } });
      expect(first[0].contextWindow).toBeNull();
      limited = false;
      const second = await findModels({ task: "chat", contextLength: 2048, cacheOptions: { dir } });
      expect(second[0].contextWindow).toBe(4096);
      // A complete list is cached: a third query makes no new requests.
      const calls = (global.fetch as any).mock.calls.length;
      await findModels({ task: "chat", contextLength: 2048, cacheOptions: { dir } });
      expect((global.fetch as any).mock.calls.length).toBe(calls);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it("ignores cache entries written by 0.6 (unversioned key)", async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "smallm-ctx-test-"));
    try {
      await getOrFetchCached("huggingface:chat", async () => [{ id: "old/stale-7B", provider: "huggingface" }], { dir });
      mockHF([{ id: "org/fresh-7B", pipeline_tag: "text-generation" }]);
      const results = await findModels({ task: "chat", contextLength: 2048, cacheOptions: { dir } });
      expect(results.map((r) => r.name)).toEqual(["org/fresh-7B"]);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});
