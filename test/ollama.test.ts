import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import { ollamaProvider, ollamaBaseUrl } from "../src/registry/ollama";
import { findModels } from "../src/index";

describe("ollamaBaseUrl (OLLAMA_HOST)", () => {
  it("reads OLLAMA_HOST the way the Ollama CLI does", () => {
    const cases: Array<[string | undefined, string]> = [
      [undefined, "http://127.0.0.1:11434"],
      ["   ", "http://127.0.0.1:11434"],
      ["gpu-box", "http://gpu-box:11434"],
      ["gpu-box:8080", "http://gpu-box:8080"],
      ["gpu-box:80", "http://gpu-box"], // explicit :80 is honored (http's default port), not replaced by 11434
      ["http://gpu-box", "http://gpu-box"], // scheme given, no port => 80, like Ollama
      ["https://ollama.example.com/", "https://ollama.example.com"],
      ["https://example.com/ollama/", "https://example.com/ollama"], // reverse-proxy path kept
      ["0.0.0.0", "http://127.0.0.1:11434"], // server bind address => loopback
      ["0.0.0.0:9000", "http://127.0.0.1:9000"],
      ["[::]:11434", "http://[::1]:11434"],
      ["[::1]", "http://[::1]:11434"],
      [":11434", "http://127.0.0.1:11434"],
      [":9000", "http://127.0.0.1:9000"],
    ];
    for (const [raw, expected] of cases) expect(ollamaBaseUrl(raw), String(raw)).toBe(expected);
  });

  it("rejects values that aren't a usable address", () => {
    expect(() => ollamaBaseUrl("ftp://gpu-box")).toThrow(/http/);
    expect(() => ollamaBaseUrl("http://user:pw@gpu-box")).toThrow(/password/);
    expect(() => ollamaBaseUrl("http://")).toThrow(/valid/);
  });
});

describe("ollamaProvider", () => {
  const originalFetch = global.fetch;
  const originalWarn = console.warn;

  beforeEach(() => {
    global.fetch = vi.fn();
    console.warn = vi.fn(); // silence expected warnings in test output
  });

  afterEach(() => {
    global.fetch = originalFetch;
    console.warn = originalWarn;
    vi.restoreAllMocks();
    vi.unstubAllEnvs(); // here, not in the test, so a failed assertion can't leak OLLAMA_HOST
  });

  it("implements the Provider interface with name 'ollama'", () => {
    expect(ollamaProvider.name).toBe("ollama");
    expect(typeof ollamaProvider.listCandidates).toBe("function");
  });

  it("fetches from the local Ollama API and maps results to RawModel", async () => {
    (global.fetch as any).mockResolvedValue({
      ok: true,
      json: async () => ({
        models: [
          {
            name: "llama3:8b",
            model: "llama3:8b",
            details: { parameter_size: "8B", families: ["llama"], quantization_level: "Q4_0" },
          },
          {
            name: "tinyllama:latest",
            model: "tinyllama:latest",
            details: { parameter_size: "1.1B", families: ["llama"] },
          },
        ],
      }),
    });

    const results = await ollamaProvider.listCandidates({ task: "chat", contextLength: 2048 });

    expect(global.fetch).toHaveBeenCalledWith("http://127.0.0.1:11434/api/tags", expect.objectContaining({ signal: expect.anything() }));
    expect(results).toHaveLength(2);
    expect(results[0]).toMatchObject({
      id: "llama3:8b",
      provider: "ollama",
      paramsB: 8,
      paramsSource: "tag",
      tags: ["Q4_0", "llama"], // quant level first, for the VRAM estimate
      pipeline_tag: undefined,
      contextWindow: null,
    });
    expect(results[1].paramsB).toBe(1.1);
  });

  it("returns paramsB: null with paramsSource 'unknown' when parameter_size is missing", async () => {
    (global.fetch as any).mockResolvedValue({
      ok: true,
      json: async () => ({ models: [{ name: "mystery-model", details: {} }] }),
    });

    const results = await ollamaProvider.listCandidates({ task: "chat", contextLength: 2048 });
    expect(results[0].paramsB).toBeNull();
    expect(results[0].paramsSource).toBe("unknown");
  });

  it("(graceful degradation) returns an empty array, doesn't throw, when the connection fails", async () => {
    (global.fetch as any).mockRejectedValue(new Error("ECONNREFUSED"));

    const results = await ollamaProvider.listCandidates({ task: "chat", contextLength: 2048 });
    expect(results).toEqual([]);
    expect(console.warn).toHaveBeenCalled();
  });

  it("(graceful degradation) returns an empty array, doesn't throw, on a non-2xx response", async () => {
    (global.fetch as any).mockResolvedValue({ ok: false, status: 500 });

    const results = await ollamaProvider.listCandidates({ task: "chat", contextLength: 2048 });
    expect(results).toEqual([]);
    expect(console.warn).toHaveBeenCalled();
  });

  it("(graceful degradation) returns an empty array, doesn't throw, on malformed JSON", async () => {
    (global.fetch as any).mockResolvedValue({
      ok: true,
      json: async () => {
        throw new Error("invalid json");
      },
    });

    const results = await ollamaProvider.listCandidates({ task: "chat", contextLength: 2048 });
    expect(results).toEqual([]);
    expect(console.warn).toHaveBeenCalled();
  });

  it("handles an empty models list from a running-but-empty Ollama installation", async () => {
    (global.fetch as any).mockResolvedValue({ ok: true, json: async () => ({ models: [] }) });

    const results = await ollamaProvider.listCandidates({ task: "chat", contextLength: 2048 });
    expect(results).toEqual([]);
    expect(console.warn).not.toHaveBeenCalled(); // this is a normal, not-erroring case
  });

  it("uses OLLAMA_HOST when set, and skips Ollama with a warning when it's invalid", async () => {
    (global.fetch as any).mockResolvedValue(new Response(JSON.stringify({ models: [] })));
    vi.stubEnv("OLLAMA_HOST", "gpu-box:9000");
    await ollamaProvider.listCandidates({ task: "chat", contextLength: 2048 });
    expect(global.fetch).toHaveBeenCalledWith("http://gpu-box:9000/api/tags", expect.objectContaining({ redirect: "error" }));

    (global.fetch as any).mockClear();
    vi.stubEnv("OLLAMA_HOST", "ftp://gpu-box");
    await expect(ollamaProvider.listCandidates({ task: "chat", contextLength: 2048 })).resolves.toEqual([]);
    expect(global.fetch).not.toHaveBeenCalled();
    expect(console.warn).toHaveBeenCalledWith(expect.stringContaining("OLLAMA_HOST"));
  });

  it("is never served from the cache, so a new OLLAMA_HOST or newly pulled model shows up at once", async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "smallm-ollama-test-"));
    try {
      (global.fetch as any).mockImplementation(async () => new Response(JSON.stringify({ models: [{ name: "a:7b" }] })));
      await findModels({ task: "chat", contextLength: 2048, providers: ["ollama"], cacheOptions: { dir } });
      vi.stubEnv("OLLAMA_HOST", "box-b");
      await findModels({ task: "chat", contextLength: 2048, providers: ["ollama"], cacheOptions: { dir } });
      expect((global.fetch as any).mock.calls.map((c: unknown[]) => c[0])).toEqual([
        "http://127.0.0.1:11434/api/tags",
        "http://box-b:11434/api/tags",
      ]);
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it("never attempts to pull, install, or download a model — only ever calls GET /api/tags", async () => {
    (global.fetch as any).mockResolvedValue({ ok: true, json: async () => ({ models: [] }) });

    await ollamaProvider.listCandidates({ task: "chat", contextLength: 2048 });

    expect(global.fetch).toHaveBeenCalledTimes(1);
    expect(global.fetch).toHaveBeenCalledWith("http://127.0.0.1:11434/api/tags", expect.objectContaining({ signal: expect.anything() }));
  });
});
