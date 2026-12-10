import { describe, it, expect, vi } from "vitest";
// @ts-expect-error plain .mjs maintainer script, no type declarations
import { benchModel, buildPrompt, mergeEntries, parseArgs } from "../scripts/bench-ollama.mjs";

const ollamaReply = (promptMs: number, evalMs: number, evalCount = 256) =>
  new Response(JSON.stringify({ prompt_eval_count: 500, prompt_eval_duration: promptMs * 1e6, eval_count: evalCount, eval_duration: evalMs * 1e6 }));

describe("bench-ollama script", () => {
  it("averages prompt + generation time over the timed runs, skipping the warm-up", async () => {
    const fetchFn = vi
      .fn()
      .mockResolvedValueOnce(ollamaReply(9999, 9999, 1)) // warm-up: load time, must be ignored
      .mockResolvedValueOnce(ollamaReply(100, 900, 256))
      .mockResolvedValueOnce(ollamaReply(200, 1000, 200));
    const entry = await benchModel({
      host: "http://127.0.0.1:11434", model: "llama3.2:3b", hardware: "cpu", runs: 2, outputTokens: 256, fetchFn, today: new Date("2026-12-08T10:00:00Z"),
    });
    expect(entry).toEqual({ modelId: "llama3.2:3b", hardware: "cpu", avgLatencyMs: 1100, measuredAt: "2026-12-08", promptTokens: 500, outputTokens: 228 });
    expect(fetchFn).toHaveBeenCalledTimes(3);
    const bodies = fetchFn.mock.calls.map((c) => JSON.parse(c[1].body));
    expect(bodies[0].options.num_predict).toBe(1);
    expect(bodies[1].options.num_predict).toBe(256);
    expect(new Set(bodies.map((b) => b.prompt)).size).toBe(3); // distinct prompts defeat Ollama's prompt cache
  });

  it("fails a model whose reply lacks timing data instead of recording a bogus number", async () => {
    const fetchFn = vi.fn().mockResolvedValue(new Response(JSON.stringify({ response: "hi" })));
    await expect(benchModel({ host: "h", model: "m", hardware: "cpu", runs: 1, outputTokens: 8, fetchFn })).rejects.toThrow(/prompt_eval_count/);
  });

  it("replaces an existing entry for the same model and hardware, keeps the rest, sorts", () => {
    const old = [
      { modelId: "b", hardware: "cpu", avgLatencyMs: 5 },
      { modelId: "a", hardware: "gpu-low", avgLatencyMs: 1 },
    ];
    const merged = mergeEntries(old, [{ modelId: "b", hardware: "cpu", avgLatencyMs: 7 }]);
    expect(merged).toEqual([
      { modelId: "a", hardware: "gpu-low", avgLatencyMs: 1 },
      { modelId: "b", hardware: "cpu", avgLatencyMs: 7 },
    ]);
  });

  it("validates flags", () => {
    expect(parseArgs(["--hardware", "gpu-low", "--models", "a, b", "--host", "http://box:11434/"])).toMatchObject({
      hardware: "gpu-low", models: ["a", "b"], host: "http://box:11434", runs: 3, outputTokens: 256, write: false,
    });
    expect(() => parseArgs([])).toThrow(/--hardware/);
    expect(() => parseArgs(["--hardware", "tpu"])).toThrow(/--hardware/);
    expect(() => parseArgs(["--hardware", "cpu", "--runs", "0"])).toThrow(/--runs/);
    expect(() => parseArgs(["--hardware", "cpu", "--models", "--write"])).toThrow(/needs a value/);
    expect(buildPrompt(1)).not.toBe(buildPrompt(2));
  });
});
