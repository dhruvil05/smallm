import { describe, it, expect } from "vitest";
import { extractParamsB, enrichWithParams } from "../src/params";
import { HFModel } from "../src/types";

function model(overrides: Partial<HFModel>): HFModel {
  return { id: "org/model", ...overrides };
}

describe("extractParamsB", () => {
  it("extracts whole-number params from id", () => {
    const result = extractParamsB(model({ id: "meta-llama/Llama-3-8B-Instruct" }));
    expect(result).toEqual({ paramsB: 8, paramsSource: "id" });
  });

  it("extracts decimal params from id", () => {
    const result = extractParamsB(model({ id: "TinyLlama/TinyLlama-1.1B-Chat-v1.0" }));
    expect(result).toEqual({ paramsB: 1.1, paramsSource: "id" });
  });

  it("extracts large params with lowercase b", () => {
    const result = extractParamsB(model({ id: "some-org/giant-model-70b" }));
    expect(result).toEqual({ paramsB: 70, paramsSource: "id" });
  });

  it("falls back to tags when id has no match", () => {
    const result = extractParamsB(model({ id: "org/mystery-model", tags: ["chat", "7B", "instruct"] }));
    expect(result).toEqual({ paramsB: 7, paramsSource: "tag" });
  });

  it("returns unknown when neither id nor tags match", () => {
    const result = extractParamsB(model({ id: "org/bert-base-uncased", tags: ["fill-mask"] }));
    expect(result).toEqual({ paramsB: null, paramsSource: "unknown" });
  });

  it("does not false-positive on words like 'Bert'", () => {
    const result = extractParamsB(model({ id: "google-bert/bert-base-cased" }));
    expect(result.paramsB).toBeNull();
  });

  it("reads sub-billion (M) sizes from the id as fractions of a billion", () => {
    expect(extractParamsB(model({ id: "facebook/opt-125m" }))).toEqual({ paramsB: 0.125, paramsSource: "id" });
    expect(extractParamsB(model({ id: "HuggingFaceTB/SmolLM2-360M-Instruct" })).paramsB).toBe(0.36);
    expect(extractParamsB(model({ id: "org/Mamba-Mixer" })).paramsB).toBeNull(); // no digit before M
  });

  it("doesn't read mixture-of-experts labels as the total size", () => {
    expect(extractParamsB(model({ id: "mistralai/Mixtral-8x7B-Instruct-v0.1" })).paramsB).toBeNull();
    expect(extractParamsB(model({ id: "Qwen/Qwen1.5-MoE-A2.7B" })).paramsB).toBeNull();
    expect(extractParamsB(model({ id: "Qwen/Qwen3-30B-A3B" })).paramsB).toBe(30); // total comes first
    expect(extractParamsB(model({ id: "org/Mixtral-8x7B", paramsB: 46.703, paramsSource: "config" }))).toEqual({ paramsB: 46.703, paramsSource: "config" });
    expect(extractParamsB(model({ id: "Qwen/Qwen2.5-0.5B-Instruct" })).paramsB).toBe(0.5);
    expect(extractParamsB(model({ id: "lmsys/vicuna7b" })).paramsB).toBe(7);
  });

  it("prefers a B label over the exact metadata count, and the count over an M label", () => {
    // "-1M" here is a 1M-token context, not the size
    const labelled = model({ id: "Qwen/Qwen2.5-7B-Instruct-1M", paramsB: 7.62, paramsSource: "config" });
    expect(extractParamsB(labelled)).toEqual({ paramsB: 7, paramsSource: "id" });
    const ambiguous = model({ id: "org/long-ctx-1M", paramsB: 3.2, paramsSource: "config" });
    expect(extractParamsB(ambiguous)).toEqual({ paramsB: 3.2, paramsSource: "config" });
    expect(enrichWithParams([model({ id: "org/gpt2", paramsB: 0.14, paramsSource: "config" })])[0]).toMatchObject({ paramsB: 0.14, paramsSource: "config" });
  });

  it("handles missing tags array gracefully", () => {
    const result = extractParamsB(model({ id: "org/no-tags-model" }));
    expect(result.paramsB).toBeNull();
  });
});

describe("enrichWithParams", () => {
  it("enriches every model in a list without mutating originals", () => {
    const input: HFModel[] = [
      model({ id: "org/model-7B" }),
      model({ id: "org/other-model" }),
    ];
    const result = enrichWithParams(input);

    expect(result[0].paramsB).toBe(7);
    expect(result[1].paramsB).toBeNull();
    expect(input[0].paramsB).toBeUndefined(); // original untouched
  });
});
