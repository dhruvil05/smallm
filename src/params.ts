import { HFModel, ParamsSource } from "./types";

/**
 * Matches patterns like "7B", "13b", "1.1B", "70B-Instruct".
 * Requires a digit immediately before the B/b, and no letter/digit right after,
 * so we don't accidentally match things like "Bert" or "B16".
 */
//
// The (?<!\d) lookbehind only lets a match start at the beginning of a digit
// run. Without it the engine retries from every digit of a long run, which
// is O(n²): a 50,000-digit tag took ~13 s. Results are identical — any match
// starting mid-run also exists starting at the run's first digit.
//
// Mixture-of-experts labels are not the total size, so they are skipped:
// the expert size in "8x7B" (Mixtral, 46.7B) and the active-parameter
// suffix in "-A2.7B" (Qwen1.5-MoE, 14.3B). The metadata count, or unknown,
// is better than a number several times too small. The last lookbehind stops
// "A2.7B" from yielding the "7" after the dot (bounded, so still linear).
const PARAM_REGEX = /(?<!\d)(?<!\d[xX])(?<![-_][aA])(?<![-_][aA]\d{1,4}\.)(\d+(?:\.\d+)?)[-_]?[bB](?![a-zA-Z0-9])/;
/** Same shape for sub-billion sizes, e.g. "opt-125m", "SmolLM2-360M". Value is in millions. */
const PARAM_M_REGEX = /(?<!\d)(\d+(?:\.\d+)?)[-_]?[mM](?![a-zA-Z0-9])/;

export interface ParamsExtractionResult {
  paramsB: number | null;
  paramsSource: ParamsSource;
}

function extractFromString(value: string, regex: RegExp): number | null {
  const match = value.match(regex);
  if (!match) return null;
  const num = parseFloat(match[1]);
  return Number.isFinite(num) ? num : null;
}

/**
 * Extracts a billions-of-params estimate for a model. Order:
 * 1. a "B" size in the id, then in the tags — the label people filter by,
 *    so `maxParamsB: 7` keeps admitting "7B" models that are really 7.6B;
 * 2. the exact count the provider read from model metadata ("config");
 * 3. an "M" size in the id ("opt-125m" -> 0.125). Last because "-1M" in a
 *    name can also mean a 1M-token context.
 */
export function extractParamsB(model: HFModel): ParamsExtractionResult {
  const fromId = extractFromString(model.id, PARAM_REGEX);
  if (fromId !== null) {
    return { paramsB: fromId, paramsSource: "id" };
  }

  for (const tag of model.tags ?? []) {
    const fromTag = extractFromString(tag, PARAM_REGEX);
    if (fromTag !== null) {
      return { paramsB: fromTag, paramsSource: "tag" };
    }
  }

  if (model.paramsSource === "config" && model.paramsB != null) {
    return { paramsB: model.paramsB, paramsSource: "config" };
  }

  const fromMillions = extractFromString(model.id, PARAM_M_REGEX);
  if (fromMillions !== null) {
    return { paramsB: fromMillions / 1000, paramsSource: "id" };
  }

  return { paramsB: null, paramsSource: "unknown" };
}

/**
 * Applies extraction to a full list, returning enriched copies (does not mutate input).
 * A size the provider already reported (e.g. Ollama's `parameter_size`) is kept:
 * overwriting it from the id would turn "llama3:latest" (70B) into "unknown"
 * and silently exempt it from the maxParamsB / vramGB hard filters.
 * A "config" count goes through extractParamsB, which ranks it below a name label.
 */
export function enrichWithParams(models: HFModel[]): HFModel[] {
  return models.map((model) => {
    if (model.paramsB != null && model.paramsSource !== undefined && model.paramsSource !== "unknown" && model.paramsSource !== "config") {
      return { ...model };
    }
    const { paramsB, paramsSource } = extractParamsB(model);
    return { ...model, paramsB, paramsSource };
  });
}
