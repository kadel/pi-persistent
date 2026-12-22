import { closeSync, constants, fstatSync, lstatSync, openSync, readSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import type { Api, Model } from "@earendil-works/pi-ai";
import { CONFIG_DIR_NAME, getAgentDir, getPackageDir } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { Compile } from "typebox/compile";
import { isRecord, type GoalState } from "../types.ts";

export const PHYSICAL_ASTRA_ID = "gpt-6.3-astra";
export const VIRTUAL_ASTRA_ID = "gpt-6.3-astra-persistent";
export const ASTRA_PROVIDERS = ["openai", "openai-codex"] as const;

type ModelIdentity = Pick<Model<Api>, "api" | "provider" | "id">;

export function isOwnedVirtual(model?: ModelIdentity): boolean {
  return model?.api === "pi-virtual" && model.id === VIRTUAL_ASTRA_ID &&
    ASTRA_PROVIDERS.some(provider => provider === model.provider);
}

export type ModelLimits = Pick<Model<Api>, "contextWindow" | "maxTokens" | "input">;
const DEFAULT_ASTRA_LIMITS: ModelLimits = { contextWindow: 272000, maxTokens: 128000, input: ["text", "image"] };
const CUSTOM_MODEL_DEFAULTS: ModelLimits = { contextWindow: 128000, maxTokens: 16384, input: ["text"] };
const DEFAULT_COMPACTION_RESERVE_TOKENS = 16384;
const MAX_CONFIG_BYTES = 1 << 20;

// Pi 1.10 utils/json.js: match strings first so URLs, escapes and quoted commas survive.
export function stripJsonComments(input: string): string {
  return input.replace(/"(?:\\.|[^"\\])*"|\/\/[^\n]*/g, m => m[0] === '"' ? m : "")
    .replace(/"(?:\\.|[^"\\])*"|,(\s*[}\]])/g, (m, tail) => tail ?? (m[0] === '"' ? m : ""));
}

function configDir(dir = process.env.PI_CODING_AGENT_DIR || "~/.pi/agent"): string {
  if (dir === "~" || /^~[/\\]/.test(dir)) return join(homedir(), dir.slice(2));
  return dir.startsWith("file://") ? fileURLToPath(dir) : dir;
}

// Bound the actual read as well as the stat: a growing file cannot bypass the cap.
function readConfigText(file: string): string | undefined {
  const fd = openSync(file, constants.O_RDONLY | constants.O_NONBLOCK);
  try {
    const stat = fstatSync(fd);
    if (!stat.isFile() || stat.size > MAX_CONFIG_BYTES) return;
    const bytes = Buffer.alloc(stat.size + 1);
    if (readSync(fd, bytes) !== stat.size) return;
    return bytes.toString("utf8", 0, stat.size).replace(/^\uFEFF/, "");
  } finally {
    closeSync(fd);
  }
}

function statIfPresent(path: string) {
  try { return lstatSync(path); } catch (error) {
    if (isRecord(error) && error.code === "ENOENT") return undefined;
    throw error;
  }
}

function settingsRecord(path: string): Record<string, unknown> | undefined {
  const text = readConfigText(path);
  const parsed: unknown = text === undefined ? undefined : JSON.parse(text);
  return isRecord(parsed) ? parsed : undefined;
}

// Pi 1.10 exposes merged settings, but its warmer uses the loaded global value.
// Establish an unambiguous startup baseline. If settings (or the directory proving
// project settings are absent) changed since process startup, require a restart.
export function hostedCacheWarmingIsOff(cwd: string, effectiveSettings: unknown, startup: boolean): boolean {
  if (!isRecord(effectiveSettings) || effectiveSettings.cacheWarming !== "off") return false;
  try {
    const globalPath = join(getAgentDir(), "settings.json");
    const global = statIfPresent(globalPath);
    if (!global?.isFile() || (startup && global.ctimeMs >= performance.timeOrigin) ||
      settingsRecord(globalPath)?.cacheWarming !== "off") return false;
    const projectDir = join(cwd, CONFIG_DIR_NAME);
    const dir = statIfPresent(projectDir);
    if (dir && !dir.isDirectory()) return false;
    const projectPath = join(projectDir, "settings.json");
    const project = statIfPresent(projectPath);
    if (startup) {
      const container = dir ?? statIfPresent(cwd);
      if (!container || container.ctimeMs >= performance.timeOrigin ||
        (project && project.ctimeMs >= performance.timeOrigin)) return false;
    }
    if (!project) return true;
    const settings = project.isFile() && settingsRecord(projectPath);
    return !!settings && !Object.hasOwn(settings, "cacheWarming");
  } catch {
    return false;
  }
}

interface ProviderConfig {
  models?: (Partial<ModelLimits> & { id: string })[];
  modelOverrides?: Record<string, Partial<ModelLimits>>;
}
interface ModelsConfig { providers: Record<string, ProviderConfig> }

// Pi publishes its full ModelsConfigSchema, including the nested pi-ai schemas.
// Compile only that trusted asset, never a profile-supplied $schema location.
function compileModelsSchema() {
  const schema = readConfigText(join(getPackageDir(), "schemas", "models.schema.json"));
  if (!schema) return undefined;
  return Compile(Type.Unsafe<ModelsConfig>(JSON.parse(schema)));
}

let modelsValidator: ReturnType<typeof compileModelsSchema>;

function readModels(agentDir?: string): ModelsConfig | undefined {
  const json = readConfigText(join(configDir(agentDir), "models.json"));
  if (!json) return undefined;
  const parsed: unknown = JSON.parse(stripJsonComments(json));
  modelsValidator ??= compileModelsSchema();
  return modelsValidator?.Check(parsed) ? parsed : undefined;
}

function positive(n: unknown): n is number {
  return typeof n === "number" && Number.isFinite(n) && n > 0;
}

function validInput(input: unknown): input is ModelLimits["input"] {
  return Array.isArray(input) && input.every(item => item === "text" || item === "image");
}

export function validModelLimits(model: ModelLimits): boolean {
  return positive(model.contextWindow) && positive(model.maxTokens) && validInput(model.input);
}

function overlay(base: ModelLimits, fields: Partial<ModelLimits> = {}): ModelLimits {
  return {
    contextWindow: fields.contextWindow ?? base.contextWindow,
    maxTokens: fields.maxTokens ?? base.maxTokens,
    input: [...(fields.input ?? base.input)],
  };
}

function composeLimits(config: ProviderConfig | undefined, modelId: string): ModelLimits {
  let limits = DEFAULT_ASTRA_LIMITS;
  for (const entry of config?.models ?? []) {
    // Each matching definition replaces the whole chat model, not just specified fields.
    if (entry.id === modelId) limits = overlay(CUSTOM_MODEL_DEFAULTS, entry);
  }
  return overlay(limits, config?.modelOverrides?.[modelId]);
}

export function resolveVirtualModelLimits(provider: string, modelId: string, options?: { agentDir?: string }): ModelLimits {
  try {
    const models = readModels(options?.agentDir);
    return composeLimits(models?.providers[provider], modelId);
  } catch {
    // Missing, unreadable or malformed profile/schema. Never log file contents.
    return overlay(DEFAULT_ASTRA_LIMITS);
  }
}

interface CompactionSettings { enabled: boolean; reserveTokens: number }

function tokenSetting(n: unknown): n is number {
  return typeof n === "number" && Number.isSafeInteger(n) && n >= 0;
}

function reserve(entry: unknown): number | undefined {
  const n = isRecord(entry) && entry.reserveTokens;
  return tokenSetting(n) ? n : undefined;
}

export function resolveCompactionSettings(settings: unknown, model?: Pick<Model<Api>, "provider" | "id">): CompactionSettings {
  const config = isRecord(settings) && isRecord(settings.compaction) ? settings.compaction : {};
  // Pi selects the virtual model's own key, not the physical transport model.
  const override = model && isRecord(config.modelOverrides) && config.modelOverrides[`${model.provider}/${model.id}`];
  return {
    enabled: typeof config.enabled === "boolean" ? config.enabled : true,
    reserveTokens: reserve(override) ?? reserve(config) ?? DEFAULT_COMPACTION_RESERVE_TOKENS,
  };
}

export function resolveCustomFooterEnabled(settings: unknown): boolean {
  return !(isRecord(settings) && isRecord(settings.piPersistent) && settings.piPersistent.customFooter === false);
}

export function resolveAutoWaveThresholdTokens(contextWindow: number, compaction: CompactionSettings): number {
  const compactAt = contextWindow - compaction.reserveTokens;
  const threshold = compaction.enabled && compactAt > 0 ? compactAt * 0.85 : contextWindow * 0.75;
  return Math.max(1, Math.floor(threshold));
}

export interface OverrideMismatch {
  physicalKey: string;
  virtualKey: string;
  physicalReserveTokens: number;
  virtualReserveTokens: number;
}

export interface EffectiveThresholds {
  tokensUsed: number | null;
  usageContextWindow: number | null;
  modelContextWindow: number | null;
  effectiveContextWindow: number | null;
  windowSource: "confirmed" | "observed-virtual" | "catalog-virtual";
  windowDiverged: boolean;
  compactEnabled: boolean;
  reserveTokens: number;
  compactStatus: "invalid" | "off" | "unknown" | "always" | "ready";
  compactThresholdTokens: number | null;
  waveMode: "manual" | "auto" | "fixed";
  wavePct: number | null;
  waveThresholdTokens: number | null;
  overrideMismatch: OverrideMismatch | null;
}

type SelectedModel = ModelIdentity & { contextWindow?: number };
type WindowOptions = { resolvedPhysicalWindow?: number | null; hasObservedRoute?: boolean };
type WaveGoal = Pick<GoalState, "wavesDisabled" | "waveContextPct">;

function windowInfo(model: SelectedModel | undefined, usageWindow: number | undefined, options: WindowOptions) {
  const usageContextWindow = positive(usageWindow) ? usageWindow : null;
  const modelContextWindow = positive(model?.contextWindow) ? model.contextWindow : null;
  let effectiveContextWindow = modelContextWindow ?? usageContextWindow;
  let windowSource: EffectiveThresholds["windowSource"] = "confirmed";
  if (isOwnedVirtual(model)) {
    if (positive(options.resolvedPhysicalWindow)) effectiveContextWindow = options.resolvedPhysicalWindow;
  } else if (model?.api === "pi-virtual") {
    // Before the first response Pi also reports the catalog window as usage.
    const observed = usageContextWindow !== null && (options.hasObservedRoute === true ||
      (modelContextWindow !== null && usageContextWindow !== modelContextWindow));
    windowSource = observed ? "observed-virtual" : "catalog-virtual";
    if (observed) effectiveContextWindow = usageContextWindow;
  }
  const windowDiverged = usageContextWindow !== null && usageContextWindow !== effectiveContextWindow;
  return { usageContextWindow, modelContextWindow, effectiveContextWindow, windowSource, windowDiverged };
}

function validTokenSettings(entry: unknown): boolean {
  return entry === undefined || (isRecord(entry) && [entry.reserveTokens, entry.keepRecentTokens]
    .every(n => n === undefined || tokenSetting(n)));
}

function mismatch(model: ModelIdentity | undefined, overrides: Record<string, unknown>, virtualReserveTokens: number): OverrideMismatch | null {
  if (!model || !isOwnedVirtual(model)) return null;
  const physicalKey = `${model.provider}/${PHYSICAL_ASTRA_ID}`;
  const physicalReserveTokens = reserve(overrides[physicalKey]);
  if (physicalReserveTokens === undefined || physicalReserveTokens === virtualReserveTokens) return null;
  return { physicalKey, virtualKey: `${model.provider}/${model.id}`, physicalReserveTokens, virtualReserveTokens };
}

function compactInfo(settings: unknown, model: SelectedModel | undefined, window: number | null, compaction: CompactionSettings) {
  const config = isRecord(settings) && isRecord(settings.compaction) ? settings.compaction : {};
  const overrides = isRecord(config.modelOverrides) ? config.modelOverrides : {};
  const selected = model && overrides[`${model.provider}/${model.id}`];
  const { enabled: compactEnabled, reserveTokens } = compaction;
  const valid = validTokenSettings(config) && validTokenSettings(selected);
  const compactThresholdTokens = valid && compactEnabled && window !== null ? window - reserveTokens : null;
  const compactStatus: EffectiveThresholds["compactStatus"] = !valid ? "invalid" : !compactEnabled ? "off" :
    compactThresholdTokens === null ? "unknown" : compactThresholdTokens < 0 ? "always" : "ready";
  return { compactEnabled, reserveTokens, compactStatus, compactThresholdTokens,
    overrideMismatch: mismatch(model, overrides, reserveTokens) };
}

// The live comparator divides before multiplying. Its first true integer can
// differ from ceil(window * pct / 100), even for a 1M window at 29%.
function fixedBoundary(window: number, pct: number): number | null {
  if (!Number.isSafeInteger(window)) return null;
  const due = (tokens: number) => tokens / window * 100 >= pct;
  let t = Math.max(1, Math.min(window, Math.ceil(window * pct / 100)));
  let low = 1, high = window;
  while (low <= high) {
    if (!due(t)) low = t + 1;
    else if (t === 1 || !due(t - 1)) return t;
    else high = t - 1;
    const next = low + Math.floor((high - low) / 2);
    if (next === t) break;
    t = next;
  }
  return null;
}

function waveInfo(goal: WaveGoal | null | undefined, window: number | null, compaction: CompactionSettings) {
  const wavePct = typeof goal?.waveContextPct === "number" ? goal.waveContextPct : null;
  const waveMode: EffectiveThresholds["waveMode"] = !goal || goal.wavesDisabled ? "manual" : wavePct === null ? "auto" : "fixed";
  const waveThresholdTokens = waveMode === "manual" || window === null ? null : wavePct === null
    ? resolveAutoWaveThresholdTokens(window, compaction) : fixedBoundary(window, wavePct);
  return { wavePct, waveMode, waveThresholdTokens };
}

export function resolveEffectiveThresholds(
  settings: unknown, model?: SelectedModel, usage?: { tokens?: number | null; contextWindow?: number },
  goal?: WaveGoal | null, options: WindowOptions = {},
): EffectiveThresholds {
  const tokens = usage?.tokens;
  const windows = windowInfo(model, usage?.contextWindow, options);
  const compaction = resolveCompactionSettings(settings, model);
  return {
    tokensUsed: typeof tokens === "number" && Number.isFinite(tokens) && tokens >= 0 ? tokens : null,
    ...windows, ...compactInfo(settings, model, windows.effectiveContextWindow, compaction),
    ...waveInfo(goal, windows.effectiveContextWindow, compaction),
  };
}
