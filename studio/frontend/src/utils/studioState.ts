import type {
  CompareLayerMode,
  CompareMethodId,
  CompareMethodItem,
  CompareResponse,
  InputDirection,
  LayerKey,
  PredictResponse,
  ResultReferenceInfo,
  SceneGroupId,
  SceneItem,
  ViewMode,
} from "../types/studio";
import { formatInteger, formatPercent } from "./formatters";
import { DEFAULT_SPLIT } from "./swipeCamera";

export const COMPARE_METHOD_ORDER: readonly CompareMethodId[] = [
  "pixel_diff",
  "siamese_unet",
  "tinycd",
];

export type TopCatalogMode = "external" | "levir";
export type LevirSubGroup = "levir_train" | "levir_val" | "levir_test";
export type PrimaryMetricKind = "scene_f1" | "changed_area";

export const DEFAULT_CATALOG_GROUP: SceneGroupId = "external_all";
export const DEFAULT_LEVIR_SUBGROUP: LevirSubGroup = "levir_val";

const REDUNDANT_LEVIR_SUBTITLES = new Set([
  "LEVIR-CD eğitim sahnesi",
  "LEVIR-CD doğrulama sahnesi",
  "LEVIR-CD test sahnesi",
]);

export function isLevirGroup(group: SceneGroupId | null | undefined): group is LevirSubGroup {
  return group === "levir_train" || group === "levir_val" || group === "levir_test";
}

export function topModeForGroup(group: SceneGroupId): TopCatalogMode {
  return isLevirGroup(group) ? "levir" : "external";
}

/**
 * Return the visible subtitle for a scene card in the left sidebar.
 * Strips repetitive generic LEVIR split labels while preserving meaningful external
 * descriptions and notable LEVIR validation notes.
 */
export function getSceneCardSubtitle(scene: Pick<SceneItem, "group" | "scenario_tr">): string | null {
  const text = (scene.scenario_tr || "").trim();
  if (!text) return null;
  if (isLevirGroup(scene.group) && REDUNDANT_LEVIR_SUBTITLES.has(text)) {
    return null;
  }
  return text;
}

/**
 * Resolve which scene should remain active after loading a catalog group.
 * - On initial boot (currentScene === null): pick the first ready scene.
 * - When switching categories with an open scene: keep the open scene untouched
 *   (updating its object reference only if the exact same ID exists in the new list).
 */
export function resolveSceneAfterCatalogLoad(
  currentScene: SceneItem | null,
  loadedScenes: readonly SceneItem[],
): SceneItem | null {
  if (!currentScene) {
    return loadedScenes.find((s) => s.ready) ?? loadedScenes[0] ?? null;
  }
  const sameInList = loadedScenes.find((s) => s.id === currentScene.id);
  return sameInList ?? currentScene;
}

/**
 * Determine the next active SceneGroupId when switching between top-level catalog modes
 * ("Tüm dış" vs "LEVIR-CD"), remembering the last selected LEVIR split in session.
 */
export function resolveGroupForTopMode(
  targetMode: TopCatalogMode,
  lastLevirSubGroup: LevirSubGroup,
): SceneGroupId {
  if (targetMode === "external") {
    return "external_all";
  }
  return lastLevirSubGroup;
}

/**
 * Decide which metric takes primary hero placement in InspectorPanel:
 * - LEVIR-CD train/val/test with a valid full-frame reference: "scene_f1"
 * - External scenes (with or without reference) or missing/partial/all-excluded refs: "changed_area"
 */
export function resolvePrimaryMetricKind(
  scene: Pick<SceneItem, "group"> | null,
  reference: Pick<
    ResultReferenceInfo,
    "available" | "full_coverage" | "scoring_state" | "error_tr"
  > | null,
): PrimaryMetricKind {
  if (
    scene &&
    isLevirGroup(scene.group) &&
    reference &&
    reference.available &&
    reference.full_coverage &&
    !reference.error_tr &&
    (reference.scoring_state === "has_change" || reference.scoring_state === "no_change")
  ) {
    return "scene_f1";
  }
  return "changed_area";
}

export interface PredictionRevealResult {
  viewMode: ViewMode;
  activeLayer: LayerKey;
  shouldCenterDivider: boolean;
  centeredSplit: number;
}

/**
 * Resolve one-shot reveal behavior when a prediction result arrives.
 * Always opens in Swipe + Prediction with centered divider ONCE per new result_id,
 * without touching camera zoom or pan focus.
 */
export function toggleInputDirection(current: InputDirection): InputDirection {
  return current === "forward" ? "reverse" : "forward";
}

export function isResultValidForSceneAndDirection(
  result: Pick<PredictResponse, "scene_id" | "direction"> | null,
  sceneId: string | null,
  direction: InputDirection,
): boolean {
  if (!result || !sceneId) return false;
  return result.scene_id === sceneId && (result.direction ?? "forward") === direction;
}

export function shouldAcceptPredictResponse(params: {
  token: number;
  currentToken: number;
  targetSceneId: string;
  currentSceneId: string | null;
  targetDirection: InputDirection;
  currentDirection: InputDirection;
}): boolean {
  return (
    params.token === params.currentToken &&
    params.targetSceneId === params.currentSceneId &&
    params.targetDirection === params.currentDirection
  );
}

/**
 * Order comparison methods strictly by stable API method ID (left to right:
 * Piksel Farkı | Siamese U-Net | TinyCD) without relying on response index order.
 */
export function orderCompareMethods(
  methods: readonly CompareMethodItem[],
): CompareMethodItem[] {
  const byId = new Map<string, CompareMethodItem>();
  for (const m of methods) {
    byId.set(m.id, m);
  }
  const ordered: CompareMethodItem[] = [];
  for (const id of COMPARE_METHOD_ORDER) {
    const found = byId.get(id);
    if (found) ordered.push(found);
  }
  return ordered;
}

export function resolveCompareLayerMode(
  requested: CompareLayerMode,
  hasValidReference: boolean,
): CompareLayerMode {
  if (requested === "error" && hasValidReference) {
    return "error";
  }
  return "prediction";
}

export type EscapeAction = "close_download_menu" | "exit_compare" | "none";

export function resolveEscapeAction(state: {
  downloadMenuOpen: boolean;
  compareMode: boolean;
}): EscapeAction {
  if (state.downloadMenuOpen) return "close_download_menu";
  if (state.compareMode) return "exit_compare";
  return "none";
}

export function canReuseCompareCache(
  cached: Pick<CompareResponse, "result_id"> | null,
  activeResultId: string | null,
): boolean {
  return Boolean(cached && activeResultId && cached.result_id === activeResultId);
}

export function shouldAcceptCompareResponse(params: {
  token: number;
  currentToken: number;
  compareModeOpen: boolean;
  targetResultId: string;
  currentResultId: string | null;
}): boolean {
  return (
    params.compareModeOpen &&
    params.token === params.currentToken &&
    params.targetResultId === params.currentResultId
  );
}

export function shouldHandleDownloadError(params: {
  aborted: boolean;
  targetResultId: string;
  currentResultId: string | null;
}): boolean {
  return !params.aborted && params.currentResultId === params.targetResultId;
}

export interface CompareColumnMetric {
  label: string;
  value: string;
  subtext: string | null;
}

export function resolveCompareMethodMetric(
  method: Pick<CompareMethodItem, "status" | "summary" | "scoring_state" | "counts" | "metrics">,
  reference: Pick<ResultReferenceInfo, "available" | "full_coverage" | "error_tr"> | null,
): CompareColumnMetric | null {
  if (method.status !== "ready") {
    return null;
  }

  const validRef = Boolean(reference && reference.available && !reference.error_tr);
  if (validRef && reference?.full_coverage) {
    if (method.scoring_state === "has_change") {
      return {
        label: "Sahne F1",
        value: formatPercent(method.metrics?.F1 ?? null),
        subtext:
          method.summary != null
            ? `Alan ${formatPercent(method.summary.changed_ratio)}`
            : null,
      };
    }
    if (method.scoring_state === "no_change") {
      return {
        label: "Sahne F1",
        value: formatPercent(method.metrics?.F1 ?? null),
        subtext:
          method.counts?.fp != null
            ? `Yanlış alarm ${formatInteger(method.counts.fp)} px`
            : null,
      };
    }
  }

  if (validRef && method.scoring_state === "partial_or_unknown") {
    return {
      label: "Recall",
      value: formatPercent(method.metrics?.Recall ?? null),
      subtext:
        method.summary != null
          ? `Alan ${formatPercent(method.summary.changed_ratio)}`
          : null,
    };
  }

  if (validRef && method.scoring_state === "all_excluded") {
    return {
      label: "Değerlendirme",
      value: "Hariç tutuldu",
      subtext:
        method.summary != null
          ? `Alan ${formatPercent(method.summary.changed_ratio)}`
          : null,
    };
  }

  return {
    label: "İşaretlenen alan",
    value: formatPercent(method.summary?.changed_ratio ?? null),
    subtext:
      method.summary != null
        ? `${formatInteger(method.summary.changed_pixels)} px`
        : null,
  };
}

export function resolvePredictionReveal(
  resultId: string | null,
  lastCenteredResultId: string | null,
): PredictionRevealResult | null {
  if (!resultId || resultId === lastCenteredResultId) {
    return null;
  }
  return {
    viewMode: "swipe",
    activeLayer: "prediction",
    shouldCenterDivider: true,
    centeredSplit: DEFAULT_SPLIT,
  };
}
