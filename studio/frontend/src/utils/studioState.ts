import type { LayerKey, ResultReferenceInfo, SceneGroupId, SceneItem, ViewMode } from "../types/studio";
import { DEFAULT_SPLIT } from "./swipeCamera";

export type TopCatalogMode = "external" | "levir";
export type LevirSubGroup = "levir_train" | "levir_val" | "levir_test";
export type PrimaryMetricKind = "scene_f1" | "changed_area";

export const DEFAULT_CATALOG_GROUP: SceneGroupId = "external_all";
export const DEFAULT_LEVIR_SUBGROUP: LevirSubGroup = "levir_val";

export function isLevirGroup(group: SceneGroupId | null | undefined): group is LevirSubGroup {
  return group === "levir_train" || group === "levir_val" || group === "levir_test";
}

export function topModeForGroup(group: SceneGroupId): TopCatalogMode {
  return isLevirGroup(group) ? "levir" : "external";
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
