import { describe, expect, it } from "vitest";
import { parseFilenameFromDisposition } from "../api/studioClient";
import type { CompareMethodItem, SceneItem } from "../types/studio";
import { formatOrderedDateSummary, formatPercent } from "./formatters";
import {
  DEFAULT_CATALOG_GROUP,
  DEFAULT_LEVIR_SUBGROUP,
  getSceneCardSubtitle,
  isLevirGroup,
  isResultValidForSceneAndDirection,
  orderCompareMethods,
  resolveCompareLayerMode,
  resolveGroupForTopMode,
  resolvePredictionReveal,
  resolvePrimaryMetricKind,
  resolveSceneAfterCatalogLoad,
  shouldAcceptPredictResponse,
  toggleInputDirection,
  topModeForGroup,
} from "./studioState";

describe("studio state rules (reveal, catalog groups, and metric priority)", () => {
  it("opens a new prediction in centered swipe mode once and ignores repeats for the same result", () => {
    const first = resolvePredictionReveal("res_1", null);
    expect(first).toEqual({
      viewMode: "swipe",
      activeLayer: "prediction",
      shouldCenterDivider: true,
      centeredSplit: 0.5,
    });

    // Same result_id on opacity/theme/panel/view changes must NOT re-center or force swipe.
    expect(resolvePredictionReveal("res_1", "res_1")).toBeNull();
    expect(resolvePredictionReveal(null, "res_1")).toBeNull();

    // A brand-new prediction result centers once again.
    const second = resolvePredictionReveal("res_2", "res_1");
    expect(second?.viewMode).toBe("swipe");
    expect(second?.centeredSplit).toBe(0.5);
  });

  it("defaults to external_all, defaults LEVIR-CD to levir_val, and remembers last LEVIR split", () => {
    expect(DEFAULT_CATALOG_GROUP).toBe("external_all");
    expect(DEFAULT_LEVIR_SUBGROUP).toBe("levir_val");
    expect(topModeForGroup("external_all")).toBe("external");
    expect(topModeForGroup("levir_val")).toBe("levir");
    expect(isLevirGroup("levir_test")).toBe(true);
    expect(isLevirGroup("external_all")).toBe(false);

    // First LEVIR visit defaults to levir_val (never levir_test automatically).
    expect(resolveGroupForTopMode("levir", DEFAULT_LEVIR_SUBGROUP)).toBe("levir_val");
    // Session memory returns to last selected LEVIR split (e.g. levir_train or levir_test).
    expect(resolveGroupForTopMode("external", "levir_train")).toBe("external_all");
    expect(resolveGroupForTopMode("levir", "levir_train")).toBe("levir_train");
    expect(resolveGroupForTopMode("levir", "levir_test")).toBe("levir_test");
  });

  it("prioritizes Sahne F1 for LEVIR-CD valid references and İşaretlenen alan for external or invalid refs", () => {
    const validRef = {
      available: true,
      full_coverage: true,
      scoring_state: "has_change" as const,
      error_tr: null,
    };
    const noChangeRef = {
      available: true,
      full_coverage: true,
      scoring_state: "no_change" as const,
      error_tr: null,
    };

    expect(resolvePrimaryMetricKind({ group: "levir_train" }, validRef)).toBe("scene_f1");
    expect(resolvePrimaryMetricKind({ group: "levir_val" }, validRef)).toBe("scene_f1");
    expect(resolvePrimaryMetricKind({ group: "levir_test" }, noChangeRef)).toBe("scene_f1");

    // External scenes keep changed_area as primary metric even with full manual reference.
    expect(resolvePrimaryMetricKind({ group: "external_all" }, validRef)).toBe("changed_area");
    expect(resolvePrimaryMetricKind({ group: "featured" }, validRef)).toBe("changed_area");

    // Missing, partial, all-excluded, or errored refs fall back to changed_area.
    expect(
      resolvePrimaryMetricKind({ group: "levir_val" }, { ...validRef, available: false }),
    ).toBe("changed_area");
    expect(
      resolvePrimaryMetricKind(
        { group: "levir_val" },
        { ...validRef, full_coverage: false, scoring_state: "partial_or_unknown" },
      ),
    ).toBe("changed_area");
    expect(
      resolvePrimaryMetricKind(
        { group: "levir_val" },
        { ...validRef, scoring_state: "all_excluded" },
      ),
    ).toBe("changed_area");

    // Valid zero F1 stays %0,00 while undefined null F1 renders Tanımsız.
    expect(formatPercent(0)).toBe("%0,00");
    expect(formatPercent(null)).toBe("Tanımsız");
  });

  it("preserves the currently open scene when switching catalog categories", () => {
    const denver = {
      id: "denver_sun_valley_mixed",
      group: "external_all",
      display_name_tr: "Denver, Colorado (Sun Valley)",
      scenario_tr: "Yapım ve kayıp birlikte",
      ready: true,
    } as SceneItem;
    const irvine = {
      id: "irvine_great_park_construction",
      group: "external_all",
      display_name_tr: "Irvine, Kaliforniya (Great Park)",
      scenario_tr: "Yeni yapılaşma, referans yok",
      ready: true,
    } as SceneItem;
    const val56 = {
      id: "val_56",
      group: "levir_val",
      display_name_tr: "LEVIR-CD val_56",
      scenario_tr: "Temiz doğrulama örneği",
      ready: true,
    } as SceneItem;
    const train1 = {
      id: "train_1",
      group: "levir_train",
      display_name_tr: "LEVIR-CD train_1",
      scenario_tr: "LEVIR-CD eğitim sahnesi",
      ready: true,
    } as SceneItem;

    // Initial boot picks first ready scene.
    expect(resolveSceneAfterCatalogLoad(null, [irvine, denver])?.id).toBe(
      "irvine_great_park_construction",
    );

    // Switching from external (Denver open) to LEVIR-CD val or train MUST keep Denver active!
    expect(resolveSceneAfterCatalogLoad(denver, [val56])?.id).toBe("denver_sun_valley_mixed");
    expect(resolveSceneAfterCatalogLoad(denver, [train1])?.id).toBe("denver_sun_valley_mixed");
    expect(resolveSceneAfterCatalogLoad(denver, [])?.id).toBe("denver_sun_valley_mixed");

    // Switching from LEVIR val (val_56 open) to external keeps val_56 active!
    expect(resolveSceneAfterCatalogLoad(val56, [irvine, denver])?.id).toBe("val_56");
  });

  it("strips repetitive LEVIR split subtitles while keeping external descriptions and notable notes", () => {
    expect(getSceneCardSubtitle({ group: "levir_val", scenario_tr: "LEVIR-CD doğrulama sahnesi" })).toBeNull();
    expect(getSceneCardSubtitle({ group: "levir_train", scenario_tr: "LEVIR-CD eğitim sahnesi" })).toBeNull();
    expect(getSceneCardSubtitle({ group: "levir_test", scenario_tr: "LEVIR-CD test sahnesi" })).toBeNull();
    expect(getSceneCardSubtitle({ group: "levir_val", scenario_tr: "Temiz doğrulama örneği" })).toBe(
      "Temiz doğrulama örneği",
    );
    expect(
      getSceneCardSubtitle({ group: "external_all", scenario_tr: "Yapım ve kayıp birlikte" }),
    ).toBe("Yapım ve kayıp birlikte");
  });

  it("enforces scene + direction + request token matching and date order formatting", () => {
    expect(toggleInputDirection("forward")).toBe("reverse");
    expect(toggleInputDirection("reverse")).toBe("forward");

    expect(
      isResultValidForSceneAndDirection({ scene_id: "denver", direction: "forward" }, "denver", "forward"),
    ).toBe(true);
    expect(
      isResultValidForSceneAndDirection({ scene_id: "denver", direction: "forward" }, "denver", "reverse"),
    ).toBe(false);
    expect(
      isResultValidForSceneAndDirection({ scene_id: "denver", direction: "reverse" }, "val_56", "reverse"),
    ).toBe(false);

    // Rapid double toggle: stale response with old token or mismatched direction is rejected.
    expect(
      shouldAcceptPredictResponse({
        token: 1,
        currentToken: 2,
        targetSceneId: "denver",
        currentSceneId: "denver",
        targetDirection: "reverse",
        currentDirection: "forward",
      }),
    ).toBe(false);
    expect(
      shouldAcceptPredictResponse({
        token: 3,
        currentToken: 3,
        targetSceneId: "denver",
        currentSceneId: "denver",
        targetDirection: "reverse",
        currentDirection: "reverse",
      }),
    ).toBe(true);

    expect(formatOrderedDateSummary("2019-08-03", "2021-08-13", "forward")).toBe(
      "03.08.2019 → 13.08.2021",
    );
    expect(formatOrderedDateSummary("2019-08-03", "2021-08-13", "reverse")).toBe(
      "13.08.2021 → 03.08.2019",
    );
    expect(formatOrderedDateSummary(null, null, "forward")).toBe("Önce / Sonra");
    expect(formatOrderedDateSummary(null, null, "reverse")).toBe("T2 → T1");
  });

  it("orders comparison methods strictly by ID, handles missing Siamese, and parses PNG filenames", () => {
    const scrambled = [
      { id: "tinycd", name: "TinyCD", status: "ready" },
      { id: "pixel_diff", name: "Piksel Farkı", status: "ready" },
      { id: "siamese_unet", name: "Siamese U-Net", status: "missing", unavailable_reason: "Ağırlık yok" },
    ] as CompareMethodItem[];
    expect(orderCompareMethods(scrambled).map((m) => m.id)).toEqual([
      "pixel_diff",
      "siamese_unet",
      "tinycd",
    ]);
    expect(resolveCompareLayerMode("error", true)).toBe("error");
    expect(resolveCompareLayerMode("error", false)).toBe("prediction");
    expect(
      parseFilenameFromDisposition('attachment; filename="denver_t2-t1_olasilik.png"', "fallback.png"),
    ).toBe("denver_t2-t1_olasilik.png");
    expect(parseFilenameFromDisposition(null, "fallback.png")).toBe("fallback.png");
  });
});
