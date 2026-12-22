import { describe, expect, it } from "vitest";
import {
  filterScenesByQuery,
  formatBeforeAfterLabels,
  formatDateRange,
  formatInteger,
  formatPercent,
  formatSeconds,
} from "./formatters";
import type { SceneItem } from "../types/studio";

describe("studio Turkish formatters and scene filtering", () => {
  it("formats percentages, integers, and undefined null metrics honestly", () => {
    expect(formatPercent(0.9042)).toBe("%90,42");
    expect(formatPercent(null)).toBe("Tanımsız");
    expect(formatPercent(Number.NaN)).toBe("Tanımsız");
    expect(formatInteger(145802)).toBe("145.802");
    expect(formatInteger(null)).toBe("Tanımsız");
    expect(formatSeconds(0.876)).toBe("0,88 sn");
  });

  it("never invents dates for LEVIR scenes and formats NAIP ISO dates cleanly", () => {
    expect(formatDateRange("2019-08-03", "2021-08-13")).toBe("03.08.2019 -> 13.08.2021");
    expect(formatDateRange(null, null)).toBeNull();

    const levirMock = {
      id: "val_56",
      t1_date: null,
      t2_date: null,
    } as SceneItem;
    expect(formatBeforeAfterLabels(levirMock)).toEqual({ before: "Önce", after: "Sonra" });
  });

  it("filters scenes case-insensitively with Turkish locale support", () => {
    const scenes = [
      {
        id: "irvine_great_park_construction",
        display_name_tr: "Irvine, Kaliforniya (Great Park)",
        scenario_tr: "Yeni yapılaşma, referans yok",
        city: "Irvine",
        state: "California",
      },
      {
        id: "denver_sun_valley_mixed",
        display_name_tr: "Denver, Colorado (Sun Valley)",
        scenario_tr: "Yapım ve kayıp birlikte",
        city: "Denver",
        state: "Colorado",
      },
    ] as SceneItem[];
    expect(filterScenesByQuery(scenes, "denver").map((s) => s.id)).toEqual(["denver_sun_valley_mixed"]);
    expect(filterScenesByQuery(scenes, "YAPIŞ").length).toBe(0);
    expect(filterScenesByQuery(scenes, "yapılaşma").map((s) => s.id)).toEqual([
      "irvine_great_park_construction",
    ]);
  });
});
