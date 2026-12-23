import type { BenchmarkResponse, InputDirection, PredictResponse, SceneItem } from "../types/studio";

export function formatPercent(ratio: number | null | undefined, digits = 2): string {
  if (ratio === null || ratio === undefined || !Number.isFinite(ratio)) {
    return "Tanımsız";
  }
  return `%${(ratio * 100).toLocaleString("tr-TR", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })}`;
}

export function formatInteger(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "Tanımsız";
  }
  return Math.round(value).toLocaleString("tr-TR");
}

export function formatSeconds(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) {
    return "Tanımsız";
  }
  return `${seconds.toLocaleString("tr-TR", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })} sn`;
}

export function formatDateRange(t1Date: string | null, t2Date: string | null): string | null {
  if (t1Date && t2Date) {
    return `${formatIsoDateTr(t1Date)} -> ${formatIsoDateTr(t2Date)}`;
  }
  return null;
}

export function formatOrderedDateSummary(
  t1Date: string | null,
  t2Date: string | null,
  direction: InputDirection,
): string {
  if (t1Date && t2Date) {
    return direction === "reverse"
      ? `${formatIsoDateTr(t2Date)} → ${formatIsoDateTr(t1Date)}`
      : `${formatIsoDateTr(t1Date)} → ${formatIsoDateTr(t2Date)}`;
  }
  return direction === "reverse" ? "T2 → T1" : "Önce / Sonra";
}

export function formatIsoDateTr(iso: string): string {
  const parts = iso.split("-");
  if (parts.length === 3 && parts[0].length === 4) {
    return `${parts[2]}.${parts[1]}.${parts[0]}`;
  }
  return iso;
}

export function formatBeforeAfterLabels(scene: SceneItem | null): { before: string; after: string } {
  if (!scene) return { before: "Önce", after: "Sonra" };
  return {
    before: scene.t1_date ? `Önce · ${formatIsoDateTr(scene.t1_date)}` : "Önce",
    after: scene.t2_date ? `Sonra · ${formatIsoDateTr(scene.t2_date)}` : "Sonra",
  };
}

export function isBenchmarkModelAligned(
  benchmark: BenchmarkResponse | null,
  result: PredictResponse | null,
): boolean {
  if (!benchmark || !result) return true;
  return benchmark.active_model.checkpoint_file === result.model.checkpoint_file;
}

export function filterScenesByQuery(scenes: readonly SceneItem[], query: string): SceneItem[] {
  const clean = query.trim().toLocaleLowerCase("tr-TR");
  if (!clean) return [...scenes];
  return scenes.filter((scene) => {
    const haystack = [
      scene.display_name_tr,
      scene.id,
      scene.scenario_tr,
      scene.city ?? "",
      scene.state ?? "",
      scene.category_tr ?? "",
    ]
      .join(" ")
      .toLocaleLowerCase("tr-TR");
    return haystack.includes(clean);
  });
}
