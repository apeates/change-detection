export type ThemeMode = "dark" | "light";

export const DEFAULT_THEME: ThemeMode = "dark";

export const RIGHT_PANEL_AUTO_OPEN_MIN_WIDTH = 1400;

export const SEMANTIC_COLORS = {
  prediction: "#38BDF8",
  tp: "#22C55E",
  fn: "#A855F7",
  fp: "#F97316",
} as const;

export const OFFICIAL_LEVIR_TEST_BENCHMARK = [
  { method: "Piksel Farkı", rule: "Eşik 30", f1Percent: 10.22 },
  { method: "Siamese U-Net", rule: "Logit > 0", f1Percent: 77.64 },
  { method: "TinyCD", rule: "p > 0,5", f1Percent: 90.47 },
] as const;

export function shouldOpenInspectorByDefault(viewportWidth: number): boolean {
  return viewportWidth >= RIGHT_PANEL_AUTO_OPEN_MIN_WIDTH;
}
