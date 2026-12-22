export type ThemeMode = "dark" | "light";

export const DEFAULT_THEME: ThemeMode = "dark";
export const THEME_STORAGE_KEY = "bcd-studio-theme";

/** Open inspector by default on MacBook 1280px+ screens so results never vanish under 1400px. */
export const RIGHT_PANEL_AUTO_OPEN_MIN_WIDTH = 1200;

export const GRAPHITE_PALETTE = {
  canvas: "#111113",
  topbar: "#171719",
  sidebar: "#19191C",
  inspector: "#1E1E22",
  selected: "#28282E",
  textPrimary: "#F3F3F5",
  textSecondary: "#A0A0A9",
  border: "#303036",
  primaryButton: "#EEEEEE",
} as const;

export const PAPER_PALETTE = {
  canvas: "#E7E6E2",
  topbar: "#F5F4F0",
  sidebar: "#FFFFFF",
  inspector: "#FFFFFF",
  selected: "#EAE9E5",
  textPrimary: "#222220",
  textSecondary: "#656561",
  border: "#DEDED9",
  primaryButton: "#242422",
} as const;

export const SEMANTIC_COLORS = {
  prediction: "#38BDF8",
  tp: "#22C55E",
  fn: "#A855F7",
  fp: "#F97316",
  excluded: "#F59E0B",
  refLost: "#EF4444",
  refNew: "#06B6D4",
} as const;

/** Exact 11-stop sample of matplotlib's inferno colormap used by probability_rgba_overlay. */
export const INFERNO_GRADIENT_STOPS = [
  "#000004",
  "#160b39",
  "#420a68",
  "#6a176e",
  "#932667",
  "#bc3754",
  "#dd513a",
  "#f37819",
  "#fca50a",
  "#f6d746",
  "#fcffa4",
] as const;

export function shouldOpenInspectorByDefault(viewportWidth: number): boolean {
  return viewportWidth >= RIGHT_PANEL_AUTO_OPEN_MIN_WIDTH;
}

export function readStoredTheme(storage?: Pick<Storage, "getItem"> | null): ThemeMode {
  try {
    const raw = storage?.getItem(THEME_STORAGE_KEY);
    if (raw === "light" || raw === "dark") {
      return raw;
    }
  } catch {
    // Ignore restricted storage access and fall back to Graphite default.
  }
  return DEFAULT_THEME;
}

export function writeStoredTheme(
  theme: ThemeMode,
  storage?: Pick<Storage, "setItem"> | null,
): void {
  try {
    storage?.setItem(THEME_STORAGE_KEY, theme);
  } catch {
    // Theme still applies in memory even if storage is unavailable.
  }
}

export function applyDocumentTheme(theme: ThemeMode, doc: Document): void {
  doc.documentElement.dataset.theme = theme;
  const meta = doc.querySelector('meta[name="color-scheme"]');
  if (meta) {
    meta.setAttribute("content", theme);
  }
}
