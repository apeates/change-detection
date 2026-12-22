import {
  ArrowsIn,
  ArrowsOut,
  Moon,
  SidebarSimple,
  SlidersHorizontal,
  Stack,
  Sun,
} from "@phosphor-icons/react";
import type { ThemeMode } from "../designSystem";

interface TopBarProps {
  theme: ThemeMode;
  onToggleTheme: () => void;
  sidebarOpen: boolean;
  onToggleSidebar: () => void;
  inspectorOpen: boolean;
  onToggleInspector: () => void;
  hasReadyResult: boolean;
  isFullscreen: boolean;
  onToggleFullscreen: () => void;
}

export function TopBar({
  theme,
  onToggleTheme,
  sidebarOpen,
  onToggleSidebar,
  inspectorOpen,
  onToggleInspector,
  hasReadyResult,
  isFullscreen,
  onToggleFullscreen,
}: TopBarProps) {
  const nextThemeLabel = theme === "dark" ? "Açık temaya geç (Paper)" : "Koyu temaya geç (Graphite)";

  return (
    <header className="topbar">
      <div className="topbar-left">
        <button
          type="button"
          className="icon-btn"
          aria-label={sidebarOpen ? "Sahne listesini kapat" : "Sahne listesini aç"}
          aria-pressed={sidebarOpen}
          title={sidebarOpen ? "Sahne listesini kapat" : "Sahne listesini aç"}
          onClick={onToggleSidebar}
        >
          <SidebarSimple size={19} weight={sidebarOpen ? "duotone" : "regular"} aria-hidden="true" />
        </button>

        <div className="brand-mark">
          <span className="brand-icon" aria-hidden="true">
            <Stack size={19} weight="duotone" />
          </span>
          <span lang="en">Building Change Detection</span>
        </div>
      </div>

      <div className="topbar-right">
        <button
          type="button"
          className="icon-btn"
          aria-label={nextThemeLabel}
          title={nextThemeLabel}
          onClick={onToggleTheme}
        >
          {theme === "dark" ? (
            <Sun size={19} weight="regular" aria-hidden="true" />
          ) : (
            <Moon size={19} weight="regular" aria-hidden="true" />
          )}
        </button>

        <button
          type="button"
          className="icon-btn"
          aria-label={inspectorOpen ? "Katmanlar ve sonuçlar panelini kapat" : "Katmanlar ve sonuçlar panelini aç"}
          aria-pressed={inspectorOpen}
          title={inspectorOpen ? "Katmanlar ve sonuçlar panelini kapat" : "Katmanlar ve sonuçlar panelini aç"}
          onClick={onToggleInspector}
        >
          <SlidersHorizontal size={19} weight={inspectorOpen ? "duotone" : "regular"} aria-hidden="true" />
          {hasReadyResult && !inspectorOpen && <span className="icon-btn-dot" aria-hidden="true" />}
        </button>

        <button
          type="button"
          className="icon-btn"
          aria-label={isFullscreen ? "Tam ekrandan çık" : "Tam ekran"}
          aria-pressed={isFullscreen}
          title={isFullscreen ? "Tam ekrandan çık" : "Tam ekran"}
          onClick={onToggleFullscreen}
        >
          {isFullscreen ? (
            <ArrowsIn size={19} weight="regular" aria-hidden="true" />
          ) : (
            <ArrowsOut size={19} weight="regular" aria-hidden="true" />
          )}
        </button>
      </div>
    </header>
  );
}
