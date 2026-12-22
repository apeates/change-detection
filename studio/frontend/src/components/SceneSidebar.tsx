import { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowCounterClockwise,
  Check,
  GlobeHemisphereWest,
  GraduationCap,
  MagnifyingGlass,
  Play,
  Shuffle,
  SidebarSimple,
  Stack,
  X,
} from "@phosphor-icons/react";
import { sceneImageUrl } from "../api/studioClient";
import type { SceneGroupId, SceneItem, ScenesResponse } from "../types/studio";
import {
  filterScenesByQuery,
  formatDateRange,
  formatSeconds,
} from "../utils/formatters";
import {
  topModeForGroup,
  type LevirSubGroup,
  type TopCatalogMode,
} from "../utils/studioState";
import { pickRandomOther } from "../utils/swipeCamera";

const PAGE_CHUNK = 40;

const LEVIR_TABS: Array<{ id: LevirSubGroup; label: string; fullLabel: string }> = [
  { id: "levir_train", label: "Eğitim", fullLabel: "LEVIR-CD Eğitim" },
  { id: "levir_val", label: "Doğrulama", fullLabel: "LEVIR-CD Doğrulama" },
  { id: "levir_test", label: "Test", fullLabel: "LEVIR-CD Test" },
];

interface SceneSidebarProps {
  activeGroup: SceneGroupId;
  onSelectTopMode: (mode: TopCatalogMode) => void;
  onSelectLevirSubGroup: (group: LevirSubGroup) => void;
  catalog: ScenesResponse | null;
  catalogLoading: boolean;
  catalogError: string | null;
  selectedSceneId: string | null;
  onSelectScene: (scene: SceneItem) => void;
  predicting: boolean;
  hasActiveResult: boolean;
  resultElapsedSeconds: number | null;
  resultExpired: boolean;
  healthReady: boolean;
  onRunPrediction: () => void;
  onCloseSidebar: () => void;
}

export function SceneSidebar({
  activeGroup,
  onSelectTopMode,
  onSelectLevirSubGroup,
  catalog,
  catalogLoading,
  catalogError,
  selectedSceneId,
  onSelectScene,
  predicting,
  hasActiveResult,
  resultElapsedSeconds,
  resultExpired,
  healthReady,
  onRunPrediction,
  onCloseSidebar,
}: SceneSidebarProps) {
  const [query, setQuery] = useState("");
  const [visibleCount, setVisibleCount] = useState(PAGE_CHUNK);
  const selectedRowRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    setQuery("");
    setVisibleCount(PAGE_CHUNK);
  }, [activeGroup]);

  const filteredScenes = useMemo(
    () => filterScenesByQuery(catalog?.scenes ?? [], query),
    [catalog?.scenes, query],
  );

  // Ensure selected scene is always inside the visible slice (e.g. after random selection).
  useEffect(() => {
    if (!selectedSceneId) return;
    const idx = filteredScenes.findIndex((s) => s.id === selectedSceneId);
    if (idx >= visibleCount) {
      setVisibleCount(idx + PAGE_CHUNK);
    }
  }, [filteredScenes, selectedSceneId, visibleCount]);

  useEffect(() => {
    selectedRowRef.current?.scrollIntoView({ block: "nearest" });
  }, [selectedSceneId]);

  const visibleScenes = filteredScenes.slice(0, visibleCount);
  const selectedScene =
    filteredScenes.find((s) => s.id === selectedSceneId) ??
    (catalog?.scenes ?? []).find((s) => s.id === selectedSceneId) ??
    null;

  const canPickRandom = filteredScenes.length >= 2 && !catalogLoading;

  const handleRandom = () => {
    const picked = pickRandomOther(filteredScenes, selectedSceneId);
    if (picked) {
      onSelectScene(picked);
    }
  };

  const activeTopMode = topModeForGroup(activeGroup);

  return (
    <aside className="scene-sidebar" aria-label="Sahne kataloğu">
      <div className="sidebar-brand-header">
        <div className="brand-mark">
          <span className="brand-icon" aria-hidden="true">
            <Stack size={18} weight="duotone" />
          </span>
          <span className="brand-title" lang="en">Building Change Detection</span>
        </div>
        <button
          type="button"
          className="icon-btn"
          aria-label="Sahne listesini kapat"
          title="Sahne listesini kapat"
          onClick={onCloseSidebar}
        >
          <SidebarSimple size={18} weight="duotone" aria-hidden="true" />
        </button>
      </div>

      <div className="sidebar-controls">
        <div className="group-grid" role="group" aria-label="Sahne grupları">
          <div className="group-row-two">
            <button
              type="button"
              className="group-pill"
              aria-pressed={activeTopMode === "external"}
              onClick={() => onSelectTopMode("external")}
            >
              <GlobeHemisphereWest
                size={15}
                weight={activeTopMode === "external" ? "duotone" : "regular"}
                aria-hidden="true"
              />
              <span>Tüm dış</span>
            </button>

            <button
              type="button"
              className="group-pill"
              aria-pressed={activeTopMode === "levir"}
              onClick={() => onSelectTopMode("levir")}
            >
              <GraduationCap
                size={15}
                weight={activeTopMode === "levir" ? "duotone" : "regular"}
                aria-hidden="true"
              />
              <span>LEVIR-CD</span>
            </button>
          </div>

          {activeTopMode === "levir" && (
            <div className="group-row-three" role="group" aria-label="LEVIR-CD bölümleri">
              {LEVIR_TABS.map((tab) => {
                const active = activeGroup === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    className="group-pill group-pill-sub"
                    aria-pressed={active}
                    aria-label={tab.fullLabel}
                    title={tab.fullLabel}
                    onClick={() => onSelectLevirSubGroup(tab.id)}
                  >
                    <span>{tab.label}</span>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {catalog?.split_purpose_tr && (
          <div className="group-context-note">{catalog.split_purpose_tr}</div>
        )}

        <div className="search-row">
          <div className="search-wrap">
            <MagnifyingGlass size={15} className="search-icon" aria-hidden="true" />
            <input
              type="search"
              className="search-input"
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                setVisibleCount(PAGE_CHUNK);
              }}
              placeholder="Sahne ara..."
              aria-label="Etkin grupta sahne ara"
            />
            {query && (
              <button
                type="button"
                className="search-clear"
                aria-label="Aramayı temizle"
                onClick={() => setQuery("")}
              >
                <X size={13} aria-hidden="true" />
              </button>
            )}
          </div>

          <button
            type="button"
            className="icon-btn"
            aria-label="Rastgele sahne seç"
            title="Filtrelenmiş gruptan rastgele sahne seç"
            disabled={!canPickRandom}
            onClick={handleRandom}
          >
            <Shuffle size={18} weight="regular" aria-hidden="true" />
          </button>
        </div>

        {catalog && !catalogLoading && (
          <div className="scene-list-meta tabular-nums">
            <span>
              {query.trim()
                ? `${filteredScenes.length} / ${catalog.count} eşleşme`
                : `${catalog.count} sahne`}
            </span>
          </div>
        )}
      </div>

      <div className="scene-list" role="list" aria-label="Sahneler">
        {catalogLoading && <div className="sidebar-empty">Sahne listesi yükleniyor...</div>}

        {!catalogLoading && catalogError && (
          <div className="sidebar-empty">{catalogError}</div>
        )}

        {!catalogLoading && !catalogError && catalog?.missing_data && (
          <div className="sidebar-empty">
            {catalog.setup_hint_tr || "Bu bölüm için yerel görüntü dosyaları bulunamadı."}
          </div>
        )}

        {!catalogLoading && !catalogError && !catalog?.missing_data && visibleScenes.length === 0 && (
          <div className="sidebar-empty">Aramayla eşleşen sahne bulunamadı.</div>
        )}

        {!catalogLoading &&
          visibleScenes.map((scene) => {
            const isSelected = scene.id === selectedSceneId;
            const dateRange = formatDateRange(scene.t1_date, scene.t2_date);
            return (
              <button
                key={scene.id}
                ref={isSelected ? selectedRowRef : undefined}
                type="button"
                role="listitem"
                className="scene-row"
                aria-current={isSelected ? "true" : undefined}
                onClick={() => onSelectScene(scene)}
              >
                <div className="scene-row-top">
                  <img
                    className="scene-thumb"
                    src={sceneImageUrl(scene.id, "t2", 112)}
                    alt=""
                    loading="lazy"
                    decoding="async"
                    width={44}
                    height={44}
                  />
                  <div className="scene-row-text">
                    <span className="scene-row-title">{scene.display_name_tr}</span>
                    <span className="scene-row-note">{scene.scenario_tr}</span>
                  </div>
                </div>

                {isSelected && (
                  <div className="scene-row-details">
                    {dateRange && (
                      <div className="scene-detail-line">
                        <span>Tarihler</span>
                        <span className="scene-detail-val tabular-nums">{dateRange}</span>
                      </div>
                    )}
                    {scene.provider && (
                      <div className="scene-detail-line">
                        <span>Kaynak</span>
                        <span className="scene-detail-val" title={scene.provider}>
                          {scene.provider}
                        </span>
                      </div>
                    )}
                    {scene.width && scene.height && (
                      <div className="scene-detail-line">
                        <span>Boyut</span>
                        <span className="scene-detail-val tabular-nums">
                          {scene.width} × {scene.height}
                          {scene.target_resolution_m
                            ? ` · ${scene.target_resolution_m.toLocaleString("tr-TR")} m/px`
                            : ""}
                        </span>
                      </div>
                    )}
                    <span className="scene-tag">
                      {scene.reference.available
                        ? scene.reference.reviewed
                          ? "Referans mevcut"
                          : "Manuel referans · Onay bekliyor"
                        : "Referans yok"}
                    </span>
                  </div>
                )}
              </button>
            );
          })}

        {!catalogLoading && visibleScenes.length < filteredScenes.length && (
          <button
            type="button"
            className="load-more-btn tabular-nums"
            onClick={() => setVisibleCount((prev) => prev + PAGE_CHUNK)}
          >
            Daha fazla göster ({filteredScenes.length - visibleScenes.length} kalan)
          </button>
        )}
      </div>

      <div className="sidebar-footer">
        {resultExpired ? (
          <button
            type="button"
            className="primary-action-btn"
            disabled={predicting || !selectedScene?.ready || !healthReady}
            onClick={onRunPrediction}
          >
            <ArrowCounterClockwise size={17} weight="bold" aria-hidden="true" />
            <span>{predicting ? "Analiz çalışıyor..." : "Yeniden analiz et"}</span>
          </button>
        ) : hasActiveResult ? (
          <div className="analysis-ready-pill">
            <span className="analysis-ready-label">
              <Check size={15} weight="bold" aria-hidden="true" />
              <span>Analiz hazır</span>
            </span>
            {resultElapsedSeconds !== null && (
              <span className="mono">{formatSeconds(resultElapsedSeconds)}</span>
            )}
          </div>
        ) : (
          <button
            type="button"
            className="primary-action-btn"
            disabled={predicting || !selectedScene?.ready || !healthReady}
            onClick={onRunPrediction}
          >
            <Play size={16} weight="fill" aria-hidden="true" />
            <span>{predicting ? "Analiz çalışıyor..." : "Değişimi göster"}</span>
          </button>
        )}
      </div>
    </aside>
  );
}
