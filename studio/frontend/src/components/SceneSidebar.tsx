import { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowCounterClockwise,
  Check,
  Flask,
  GlobeHemisphereWest,
  GraduationCap,
  MagnifyingGlass,
  Play,
  Shuffle,
  StarFour,
  X,
} from "@phosphor-icons/react";
import { sceneImageUrl } from "../api/studioClient";
import type { SceneGroupId, SceneItem, ScenesResponse } from "../types/studio";
import {
  filterScenesByQuery,
  formatDateRange,
  formatSeconds,
} from "../utils/formatters";
import { pickRandomOther } from "../utils/swipeCamera";

const PAGE_CHUNK = 40;

const GROUP_TABS: Array<{ id: SceneGroupId; label: string; wide?: boolean }> = [
  { id: "featured", label: "Öne çıkanlar" },
  { id: "external_all", label: "Tüm dış" },
  { id: "levir_train", label: "LEVIR Eğitim" },
  { id: "levir_val", label: "LEVIR Doğrulama" },
  { id: "levir_test", label: "LEVIR Test", wide: true },
];

function groupIcon(id: SceneGroupId, active: boolean) {
  const weight = active ? "duotone" : "regular";
  switch (id) {
    case "featured":
      return <StarFour size={15} weight={weight} aria-hidden="true" />;
    case "external_all":
      return <GlobeHemisphereWest size={15} weight={weight} aria-hidden="true" />;
    case "levir_test":
      return <Flask size={15} weight={weight} aria-hidden="true" />;
    default:
      return <GraduationCap size={15} weight={weight} aria-hidden="true" />;
  }
}

interface SceneSidebarProps {
  activeGroup: SceneGroupId;
  onSelectGroup: (group: SceneGroupId) => void;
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
}

export function SceneSidebar({
  activeGroup,
  onSelectGroup,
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

  return (
    <aside className="scene-sidebar" aria-label="Sahne kataloğu">
      <div className="sidebar-controls">
        <div className="group-grid" role="group" aria-label="Sahne grupları">
          {GROUP_TABS.map((tab) => {
            const active = activeGroup === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                className={`group-pill${tab.wide ? " group-pill-wide" : ""}`}
                aria-pressed={active}
                onClick={() => onSelectGroup(tab.id)}
              >
                {groupIcon(tab.id, active)}
                <span>{tab.label}</span>
                {active && catalog && !catalogLoading && (
                  <span className="group-pill-count tabular-nums">{catalog.count}</span>
                )}
              </button>
            );
          })}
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
                        <span className="tabular-nums">{dateRange}</span>
                      </div>
                    )}
                    {scene.provider && (
                      <div className="scene-detail-line">
                        <span>Kaynak</span>
                        <span>{scene.provider}</span>
                      </div>
                    )}
                    {scene.width && scene.height && (
                      <div className="scene-detail-line">
                        <span>Boyut</span>
                        <span className="tabular-nums">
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
