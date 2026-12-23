import { useCallback, useEffect, useRef, useState } from "react";
import {
  compareResult,
  downloadPngFromUrl,
  fetchBenchmark,
  fetchHealth,
  fetchScenes,
  predictScene,
  StudioApiError,
} from "./api/studioClient";
import { InspectorPanel } from "./components/InspectorPanel";
import { MethodCompareView } from "./components/MethodCompareView";
import { SceneSidebar } from "./components/SceneSidebar";
import { StageCanvas } from "./components/StageCanvas";
import {
  applyDocumentTheme,
  readStoredTheme,
  shouldOpenInspectorByDefault,
  THEME_STORAGE_KEY,
  writeStoredTheme,
  type ThemeMode,
} from "./designSystem";
import type {
  BenchmarkResponse,
  CompareLayerMode,
  CompareResponse,
  DownloadKind,
  InputDirection,
  LayerKey,
  PredictResponse,
  SceneGroupId,
  SceneItem,
  ScenesResponse,
  ViewMode,
} from "./types/studio";
import {
  canReuseCompareCache,
  DEFAULT_CATALOG_GROUP,
  DEFAULT_LEVIR_SUBGROUP,
  isResultValidForSceneAndDirection,
  resolveCompareLayerMode,
  resolveEscapeAction,
  resolveGroupForTopMode,
  resolveSceneAfterCatalogLoad,
  shouldAcceptCompareResponse,
  shouldAcceptPredictResponse,
  shouldHandleDownloadError,
  toggleInputDirection,
  type LevirSubGroup,
  type TopCatalogMode,
} from "./utils/studioState";

interface BannerNotice {
  message: string;
  isExpired?: boolean;
  isWarning?: boolean;
}

export function App() {
  const [theme, setTheme] = useState<ThemeMode>(() =>
    readStoredTheme(typeof window !== "undefined" ? window.localStorage : null),
  );
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(() =>
    typeof window !== "undefined" ? window.innerWidth >= 960 : true,
  );
  const [inspectorOpen, setInspectorOpen] = useState<boolean>(() =>
    typeof window !== "undefined" ? shouldOpenInspectorByDefault(window.innerWidth) : true,
  );

  const [healthReady, setHealthReady] = useState<boolean>(true);
  const [benchmark, setBenchmark] = useState<BenchmarkResponse | null>(null);
  const [benchmarkError, setBenchmarkError] = useState<string | null>(null);

  const [activeGroup, setActiveGroup] = useState<SceneGroupId>(DEFAULT_CATALOG_GROUP);
  const [lastLevirSubGroup, setLastLevirSubGroup] = useState<LevirSubGroup>(DEFAULT_LEVIR_SUBGROUP);
  const [catalog, setCatalog] = useState<ScenesResponse | null>(null);
  const [catalogLoading, setCatalogLoading] = useState<boolean>(true);
  const [catalogError, setCatalogError] = useState<string | null>(null);

  const [selectedScene, setSelectedScene] = useState<SceneItem | null>(null);
  const [direction, setDirection] = useState<InputDirection>("forward");
  const [viewMode, setViewMode] = useState<ViewMode>("swipe");
  const [activeLayer, setActiveLayer] = useState<LayerKey>("original");
  const [opacityPercent, setOpacityPercent] = useState<number>(60);

  const [predicting, setPredicting] = useState<boolean>(false);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [resultExpired, setResultExpired] = useState<boolean>(false);
  const [bannerError, setBannerError] = useState<BannerNotice | null>(null);
  const [downloadMenuOpen, setDownloadMenuOpen] = useState<boolean>(false);
  const [downloadingKind, setDownloadingKind] = useState<DownloadKind | null>(null);

  const [compareMode, setCompareMode] = useState<boolean>(false);
  const [compareData, setCompareData] = useState<CompareResponse | null>(null);
  const [compareLoading, setCompareLoading] = useState<boolean>(false);
  const [compareError, setCompareError] = useState<string | null>(null);
  const [compareLayerMode, setCompareLayerMode] = useState<CompareLayerMode>("prediction");

  const predictAbortRef = useRef<AbortController | null>(null);
  const downloadAbortRef = useRef<AbortController | null>(null);
  const compareAbortRef = useRef<AbortController | null>(null);
  const predictTokenRef = useRef<number>(0);
  const compareTokenRef = useRef<number>(0);
  const savedPanelsRef = useRef<{ sidebarOpen: boolean; inspectorOpen: boolean } | null>(null);
  const selectedSceneRef = useRef<SceneItem | null>(null);
  const directionRef = useRef<InputDirection>(direction);
  const resultRef = useRef<PredictResponse | null>(result);
  const compareModeRef = useRef<boolean>(compareMode);
  selectedSceneRef.current = selectedScene;
  directionRef.current = direction;
  resultRef.current = result;
  compareModeRef.current = compareMode;

  // Sync Graphite/Paper theme to document and localStorage; listen across tabs.
  useEffect(() => {
    applyDocumentTheme(theme, document);
    writeStoredTheme(theme, window.localStorage);
  }, [theme]);

  useEffect(() => {
    const onStorage = (e: StorageEvent) => {
      if (e.key === THEME_STORAGE_KEY && (e.newValue === "dark" || e.newValue === "light")) {
        setTheme(e.newValue);
      }
    };
    window.addEventListener("storage", onStorage);
    return () => {
      window.removeEventListener("storage", onStorage);
    };
  }, []);

  // Abort any in-flight predict, download, or compare requests on unmount.
  useEffect(() => {
    return () => {
      predictAbortRef.current?.abort();
      downloadAbortRef.current?.abort();
      compareAbortRef.current?.abort();
    };
  }, []);

  // Load health & archived LEVIR-CD benchmark once at startup (never touches LEVIR test images).
  useEffect(() => {
    const controller = new AbortController();
    fetchHealth(controller.signal)
      .then((h) => {
        setHealthReady(h.ready);
        if (!h.ready) {
          setBannerError({
            message: h.reason_tr ?? "Varsayılan TinyCD modeli hazır değil.",
            isWarning: true,
          });
        }
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setHealthReady(false);
        setBannerError({
          message:
            err instanceof StudioApiError
              ? err.messageTr
              : "Yerel Studio API sunucusuna bağlanılamadı.",
        });
      });

    fetchBenchmark(controller.signal)
      .then((b) => {
        setBenchmark(b);
        setBenchmarkError(null);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setBenchmarkError(
          err instanceof StudioApiError
            ? err.messageTr
            : "Arşivlenmiş LEVIR-CD test özeti okunamadı.",
        );
      });

    return () => controller.abort();
  }, []);

  const restorePanelsAfterCompare = useCallback(() => {
    const saved = savedPanelsRef.current;
    savedPanelsRef.current = null;
    if (saved) {
      setSidebarOpen(saved.sidebarOpen);
      setInspectorOpen(saved.inspectorOpen);
    }
  }, []);

  const exitCompareMode = useCallback(() => {
    compareTokenRef.current += 1;
    compareAbortRef.current?.abort();
    compareAbortRef.current = null;
    setCompareLoading(false);
    setCompareError(null);
    setCompareMode(false);
    restorePanelsAfterCompare();
  }, [restorePanelsAfterCompare]);

  const clearPredictionState = useCallback(
    (resetViewMode: boolean) => {
      predictTokenRef.current += 1;
      predictAbortRef.current?.abort();
      predictAbortRef.current = null;
      downloadAbortRef.current?.abort();
      downloadAbortRef.current = null;
      compareTokenRef.current += 1;
      compareAbortRef.current?.abort();
      compareAbortRef.current = null;
      setPredicting(false);
      setResult(null);
      setResultExpired(false);
      setDownloadMenuOpen(false);
      setDownloadingKind(null);
      setCompareData(null);
      setCompareLoading(false);
      setCompareError(null);
      setCompareLayerMode("prediction");
      if (compareModeRef.current) {
        setCompareMode(false);
        restorePanelsAfterCompare();
      }
      setActiveLayer("original");
      if (resetViewMode) {
        setViewMode("swipe");
      }
      setBannerError((prev) => (prev?.isWarning ? prev : null));
    },
    [restorePanelsAfterCompare],
  );

  // Load scenes whenever activeGroup changes; preserve any already-open scene and its analysis!
  useEffect(() => {
    const controller = new AbortController();
    setCatalogLoading(true);
    setCatalogError(null);

    fetchScenes(activeGroup, controller.signal)
      .then((resp) => {
        if (controller.signal.aborted) return;
        setCatalog(resp);
        setCatalogLoading(false);

        const nextScene = resolveSceneAfterCatalogLoad(selectedSceneRef.current, resp.scenes);
        if (nextScene !== selectedSceneRef.current) {
          setSelectedScene(nextScene);
        }
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setCatalogLoading(false);
        setCatalog(null);
        setCatalogError(
          err instanceof StudioApiError
            ? err.messageTr
            : "Sahne listesi yüklenemedi.",
        );
      });

    return () => controller.abort();
  }, [activeGroup]);

  const handleSelectTopCatalogMode = useCallback(
    (mode: TopCatalogMode) => {
      setActiveGroup(resolveGroupForTopMode(mode, lastLevirSubGroup));
    },
    [lastLevirSubGroup],
  );

  const handleSelectLevirSubGroup = useCallback((group: LevirSubGroup) => {
    setLastLevirSubGroup(group);
    setActiveGroup(group);
  }, []);

  const handleSelectScene = useCallback(
    (scene: SceneItem) => {
      if (scene.id === selectedScene?.id) return;
      clearPredictionState(true);
      setDirection("forward");
      setSelectedScene(scene);
      if (window.innerWidth < 960) {
        setSidebarOpen(false);
      }
    },
    [selectedScene?.id, clearPredictionState],
  );

  const handleToggleDirection = useCallback(() => {
    if (!selectedSceneRef.current) return;
    clearPredictionState(false);
    setDirection((prev) => toggleInputDirection(prev));
  }, [clearPredictionState]);

  const handleRunPrediction = useCallback(async () => {
    if (!selectedScene || predicting) return;
    if (!selectedScene.ready) {
      setBannerError({
        message: "Bu sahnenin yerel görüntü dosyaları hazır değil.",
      });
      return;
    }

    predictAbortRef.current?.abort();
    const controller = new AbortController();
    predictAbortRef.current = controller;
    const token = ++predictTokenRef.current;
    const targetSceneId = selectedScene.id;
    const targetDirection = directionRef.current;

    setPredicting(true);
    setResultExpired(false);
    setBannerError(null);

    try {
      const response = await predictScene(targetSceneId, targetDirection, controller.signal);
      if (
        controller.signal.aborted ||
        !shouldAcceptPredictResponse({
          token,
          currentToken: predictTokenRef.current,
          targetSceneId,
          currentSceneId: selectedSceneRef.current?.id ?? null,
          targetDirection,
          currentDirection: directionRef.current,
        })
      ) {
        return;
      }
      setResult(response);
      setActiveLayer("prediction");
      setViewMode("swipe");
      setPredicting(false);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      if (token !== predictTokenRef.current) {
        return;
      }
      setPredicting(false);
      setBannerError({
        message:
          err instanceof StudioApiError
            ? err.messageTr
            : "Tahmin çalıştırılırken beklenmeyen bir hata oluştu.",
      });
    }
  }, [selectedScene, predicting]);

  const handleResultExpired = useCallback(
    (message: string) => {
      downloadAbortRef.current?.abort();
      downloadAbortRef.current = null;
      compareTokenRef.current += 1;
      compareAbortRef.current?.abort();
      compareAbortRef.current = null;
      setResult(null);
      setCompareData(null);
      setCompareLoading(false);
      setCompareError(null);
      if (compareModeRef.current) {
        setCompareMode(false);
        restorePanelsAfterCompare();
      }
      setActiveLayer("original");
      setDownloadMenuOpen(false);
      setDownloadingKind(null);
      setResultExpired(true);
      setBannerError({ message, isExpired: true, isWarning: true });
    },
    [restorePanelsAfterCompare],
  );

  const handleLayerError = useCallback((message: string) => {
    setBannerError({ message });
  }, []);

  const activeSceneResult = isResultValidForSceneAndDirection(
    result,
    selectedScene?.id ?? null,
    direction,
  )
    ? result
    : null;

  const requestCompareForResult = useCallback(
    async (targetResult: PredictResponse) => {
      compareAbortRef.current?.abort();
      const controller = new AbortController();
      compareAbortRef.current = controller;
      const token = ++compareTokenRef.current;

      setCompareLoading(true);
      setCompareError(null);

      try {
        const resp = await compareResult(targetResult.result_id, controller.signal);
        if (
          controller.signal.aborted ||
          !shouldAcceptCompareResponse({
            token,
            currentToken: compareTokenRef.current,
            compareModeOpen: compareModeRef.current,
            targetResultId: targetResult.result_id,
            currentResultId: resultRef.current?.result_id ?? null,
          })
        ) {
          return;
        }
        setCompareData(resp);
        setCompareLoading(false);
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
        if (
          !shouldAcceptCompareResponse({
            token,
            currentToken: compareTokenRef.current,
            compareModeOpen: compareModeRef.current,
            targetResultId: targetResult.result_id,
            currentResultId: resultRef.current?.result_id ?? null,
          })
        ) {
          return;
        }
        setCompareLoading(false);
        if (err instanceof StudioApiError && err.status === 410) {
          handleResultExpired(err.messageTr);
          return;
        }
        setCompareError(
          err instanceof StudioApiError
            ? err.messageTr
            : "Yöntem kıyası hesaplanırken beklenmeyen bir hata oluştu.",
        );
      }
    },
    [handleResultExpired],
  );

  const handleOpenCompare = useCallback(() => {
    if (!activeSceneResult || predicting) return;
    if (!compareModeRef.current) {
      savedPanelsRef.current = { sidebarOpen, inspectorOpen };
      setSidebarOpen(false);
      setInspectorOpen(false);
      setDownloadMenuOpen(false);
    }
    const initialMode = resolveCompareLayerMode(
      activeLayer === "error" ? "error" : "prediction",
      Boolean(activeSceneResult.reference.available && !activeSceneResult.reference.error_tr),
    );
    setCompareLayerMode(initialMode);
    setCompareMode(true);
    compareModeRef.current = true;

    if (canReuseCompareCache(compareData, activeSceneResult.result_id)) {
      setCompareError(null);
      setCompareLoading(false);
      return;
    }

    setCompareData(null);
    void requestCompareForResult(activeSceneResult);
  }, [
    activeSceneResult,
    predicting,
    sidebarOpen,
    inspectorOpen,
    activeLayer,
    compareData,
    requestCompareForResult,
  ]);

  const handleRetryCompare = useCallback(() => {
    if (!activeSceneResult) return;
    void requestCompareForResult(activeSceneResult);
  }, [activeSceneResult, requestCompareForResult]);

  // Global Escape hierarchy: close download menu first, then exit comparison mode.
  useEffect(() => {
    if (!downloadMenuOpen && !compareMode) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      const action = resolveEscapeAction({ downloadMenuOpen, compareMode });
      if (action === "close_download_menu") {
        e.preventDefault();
        setDownloadMenuOpen(false);
      } else if (action === "exit_compare") {
        e.preventDefault();
        exitCompareMode();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [downloadMenuOpen, compareMode, exitCompareMode]);

  const handleDownloadPng = useCallback(
    async (kind: DownloadKind) => {
      if (!activeSceneResult || downloadingKind !== null) return;
      const url =
        activeSceneResult.downloads?.[kind] ??
        (kind === "comparison" ? activeSceneResult.comparison_download_url : undefined);
      if (!url) return;

      downloadAbortRef.current?.abort();
      const controller = new AbortController();
      downloadAbortRef.current = controller;
      const targetResultId = activeSceneResult.result_id;
      const dirSlug = activeSceneResult.direction === "reverse" ? "t2-t1" : "t1-t2";
      const kindSlug =
        kind === "comparison"
          ? "karsilastirma"
          : kind === "prediction"
            ? "tahmin"
            : kind === "error"
              ? "hata_analizi"
              : "olasilik";
      const fallbackName = `${activeSceneResult.scene_id ?? "sahne"}_${dirSlug}_${kindSlug}.png`;

      setDownloadingKind(kind);
      try {
        await downloadPngFromUrl(url, fallbackName, controller.signal);
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
        if (
          !shouldHandleDownloadError({
            aborted: controller.signal.aborted,
            targetResultId,
            currentResultId: resultRef.current?.result_id ?? null,
          })
        ) {
          return;
        }
        if (err instanceof StudioApiError && err.status === 410) {
          handleResultExpired(err.messageTr);
          return;
        }
        setBannerError({
          message:
            err instanceof StudioApiError
              ? err.messageTr
              : "Görsel indirilirken bir hata oluştu.",
        });
      } finally {
        if (!controller.signal.aborted) {
          setDownloadingKind(null);
        }
      }
    },
    [activeSceneResult, downloadingKind, handleResultExpired],
  );

  return (
    <div className="studio-shell">
      <main className="workspace-body">
        <div
          className="sidebar-drawer"
          data-open={sidebarOpen ? "true" : "false"}
          aria-hidden={!sidebarOpen}
        >
          <SceneSidebar
            activeGroup={activeGroup}
            onSelectTopMode={handleSelectTopCatalogMode}
            onSelectLevirSubGroup={handleSelectLevirSubGroup}
            catalog={catalog}
            catalogLoading={catalogLoading}
            catalogError={catalogError}
            selectedScene={selectedScene}
            onSelectScene={handleSelectScene}
            predicting={predicting}
            hasActiveResult={Boolean(activeSceneResult)}
            resultElapsedSeconds={activeSceneResult?.elapsed_seconds ?? null}
            resultExpired={resultExpired}
            healthReady={healthReady}
            onRunPrediction={handleRunPrediction}
            onCloseSidebar={() => setSidebarOpen(false)}
          />
        </div>

        <StageCanvas
          hidden={compareMode}
          theme={theme}
          onToggleTheme={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
          scene={selectedScene}
          direction={direction}
          onToggleDirection={handleToggleDirection}
          result={activeSceneResult}
          viewMode={viewMode}
          onChangeViewMode={setViewMode}
          activeLayer={activeLayer}
          opacityPercent={opacityPercent}
          predicting={predicting}
          sidebarOpen={sidebarOpen}
          onOpenSidebar={() => setSidebarOpen(true)}
          inspectorOpen={inspectorOpen}
          onToggleInspector={() => setInspectorOpen((prev) => !prev)}
          onOpenCompare={handleOpenCompare}
          compareLoading={compareLoading}
          healthReady={healthReady}
          onRunPrediction={handleRunPrediction}
          bannerError={bannerError}
          onDismissBanner={() => setBannerError(null)}
          onResultExpired={handleResultExpired}
          onLayerError={handleLayerError}
        />

        {compareMode && (
          <MethodCompareView
            theme={theme}
            onToggleTheme={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
            scene={selectedScene}
            direction={direction}
            onToggleDirection={handleToggleDirection}
            result={activeSceneResult}
            compareData={
              canReuseCompareCache(compareData, activeSceneResult?.result_id ?? null)
                ? compareData
                : null
            }
            compareLoading={compareLoading}
            compareError={compareError}
            onRetryCompare={handleRetryCompare}
            compareLayerMode={compareLayerMode}
            onChangeCompareLayerMode={setCompareLayerMode}
            opacityPercent={opacityPercent}
            onChangeOpacity={setOpacityPercent}
            onExitCompare={exitCompareMode}
            onResultExpired={handleResultExpired}
            onLayerError={handleLayerError}
          />
        )}

        <div
          className="inspector-drawer"
          data-open={inspectorOpen ? "true" : "false"}
          aria-hidden={!inspectorOpen}
        >
          <InspectorPanel
            scene={selectedScene}
            direction={direction}
            result={activeSceneResult}
            activeLayer={activeLayer}
            onSelectLayer={setActiveLayer}
            opacityPercent={opacityPercent}
            onChangeOpacity={setOpacityPercent}
            benchmark={benchmark}
            benchmarkError={benchmarkError}
            onDownloadPng={handleDownloadPng}
            downloadingKind={downloadingKind}
            downloadMenuOpen={downloadMenuOpen}
            onToggleDownloadMenu={setDownloadMenuOpen}
            onClose={() => {
              setDownloadMenuOpen(false);
              setInspectorOpen(false);
            }}
          />
        </div>
      </main>
    </div>
  );
}
