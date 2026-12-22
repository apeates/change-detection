import { useCallback, useEffect, useRef, useState } from "react";
import {
  fetchBenchmark,
  fetchHealth,
  fetchScenes,
  predictScene,
  StudioApiError,
} from "./api/studioClient";
import { InspectorPanel } from "./components/InspectorPanel";
import { SceneSidebar } from "./components/SceneSidebar";
import { StageCanvas } from "./components/StageCanvas";
import { TopBar } from "./components/TopBar";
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
  LayerKey,
  PredictResponse,
  SceneGroupId,
  SceneItem,
  ScenesResponse,
  ViewMode,
} from "./types/studio";
import {
  DEFAULT_CATALOG_GROUP,
  DEFAULT_LEVIR_SUBGROUP,
  resolveGroupForTopMode,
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
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);

  const [healthReady, setHealthReady] = useState<boolean>(true);
  const [benchmark, setBenchmark] = useState<BenchmarkResponse | null>(null);
  const [benchmarkError, setBenchmarkError] = useState<string | null>(null);

  const [activeGroup, setActiveGroup] = useState<SceneGroupId>(DEFAULT_CATALOG_GROUP);
  const [lastLevirSubGroup, setLastLevirSubGroup] = useState<LevirSubGroup>(DEFAULT_LEVIR_SUBGROUP);
  const [catalog, setCatalog] = useState<ScenesResponse | null>(null);
  const [catalogLoading, setCatalogLoading] = useState<boolean>(true);
  const [catalogError, setCatalogError] = useState<string | null>(null);

  const [selectedScene, setSelectedScene] = useState<SceneItem | null>(null);
  const [viewMode, setViewMode] = useState<ViewMode>("swipe");
  const [activeLayer, setActiveLayer] = useState<LayerKey>("original");
  const [opacityPercent, setOpacityPercent] = useState<number>(60);

  const [predicting, setPredicting] = useState<boolean>(false);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [resultExpired, setResultExpired] = useState<boolean>(false);
  const [bannerError, setBannerError] = useState<BannerNotice | null>(null);

  const predictAbortRef = useRef<AbortController | null>(null);
  const predictTokenRef = useRef<number>(0);
  const selectedSceneIdRef = useRef<string | null>(null);
  selectedSceneIdRef.current = selectedScene?.id ?? null;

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
    const onFsChange = () => setIsFullscreen(Boolean(document.fullscreenElement));
    window.addEventListener("storage", onStorage);
    document.addEventListener("fullscreenchange", onFsChange);
    return () => {
      window.removeEventListener("storage", onStorage);
      document.removeEventListener("fullscreenchange", onFsChange);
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

  const resetSceneAnalysisState = useCallback(() => {
    predictTokenRef.current += 1;
    predictAbortRef.current?.abort();
    predictAbortRef.current = null;
    setPredicting(false);
    setResult(null);
    setResultExpired(false);
    setActiveLayer("original");
    setViewMode("swipe");
    setBannerError((prev) => (prev?.isWarning ? prev : null));
  }, []);

  // Load scenes whenever activeGroup changes; keep scene/title/image consistent with active group.
  useEffect(() => {
    const controller = new AbortController();
    setCatalogLoading(true);
    setCatalogError(null);

    fetchScenes(activeGroup, controller.signal)
      .then((resp) => {
        if (controller.signal.aborted) return;
        setCatalog(resp);
        setCatalogLoading(false);

        const currentId = selectedSceneIdRef.current;
        const matchInGroup = currentId
          ? resp.scenes.find((s) => s.id === currentId)
          : undefined;
        if (matchInGroup) {
          setSelectedScene(matchInGroup);
          return;
        }
        const nextScene = resp.scenes.find((s) => s.ready) ?? resp.scenes[0] ?? null;
        if (nextScene?.id !== currentId) {
          resetSceneAnalysisState();
        }
        setSelectedScene(nextScene);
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
  }, [activeGroup, resetSceneAnalysisState]);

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
      resetSceneAnalysisState();
      setSelectedScene(scene);
      if (window.innerWidth < 960) {
        setSidebarOpen(false);
      }
    },
    [selectedScene?.id, resetSceneAnalysisState],
  );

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

    setPredicting(true);
    setResultExpired(false);
    setBannerError(null);

    try {
      const response = await predictScene(targetSceneId, controller.signal);
      if (controller.signal.aborted || token !== predictTokenRef.current) {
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

  const handleResultExpired = useCallback((message: string) => {
    setResult(null);
    setActiveLayer("original");
    setResultExpired(true);
    setBannerError({ message, isExpired: true, isWarning: true });
  }, []);

  const handleLayerError = useCallback((message: string) => {
    setBannerError({ message });
  }, []);

  const handleToggleFullscreen = () => {
    if (document.fullscreenElement) {
      document.exitFullscreen().catch(() => {});
    } else {
      document.documentElement.requestFullscreen?.().catch(() => {
        setBannerError({
          message: "Tarayıcı tam ekran isteğini engelledi; tarayıcı menüsünden tam ekran açabilirsiniz.",
          isWarning: true,
        });
      });
    }
  };

  const activeSceneResult =
    result && selectedScene && result.scene_id === selectedScene.id ? result : null;

  return (
    <div className="studio-shell">
      <TopBar
        theme={theme}
        onToggleTheme={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
        sidebarOpen={sidebarOpen}
        onToggleSidebar={() => setSidebarOpen((prev) => !prev)}
        inspectorOpen={inspectorOpen}
        onToggleInspector={() => setInspectorOpen((prev) => !prev)}
        hasReadyResult={Boolean(activeSceneResult)}
        isFullscreen={isFullscreen}
        onToggleFullscreen={handleToggleFullscreen}
      />

      <main className="workspace-body">
        {sidebarOpen && (
          <SceneSidebar
            activeGroup={activeGroup}
            onSelectTopMode={handleSelectTopCatalogMode}
            onSelectLevirSubGroup={handleSelectLevirSubGroup}
            catalog={catalog}
            catalogLoading={catalogLoading}
            catalogError={catalogError}
            selectedSceneId={selectedScene?.id ?? null}
            onSelectScene={handleSelectScene}
            predicting={predicting}
            hasActiveResult={Boolean(activeSceneResult)}
            resultElapsedSeconds={activeSceneResult?.elapsed_seconds ?? null}
            resultExpired={resultExpired}
            healthReady={healthReady}
            onRunPrediction={handleRunPrediction}
          />
        )}

        <StageCanvas
          theme={theme}
          scene={selectedScene}
          result={activeSceneResult}
          viewMode={viewMode}
          onChangeViewMode={setViewMode}
          activeLayer={activeLayer}
          opacityPercent={opacityPercent}
          predicting={predicting}
          sidebarOpen={sidebarOpen}
          inspectorOpen={inspectorOpen}
          onOpenInspector={() => setInspectorOpen(true)}
          healthReady={healthReady}
          onRunPrediction={handleRunPrediction}
          bannerError={bannerError}
          onDismissBanner={() => setBannerError(null)}
          onResultExpired={handleResultExpired}
          onLayerError={handleLayerError}
        />

        {inspectorOpen && (
          <InspectorPanel
            scene={selectedScene}
            result={activeSceneResult}
            activeLayer={activeLayer}
            onSelectLayer={setActiveLayer}
            opacityPercent={opacityPercent}
            onChangeOpacity={setOpacityPercent}
            benchmark={benchmark}
            benchmarkError={benchmarkError}
            onClose={() => setInspectorOpen(false)}
          />
        )}
      </main>
    </div>
  );
}
