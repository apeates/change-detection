import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowCounterClockwise,
  ArrowLeft,
  ArrowsLeftRight,
  Minus,
  Moon,
  Plus,
  Sun,
  Warning,
} from "@phosphor-icons/react";
import { fetchImageBlob, rawLayerUrl, sceneImageUrl, StudioApiError } from "../api/studioClient";
import { SEMANTIC_COLORS } from "../designSystem";
import type {
  CompareLayerMode,
  CompareMethodItem,
  CompareResponse,
  InputDirection,
  PredictResponse,
  SceneItem,
} from "../types/studio";
import { formatOrderedDateSummary } from "../utils/formatters";
import {
  closeDecoded,
  decodeBlob,
  imageDimensions,
  type DecodedImage,
} from "../utils/imageDecode";
import {
  orderCompareMethods,
  resolveCompareLayerMode,
  resolveCompareMethodMetric,
} from "../utils/studioState";
import {
  canPanCamera,
  clamp,
  clampCamera,
  computeDrawRect,
  createInitialCamera,
  panCameraByPixels,
  zoomCameraAtPoint,
  type CameraState,
} from "../utils/swipeCamera";

const COMPARE_PADDING = 10;

interface MethodCompareViewProps {
  theme: "dark" | "light";
  onToggleTheme: () => void;
  scene: SceneItem | null;
  direction: InputDirection;
  onToggleDirection: () => void;
  result: PredictResponse | null;
  compareData: CompareResponse | null;
  compareLoading: boolean;
  compareError: string | null;
  onRetryCompare: () => void;
  compareLayerMode: CompareLayerMode;
  onChangeCompareLayerMode: (mode: CompareLayerMode) => void;
  opacityPercent: number;
  onChangeOpacity: (next: number) => void;
  onExitCompare: () => void;
  onResultExpired: (message: string) => void;
  onLayerError: (message: string) => void;
}

export function MethodCompareView({
  theme,
  onToggleTheme,
  scene,
  direction,
  onToggleDirection,
  result,
  compareData,
  compareLoading,
  compareError,
  onRetryCompare,
  compareLayerMode,
  onChangeCompareLayerMode,
  opacityPercent,
  onChangeOpacity,
  onExitCompare,
  onResultExpired,
  onLayerError,
}: MethodCompareViewProps) {
  const orderedMethods = useMemo(
    () => (compareData ? orderCompareMethods(compareData.methods) : []),
    [compareData],
  );
  const reference = compareData?.reference ?? result?.reference ?? null;
  const hasValidReference = Boolean(reference && reference.available && !reference.error_tr);
  const effectiveMode = resolveCompareLayerMode(compareLayerMode, hasValidReference);

  const cameraRef = useRef<CameraState>(createInitialCamera());
  const opacityRef = useRef<number>(opacityPercent);
  opacityRef.current = opacityPercent;

  const viewportRefs = useRef<Map<string, HTMLDivElement>>(new Map());
  const canvasRefs = useRef<Map<string, HTMLCanvasElement>>(new Map());
  const viewportSizesRef = useRef<Map<string, { width: number; height: number }>>(new Map());
  const baseImageRef = useRef<DecodedImage | null>(null);
  const overlayCacheRef = useRef<Map<string, DecodedImage>>(new Map());
  const activeOverlaysRef = useRef<Map<string, DecodedImage>>(new Map());
  const frameColorRef = useRef<string>("");
  const rafRef = useRef<number | null>(null);
  const orderedMethodsRef = useRef<CompareMethodItem[]>(orderedMethods);
  orderedMethodsRef.current = orderedMethods;

  const [zoomPercent, setZoomPercent] = useState(100);
  const [canPan, setCanPan] = useState(false);
  const [baseLoading, setBaseLoading] = useState(false);
  const [baseError, setBaseError] = useState<string | null>(null);
  const [layersLoading, setLayersLoading] = useState(false);

  const getReferenceViewportSize = useCallback((): { width: number; height: number } => {
    for (const m of orderedMethodsRef.current) {
      const sz = viewportSizesRef.current.get(m.id);
      if (sz && sz.width >= 2 && sz.height >= 2) return sz;
    }
    for (const sz of viewportSizesRef.current.values()) {
      if (sz.width >= 2 && sz.height >= 2) return sz;
    }
    return { width: 320, height: 320 };
  }, []);

  const syncZoomUi = useCallback(() => {
    const baseImg = baseImageRef.current;
    const nextZoomPct = Math.round(cameraRef.current.zoom * 100);
    setZoomPercent((prev) => (prev === nextZoomPct ? prev : nextZoomPct));
    if (!baseImg) {
      setCanPan(false);
      return;
    }
    const { width: imgW, height: imgH } = imageDimensions(baseImg);
    const { width: stageW, height: stageH } = getReferenceViewportSize();
    const panOk = canPanCamera(stageW, stageH, imgW, imgH, cameraRef.current.zoom, COMPARE_PADDING);
    setCanPan((prev) => (prev === panOk ? prev : panOk));
  }, [getReferenceViewportSize]);

  const paintAll = useCallback(() => {
    rafRef.current = null;
    const baseImg = baseImageRef.current;
    const dpr = window.devicePixelRatio || 1;
    const alpha = clamp(opacityRef.current / 100, 0, 1);
    const frameColor = frameColorRef.current;

    if (baseImg) {
      const { width: imgW, height: imgH } = imageDimensions(baseImg);
      const refSize = getReferenceViewportSize();
      cameraRef.current = clampCamera(
        cameraRef.current,
        refSize.width,
        refSize.height,
        imgW,
        imgH,
        COMPARE_PADDING,
      );
    }

    for (const method of orderedMethodsRef.current) {
      if (method.status !== "ready") continue;
      const canvas = canvasRefs.current.get(method.id);
      const size = viewportSizesRef.current.get(method.id);
      if (!canvas || !size || size.width < 2 || size.height < 2) continue;
      const ctx = canvas.getContext("2d");
      if (!ctx) continue;

      const targetW = Math.max(1, Math.round(size.width * dpr));
      const targetH = Math.max(1, Math.round(size.height * dpr));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, size.width, size.height);
      if (!baseImg) continue;

      const { width: imgW, height: imgH } = imageDimensions(baseImg);
      const cam = cameraRef.current;
      const drawRect = computeDrawRect(
        size.width,
        size.height,
        imgW,
        imgH,
        cam,
        COMPARE_PADDING,
      );

      ctx.imageSmoothingEnabled = cam.zoom < 3;
      ctx.drawImage(baseImg, drawRect.x, drawRect.y, drawRect.width, drawRect.height);

      const overlayImg = activeOverlaysRef.current.get(method.id);
      if (overlayImg && alpha > 0) {
        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.drawImage(overlayImg, drawRect.x, drawRect.y, drawRect.width, drawRect.height);
        ctx.restore();
      }

      if (frameColor) {
        ctx.strokeStyle = frameColor;
        ctx.lineWidth = 1;
        ctx.strokeRect(
          Math.round(drawRect.x) + 0.5,
          Math.round(drawRect.y) + 0.5,
          Math.max(1, Math.round(drawRect.width) - 1),
          Math.max(1, Math.round(drawRect.height) - 1),
        );
      }
    }
  }, [getReferenceViewportSize]);

  const schedulePaint = useCallback(() => {
    if (rafRef.current === null) {
      rafRef.current = window.requestAnimationFrame(paintAll);
    }
  }, [paintAll]);

  // Reset shared camera and clear overlay cache when result changes.
  useEffect(() => {
    overlayCacheRef.current.forEach((img) => closeDecoded(img));
    overlayCacheRef.current.clear();
    activeOverlaysRef.current.clear();
    cameraRef.current = createInitialCamera();
    setZoomPercent(100);
    setCanPan(false);
    schedulePaint();
  }, [result?.result_id, schedulePaint]);

  // Load the active second input image once (T2 in forward, T1 in reverse).
  useEffect(() => {
    closeDecoded(baseImageRef.current);
    baseImageRef.current = null;
    setBaseError(null);
    schedulePaint();

    if (!scene || !scene.ready) {
      setBaseLoading(false);
      return;
    }

    const controller = new AbortController();
    const secondSlot = direction === "reverse" ? "t1" : "t2";
    setBaseLoading(true);

    (async () => {
      try {
        const blob = await fetchImageBlob(sceneImageUrl(scene.id, secondSlot), controller.signal);
        const decoded = await decodeBlob(blob);
        if (controller.signal.aborted) {
          closeDecoded(decoded);
          return;
        }
        baseImageRef.current = decoded;
        setBaseLoading(false);
        syncZoomUi();
        schedulePaint();
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setBaseLoading(false);
        setBaseError(
          err instanceof StudioApiError
            ? err.messageTr
            : "Karşılaştırma taban görüntüsü yüklenemedi.",
        );
      }
    })();

    return () => {
      controller.abort();
    };
  }, [scene?.id, scene?.ready, direction, schedulePaint, syncZoomUi]);

  // Load raw W x H RGBA overlay layers for ready methods (cached per result_id:method:mode).
  useEffect(() => {
    if (!compareData || orderedMethods.length === 0) {
      activeOverlaysRef.current.clear();
      setLayersLoading(false);
      schedulePaint();
      return;
    }

    const controller = new AbortController();
    const toFetch: Array<{ methodId: string; cacheKey: string; layerPath: string }> = [];
    const nextActive = new Map<string, DecodedImage>();

    for (const method of orderedMethods) {
      if (method.status !== "ready") continue;
      const layerPath = method.layers[effectiveMode];
      if (!layerPath) continue;
      const cacheKey = `${compareData.result_id}:${method.id}:${effectiveMode}`;
      const cached = overlayCacheRef.current.get(cacheKey);
      if (cached) {
        nextActive.set(method.id, cached);
      } else {
        toFetch.push({ methodId: method.id, cacheKey, layerPath });
      }
    }

    activeOverlaysRef.current = nextActive;
    schedulePaint();

    if (toFetch.length === 0) {
      setLayersLoading(false);
      return;
    }

    setLayersLoading(true);
    (async () => {
      try {
        const loaded = await Promise.all(
          toFetch.map(async (item) => {
            const blob = await fetchImageBlob(rawLayerUrl(item.layerPath), controller.signal);
            const decoded = await decodeBlob(blob);
            return { ...item, decoded };
          }),
        );
        if (controller.signal.aborted) {
          loaded.forEach((entry) => closeDecoded(entry.decoded));
          return;
        }
        const merged = new Map(activeOverlaysRef.current);
        for (const entry of loaded) {
          overlayCacheRef.current.set(entry.cacheKey, entry.decoded);
          merged.set(entry.methodId, entry.decoded);
        }
        activeOverlaysRef.current = merged;
        setLayersLoading(false);
        schedulePaint();
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setLayersLoading(false);
        if (err instanceof StudioApiError && err.status === 410) {
          onResultExpired(err.messageTr);
          return;
        }
        onLayerError(
          err instanceof StudioApiError
            ? err.messageTr
            : "Yöntem kıyası katmanları yüklenirken bir hata oluştu.",
        );
      }
    })();

    return () => {
      controller.abort();
    };
  }, [compareData, orderedMethods, effectiveMode, schedulePaint, onResultExpired, onLayerError]);

  // Cache --stage-frame color on theme change and repaint.
  useEffect(() => {
    frameColorRef.current = getComputedStyle(document.documentElement)
      .getPropertyValue("--stage-frame")
      .trim();
    schedulePaint();
  }, [theme, schedulePaint]);

  // Repaint immediately on opacity slider change with ZERO network calls.
  useEffect(() => {
    schedulePaint();
  }, [opacityPercent, schedulePaint]);

  // Observe every active column viewport size and attach non-passive wheel zoom on each.
  useEffect(() => {
    const ro = new ResizeObserver((entries) => {
      let changed = false;
      for (const entry of entries) {
        const id = (entry.target as HTMLElement).dataset.methodId;
        if (!id) continue;
        if (entry.contentRect.width < 2 || entry.contentRect.height < 2) continue;
        viewportSizesRef.current.set(id, {
          width: entry.contentRect.width,
          height: entry.contentRect.height,
        });
        changed = true;
      }
      if (changed) {
        syncZoomUi();
        schedulePaint();
      }
    });

    const wheelCleanups: Array<() => void> = [];

    for (const method of orderedMethods) {
      if (method.status !== "ready") continue;
      const el = viewportRefs.current.get(method.id);
      if (!el) continue;
      const rect = el.getBoundingClientRect();
      if (rect.width >= 2 && rect.height >= 2) {
        viewportSizesRef.current.set(method.id, { width: rect.width, height: rect.height });
      }
      ro.observe(el);

      const onWheel = (e: WheelEvent) => {
        const baseImg = baseImageRef.current;
        if (!baseImg) return;
        const size = viewportSizesRef.current.get(method.id);
        if (!size || size.width < 2 || size.height < 2) return;
        e.preventDefault();
        const box = el.getBoundingClientRect();
        const { width: imgW, height: imgH } = imageDimensions(baseImg);
        const factor = Math.exp(-e.deltaY * 0.002);
        cameraRef.current = zoomCameraAtPoint(
          cameraRef.current,
          factor,
          e.clientX - box.left,
          e.clientY - box.top,
          size.width,
          size.height,
          imgW,
          imgH,
          COMPARE_PADDING,
        );
        syncZoomUi();
        schedulePaint();
      };
      el.addEventListener("wheel", onWheel, { passive: false });
      wheelCleanups.push(() => el.removeEventListener("wheel", onWheel));
    }

    syncZoomUi();
    schedulePaint();

    return () => {
      ro.disconnect();
      wheelCleanups.forEach((fn) => fn());
    };
  }, [orderedMethods, schedulePaint, syncZoomUi]);

  // Release decoded GPU images and RAF on unmount.
  useEffect(() => {
    return () => {
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      closeDecoded(baseImageRef.current);
      baseImageRef.current = null;
      overlayCacheRef.current.forEach((img) => closeDecoded(img));
      overlayCacheRef.current.clear();
      activeOverlaysRef.current.clear();
    };
  }, []);

  const applySharedCenterZoom = (factor: number) => {
    const baseImg = baseImageRef.current;
    if (!baseImg) return;
    const { width: imgW, height: imgH } = imageDimensions(baseImg);
    const { width: stageW, height: stageH } = getReferenceViewportSize();
    cameraRef.current = zoomCameraAtPoint(
      cameraRef.current,
      factor,
      stageW / 2,
      stageH / 2,
      stageW,
      stageH,
      imgW,
      imgH,
      COMPARE_PADDING,
    );
    syncZoomUi();
    schedulePaint();
  };

  const resetSharedCamera = () => {
    cameraRef.current = createInitialCamera();
    syncZoomUi();
    schedulePaint();
  };

  const handleColumnPointerDown = (
    methodId: string,
    e: React.PointerEvent<HTMLDivElement>,
  ) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    const baseImg = baseImageRef.current;
    if (!baseImg) return;
    const size = viewportSizesRef.current.get(methodId);
    if (!size || size.width < 2 || size.height < 2) return;

    const { width: imgW, height: imgH } = imageDimensions(baseImg);
    if (!canPanCamera(size.width, size.height, imgW, imgH, cameraRef.current.zoom, COMPARE_PADDING)) {
      return;
    }

    e.preventDefault();
    const vpEl = e.currentTarget;
    const pointerId = e.pointerId;
    vpEl.setPointerCapture(pointerId);
    document.body.classList.add("bcd-dragging-pan");

    let lastX = e.clientX;
    let lastY = e.clientY;

    const onMove = (ev: PointerEvent) => {
      if (ev.pointerId !== pointerId) return;
      const dx = ev.clientX - lastX;
      const dy = ev.clientY - lastY;
      lastX = ev.clientX;
      lastY = ev.clientY;
      const curSize = viewportSizesRef.current.get(methodId) ?? size;
      cameraRef.current = panCameraByPixels(
        cameraRef.current,
        dx,
        dy,
        curSize.width,
        curSize.height,
        imgW,
        imgH,
        COMPARE_PADDING,
      );
      schedulePaint();
    };

    const cleanup = () => {
      document.body.classList.remove("bcd-dragging-pan");
      vpEl.removeEventListener("pointermove", onMove);
      vpEl.removeEventListener("pointerup", cleanup);
      vpEl.removeEventListener("pointercancel", cleanup);
      vpEl.removeEventListener("lostpointercapture", cleanup);
      window.removeEventListener("blur", cleanup);
      if (vpEl.hasPointerCapture(pointerId)) {
        try {
          vpEl.releasePointerCapture(pointerId);
        } catch {
          // Ignore if already released.
        }
      }
    };

    vpEl.addEventListener("pointermove", onMove);
    vpEl.addEventListener("pointerup", cleanup);
    vpEl.addEventListener("pointercancel", cleanup);
    vpEl.addEventListener("lostpointercapture", cleanup);
    window.addEventListener("blur", cleanup);
  };

  const isReverse = direction === "reverse";
  const orderedDateText = scene
    ? formatOrderedDateSummary(scene.t1_date, scene.t2_date, direction)
    : "Önce / Sonra";
  const showFpInLegend = reference?.full_coverage ?? true;
  const hasExcludedPixels = (reference?.counts?.excluded_pixels ?? 0) > 0;
  const dimWidth = result?.image.width ?? scene?.width;
  const dimHeight = result?.image.height ?? scene?.height;
  const nextThemeLabel =
    theme === "dark" ? "Açık temaya geç (Paper)" : "Koyu temaya geç (Graphite)";

  return (
    <section className="compare-view" aria-label="Üçlü yöntem kıyası">
      <div className="stage-bar compare-bar">
        <div className="stage-bar-left">
          <button
            type="button"
            className="compare-back-btn"
            onClick={onExitCompare}
          >
            <ArrowLeft size={16} weight="regular" aria-hidden="true" />
            <span>Tek görünüme dön</span>
          </button>

          <div className="stage-scene-meta">
            <span className="stage-scene-title">
              {scene ? scene.display_name_tr : "Sahne"}
            </span>
            <span className="stage-scene-dates tabular-nums">{orderedDateText}</span>
            {isReverse && <span className="reverse-order-pill">Ters sıra</span>}
          </div>
        </div>

        <div className="stage-mode-cluster">
          <div className="segmented-control" role="group" aria-label="Kıyas katmanı">
            <button
              type="button"
              className="segmented-btn"
              aria-pressed={effectiveMode === "prediction"}
              onClick={() => onChangeCompareLayerMode("prediction")}
            >
              Tahmin
            </button>
            <button
              type="button"
              className="segmented-btn"
              disabled={!hasValidReference}
              aria-pressed={effectiveMode === "error"}
              title={
                hasValidReference
                  ? "Üç yöntemde referansla hata analizi"
                  : "Bu sahnede geçerli referans maskesi yok"
              }
              onClick={() => onChangeCompareLayerMode("error")}
            >
              Hata analizi
            </button>
          </div>

          <label className="compare-opacity-inline">
            <span className="compare-opacity-label">Opaklık</span>
            <input
              type="range"
              min={0}
              max={100}
              step={1}
              value={opacityPercent}
              onChange={(e) => onChangeOpacity(Number(e.target.value))}
              aria-label="Karşılaştırma katman opaklığı"
            />
            <span className="compare-opacity-val mono">%{opacityPercent}</span>
          </label>

          <button
            type="button"
            className="icon-btn direction-swap-btn"
            aria-label="Görüntü sırasını değiştir"
            aria-pressed={isReverse}
            title="Görüntü sırasını değiştir (tek görünüme döner ve yeni tahmin gerektirir)"
            onClick={onToggleDirection}
          >
            <ArrowsLeftRight
              size={17}
              weight={isReverse ? "duotone" : "regular"}
              aria-hidden="true"
            />
          </button>
        </div>

        <div className="stage-bar-right">
          <div className="zoom-group" role="group" aria-label="Ortak yakınlaştırma">
            <button
              type="button"
              className="icon-btn"
              aria-label="Uzaklaştır"
              title="Uzaklaştır"
              onClick={() => applySharedCenterZoom(1 / 1.25)}
            >
              <Minus size={16} aria-hidden="true" />
            </button>
            <span className="zoom-readout mono">%{zoomPercent}</span>
            <button
              type="button"
              className="icon-btn"
              aria-label="Yakınlaştır"
              title="Yakınlaştır"
              onClick={() => applySharedCenterZoom(1.25)}
            >
              <Plus size={16} aria-hidden="true" />
            </button>
            <button
              type="button"
              className="icon-btn"
              aria-label="Ortak kamerayı sıfırla"
              title="Sığdır / Sıfırla"
              onClick={resetSharedCamera}
            >
              <ArrowCounterClockwise size={16} aria-hidden="true" />
            </button>
          </div>

          <button
            type="button"
            className="icon-btn"
            aria-label={nextThemeLabel}
            title={nextThemeLabel}
            onClick={onToggleTheme}
          >
            {theme === "dark" ? (
              <Sun size={18} weight="regular" aria-hidden="true" />
            ) : (
              <Moon size={18} weight="regular" aria-hidden="true" />
            )}
          </button>
        </div>
      </div>

      <div className="compare-body">
        {compareLoading && !compareData ? (
          <div className="compare-state-box">
            <p className="compare-state-title">Yöntem kıyası hazırlanıyor...</p>
            <p className="compare-state-sub">
              Mevcut TinyCD sonucu korunur; Siamese U-Net ilk girişte yerel ağırlıktan yüklenebilir.
            </p>
          </div>
        ) : compareError && !compareData ? (
          <div className="compare-state-box" role="alert">
            <Warning size={20} weight="regular" aria-hidden="true" />
            <p className="compare-state-title">{compareError}</p>
            <p className="compare-state-sub">
              Tek sahnedeki TinyCD sonucunuz korundu. Tekrar deneyebilir veya tek görünüme
              dönebilirsiniz.
            </p>
            <div className="compare-state-actions">
              <button type="button" className="banner-action" onClick={onRetryCompare}>
                Tekrar dene
              </button>
              <button type="button" className="banner-action" onClick={onExitCompare}>
                Tek görünüme dön
              </button>
            </div>
          </div>
        ) : baseError ? (
          <div className="compare-state-box" role="alert">
            <Warning size={20} weight="regular" aria-hidden="true" />
            <p className="compare-state-title">{baseError}</p>
            <button type="button" className="banner-action" onClick={onExitCompare}>
              Tek görünüme dön
            </button>
          </div>
        ) : (
          <div className="compare-grid">
            {orderedMethods.map((method) => {
              const metric = resolveCompareMethodMetric(method, reference);
              const isReady = method.status === "ready";
              return (
                <article key={method.id} className="compare-column">
                  <header className="compare-col-header">
                    <div className="compare-col-title-group">
                      <h2 className="compare-col-title">{method.name}</h2>
                      <span className="compare-col-rule mono">{method.decision_rule}</span>
                    </div>

                    {isReady && metric ? (
                      <div className="compare-col-metric">
                        <span className="compare-col-metric-label">{metric.label}</span>
                        <span className="compare-col-metric-val tabular-nums">{metric.value}</span>
                        {metric.subtext && (
                          <span className="compare-col-metric-sub tabular-nums">
                            {metric.subtext}
                          </span>
                        )}
                      </div>
                    ) : (
                      <span className="compare-col-badge">Hazır değil</span>
                    )}
                  </header>

                  {isReady ? (
                    <div
                      ref={(el) => {
                        if (el) viewportRefs.current.set(method.id, el);
                        else viewportRefs.current.delete(method.id);
                      }}
                      data-method-id={method.id}
                      className={`compare-col-viewport${canPan ? " is-pannable" : ""}`}
                      onPointerDown={(e) => handleColumnPointerDown(method.id, e)}
                      onDoubleClick={resetSharedCamera}
                    >
                      <canvas
                        ref={(el) => {
                          if (el) canvasRefs.current.set(method.id, el);
                          else canvasRefs.current.delete(method.id);
                        }}
                        className="stage-canvas"
                        aria-label={`${method.name} sonucu`}
                      />
                      {(baseLoading || layersLoading) && (
                        <div className="stage-loading-pill">Yükleniyor...</div>
                      )}
                    </div>
                  ) : (
                    <div className="compare-unavailable" role="status">
                      <Warning size={20} weight="regular" aria-hidden="true" />
                      <p className="compare-unavailable-title">{method.name} hazır değil</p>
                      <p className="compare-unavailable-reason">
                        {method.unavailable_reason ??
                          "Yerel ağırlık dosyası bulunamadı veya doğrulanamadı."}
                      </p>
                    </div>
                  )}
                </article>
              );
            })}
          </div>
        )}
      </div>

      <footer className="stage-footer">
        <div className="legend-group">
          {effectiveMode === "prediction" && (
            <>
              <span className="legend-item">
                <span
                  className="legend-swatch"
                  style={{ background: SEMANTIC_COLORS.prediction }}
                />
                Değişim tahmini
              </span>
              <span className="legend-note">
                {isReverse
                  ? "İkinci girdi (T1) üstünde katman"
                  : "İkinci girdi (T2) üstünde katman"}
              </span>
            </>
          )}

          {effectiveMode === "error" && (
            <>
              <span className="legend-item">
                <span className="legend-swatch" style={{ background: SEMANTIC_COLORS.tp }} />
                Doğru tespit (TP)
              </span>
              <span className="legend-item">
                <span className="legend-swatch" style={{ background: SEMANTIC_COLORS.fn }} />
                Kaçırılan (FN)
              </span>
              {showFpInLegend ? (
                <span className="legend-item">
                  <span className="legend-swatch" style={{ background: SEMANTIC_COLORS.fp }} />
                  Yanlış alarm (FP)
                </span>
              ) : (
                <span className="legend-note">Kısmi kapsam: FP gösterilmez</span>
              )}
              {hasExcludedPixels && (
                <span className="legend-item">
                  <span
                    className="legend-swatch"
                    style={{ background: SEMANTIC_COLORS.excluded }}
                  />
                  Belirsiz / hariç (255)
                </span>
              )}
              {isReverse && <span className="legend-note">Ters sıra · İkili değişim</span>}
            </>
          )}
        </div>

        <div className="stage-tech-meta mono">
          {dimWidth && dimHeight ? `${dimWidth} × ${dimHeight} px` : ""}
          {dimWidth && dimHeight ? " · " : ""}
          Ortak kamera
        </div>
      </footer>
    </section>
  );
}
