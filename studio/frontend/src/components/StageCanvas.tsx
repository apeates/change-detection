import { useCallback, useEffect, useRef, useState } from "react";
import {
  ArrowCounterClockwise,
  ArrowsHorizontal,
  ArrowsLeftRight,
  Columns,
  Minus,
  Moon,
  Play,
  Plus,
  SidebarSimple,
  SlidersHorizontal,
  Sun,
  Warning,
} from "@phosphor-icons/react";
import { fetchImageBlob, rawLayerUrl, sceneImageUrl, StudioApiError } from "../api/studioClient";
import { INFERNO_GRADIENT_STOPS, SEMANTIC_COLORS } from "../designSystem";
import type {
  InputDirection,
  LayerKey,
  PredictResponse,
  SceneItem,
  ViewMode,
} from "../types/studio";
import { formatOrderedDateSummary } from "../utils/formatters";
import { isResultValidForSceneAndDirection, resolvePredictionReveal } from "../utils/studioState";
import {
  canPanCamera,
  clamp,
  clampCamera,
  computeDividerPixelX,
  computeDrawRect,
  computeSwipeSplitFromDelta,
  computeSwipeVisualBounds,
  createInitialCamera,
  DEFAULT_SPLIT,
  MAX_SPLIT,
  MIN_SPLIT,
  panCameraByPixels,
  zoomCameraAtPoint,
  type CameraState,
} from "../utils/swipeCamera";

const STAGE_PADDING = 14;

type DecodedImage = ImageBitmap | HTMLImageElement;

function isBitmap(img: DecodedImage): img is ImageBitmap {
  return typeof ImageBitmap !== "undefined" && img instanceof ImageBitmap;
}

function closeDecoded(img: DecodedImage | null): void {
  if (!img) return;
  if (isBitmap(img)) {
    img.close();
  }
}

function imageDimensions(img: DecodedImage): { width: number; height: number } {
  if (isBitmap(img)) {
    return { width: img.width, height: img.height };
  }
  return { width: img.naturalWidth || img.width, height: img.naturalHeight || img.height };
}

async function decodeBlob(blob: Blob): Promise<DecodedImage> {
  if (typeof createImageBitmap === "function") {
    return createImageBitmap(blob);
  }
  const url = URL.createObjectURL(blob);
  try {
    return await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error("Görüntü çözümlenemedi."));
      el.src = url;
    });
  } finally {
    URL.revokeObjectURL(url);
  }
}

interface StageCanvasProps {
  theme: "dark" | "light";
  onToggleTheme: () => void;
  scene: SceneItem | null;
  direction: InputDirection;
  onToggleDirection: () => void;
  result: PredictResponse | null;
  viewMode: ViewMode;
  onChangeViewMode: (mode: ViewMode) => void;
  activeLayer: LayerKey;
  opacityPercent: number;
  predicting: boolean;
  sidebarOpen: boolean;
  onOpenSidebar: () => void;
  inspectorOpen: boolean;
  onToggleInspector: () => void;
  onOpenCompare?: () => void;
  compareLoading?: boolean;
  healthReady: boolean;
  onRunPrediction: () => void;
  bannerError: { message: string; isExpired?: boolean; isWarning?: boolean } | null;
  onDismissBanner: () => void;
  onResultExpired: (message: string) => void;
  onLayerError: (message: string) => void;
}

export function StageCanvas({
  theme,
  onToggleTheme,
  scene,
  direction,
  onToggleDirection,
  result,
  viewMode,
  onChangeViewMode,
  activeLayer,
  opacityPercent,
  predicting,
  sidebarOpen,
  onOpenSidebar,
  inspectorOpen,
  onToggleInspector,
  onOpenCompare,
  compareLoading = false,
  healthReady,
  onRunPrediction,
  bannerError,
  onDismissBanner,
  onResultExpired,
  onLayerError,
}: StageCanvasProps) {
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dividerRef = useRef<HTMLDivElement | null>(null);

  const cameraRef = useRef<CameraState>(createInitialCamera());
  const splitRef = useRef<number>(DEFAULT_SPLIT);
  const viewModeRef = useRef<ViewMode>(viewMode);
  const directionRef = useRef<InputDirection>(direction);
  const opacityRef = useRef<number>(opacityPercent);
  const activeLayerRef = useRef<LayerKey>(activeLayer);

  const stageSizeRef = useRef<{ width: number; height: number }>({ width: 1, height: 1 });
  const baseImagesRef = useRef<{ sceneId: string | null; t1: DecodedImage | null; t2: DecodedImage | null }>({
    sceneId: null,
    t1: null,
    t2: null,
  });
  const overlayCacheRef = useRef<Map<string, DecodedImage>>(new Map());
  const activeOverlayRef = useRef<{ key: string | null; image: DecodedImage | null }>({
    key: null,
    image: null,
  });
  const lastCenteredResultIdRef = useRef<string | null>(null);
  const frameColorRef = useRef<string>("");
  const rafRef = useRef<number | null>(null);

  const [zoomPercent, setZoomPercent] = useState(100);
  const [canPan, setCanPan] = useState(false);
  const [imagesLoading, setImagesLoading] = useState(false);
  const [imageLoadError, setImageLoadError] = useState<string | null>(null);
  const [layerLoading, setLayerLoading] = useState(false);
  const [splitAriaValue, setSplitAriaValue] = useState(50);

  viewModeRef.current = viewMode;
  directionRef.current = direction;
  opacityRef.current = opacityPercent;
  activeLayerRef.current = activeLayer;

  const paintNow = useCallback(() => {
    rafRef.current = null;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const { width: stageW, height: stageH } = stageSizeRef.current;
    const dpr = window.devicePixelRatio || 1;
    const targetW = Math.max(1, Math.round(stageW * dpr));
    const targetH = Math.max(1, Math.round(stageH * dpr));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, stageW, stageH);

    const { t1, t2 } = baseImagesRef.current;
    if (!t1 || !t2) {
      if (dividerRef.current) dividerRef.current.hidden = true;
      return;
    }
    const firstImg = directionRef.current === "reverse" ? t2 : t1;
    const secondImg = directionRef.current === "reverse" ? t1 : t2;

    const { width: imgW, height: imgH } = imageDimensions(firstImg);
    const cam = clampCamera(cameraRef.current, stageW, stageH, imgW, imgH, STAGE_PADDING);
    cameraRef.current = cam;
    const drawRect = computeDrawRect(stageW, stageH, imgW, imgH, cam, STAGE_PADDING);
    const mode = viewModeRef.current;
    const overlayImg = activeLayerRef.current === "original" ? null : activeOverlayRef.current.image;
    const alpha = clamp(opacityRef.current / 100, 0, 1);

    ctx.imageSmoothingEnabled = cam.zoom < 3;

    if (mode === "before") {
      ctx.drawImage(firstImg, drawRect.x, drawRect.y, drawRect.width, drawRect.height);
    } else if (mode === "after") {
      ctx.drawImage(secondImg, drawRect.x, drawRect.y, drawRect.width, drawRect.height);
      if (overlayImg && alpha > 0) {
        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.drawImage(overlayImg, drawRect.x, drawRect.y, drawRect.width, drawRect.height);
        ctx.restore();
      }
    } else {
      // Swipe mode: first input clean on left, second input (+ optional RGBA overlay) on right.
      const dividerX = computeDividerPixelX(splitRef.current, stageW, drawRect);

      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, dividerX, stageH);
      ctx.clip();
      ctx.drawImage(firstImg, drawRect.x, drawRect.y, drawRect.width, drawRect.height);
      ctx.restore();

      ctx.save();
      ctx.beginPath();
      ctx.rect(dividerX, 0, Math.max(0, stageW - dividerX), stageH);
      ctx.clip();
      ctx.drawImage(secondImg, drawRect.x, drawRect.y, drawRect.width, drawRect.height);
      if (overlayImg && alpha > 0) {
        ctx.globalAlpha = alpha;
        ctx.drawImage(overlayImg, drawRect.x, drawRect.y, drawRect.width, drawRect.height);
      }
      ctx.restore();

      if (dividerRef.current) {
        dividerRef.current.hidden = false;
        dividerRef.current.style.left = `${dividerX}px`;
        const clipTop = Math.max(0, Math.round(drawRect.y));
        const clipBottom = Math.max(0, Math.round(stageH - (drawRect.y + drawRect.height)));
        dividerRef.current.style.setProperty("--swipe-top", `${clipTop}px`);
        dividerRef.current.style.setProperty("--swipe-bottom", `${clipBottom}px`);
      }
    }

    if (mode !== "swipe" && dividerRef.current) {
      dividerRef.current.hidden = true;
    }

    // Subtle 1px frame around image so light roofs in Paper theme stay crisp against #E7E6E2 mat.
    const frameColor = frameColorRef.current;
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
  }, []);

  const schedulePaint = useCallback(() => {
    if (rafRef.current === null) {
      rafRef.current = window.requestAnimationFrame(paintNow);
    }
  }, [paintNow]);

  const syncZoomUi = useCallback(() => {
    const t1 = baseImagesRef.current.t1;
    const nextZoomPct = Math.round(cameraRef.current.zoom * 100);
    setZoomPercent((prev) => (prev === nextZoomPct ? prev : nextZoomPct));
    if (t1) {
      const { width: imgW, height: imgH } = imageDimensions(t1);
      const { width: stageW, height: stageH } = stageSizeRef.current;
      const panOk = canPanCamera(stageW, stageH, imgW, imgH, cameraRef.current.zoom, STAGE_PADDING);
      setCanPan((prev) => (prev === panOk ? prev : panOk));
    } else {
      setCanPan(false);
    }
  }, []);

  // Observe viewport size changes (e.g. sidebar/inspector toggle) while preserving focal point.
  useEffect(() => {
    const el = viewportRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      stageSizeRef.current = {
        width: Math.max(1, entry.contentRect.width),
        height: Math.max(1, entry.contentRect.height),
      };
      syncZoomUi();
      schedulePaint();
    });
    ro.observe(el);
    return () => {
      ro.disconnect();
      if (rafRef.current !== null) {
        window.cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    };
  }, [schedulePaint, syncZoomUi]);

  // Clear all cached overlays when result changes or clears, and center swipe divider ONCE
  // per newly arrived result_id without resetting zoom or camera focus.
  useEffect(() => {
    const prevCache = overlayCacheRef.current;
    prevCache.forEach((img) => closeDecoded(img));
    prevCache.clear();
    activeOverlayRef.current = { key: null, image: null };

    const resultId = result?.result_id ?? null;
    if (!resultId) {
      lastCenteredResultIdRef.current = null;
    } else {
      const reveal = resolvePredictionReveal(resultId, lastCenteredResultIdRef.current);
      if (reveal?.shouldCenterDivider) {
        lastCenteredResultIdRef.current = resultId;
        splitRef.current = reveal.centeredSplit;
        setSplitAriaValue(Math.round(reveal.centeredSplit * 100));
      }
    }
    schedulePaint();
  }, [result?.result_id, schedulePaint]);

  // Load full-resolution T1 & T2 for the currently selected scene only; abort stale requests.
  useEffect(() => {
    const sceneId = scene?.id ?? null;

    // Immediately drop previous scene imagery & overlays so old pixels NEVER flash on new scene.
    closeDecoded(baseImagesRef.current.t1);
    closeDecoded(baseImagesRef.current.t2);
    baseImagesRef.current = { sceneId, t1: null, t2: null };
    activeOverlayRef.current = { key: null, image: null };
    cameraRef.current = createInitialCamera();
    splitRef.current = DEFAULT_SPLIT;
    setSplitAriaValue(Math.round(DEFAULT_SPLIT * 100));
    setZoomPercent(100);
    setCanPan(false);
    setImageLoadError(null);
    schedulePaint();

    if (!scene || !scene.ready) {
      setImagesLoading(false);
      return;
    }

    const controller = new AbortController();
    setImagesLoading(true);

    (async () => {
      try {
        const [b1, b2] = await Promise.all([
          fetchImageBlob(sceneImageUrl(scene.id, "t1"), controller.signal),
          fetchImageBlob(sceneImageUrl(scene.id, "t2"), controller.signal),
        ]);
        const [img1, img2] = await Promise.all([decodeBlob(b1), decodeBlob(b2)]);
        if (controller.signal.aborted) {
          closeDecoded(img1);
          closeDecoded(img2);
          return;
        }
        baseImagesRef.current = { sceneId: scene.id, t1: img1, t2: img2 };
        setImagesLoading(false);
        syncZoomUi();
        schedulePaint();
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
        setImagesLoading(false);
        setImageLoadError(
          err instanceof StudioApiError
            ? err.messageTr
            : "Sahne görüntüleri yüklenirken bir hata oluştu.",
        );
      }
    })();

    return () => {
      controller.abort();
    };
  }, [scene?.id, scene?.ready, schedulePaint, syncZoomUi]);

  // Load raw W x H RGBA overlay ONLY when result_id or activeLayer changes (never on opacity drag!).
  useEffect(() => {
    if (
      !result ||
      activeLayer === "original" ||
      !isResultValidForSceneAndDirection(result, scene?.id ?? null, direction)
    ) {
      activeOverlayRef.current = { key: null, image: null };
      setLayerLoading(false);
      schedulePaint();
      return;
    }

    const layerPath = result.layers[activeLayer];
    if (!layerPath) {
      activeOverlayRef.current = { key: null, image: null };
      setLayerLoading(false);
      schedulePaint();
      return;
    }

    const cacheKey = `${result.result_id}:${activeLayer}`;
    const cached = overlayCacheRef.current.get(cacheKey);
    if (cached) {
      activeOverlayRef.current = { key: cacheKey, image: cached };
      setLayerLoading(false);
      schedulePaint();
      return;
    }

    const controller = new AbortController();
    setLayerLoading(true);

    (async () => {
      try {
        const blob = await fetchImageBlob(rawLayerUrl(layerPath), controller.signal);
        const decoded = await decodeBlob(blob);
        if (controller.signal.aborted) {
          closeDecoded(decoded);
          return;
        }
        overlayCacheRef.current.set(cacheKey, decoded);
        activeOverlayRef.current = { key: cacheKey, image: decoded };
        setLayerLoading(false);
        schedulePaint();
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
        setLayerLoading(false);
        if (err instanceof StudioApiError && err.status === 410) {
          onResultExpired(err.messageTr);
          return;
        }
        onLayerError(
          err instanceof StudioApiError
            ? err.messageTr
            : "Analiz katmanı yüklenirken bir hata oluştu.",
        );
      }
    })();

    return () => {
      controller.abort();
    };
  }, [result, activeLayer, scene?.id, direction, schedulePaint, onResultExpired, onLayerError]);

  // Cache --stage-frame color on theme change (avoids forced style recalc inside ResizeObserver frames).
  useEffect(() => {
    frameColorRef.current = getComputedStyle(document.documentElement)
      .getPropertyValue("--stage-frame")
      .trim();
    schedulePaint();
  }, [theme, schedulePaint]);

  // Repaint on viewMode, direction, or opacity change with ZERO network calls and preserved camera/split.
  useEffect(() => {
    schedulePaint();
  }, [viewMode, direction, opacityPercent, schedulePaint]);

  // Release GPU/ImageBitmap memory on unmount.
  useEffect(() => {
    return () => {
      closeDecoded(baseImagesRef.current.t1);
      closeDecoded(baseImagesRef.current.t2);
      overlayCacheRef.current.forEach((img) => closeDecoded(img));
      overlayCacheRef.current.clear();
    };
  }, []);

  // Wheel zoom anchored under cursor.
  useEffect(() => {
    const vp = viewportRef.current;
    if (!vp) return;
    const onWheel = (e: WheelEvent) => {
      const t1 = baseImagesRef.current.t1;
      if (!t1) return;
      e.preventDefault();
      const rect = vp.getBoundingClientRect();
      const { width: imgW, height: imgH } = imageDimensions(t1);
      const factor = Math.exp(-e.deltaY * 0.002);
      cameraRef.current = zoomCameraAtPoint(
        cameraRef.current,
        factor,
        e.clientX - rect.left,
        e.clientY - rect.top,
        stageSizeRef.current.width,
        stageSizeRef.current.height,
        imgW,
        imgH,
        STAGE_PADDING,
      );
      syncZoomUi();
      schedulePaint();
    };
    vp.addEventListener("wheel", onWheel, { passive: false });
    return () => vp.removeEventListener("wheel", onWheel);
  }, [schedulePaint, syncZoomUi]);

  // Zoom button handlers (anchored at stage center).
  const applyCenterZoom = (factor: number) => {
    const t1 = baseImagesRef.current.t1;
    if (!t1) return;
    const { width: imgW, height: imgH } = imageDimensions(t1);
    const { width: stageW, height: stageH } = stageSizeRef.current;
    cameraRef.current = zoomCameraAtPoint(
      cameraRef.current,
      factor,
      stageW / 2,
      stageH / 2,
      stageW,
      stageH,
      imgW,
      imgH,
      STAGE_PADDING,
    );
    syncZoomUi();
    schedulePaint();
  };

  const resetCamera = () => {
    cameraRef.current = createInitialCamera();
    splitRef.current = DEFAULT_SPLIT;
    setSplitAriaValue(Math.round(DEFAULT_SPLIT * 100));
    syncZoomUi();
    schedulePaint();
  };

  // Offset-preserving swipe drag with strict body cursor/selection cleanup.
  const handleSwipePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    const t1 = baseImagesRef.current.t1;
    if (!t1) return;
    e.stopPropagation();
    e.preventDefault();

    const dividerEl = e.currentTarget;
    const pointerId = e.pointerId;
    dividerEl.setPointerCapture(pointerId);

    const { width: imgW, height: imgH } = imageDimensions(t1);
    const { width: stageW, height: stageH } = stageSizeRef.current;
    const drawRect = computeDrawRect(stageW, stageH, imgW, imgH, cameraRef.current, STAGE_PADDING);
    const bounds = computeSwipeVisualBounds(stageW, drawRect);

    const startClientX = e.clientX;
    const startSplit = splitRef.current;
    document.body.classList.add("bcd-dragging-swipe");

    const onMove = (ev: PointerEvent) => {
      if (ev.pointerId !== pointerId) return;
      splitRef.current = computeSwipeSplitFromDelta(
        startSplit,
        startClientX,
        ev.clientX,
        bounds.width,
      );
      schedulePaint();
    };

    const cleanup = () => {
      document.body.classList.remove("bcd-dragging-swipe");
      dividerEl.removeEventListener("pointermove", onMove);
      dividerEl.removeEventListener("pointerup", cleanup);
      dividerEl.removeEventListener("pointercancel", cleanup);
      dividerEl.removeEventListener("lostpointercapture", cleanup);
      window.removeEventListener("blur", cleanup);
      if (dividerEl.hasPointerCapture(pointerId)) {
        try {
          dividerEl.releasePointerCapture(pointerId);
        } catch {
          // Ignore if pointer already released.
        }
      }
      setSplitAriaValue(Math.round(splitRef.current * 100));
    };

    dividerEl.addEventListener("pointermove", onMove);
    dividerEl.addEventListener("pointerup", cleanup);
    dividerEl.addEventListener("pointercancel", cleanup);
    dividerEl.addEventListener("lostpointercapture", cleanup);
    window.addEventListener("blur", cleanup);
  };

  const handleSwipeKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const step = e.shiftKey ? 0.1 : 0.02;
    let next = splitRef.current;
    if (e.key === "ArrowLeft") next -= step;
    else if (e.key === "ArrowRight") next += step;
    else if (e.key === "Home") next = MIN_SPLIT;
    else if (e.key === "End") next = MAX_SPLIT;
    else return;
    e.preventDefault();
    splitRef.current = clamp(next, MIN_SPLIT, MAX_SPLIT);
    setSplitAriaValue(Math.round(splitRef.current * 100));
    schedulePaint();
  };

  // Canvas pan ONLY when zoomed in (canPan) and never colliding with swipe handle.
  const handleCanvasPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    if (dividerRef.current?.contains(e.target as Node)) return;
    const t1 = baseImagesRef.current.t1;
    if (!t1) return;
    const { width: imgW, height: imgH } = imageDimensions(t1);
    const { width: stageW, height: stageH } = stageSizeRef.current;
    if (!canPanCamera(stageW, stageH, imgW, imgH, cameraRef.current.zoom, STAGE_PADDING)) {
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
      cameraRef.current = panCameraByPixels(
        cameraRef.current,
        dx,
        dy,
        stageSizeRef.current.width,
        stageSizeRef.current.height,
        imgW,
        imgH,
        STAGE_PADDING,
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
  const hasValidResult = isResultValidForSceneAndDirection(result, scene?.id ?? null, direction);
  const hasOverlay = Boolean(hasValidResult && activeLayer !== "original");
  const showFpInLegend = result?.reference.full_coverage ?? true;
  const hasExcludedPixels = (result?.reference.counts?.excluded_pixels ?? 0) > 0;
  const infernoCss = `linear-gradient(90deg, ${INFERNO_GRADIENT_STOPS.join(", ")})`;

  const dimWidth = result?.image.width ?? scene?.width;
  const dimHeight = result?.image.height ?? scene?.height;
  const nextThemeLabel = theme === "dark" ? "Açık temaya geç (Paper)" : "Koyu temaya geç (Graphite)";
  const swipeOrderNote = isReverse
    ? "Kıyasta sol T2 temiz, sağ T1 katmanlı"
    : "Kıyasta sol T1 temiz, sağ T2 katmanlı";
  const modeButtons: ReadonlyArray<readonly [ViewMode, string]> = isReverse
    ? [
        ["before", "İlk girdi"],
        ["swipe", "Kıyas"],
        ["after", "İkinci girdi"],
      ]
    : [
        ["before", "Önce"],
        ["swipe", "Kıyas"],
        ["after", "Sonra"],
      ];

  return (
    <section className="stage-column" aria-label="Görüntü inceleme alanı">
      <div className="stage-bar">
        <div className="stage-bar-left">
          {!sidebarOpen && (
            <button
              type="button"
              className="icon-btn"
              aria-label="Sahne listesini aç"
              title="Sahne listesini aç"
              onClick={onOpenSidebar}
            >
              <SidebarSimple size={18} weight="regular" aria-hidden="true" />
            </button>
          )}

          <div className="stage-scene-meta">
            <span className="stage-scene-title">
              {scene ? scene.display_name_tr : "Sahne seçilmedi"}
            </span>
            <span className="stage-scene-dates tabular-nums">{orderedDateText}</span>
            {isReverse && <span className="reverse-order-pill">Ters sıra</span>}
          </div>
        </div>

        <div className="stage-mode-cluster">
          <div className="segmented-control" role="group" aria-label="Görüntüleme modu">
            {modeButtons.map(([modeId, label]) => (
              <button
                key={modeId}
                type="button"
                className="segmented-btn"
                aria-pressed={viewMode === modeId}
                onClick={() => onChangeViewMode(modeId)}
              >
                {label}
              </button>
            ))}
          </div>

          <button
            type="button"
            className="icon-btn direction-swap-btn"
            aria-label="Görüntü sırasını değiştir"
            aria-pressed={isReverse}
            title={
              isReverse
                ? "Görüntü sırasını değiştir (etkin: T2 → T1, ters sıra)"
                : "Görüntü sırasını değiştir (etkin: T1 → T2)"
            }
            disabled={!scene}
            onClick={onToggleDirection}
          >
            <ArrowsLeftRight
              size={17}
              weight={isReverse ? "duotone" : "regular"}
              aria-hidden="true"
            />
          </button>

          {onOpenCompare && (
            <button
              type="button"
              className="stage-compare-btn"
              disabled={!hasValidResult || predicting || compareLoading}
              title={
                hasValidResult
                  ? "Piksel Farkı, Siamese U-Net ve TinyCD sonuçlarını yan yana incele"
                  : "Yöntem kıyası için önce Değişimi göster ile tahmin çalıştırın"
              }
              onClick={onOpenCompare}
            >
              <Columns size={16} weight="regular" aria-hidden="true" />
              <span>{compareLoading ? "Yükleniyor..." : "Yöntem kıyası"}</span>
            </button>
          )}
        </div>

        <div className="stage-bar-right">
          <div className="zoom-group" role="group" aria-label="Yakınlaştırma">
            <button
              type="button"
              className="icon-btn"
              aria-label="Uzaklaştır"
              title="Uzaklaştır"
              onClick={() => applyCenterZoom(1 / 1.25)}
            >
              <Minus size={16} aria-hidden="true" />
            </button>
            <span className="zoom-readout mono">%{zoomPercent}</span>
            <button
              type="button"
              className="icon-btn"
              aria-label="Yakınlaştır"
              title="Yakınlaştır"
              onClick={() => applyCenterZoom(1.25)}
            >
              <Plus size={16} aria-hidden="true" />
            </button>
            <button
              type="button"
              className="icon-btn"
              aria-label="Sığdır ve sıfırla"
              title="Görüntüyü sığdır ve sıfırla"
              onClick={resetCamera}
            >
              <ArrowCounterClockwise size={16} aria-hidden="true" />
            </button>
          </div>

          {!sidebarOpen && !result && (
            <button
              type="button"
              className="primary-action-btn primary-action-btn-compact"
              disabled={predicting || !scene?.ready || !healthReady}
              onClick={onRunPrediction}
            >
              <Play size={14} weight="fill" aria-hidden="true" />
              <span>{predicting ? "Çalışıyor..." : "Değişimi göster"}</span>
            </button>
          )}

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

          <button
            type="button"
            className="stage-inspector-toggle"
            aria-pressed={inspectorOpen}
            aria-label={
              inspectorOpen
                ? "Katmanlar ve sonuçlar panelini kapat"
                : "Katmanlar ve sonuçlar panelini aç"
            }
            title={
              inspectorOpen
                ? "Katmanlar ve sonuçlar panelini kapat"
                : "Katmanlar ve sonuçlar panelini aç"
            }
            onClick={onToggleInspector}
          >
            <SlidersHorizontal
              size={16}
              weight={inspectorOpen ? "duotone" : "regular"}
              aria-hidden="true"
            />
            <span>{result && !inspectorOpen ? "Sonuçlar" : "Panel"}</span>
            {result && !inspectorOpen && <span className="icon-btn-dot" aria-hidden="true" />}
          </button>
        </div>
      </div>

      {(bannerError || imageLoadError) && (
        <div
          className={`stage-banner${bannerError?.isWarning ? " stage-banner-warn" : ""}`}
          role="alert"
        >
          <div className="stage-banner-text">
            <Warning size={17} weight="fill" aria-hidden="true" />
            <span>{bannerError?.message ?? imageLoadError}</span>
          </div>
          <div className="stage-banner-actions">
            {bannerError?.isExpired && (
              <button
                type="button"
                className="banner-btn"
                disabled={predicting}
                onClick={onRunPrediction}
              >
                Yeniden analiz et
              </button>
            )}
            <button
              type="button"
              className="banner-btn"
              onClick={() => {
                setImageLoadError(null);
                onDismissBanner();
              }}
            >
              Kapat
            </button>
          </div>
        </div>
      )}

      <div
        ref={viewportRef}
        className={`canvas-viewport${canPan ? " can-pan" : ""}`}
        onPointerDown={handleCanvasPointerDown}
        onDoubleClick={resetCamera}
      >
        <canvas ref={canvasRef} className="stage-canvas" aria-label="İki tarihli görüntü tuvali" />

        <div
          ref={dividerRef}
          className="swipe-divider"
          role="slider"
          tabIndex={0}
          hidden={viewMode !== "swipe"}
          aria-label="Önce ve Sonra karşılaştırma ayırıcısı"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={splitAriaValue}
          onPointerDown={handleSwipePointerDown}
          onKeyDown={handleSwipeKeyDown}
        >
          <span className="swipe-handle" aria-hidden="true">
            <ArrowsHorizontal size={15} weight="bold" />
          </span>
        </div>

        {(imagesLoading || predicting || layerLoading) && (
          <div className="stage-loading-overlay" aria-live="polite">
            <div className="stage-loading-pill">
              {predicting
                ? "TinyCD tahmini hesaplanıyor..."
                : layerLoading
                  ? "Katman hazırlanıyor..."
                  : "Görüntü çifti yükleniyor..."}
            </div>
          </div>
        )}
      </div>

      <footer className="stage-footer">
        <div className="legend-group">
          {!hasOverlay && (
            <span className="legend-note">
              {viewMode === "swipe"
                ? isReverse
                  ? "Sol: İlk girdi (T2) · Sağ: İkinci girdi (T1) · Ayırıcıyı sürükleyin veya ok tuşlarını kullanın"
                  : "Sol: Önce (T1) · Sağ: Sonra (T2) · Ayırıcıyı sürükleyin veya ok tuşlarını kullanın"
                : viewMode === "before"
                  ? isReverse
                    ? "İlk girdi (T2) görüntüsü"
                    : "Önce (T1) görüntüsü"
                  : isReverse
                    ? "İkinci girdi (T1) görüntüsü"
                    : "Sonra (T2) görüntüsü"}
            </span>
          )}

          {hasOverlay && activeLayer === "prediction" && (
            <>
              <span className="legend-item">
                <i className="legend-swatch" style={{ background: SEMANTIC_COLORS.prediction }} />
                Değişim tahmini (p &gt; 0,5)
              </span>
              {viewMode === "swipe" && <span className="legend-note">{swipeOrderNote}</span>}
            </>
          )}

          {hasOverlay && activeLayer === "error" && (
            <>
              <span className="legend-item">
                <i className="legend-swatch" style={{ background: SEMANTIC_COLORS.tp }} />
                Doğru (TP)
              </span>
              <span className="legend-item">
                <i className="legend-swatch" style={{ background: SEMANTIC_COLORS.fn }} />
                Kaçırılan (FN)
              </span>
              {showFpInLegend && (
                <span className="legend-item">
                  <i className="legend-swatch" style={{ background: SEMANTIC_COLORS.fp }} />
                  Fazladan (FP)
                </span>
              )}
              {hasExcludedPixels && (
                <span className="legend-item">
                  <i className="legend-swatch" style={{ background: SEMANTIC_COLORS.excluded }} />
                  Hariç (255)
                </span>
              )}
              {viewMode === "swipe" && <span className="legend-note">{swipeOrderNote}</span>}
            </>
          )}

          {hasOverlay && activeLayer === "reference" && (
            <>
              <span className="legend-item">
                <i className="legend-swatch" style={{ background: SEMANTIC_COLORS.refLost }} />
                Kayıp yapı (1)
              </span>
              <span className="legend-item">
                <i className="legend-swatch" style={{ background: SEMANTIC_COLORS.refNew }} />
                Yeni yapı (2)
              </span>
              {hasExcludedPixels && (
                <span className="legend-item">
                  <i className="legend-swatch" style={{ background: SEMANTIC_COLORS.excluded }} />
                  Hariç (255)
                </span>
              )}
              {viewMode === "swipe" && <span className="legend-note">{swipeOrderNote}</span>}
            </>
          )}

          {hasOverlay && activeLayer === "probability" && (
            <div className="prob-scale">
              <span className="mono">0,00</span>
              <div className="prob-bar-wrap" style={{ background: infernoCss }}>
                <span className="prob-threshold-tick" title="Karar eşiği: 0,50" />
              </div>
              <span className="mono">1,00</span>
              <span className="legend-note">Eşik 0,50</span>
              {viewMode === "swipe" && <span className="legend-note">· {swipeOrderNote}</span>}
            </div>
          )}
        </div>

        <div className="stage-tech-meta tabular-nums">
          {dimWidth && dimHeight ? `${dimWidth} × ${dimHeight} px` : ""}
          {scene?.target_resolution_m
            ? ` · ${scene.target_resolution_m.toLocaleString("tr-TR")} m/px`
            : ""}
        </div>
      </footer>
    </section>
  );
}
