export interface CameraState {
  zoom: number;
  /** Pan offset in normalized viewport-fitted image units along X. */
  panX: number;
  /** Pan offset in normalized viewport-fitted image units along Y. */
  panY: number;
}

export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export const MIN_ZOOM = 1;
export const MAX_ZOOM = 8;
export const MIN_SPLIT = 0.02;
export const MAX_SPLIT = 0.98;
export const DEFAULT_SPLIT = 0.5;

export function createInitialCamera(): CameraState {
  return { zoom: 1, panX: 0, panY: 0 };
}

export function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

/**
 * Compute the base fitted rectangle of an image inside the canvas stage (at zoom = 1),
 * preserving exact aspect ratio and centering with optional outer padding.
 */
export function computeFittedRect(
  stageWidth: number,
  stageHeight: number,
  imageWidth: number,
  imageHeight: number,
  padding = 12,
): Rect {
  const availW = Math.max(1, stageWidth - padding * 2);
  const availH = Math.max(1, stageHeight - padding * 2);
  const imgW = Math.max(1, imageWidth);
  const imgH = Math.max(1, imageHeight);
  const scale = Math.min(availW / imgW, availH / imgH);
  const width = Math.max(1, imgW * scale);
  const height = Math.max(1, imgH * scale);
  return {
    x: (stageWidth - width) / 2,
    y: (stageHeight - height) / 2,
    width,
    height,
  };
}

/**
 * Compute the rendered image rectangle in stage CSS coordinates for a given camera transform.
 * T1, T2, and every raw RGBA overlay share this exact rectangle so alignment is locked to 0 px.
 */
export function computeDrawRect(
  stageWidth: number,
  stageHeight: number,
  imageWidth: number,
  imageHeight: number,
  camera: CameraState,
  padding = 12,
): Rect {
  const fit = computeFittedRect(stageWidth, stageHeight, imageWidth, imageHeight, padding);
  const width = fit.width * camera.zoom;
  const height = fit.height * camera.zoom;
  const x = (stageWidth - width) / 2 + camera.panX * fit.width;
  const y = (stageHeight - height) / 2 + camera.panY * fit.height;
  return { x, y, width, height };
}

/**
 * Compute maximum pan bounds (in fitted-rect normalized units) so the image never drifts
 * off the stage. Panning is only possible when the zoomed image exceeds the stage.
 */
export function computePanLimits(
  stageWidth: number,
  stageHeight: number,
  imageWidth: number,
  imageHeight: number,
  zoom: number,
  padding = 12,
): { maxX: number; maxY: number } {
  const fit = computeFittedRect(stageWidth, stageHeight, imageWidth, imageHeight, padding);
  const maxPxX = Math.max(0, (fit.width * zoom - Math.min(stageWidth, fit.width)) / 2);
  const maxPxY = Math.max(0, (fit.height * zoom - Math.min(stageHeight, fit.height)) / 2);
  return {
    maxX: maxPxX / fit.width,
    maxY: maxPxY / fit.height,
  };
}

export function canPanCamera(
  stageWidth: number,
  stageHeight: number,
  imageWidth: number,
  imageHeight: number,
  zoom: number,
  padding = 12,
): boolean {
  if (zoom <= MIN_ZOOM + 1e-6) return false;
  const limits = computePanLimits(stageWidth, stageHeight, imageWidth, imageHeight, zoom, padding);
  return limits.maxX > 1e-4 || limits.maxY > 1e-4;
}

export function clampCamera(
  camera: CameraState,
  stageWidth: number,
  stageHeight: number,
  imageWidth: number,
  imageHeight: number,
  padding = 12,
): CameraState {
  const zoom = clamp(camera.zoom, MIN_ZOOM, MAX_ZOOM);
  const limits = computePanLimits(stageWidth, stageHeight, imageWidth, imageHeight, zoom, padding);
  return {
    zoom,
    panX: clamp(camera.panX, -limits.maxX, limits.maxX),
    panY: clamp(camera.panY, -limits.maxY, limits.maxY),
  };
}

/**
 * Zoom around a specific stage CSS coordinate (anchorX, anchorY) while keeping the image
 * point under that coordinate fixed on screen.
 */
export function zoomCameraAtPoint(
  camera: CameraState,
  factor: number,
  anchorX: number,
  anchorY: number,
  stageWidth: number,
  stageHeight: number,
  imageWidth: number,
  imageHeight: number,
  padding = 12,
): CameraState {
  const fit = computeFittedRect(stageWidth, stageHeight, imageWidth, imageHeight, padding);
  const before = computeDrawRect(stageWidth, stageHeight, imageWidth, imageHeight, camera, padding);
  const nextZoom = clamp(camera.zoom * factor, MIN_ZOOM, MAX_ZOOM);
  if (Math.abs(nextZoom - camera.zoom) < 1e-6) {
    return clampCamera(camera, stageWidth, stageHeight, imageWidth, imageHeight, padding);
  }
  const u = (anchorX - before.x) / before.width;
  const v = (anchorY - before.y) / before.height;
  const nextW = fit.width * nextZoom;
  const nextH = fit.height * nextZoom;
  const nextX = anchorX - u * nextW;
  const nextY = anchorY - v * nextH;
  const nextPanX = (nextX - (stageWidth - nextW) / 2) / fit.width;
  const nextPanY = (nextY - (stageHeight - nextH) / 2) / fit.height;
  return clampCamera(
    { zoom: nextZoom, panX: nextPanX, panY: nextPanY },
    stageWidth,
    stageHeight,
    imageWidth,
    imageHeight,
    padding,
  );
}

/**
 * Pan camera by CSS pixel deltas (dx, dy) from a drag gesture.
 */
export function panCameraByPixels(
  camera: CameraState,
  dx: number,
  dy: number,
  stageWidth: number,
  stageHeight: number,
  imageWidth: number,
  imageHeight: number,
  padding = 12,
): CameraState {
  const fit = computeFittedRect(stageWidth, stageHeight, imageWidth, imageHeight, padding);
  return clampCamera(
    {
      zoom: camera.zoom,
      panX: camera.panX + dx / fit.width,
      panY: camera.panY + dy / fit.height,
    },
    stageWidth,
    stageHeight,
    imageWidth,
    imageHeight,
    padding,
  );
}

/**
 * Compute the new swipe divider ratio [MIN_SPLIT, MAX_SPLIT] using the initial divider ratio
 * and exact pointer movement delta relative to the visible image width.
 * Grabbing 14 px off-center on the handle produces ZERO initial jump and 1:1 pixel tracking.
 */
export function computeSwipeSplitFromDelta(
  startSplit: number,
  pointerStartX: number,
  pointerCurrentX: number,
  visibleBoundsWidth: number,
): number {
  const safeWidth = Math.max(1, visibleBoundsWidth);
  const deltaRatio = (pointerCurrentX - pointerStartX) / safeWidth;
  return clamp(startSplit + deltaRatio, MIN_SPLIT, MAX_SPLIT);
}

/**
 * Convert a normalized split ratio into exact clipped visible X coordinates within the stage.
 * Both the canvas clip and the CSS divider line use this rounded integer coordinate.
 */
export function computeSwipeVisualBounds(
  stageWidth: number,
  drawRect: Rect,
): { left: number; width: number } {
  const left = Math.max(0, drawRect.x);
  const right = Math.min(stageWidth, drawRect.x + drawRect.width);
  return { left, width: Math.max(1, right - left) };
}

export function computeDividerPixelX(
  split: number,
  stageWidth: number,
  drawRect: Rect,
): number {
  const bounds = computeSwipeVisualBounds(stageWidth, drawRect);
  return Math.round(bounds.left + clamp(split, MIN_SPLIT, MAX_SPLIT) * bounds.width);
}

/**
 * Pick a random item from a filtered list excluding the currently active ID.
 * Returns null if fewer than 2 candidates exist.
 */
export function pickRandomOther<T extends { id: string }>(
  items: readonly T[],
  currentId: string | null,
  rng: () => number = Math.random,
): T | null {
  const pool = currentId ? items.filter((item) => item.id !== currentId) : [...items];
  if (pool.length === 0) return null;
  const idx = Math.min(pool.length - 1, Math.max(0, Math.floor(rng() * pool.length)));
  return pool[idx];
}
