import { describe, expect, it } from "vitest";
import {
  canPanCamera,
  computeDividerPixelX,
  computeDrawRect,
  computeFittedRect,
  computeSwipeSplitFromDelta,
  computeSwipeVisualBounds,
  createInitialCamera,
  panCameraByPixels,
  pickRandomOther,
  zoomCameraAtPoint,
} from "./swipeCamera";

describe("swipe offset tracking and camera geometry", () => {
  it("moves swipe line by exact pointer delta whether grabbed at center or 14 px off-center", () => {
    const visibleWidth = 700;
    const startSplit = 0.5;

    // Grabbed at center (x = 400), moved +2 px -> +2 px divider movement
    const splitCenter0 = computeSwipeSplitFromDelta(startSplit, 400, 400, visibleWidth);
    const splitCenter2 = computeSwipeSplitFromDelta(startSplit, 400, 402, visibleWidth);
    expect(splitCenter0).toBeCloseTo(startSplit, 6);
    expect((splitCenter2 - splitCenter0) * visibleWidth).toBeCloseTo(2, 5);

    // Grabbed 14 px off-center (x = 414), 0 px move -> 0 px jump; +2 px move -> exact +2 px move!
    const splitEdge0 = computeSwipeSplitFromDelta(startSplit, 414, 414, visibleWidth);
    const splitEdge2 = computeSwipeSplitFromDelta(startSplit, 414, 416, visibleWidth);
    expect(splitEdge0).toBeCloseTo(startSplit, 6);
    expect((splitEdge2 - splitEdge0) * visibleWidth).toBeCloseTo(2, 5);
  });

  it("aligns divider pixel coordinate to the visible image bounds", () => {
    const rect = computeDrawRect(900, 700, 720, 720, createInitialCamera(), 12);
    const bounds = computeSwipeVisualBounds(900, rect);
    expect(bounds.left).toBeCloseTo(rect.x, 4);
    expect(bounds.width).toBeCloseTo(rect.width, 4);
    expect(computeDividerPixelX(0.5, 900, rect)).toBe(Math.round(rect.x + rect.width * 0.5));
    expect(computeDividerPixelX(0, 900, rect)).toBe(Math.round(rect.x));
    expect(computeDividerPixelX(1, 900, rect)).toBe(Math.round(rect.x + rect.width));
    expect(computeSwipeSplitFromDelta(0.5, 500, -500, 700)).toBe(0);
    expect(computeSwipeSplitFromDelta(0.5, 500, 1500, 700)).toBe(1);
  });

  it("preserves aspect ratio for rectangular images and disables pan at 100% zoom", () => {
    const fit = computeFittedRect(800, 600, 1200, 600, 10);
    expect(fit.width / fit.height).toBeCloseTo(2.0, 5);
    expect(canPanCamera(800, 600, 1200, 600, 1.0, 10)).toBe(false);
    expect(canPanCamera(800, 600, 1200, 600, 1.5, 10)).toBe(true);
  });

  it("keeps the exact image coordinate fixed under cursor during zoom and clamps pan", () => {
    const cam0 = createInitialCamera();
    const anchorX = 320;
    const anchorY = 260;
    const rect0 = computeDrawRect(800, 600, 720, 720, cam0, 12);
    const u0 = (anchorX - rect0.x) / rect0.width;
    const v0 = (anchorY - rect0.y) / rect0.height;

    const cam1 = zoomCameraAtPoint(cam0, 2.0, anchorX, anchorY, 800, 600, 720, 720, 12);
    const rect1 = computeDrawRect(800, 600, 720, 720, cam1, 12);
    const u1 = (anchorX - rect1.x) / rect1.width;
    const v1 = (anchorY - rect1.y) / rect1.height;

    expect(u1).toBeCloseTo(u0, 5);
    expect(v1).toBeCloseTo(v0, 5);

    const panned = panCameraByPixels(cam1, 5000, -5000, 800, 600, 720, 720, 12);
    const rectP = computeDrawRect(800, 600, 720, 720, panned, 12);
    expect(rectP.x).toBeLessThanOrEqual(rect0.x + 1);
  });

  it("picks a random scene excluding current without repeating", () => {
    const items = [{ id: "a" }, { id: "b" }, { id: "c" }];
    expect(pickRandomOther(items, "b", () => 0.0)?.id).toBe("a");
    expect(pickRandomOther(items, "b", () => 0.99)?.id).toBe("c");
    expect(pickRandomOther([{ id: "only" }], "only")).toBeNull();
  });

  it("keeps the exact same normalized image coordinate centered across 3 compare panels", () => {
    // Rectangular image (960x640) zoomed and panned from panel 1, then rendered in panels 1, 2, 3.
    const imgW = 960;
    const imgH = 640;
    const panelSizes = [
      { width: 420, height: 520 },
      { width: 421, height: 520 },
      { width: 420, height: 520 },
    ];
    let cam = createInitialCamera();
    cam = zoomCameraAtPoint(cam, 2.5, 160, 210, panelSizes[0].width, panelSizes[0].height, imgW, imgH, 10);
    cam = panCameraByPixels(cam, -45, 30, panelSizes[0].width, panelSizes[0].height, imgW, imgH, 10);

    const centerCoords = panelSizes.map((sz) => {
      const rect = computeDrawRect(sz.width, sz.height, imgW, imgH, cam, 10);
      expect(rect.width / rect.height).toBeCloseTo(imgW / imgH, 5);
      return {
        u: (sz.width / 2 - rect.x) / rect.width,
        v: (sz.height / 2 - rect.y) / rect.height,
      };
    });

    expect(centerCoords[1].u).toBeCloseTo(centerCoords[0].u, 6);
    expect(centerCoords[1].v).toBeCloseTo(centerCoords[0].v, 6);
    expect(centerCoords[2].u).toBeCloseTo(centerCoords[0].u, 6);
    expect(centerCoords[2].v).toBeCloseTo(centerCoords[0].v, 6);
  });
});
