import { useEffect, useRef, type PointerEvent as ReactPointerEvent, type RefObject } from "react";
import { canPanCamera, panCameraByPixels, type CameraState } from "./swipeCamera";

type Size = { width: number; height: number };

export function useCameraPan(camera: RefObject<CameraState>, padding: number, paint: () => void) {
  const stop = useRef<(() => void) | null>(null);
  useEffect(() => () => stop.current?.(), []);

  return (event: ReactPointerEvent<HTMLDivElement>, image: Size, viewport: () => Size) => {
    if (!event.isPrimary || (event.button !== 0 && event.pointerType === "mouse")) return;
    const { width, height } = viewport();
    if (!canPanCamera(width, height, image.width, image.height, camera.current.zoom, padding)) return;

    event.preventDefault();
    stop.current?.();
    const target: HTMLDivElement = event.currentTarget;
    const pointerId = event.pointerId;
    try {
      target.setPointerCapture(pointerId);
    } catch {
      // Ignore if pointer capture is unavailable or already released.
    }
    document.body.classList.add("bcd-dragging-pan");
    let x = event.clientX;
    let y = event.clientY;

    const controller = new AbortController();
    const options = { signal: controller.signal };
    const cleanup = () => {
      controller.abort();
      stop.current = null;
      document.body.classList.remove("bcd-dragging-pan");
      try {
        if (target.hasPointerCapture(pointerId)) target.releasePointerCapture(pointerId);
      } catch {
        // Ignore if pointer already released.
      }
    };
    stop.current = cleanup;

    target.addEventListener("pointermove", (e) => {
      if (e.pointerId !== pointerId) return;
      const size = viewport();
      camera.current = panCameraByPixels(
        camera.current, e.clientX - x, e.clientY - y,
        size.width, size.height, image.width, image.height, padding,
      );
      x = e.clientX;
      y = e.clientY;
      paint();
    }, options);

    const end = (e: PointerEvent) => {
      if (e.pointerId === pointerId) cleanup();
    };
    target.addEventListener("pointerup", end, options);
    target.addEventListener("pointercancel", end, options);
    target.addEventListener("lostpointercapture", end, options);
    window.addEventListener("blur", cleanup, options);
  };
}
