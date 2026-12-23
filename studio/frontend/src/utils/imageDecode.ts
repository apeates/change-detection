export type DecodedImage = ImageBitmap | HTMLImageElement;

export function isBitmap(img: DecodedImage): img is ImageBitmap {
  return typeof ImageBitmap !== "undefined" && img instanceof ImageBitmap;
}

export function closeDecoded(img: DecodedImage | null): void {
  if (!img) return;
  if (isBitmap(img)) {
    img.close();
  }
}

export function imageDimensions(img: DecodedImage): { width: number; height: number } {
  if (isBitmap(img)) {
    return { width: img.width, height: img.height };
  }
  return { width: img.naturalWidth || img.width, height: img.naturalHeight || img.height };
}

export async function decodeBlob(blob: Blob): Promise<DecodedImage> {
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

/**
 * Wait for a batch of decode tasks via Promise.allSettled so that if any sibling
 * fails or the AbortSignal fires, every already-decoded ImageBitmap is closed
 * immediately instead of leaking GPU memory until GC.
 */
export async function settleAllDecoded<T>(
  tasks: ReadonlyArray<Promise<T>>,
  extractImage: (value: T) => DecodedImage,
  signal?: AbortSignal,
): Promise<T[] | null> {
  const settled = await Promise.allSettled(tasks);
  const values: T[] = [];
  let firstError: unknown;
  let failed = false;

  for (const entry of settled) {
    if (entry.status === "fulfilled") {
      values.push(entry.value);
    } else if (!failed) {
      failed = true;
      firstError = entry.reason;
    }
  }

  if (signal?.aborted) {
    values.forEach((value) => closeDecoded(extractImage(value)));
    return null;
  }

  if (failed) {
    values.forEach((value) => closeDecoded(extractImage(value)));
    throw firstError;
  }

  return values;
}
