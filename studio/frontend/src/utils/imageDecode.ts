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
