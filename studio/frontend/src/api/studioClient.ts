import type {
  BenchmarkResponse,
  CompareResponse,
  HealthResponse,
  InputDirection,
  PredictResponse,
  SceneGroupId,
  ScenesResponse,
} from "../types/studio";

export class StudioApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly messageTr: string;

  constructor(status: number, code: string, messageTr: string) {
    super(messageTr);
    this.name = "StudioApiError";
    this.status = status;
    this.code = code;
    this.messageTr = messageTr;
  }
}

export function fallbackMessageForStatus(status: number): string {
  switch (status) {
    case 400:
      return "Geçersiz istek parametreleri gönderildi.";
    case 404:
      return "İstenen sahne, görüntü veya katman bulunamadı.";
    case 409:
      return "Sahnenin yerel görüntü dosyaları hazır değil.";
    case 410:
      return "Bu tahmin sonucu bellek sınırından veya süre dolumundan dolayı temizlendi; yeniden analiz edebilirsiniz.";
    case 503:
      return "TinyCD modeli veya yerel kaynak dosyaları şu anda hazır değil.";
    default:
      return "Yerel Studio API sunucusuna bağlanılamadı. Sunucunun çalıştığını kontrol edin.";
  }
}

async function parseApiError(response: Response): Promise<StudioApiError> {
  try {
    const body = (await response.json()) as {
      error?: { code?: string; message_tr?: string };
    };
    const code = body?.error?.code ?? `http_${response.status}`;
    const messageTr = body?.error?.message_tr ?? fallbackMessageForStatus(response.status);
    return new StudioApiError(response.status, code, messageTr);
  } catch {
    return new StudioApiError(
      response.status,
      `http_${response.status}`,
      fallbackMessageForStatus(response.status),
    );
  }
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, init);
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    throw new StudioApiError(
      0,
      "network_error",
      "Yerel API sunucusuna ulaşılamadı. Studio API'nin 127.0.0.1 üzerinde çalıştığını doğrulayın.",
    );
  }
  if (!response.ok) {
    throw await parseApiError(response);
  }
  return (await response.json()) as T;
}

export function sceneImageUrl(sceneId: string, date: "t1" | "t2", maxSize?: number): string {
  const base = `/api/scenes/${encodeURIComponent(sceneId)}/images/${date}`;
  return maxSize ? `${base}?max_size=${Math.round(maxSize)}` : base;
}

export function rawLayerUrl(layerPath: string): string {
  const sep = layerPath.includes("?") ? "&" : "?";
  return `${layerPath}${sep}format=rgba`;
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  let response: Response;
  try {
    response = await fetch("/api/health", { signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    throw new StudioApiError(
      0,
      "network_error",
      "Yerel API sunucusuna ulaşılamadı. Studio API'nin 127.0.0.1 üzerinde çalıştığını doğrulayın.",
    );
  }
  if (response.status === 200 || response.status === 503) {
    try {
      return (await response.json()) as HealthResponse;
    } catch {
      throw new StudioApiError(response.status, "invalid_health", fallbackMessageForStatus(response.status));
    }
  }
  throw await parseApiError(response);
}

export function fetchScenes(group: SceneGroupId, signal?: AbortSignal): Promise<ScenesResponse> {
  return fetchJson<ScenesResponse>(`/api/scenes?group=${encodeURIComponent(group)}`, { signal });
}

export function fetchBenchmark(signal?: AbortSignal): Promise<BenchmarkResponse> {
  return fetchJson<BenchmarkResponse>("/api/benchmark", { signal });
}

export function predictScene(
  sceneId: string,
  direction: InputDirection = "forward",
  signal?: AbortSignal,
): Promise<PredictResponse> {
  return fetchJson<PredictResponse>("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scene_id: sceneId, direction }),
    signal,
  });
}

export function compareResult(
  resultId: string,
  signal?: AbortSignal,
): Promise<CompareResponse> {
  return fetchJson<CompareResponse>(`/api/results/${encodeURIComponent(resultId)}/compare`, {
    method: "POST",
    signal,
  });
}

export function parseFilenameFromDisposition(
  headerValue: string | null,
  fallback: string,
): string {
  if (!headerValue) return fallback;
  const match = headerValue.match(/filename="([^"]+)"/i);
  const raw = match?.[1]?.trim();
  if (!raw) return fallback;
  const safe = raw.replace(/[^a-zA-Z0-9._-]+/g, "_");
  return safe.endsWith(".png") ? safe : fallback;
}

export async function downloadPngFromUrl(
  url: string,
  fallbackFilename: string,
  signal?: AbortSignal,
): Promise<string> {
  let response: Response;
  try {
    response = await fetch(url, { signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    throw new StudioApiError(0, "network_error", "Görsel indirilirken yerel bağlantı kesildi.");
  }
  if (!response.ok) {
    throw await parseApiError(response);
  }
  const contentType = (response.headers.get("content-type") ?? "").toLowerCase();
  if (!contentType.includes("image/png")) {
    throw new StudioApiError(
      500,
      "unexpected_content_type",
      "Sunucudan beklenen PNG dosyası yerine farklı bir yanıt alındı.",
    );
  }
  const blob = await response.blob();
  const filename = parseFilenameFromDisposition(
    response.headers.get("content-disposition"),
    fallbackFilename,
  );
  const objectUrl = URL.createObjectURL(blob);
  try {
    const link = document.createElement("a");
    link.href = objectUrl;
    link.download = filename;
    link.rel = "noopener";
    document.body.appendChild(link);
    link.click();
    link.remove();
  } finally {
    window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
  }
  return filename;
}

export async function fetchImageBlob(url: string, signal?: AbortSignal): Promise<Blob> {
  let response: Response;
  try {
    response = await fetch(url, { signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    throw new StudioApiError(0, "network_error", "Görüntü indirilirken yerel bağlantı kesildi.");
  }
  if (!response.ok) {
    throw await parseApiError(response);
  }
  return response.blob();
}
