import { useEffect, useRef } from "react";
import { CaretDown, DownloadSimple } from "@phosphor-icons/react";
import type { DownloadKind, PredictResponse } from "../types/studio";

interface DownloadMenuProps {
  result: PredictResponse;
  hasErrorLayer: boolean;
  errorDisabledReason: string;
  downloadingKind: DownloadKind | null;
  open: boolean;
  onToggleOpen: (open: boolean) => void;
  onDownloadPng: (kind: DownloadKind) => void;
}

export function DownloadMenu({
  result,
  hasErrorLayer,
  errorDisabledReason,
  downloadingKind,
  open,
  onToggleOpen,
  onDownloadPng,
}: DownloadMenuProps) {
  const downloadWrapRef = useRef<HTMLDivElement | null>(null);
  const downloadTriggerRef = useRef<HTMLButtonElement | null>(null);
  const menuItemRefs = useRef<Array<HTMLButtonElement | null>>([]);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: PointerEvent) => {
      if (downloadWrapRef.current && !downloadWrapRef.current.contains(e.target as Node)) {
        onToggleOpen(false);
      }
    };
    document.addEventListener("pointerdown", onPointerDown);
    return () => document.removeEventListener("pointerdown", onPointerDown);
  }, [open, onToggleOpen]);

  useEffect(() => {
    if (!open) return;
    const firstEnabled = menuItemRefs.current.find((el) => el && !el.disabled);
    firstEnabled?.focus();
  }, [open]);

  const canDownloadError = Boolean(hasErrorLayer && result.downloads?.error);
  const downloadOptions: Array<{
    kind: DownloadKind;
    label: string;
    desc: string;
    enabled: boolean;
    reason?: string;
  }> = [
    {
      kind: "comparison",
      label: "Karşılaştırma görseli",
      desc: "İki tarih, TinyCD tahmini ve uygun referansta hata analizi",
      enabled: Boolean(result.downloads?.comparison || result.comparison_download_url),
    },
    {
      kind: "prediction",
      label: "Tahmin görseli",
      desc: "İkinci girdi üzerinde mavi TinyCD değişim tahmini",
      enabled: Boolean(result.downloads?.prediction),
    },
    {
      kind: "error",
      label: "Hata analizi",
      desc: "İkinci girdi üzerinde hata renkleri ve Türkçe lejant",
      enabled: canDownloadError,
      reason: canDownloadError ? undefined : errorDisabledReason,
    },
    {
      kind: "probability",
      label: "Olasılık haritası",
      desc: "0–1 değişim skoru ve eşik ölçeği (termal ölçüm değil)",
      enabled: Boolean(result.downloads?.probability),
    },
  ];

  const handleMenuKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const enabledItems = menuItemRefs.current.filter(
      (el): el is HTMLButtonElement => Boolean(el && !el.disabled),
    );
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      onToggleOpen(false);
      downloadTriggerRef.current?.focus();
      return;
    }
    if (enabledItems.length === 0) return;
    const currentIdx = enabledItems.indexOf(document.activeElement as HTMLButtonElement);
    if (e.key === "ArrowDown") {
      e.preventDefault();
      const next = enabledItems[(currentIdx + 1) % enabledItems.length];
      next?.focus();
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      const prev = enabledItems[(currentIdx - 1 + enabledItems.length) % enabledItems.length];
      prev?.focus();
    } else if (e.key === "Home") {
      e.preventDefault();
      enabledItems[0]?.focus();
    } else if (e.key === "End") {
      e.preventDefault();
      enabledItems[enabledItems.length - 1]?.focus();
    }
  };

  return (
    <div className="download-menu-wrap" ref={downloadWrapRef}>
      <button
        ref={downloadTriggerRef}
        type="button"
        className="download-trigger-btn"
        aria-haspopup="menu"
        aria-expanded={open}
        disabled={downloadingKind !== null}
        onClick={() => onToggleOpen(!open)}
      >
        <span className="download-trigger-left">
          <DownloadSimple size={16} weight="regular" aria-hidden="true" />
          <span>{downloadingKind ? "Hazırlanıyor..." : "Görseli indir"}</span>
        </span>
        <CaretDown size={14} aria-hidden="true" />
      </button>

      {open && (
        <div
          className="download-menu"
          role="menu"
          aria-label="PNG indirme seçenekleri"
          onKeyDown={handleMenuKeyDown}
        >
          <div className="download-menu-hint">
            Tam sahne, sabit rapor opaklığıyla indirilir.
          </div>
          {downloadOptions.map((opt, idx) => (
            <button
              key={opt.kind}
              ref={(el) => {
                menuItemRefs.current[idx] = el;
              }}
              type="button"
              role="menuitem"
              className="download-menu-item"
              disabled={!opt.enabled || downloadingKind !== null}
              onClick={() => {
                onToggleOpen(false);
                onDownloadPng(opt.kind);
              }}
            >
              <span className="download-item-top">
                <span className="download-item-label">{opt.label}</span>
                {!opt.enabled && opt.reason && (
                  <span className="layer-disabled-reason">{opt.reason}</span>
                )}
              </span>
              <span className="download-item-desc">{opt.desc}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
