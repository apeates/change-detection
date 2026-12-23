import { INFERNO_GRADIENT_STOPS, SEMANTIC_COLORS } from "../designSystem";
import type { LayerKey, ViewMode } from "../types/studio";

interface StageLegendProps {
  variant: "stage" | "compare";
  layer: LayerKey;
  hasOverlay: boolean;
  isReverse: boolean;
  viewMode?: ViewMode;
  fullCoverage: boolean;
  hasExcludedPixels: boolean;
}

const INFERNO_GRADIENT_CSS = `linear-gradient(90deg, ${INFERNO_GRADIENT_STOPS.join(", ")})`;

function LegendSwatch({ color, label }: { color: string; label: string }) {
  return (
    <span className="legend-item">
      <span className="legend-swatch" style={{ background: color }} aria-hidden="true" />
      {label}
    </span>
  );
}

export function StageLegend({
  variant,
  layer,
  hasOverlay,
  isReverse,
  viewMode = "after",
  fullCoverage,
  hasExcludedPixels,
}: StageLegendProps) {
  const isCompare = variant === "compare";
  const swipeOrderNote = isReverse
    ? "Kıyasta sol T2 temiz, sağ T1 katmanlı"
    : "Kıyasta sol T1 temiz, sağ T2 katmanlı";

  return (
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

      {hasOverlay && layer === "prediction" && (
        <>
          <LegendSwatch
            color={SEMANTIC_COLORS.prediction}
            label={isCompare ? "Değişim tahmini" : "Değişim tahmini (p > 0,5)"}
          />
          {isCompare ? (
            <span className="legend-note">
              {isReverse
                ? "İkinci girdi (T1) üstünde katman"
                : "İkinci girdi (T2) üstünde katman"}
            </span>
          ) : (
            viewMode === "swipe" && <span className="legend-note">{swipeOrderNote}</span>
          )}
        </>
      )}

      {hasOverlay && layer === "error" && (
        <>
          <LegendSwatch
            color={SEMANTIC_COLORS.tp}
            label={isCompare ? "Doğru tespit (TP)" : "Doğru (TP)"}
          />
          <LegendSwatch color={SEMANTIC_COLORS.fn} label="Kaçırılan (FN)" />
          {fullCoverage ? (
            <LegendSwatch
              color={SEMANTIC_COLORS.fp}
              label={isCompare ? "Yanlış alarm (FP)" : "Fazladan (FP)"}
            />
          ) : (
            isCompare && <span className="legend-note">Kısmi kapsam: FP gösterilmez</span>
          )}
          {hasExcludedPixels && (
            <LegendSwatch
              color={SEMANTIC_COLORS.excluded}
              label={isCompare ? "Belirsiz / hariç (255)" : "Hariç (255)"}
            />
          )}
          {isCompare ? (
            isReverse && <span className="legend-note">Ters sıra · İkili değişim</span>
          ) : (
            viewMode === "swipe" && <span className="legend-note">{swipeOrderNote}</span>
          )}
        </>
      )}

      {hasOverlay && layer === "reference" && (
        <>
          <LegendSwatch color={SEMANTIC_COLORS.refLost} label="Kayıp yapı (1)" />
          <LegendSwatch color={SEMANTIC_COLORS.refNew} label="Yeni yapı (2)" />
          {hasExcludedPixels && (
            <LegendSwatch color={SEMANTIC_COLORS.excluded} label="Hariç (255)" />
          )}
          {viewMode === "swipe" && <span className="legend-note">{swipeOrderNote}</span>}
        </>
      )}

      {hasOverlay && layer === "probability" && (
        <div className="prob-scale">
          <span className="mono">0,00</span>
          <div className="prob-bar-wrap" style={{ background: INFERNO_GRADIENT_CSS }}>
            <span className="prob-threshold-tick" title="Karar eşiği: 0,50" />
          </div>
          <span className="mono">1,00</span>
          <span className="legend-note">Eşik 0,50</span>
          {viewMode === "swipe" && <span className="legend-note">· {swipeOrderNote}</span>}
        </div>
      )}
    </div>
  );
}
