import { CaretDown, Info, Warning } from "@phosphor-icons/react";
import type {
  InputDirection,
  LayerKey,
  PredictResponse,
  SceneItem,
} from "../types/studio";
import { formatInteger, formatPercent, formatSeconds } from "../utils/formatters";
import { resolvePrimaryMetricKind } from "../utils/studioState";

interface InspectorMetricsProps {
  scene: SceneItem | null;
  direction: InputDirection;
  result: PredictResponse;
  activeLayer: LayerKey;
}

export function InspectorMetrics({
  scene,
  direction,
  result,
  activeLayer,
}: InspectorMetricsProps) {
  const isReverse = direction === "reverse";
  const ref = result.reference;
  const counts = ref.counts;
  const metrics = ref.metrics;
  const scoringState = ref.scoring_state;
  const primaryMetric = resolvePrimaryMetricKind(scene, ref);
  const splitBadgeText = scene?.category_tr ?? null;
  const actualOrderText = isReverse ? "T2 → T1" : "T1 → T2";

  return (
    <>
      <div className="inspector-section">
        <h3 className="section-heading">
          <span lang="en">TinyCD</span> ·{" "}
          {isReverse ? "Ters sıra · İkili değişim" : "Tek sahne özeti"}
        </h3>

        {primaryMetric === "scene_f1" ? (
          <>
            <div className="metric-primary">
              <span className="metric-primary-label">Sahne F1</span>
              <span className="metric-primary-value mono">
                {formatPercent(metrics?.F1)}
              </span>
              {splitBadgeText && (
                <span className="metric-primary-sub">{splitBadgeText}</span>
              )}
            </div>

            <div className="kv-list">
              <div className="kv-row">
                <span className="kv-key">Sahne IoU</span>
                <span className="kv-val mono">{formatPercent(metrics?.IoU)}</span>
              </div>
              <div className="kv-row">
                <span className="kv-key">Precision</span>
                <span className="kv-val mono">{formatPercent(metrics?.Precision)}</span>
              </div>
              <div className="kv-row">
                <span className="kv-key">Recall</span>
                <span className="kv-val mono">{formatPercent(metrics?.Recall)}</span>
              </div>
              {scoringState === "no_change" && (
                <div className="kv-row">
                  <span className="kv-key">Yanlış alarm (FP)</span>
                  <span className="kv-val mono">{formatInteger(counts?.fp)} px</span>
                </div>
              )}
              <div className="kv-row">
                <span className="kv-key">İşaretlenen alan</span>
                <span className="kv-val mono">
                  {formatPercent(result.summary.changed_ratio)}
                </span>
              </div>
              <div className="kv-row">
                <span className="kv-key">İşaretlenen piksel</span>
                <span className="kv-val mono">
                  {formatInteger(result.summary.changed_pixels)} /{" "}
                  {formatInteger(result.summary.total_pixels)}
                </span>
              </div>
              <div className="kv-row">
                <span className="kv-key">
                  En az {result.summary.regions_min_pixels} px kümeler
                </span>
                <span className="kv-val mono">
                  {formatInteger(result.summary.region_count)} bölge
                </span>
              </div>
            </div>
            <p className="subtle-footnote">
              Bağlı piksel kümesi sayısıdır; bina adedi olarak yorumlanmamalıdır.
            </p>
          </>
        ) : (
          <>
            <div className="metric-primary">
              <span className="metric-primary-label">İşaretlenen alan</span>
              <span className="metric-primary-value mono">
                {formatPercent(result.summary.changed_ratio)}
              </span>
              <span className="metric-primary-sub tabular-nums">
                {formatInteger(result.summary.changed_pixels)} /{" "}
                {formatInteger(result.summary.total_pixels)} px
              </span>
            </div>

            <div className="kv-list">
              <div className="kv-row">
                <span className="kv-key">
                  En az {result.summary.regions_min_pixels} px kümeler
                </span>
                <span className="kv-val mono">
                  {formatInteger(result.summary.region_count)} bölge
                </span>
              </div>
            </div>
            <p className="subtle-footnote">
              Bağlı piksel kümesi sayısıdır; bina adedi olarak yorumlanmamalıdır.
            </p>

            {ref.error_tr && (
              <div className="notice-box notice-err">
                <Warning
                  size={14}
                  weight="fill"
                  style={{ verticalAlign: "-2px", marginRight: 6 }}
                />
                {ref.error_tr}
              </div>
            )}

            {!ref.available && !ref.error_tr && (
              <div className="notice-box">
                Bu sahnede referans maskesi yok; doğruluk metriği üretilmez.
              </div>
            )}

            {ref.available && scoringState === "all_excluded" && (
              <div className="notice-box notice-warn">
                <strong>Değerlendirilemez:</strong> Referans maskesindeki tüm pikseller
                değerlendirme dışı (255) sınıfındadır.
              </div>
            )}

            {ref.available && scoringState === "partial_or_unknown" && (
              <>
                <div className="kv-list">
                  <div className="kv-row">
                    <span className="kv-key">Recall</span>
                    <span className="kv-val mono">{formatPercent(metrics?.Recall)}</span>
                  </div>
                </div>
                <div className="notice-box notice-warn">
                  Referans kapsamı kısmi veya bilinmiyor ({ref.coverage}); FP, F1, IoU ve
                  Precision gösterilmez.
                </div>
              </>
            )}

            {ref.available &&
              (scoringState === "has_change" || scoringState === "no_change") && (
                <div className="kv-list">
                  <div className="kv-row">
                    <span className="kv-key">Sahne F1</span>
                    <span className="kv-val mono">{formatPercent(metrics?.F1)}</span>
                  </div>
                  <div className="kv-row">
                    <span className="kv-key">Sahne IoU</span>
                    <span className="kv-val mono">{formatPercent(metrics?.IoU)}</span>
                  </div>
                  {scoringState === "no_change" && (
                    <div className="kv-row">
                      <span className="kv-key">Yanlış alarm (FP)</span>
                      <span className="kv-val mono">{formatInteger(counts?.fp)} px</span>
                    </div>
                  )}
                </div>
              )}
          </>
        )}

        {ref.warning_tr && (
          <div className="notice-box notice-warn">{ref.warning_tr}</div>
        )}

        {ref.scope_note_tr && (
          <p className="subtle-footnote">{ref.scope_note_tr}</p>
        )}

        {(isReverse || activeLayer === "reference" || ref.is_manual_external) && (
          <p className="subtle-footnote">
            <Info size={13} style={{ verticalAlign: "-2px", marginRight: 5 }} />
            {ref.direction_note_tr}
          </p>
        )}
      </div>

      <details className="inspector-details">
        <summary>
          <span>Piksel dökümü</span>
          <CaretDown size={14} aria-hidden="true" />
        </summary>
        <div className="inspector-details-body">
          <div className="kv-list">
            {ref.available && scoringState !== "all_excluded" && (
              <>
                {primaryMetric !== "scene_f1" && ref.full_coverage && (
                  <div className="kv-row">
                    <span className="kv-key">Precision</span>
                    <span className="kv-val mono">{formatPercent(metrics?.Precision)}</span>
                  </div>
                )}
                {primaryMetric !== "scene_f1" && (
                  <div className="kv-row">
                    <span className="kv-key">Recall</span>
                    <span className="kv-val mono">{formatPercent(metrics?.Recall)}</span>
                  </div>
                )}
                {!isReverse && counts && counts.lost_pixels !== null && (
                  <div className="kv-row">
                    <span className="kv-key">Kayıp yapı recall</span>
                    <span className="kv-val mono">{formatPercent(metrics?.lost_recall)}</span>
                  </div>
                )}
                {!isReverse && counts && counts.new_pixels !== null && (
                  <div className="kv-row">
                    <span className="kv-key">Yeni yapı recall</span>
                    <span className="kv-val mono">{formatPercent(metrics?.new_recall)}</span>
                  </div>
                )}
                <div className="kv-row">
                  <span className="kv-key">Doğru tespit (TP)</span>
                  <span className="kv-val mono">{formatInteger(counts?.tp)} px</span>
                </div>
                {ref.full_coverage && (
                  <div className="kv-row">
                    <span className="kv-key">Fazladan (FP)</span>
                    <span className="kv-val mono">{formatInteger(counts?.fp)} px</span>
                  </div>
                )}
                <div className="kv-row">
                  <span className="kv-key">Kaçırılan (FN)</span>
                  <span className="kv-val mono">{formatInteger(counts?.fn)} px</span>
                </div>
              </>
            )}

            {counts && (
              <>
                <div className="kv-row">
                  <span className="kv-key">Hariç (255)</span>
                  <span className="kv-val mono">{formatInteger(counts.excluded_pixels)} px</span>
                </div>
                <div className="kv-row">
                  <span className="kv-key">Geçerli alan</span>
                  <span className="kv-val mono">{formatInteger(counts.valid_pixels)} px</span>
                </div>
              </>
            )}

            <div className="kv-row">
              <span className="kv-key">
                Küme pikseli (&ge; {result.summary.regions_min_pixels} px)
              </span>
              <span className="kv-val mono">
                {formatInteger(result.summary.filtered_region_pixels)} px
              </span>
            </div>
            <div className="kv-row">
              <span className="kv-key">Karar kuralı</span>
              <span className="kv-val mono">p &gt; 0,5 · {actualOrderText}</span>
            </div>
            <div className="kv-row">
              <span className="kv-key">Çıkarım süresi</span>
              <span className="kv-val mono">
                {formatSeconds(result.elapsed_seconds)} ({result.image.tiles} parça)
              </span>
            </div>
          </div>
        </div>
      </details>
    </>
  );
}
