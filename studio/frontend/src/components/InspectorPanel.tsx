import { CaretDown, Info, Stack, Warning, X } from "@phosphor-icons/react";
import { SEMANTIC_COLORS } from "../designSystem";
import type {
  BenchmarkResponse,
  DownloadKind,
  InputDirection,
  LayerKey,
  PredictResponse,
  SceneItem,
} from "../types/studio";
import {
  formatInteger,
  formatOrderedDateSummary,
  formatPercent,
  formatSeconds,
  isBenchmarkModelAligned,
} from "../utils/formatters";
import { isResultValidForSceneAndDirection, resolvePrimaryMetricKind } from "../utils/studioState";

interface InspectorPanelProps {
  scene: SceneItem | null;
  direction: InputDirection;
  result: PredictResponse | null;
  activeLayer: LayerKey;
  onSelectLayer: (layer: LayerKey) => void;
  opacityPercent: number;
  onChangeOpacity: (percent: number) => void;
  benchmark: BenchmarkResponse | null;
  benchmarkError: string | null;
  onDownloadPng?: (kind: DownloadKind) => void;
  downloadingKind?: DownloadKind | null;
  downloadMenuOpen?: boolean;
  onToggleDownloadMenu?: (open: boolean) => void;
  onClose: () => void;
}

export function InspectorPanel({
  scene,
  direction,
  result,
  activeLayer,
  onSelectLayer,
  opacityPercent,
  onChangeOpacity,
  benchmark,
  benchmarkError,
  onDownloadPng,
  downloadingKind = null,
  downloadMenuOpen = false,
  onToggleDownloadMenu,
  onClose,
}: InspectorPanelProps) {
  const isReverse = direction === "reverse";
  const activeResult = isResultValidForSceneAndDirection(result, scene?.id ?? null, direction)
    ? result
    : null;
  const ref = activeResult?.reference ?? null;
  const counts = ref?.counts ?? null;
  const metrics = ref?.metrics ?? null;
  const scoringState = ref?.scoring_state ?? null;

  const hasErrorLayer = Boolean(activeResult?.available_views.includes("error") && activeResult.layers.error);
  const hasRefLayer = Boolean(
    !isReverse && activeResult?.available_views.includes("reference") && activeResult.layers.reference,
  );
  const hasProbLayer = Boolean(
    activeResult?.available_views.includes("probability") && activeResult.layers.probability,
  );

  const errorDisabledReason = ref?.error_tr
    ? "Doğrulanamadı"
    : "Referans yok";
  const refDisabledReason = isReverse
    ? "Ters sırada kapalı"
    : ref?.error_tr
      ? "Doğrulanamadı"
      : activeResult?.reference.available
        ? "İkili etiket"
        : "Referans yok";

  const layerOptions: Array<{
    key: LayerKey;
    label: string;
    dotColor?: string;
    enabled: boolean;
    reason?: string;
  }> = [
    { key: "original", label: "Orijinal", enabled: true },
    {
      key: "prediction",
      label: "Tahmin",
      dotColor: SEMANTIC_COLORS.prediction,
      enabled: Boolean(activeResult?.layers.prediction),
    },
    {
      key: "error",
      label: "Hata analizi",
      dotColor: SEMANTIC_COLORS.tp,
      enabled: hasErrorLayer,
      reason: hasErrorLayer ? undefined : errorDisabledReason,
    },
    {
      key: "reference",
      label: "Referans",
      dotColor: SEMANTIC_COLORS.refNew,
      enabled: hasRefLayer,
      reason: hasRefLayer ? undefined : refDisabledReason,
    },
    {
      key: "probability",
      label: "Olasılık",
      dotColor: SEMANTIC_COLORS.fp,
      enabled: hasProbLayer,
    },
  ];

  const orderedDateText = scene
    ? formatOrderedDateSummary(scene.t1_date, scene.t2_date, direction)
    : null;
  const modelAligned = isBenchmarkModelAligned(benchmark, activeResult);
  const primaryMetric = resolvePrimaryMetricKind(scene, ref);
  const splitBadgeText = scene?.category_tr ?? null;
  const actualOrderText = isReverse ? "T2 → T1" : "T1 → T2";
  // Keep optional download props referenced until Commit 2 wires the dropdown UI.
  void onDownloadPng;
  void downloadingKind;
  void downloadMenuOpen;
  void onToggleDownloadMenu;

  return (
    <aside className="inspector-gutter" aria-label="Katmanlar ve sonuçlar">
      <div className="inspector-card">
        <div className="inspector-header">
          <h2 className="inspector-title">Katmanlar ve sonuçlar</h2>
          <button
            type="button"
            className="icon-btn"
            aria-label="Katmanlar ve sonuçlar panelini kapat"
            title="Paneli kapat"
            onClick={onClose}
          >
            <X size={17} aria-hidden="true" />
          </button>
        </div>

        <div className="inspector-scroll">
          {!activeResult ? (
            <div className="inspector-section">
              <div className="kv-list">
                {scene && (
                  <>
                    <div className="kv-row">
                      <span className="kv-key">Sahne</span>
                      <span className="kv-val">{scene.display_name_tr}</span>
                    </div>
                    {orderedDateText && (
                      <div className="kv-row">
                        <span className="kv-key">Girdi sırası</span>
                        <span className="kv-val tabular-nums">
                          {orderedDateText}
                          {isReverse ? " (Ters sıra)" : ""}
                        </span>
                      </div>
                    )}
                    {scene.provider && (
                      <div className="kv-row">
                        <span className="kv-key">Kaynak</span>
                        <span className="kv-val">{scene.provider}</span>
                      </div>
                    )}
                    {scene.width && scene.height && (
                      <div className="kv-row">
                        <span className="kv-key">Görüntü</span>
                        <span className="kv-val tabular-nums">
                          {scene.width} × {scene.height} px
                        </span>
                      </div>
                    )}
                    {scene.category_tr && (
                      <div className="kv-row">
                        <span className="kv-key">Bölüm</span>
                        <span className="kv-val">{scene.category_tr}</span>
                      </div>
                    )}
                  </>
                )}
              </div>

              <div className="notice-box">
                {isReverse ? (
                  <>
                    <strong>Ters sıra ({actualOrderText})</strong> etkin. Bu sıra için henüz
                    tahmin çalıştırılmadı; <strong>Değişimi göster</strong> ile{" "}
                    <span lang="en">TinyCD</span> tahminini başlatın.
                  </>
                ) : (
                  <>
                    İki tarihi karşılaştırın. Hazır olduğunuzda{" "}
                    <strong>Değişimi göster</strong> ile <span lang="en">TinyCD</span> tahminini
                    başlatın.
                  </>
                )}
              </div>
            </div>
          ) : (
            <>
              <div className="inspector-section">
                <h3 className="section-heading">Katmanlar</h3>
                <div className="layer-list" role="group" aria-label="Analiz katmanları">
                  {layerOptions.map((opt) => (
                    <button
                      key={opt.key}
                      type="button"
                      className="layer-option"
                      disabled={!opt.enabled}
                      aria-pressed={activeLayer === opt.key}
                      title={opt.enabled ? opt.label : `${opt.label}: ${opt.reason ?? "Kullanılamıyor"}`}
                      onClick={() => onSelectLayer(opt.key)}
                    >
                      <span className="layer-option-left">
                        {opt.dotColor ? (
                          <span
                            className="layer-dot"
                            style={{ background: opt.dotColor }}
                            aria-hidden="true"
                          />
                        ) : (
                          <Stack size={14} weight="regular" aria-hidden="true" />
                        )}
                        <span>{opt.label}</span>
                      </span>
                      {!opt.enabled && opt.reason && (
                        <span className="layer-disabled-reason">{opt.reason}</span>
                      )}
                    </button>
                  ))}
                </div>

                <div className="opacity-control">
                  <div className="opacity-header">
                    <label htmlFor="studio-opacity-slider">Katman opaklığı</label>
                    <span className="mono">%{opacityPercent}</span>
                  </div>
                  <input
                    id="studio-opacity-slider"
                    type="range"
                    className="opacity-slider"
                    min={0}
                    max={100}
                    step={1}
                    value={opacityPercent}
                    disabled={activeLayer === "original"}
                    onChange={(e) => onChangeOpacity(Number(e.target.value))}
                  />
                </div>
              </div>

              <div className="inspector-section">
                <h3 className="section-heading">
                  <span lang="en">TinyCD</span> · {isReverse ? "Ters sıra · İkili değişim" : "Tek sahne özeti"}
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
                          {formatPercent(activeResult.summary.changed_ratio)}
                        </span>
                      </div>
                      <div className="kv-row">
                        <span className="kv-key">İşaretlenen piksel</span>
                        <span className="kv-val mono">
                          {formatInteger(activeResult.summary.changed_pixels)} /{" "}
                          {formatInteger(activeResult.summary.total_pixels)}
                        </span>
                      </div>
                      <div className="kv-row">
                        <span className="kv-key">
                          En az {activeResult.summary.regions_min_pixels} px kümeler
                        </span>
                        <span className="kv-val mono">
                          {formatInteger(activeResult.summary.region_count)} bölge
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
                        {formatPercent(activeResult.summary.changed_ratio)}
                      </span>
                      <span className="metric-primary-sub tabular-nums">
                        {formatInteger(activeResult.summary.changed_pixels)} /{" "}
                        {formatInteger(activeResult.summary.total_pixels)} px
                      </span>
                    </div>

                    <div className="kv-list">
                      <div className="kv-row">
                        <span className="kv-key">
                          En az {activeResult.summary.regions_min_pixels} px kümeler
                        </span>
                        <span className="kv-val mono">
                          {formatInteger(activeResult.summary.region_count)} bölge
                        </span>
                      </div>
                    </div>
                    <p className="subtle-footnote">
                      Bağlı piksel kümesi sayısıdır; bina adedi olarak yorumlanmamalıdır.
                    </p>

                    {ref?.error_tr && (
                      <div className="notice-box notice-err">
                        <Warning
                          size={14}
                          weight="fill"
                          style={{ verticalAlign: "-2px", marginRight: 6 }}
                        />
                        {ref.error_tr}
                      </div>
                    )}

                    {ref && !ref.available && !ref.error_tr && (
                      <div className="notice-box">
                        Bu sahnede referans maskesi yok; doğruluk metriği üretilmez.
                      </div>
                    )}

                    {ref?.available && scoringState === "all_excluded" && (
                      <div className="notice-box notice-warn">
                        <strong>Değerlendirilemez:</strong> Referans maskesindeki tüm pikseller
                        değerlendirme dışı (255) sınıfındadır.
                      </div>
                    )}

                    {ref?.available && scoringState === "partial_or_unknown" && (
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

                    {ref?.available &&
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

                {ref?.warning_tr && (
                  <div className="notice-box notice-warn">{ref.warning_tr}</div>
                )}

                {ref?.scope_note_tr && (
                  <p className="subtle-footnote">{ref.scope_note_tr}</p>
                )}

                {ref && (isReverse || activeLayer === "reference" || ref.is_manual_external) && (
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
                    {ref?.available && scoringState !== "all_excluded" && (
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
                      <span className="kv-key">Küme pikseli (&ge; {activeResult.summary.regions_min_pixels} px)</span>
                      <span className="kv-val mono">
                        {formatInteger(activeResult.summary.filtered_region_pixels)} px
                      </span>
                    </div>
                    <div className="kv-row">
                      <span className="kv-key">Karar kuralı</span>
                      <span className="kv-val mono">p &gt; 0,5 · {actualOrderText}</span>
                    </div>
                    <div className="kv-row">
                      <span className="kv-key">Çıkarım süresi</span>
                      <span className="kv-val mono">
                        {formatSeconds(activeResult.elapsed_seconds)} ({activeResult.image.tiles} parça)
                      </span>
                    </div>
                  </div>
                </div>
              </details>
            </>
          )}

          <details className="inspector-details">
            <summary>
              <span>Resmi LEVIR-CD test arşivi</span>
              <CaretDown size={14} aria-hidden="true" />
            </summary>
            <div className="inspector-details-body">
              {benchmarkError && <div className="notice-box notice-err">{benchmarkError}</div>}
              {!benchmark && !benchmarkError && (
                <p className="subtle-footnote">Arşiv özeti yükleniyor...</p>
              )}
              {benchmark && (
                <>
                  {!modelAligned && (
                    <div className="notice-box notice-warn">
                      Arşivdeki varsayılan model kimliği etkin tahmin modeliyle uyuşmuyor.
                    </div>
                  )}
                  <p className="subtle-footnote">
                    {benchmark.official_pairs} test çifti · Global değişim F1 (tek sahne sonucundan ayrıdır)
                  </p>
                  <div className="kv-list">
                    {benchmark.methods
                      .filter((m) => m.role !== "legacy_reference")
                      .map((m) => (
                        <div key={m.id} className="kv-row">
                          <span className="kv-key">{m.name}</span>
                          <span className="kv-val mono">{formatPercent(m.metrics.F1)}</span>
                        </div>
                      ))}
                  </div>
                </>
              )}
            </div>
          </details>
        </div>
      </div>
    </aside>
  );
}
