export type SceneGroupId =
  | "featured"
  | "external_all"
  | "levir_train"
  | "levir_val"
  | "levir_test";

export type ViewMode = "before" | "swipe" | "after";
export type InputDirection = "forward" | "reverse";
export type LayerKey = "original" | "prediction" | "error" | "reference" | "probability";
export type CompareLayerMode = "prediction" | "error";
export type DownloadKind = "comparison" | "prediction" | "error" | "probability";
export type CompareMethodId = "pixel_diff" | "siamese_unet" | "tinycd";

export interface SceneReferenceMeta {
  expected: boolean;
  available: boolean;
  status: string;
  coverage: string;
  reviewed: boolean;
  source: string;
  is_official_benchmark: boolean;
  scope_note_tr: string;
  warning_tr: string | null;
}

export interface SceneItem {
  id: string;
  group: SceneGroupId;
  order?: number;
  display_name_tr: string;
  scenario_tr: string;
  short_note_tr?: string;
  split_purpose_tr?: string | null;
  city?: string;
  state?: string;
  category_tr?: string;
  t1_date: string | null;
  t2_date: string | null;
  width?: number;
  height?: number;
  target_resolution_m?: number;
  ground_extent_m?: [number, number];
  provider?: string;
  license?: string;
  license_url?: string;
  ready: boolean;
  images: {
    t1: string;
    t2: string;
  };
  reference: SceneReferenceMeta;
}

export interface ScenesResponse {
  group: SceneGroupId;
  count: number;
  source_external_count?: number;
  missing_data?: boolean;
  setup_hint_tr?: string | null;
  split_purpose_tr?: string | null;
  note_tr: string;
  scenes: SceneItem[];
}

export interface HealthResponse {
  status: string;
  ready: boolean;
  reason_tr: string | null;
  model: {
    name: string;
    role: string;
    checkpoint_file: string;
    epoch: number;
    threshold: number;
    decision: string;
    direction: string;
    loaded: boolean;
  };
  siamese_available: boolean;
  retention: {
    max_results: number;
    ttl_seconds: number;
    active_results: number;
  };
}

export interface PredictionSummary {
  changed_pixels: number;
  total_pixels: number;
  changed_ratio: number;
  regions_min_pixels: number;
  region_count: number;
  filtered_region_pixels: number;
}

export interface ReferenceCounts {
  tp: number;
  fp: number | null;
  fn: number;
  lost_hits: number | null;
  lost_pixels: number | null;
  new_hits: number | null;
  new_pixels: number | null;
  change_pixels: number;
  valid_pixels: number;
  excluded_pixels: number;
  all_excluded: boolean;
  full_coverage: boolean;
}

export interface ReferenceMetrics {
  Precision: number | null;
  Recall: number | null;
  F1: number | null;
  IoU: number | null;
  lost_recall: number | null;
  new_recall: number | null;
}

export interface ResultReferenceInfo {
  status: string;
  available: boolean;
  coverage: string;
  full_coverage: boolean;
  reviewed: boolean;
  is_manual_external: boolean;
  is_official_benchmark: boolean;
  direction_note_tr: string;
  scope_note_tr: string;
  warning_tr: string | null;
  error_tr: string | null;
  scoring_state: "has_change" | "no_change" | "partial_or_unknown" | "all_excluded" | null;
  counts: ReferenceCounts | null;
  metrics: ReferenceMetrics | null;
  class_pixels: Record<"0" | "1" | "2" | "255", number> | null;
}

export interface PredictResponse {
  result_id: string;
  source_kind: "preset" | "upload";
  scene_id: string | null;
  direction: InputDirection;
  input_order: string;
  title: string;
  before_title: string;
  after_title: string;
  scene: SceneItem | null;
  image: {
    width: number;
    height: number;
    tile_size: number;
    tiles: number;
  };
  model: {
    name: string;
    role: string;
    checkpoint_file: string;
    epoch: number;
    threshold: number;
    decision: string;
    default_direction?: string;
    direction: string;
  };
  elapsed_seconds: number;
  summary: PredictionSummary;
  reference: ResultReferenceInfo;
  available_views: string[];
  layers: Partial<Record<"prediction" | "probability" | "error" | "reference", string>>;
  downloads?: Partial<Record<DownloadKind, string>>;
  compare_url: string;
  comparison_download_url: string;
}

export interface CompareMethodItem {
  id: CompareMethodId | string;
  name: string;
  decision_rule: string;
  status: "ready" | "missing" | "invalid" | string;
  unavailable_reason: string | null;
  summary: PredictionSummary | null;
  scoring_state: "has_change" | "no_change" | "partial_or_unknown" | "all_excluded" | null;
  counts: ReferenceCounts | null;
  metrics: ReferenceMetrics | null;
  layers: Partial<Record<"prediction" | "error", string>>;
}

export interface CompareResponse {
  result_id: string;
  direction?: InputDirection;
  input_order?: string;
  reference: ResultReferenceInfo;
  methods: CompareMethodItem[];
  official_benchmark_note_tr: string;
}

export interface BenchmarkMethod {
  id: string;
  name: string;
  role: string;
  pairs: number;
  metrics: {
    F1?: number;
    IoU?: number;
    Precision?: number;
    Recall?: number;
  };
}

export interface BenchmarkResponse {
  dataset: string;
  split: string;
  official_pairs: number;
  official_patches: number;
  sensitivity_pairs: number;
  sensitivity_excluded: string[];
  active_model: {
    role: string;
    name: string;
    checkpoint_file: string;
    checkpoint_sha256: string;
    epoch: number;
    official: {
      pairs: number;
      metrics: Record<string, number>;
    };
    sensitivity: {
      pairs: number;
      metrics: Record<string, number>;
    };
    source_archive: string;
  };
  legacy_model: {
    role: string;
    name: string;
    checkpoint_file: string;
    epoch: number;
    official: {
      pairs: number;
      metrics: Record<string, number>;
    };
    source_archive: string;
  };
  methods: BenchmarkMethod[];
}
