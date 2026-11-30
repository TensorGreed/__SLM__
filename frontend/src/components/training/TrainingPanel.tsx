/**
 * Training orchestrator panel — config editor, run launcher, live metrics, checkpoints, and post-run review.
 */

import { useEffect, useMemo, useRef, useState } from 'react';

import api from '../../api/client';
import type { ErrorEnvelope } from '../../api/errors';
import { parseErrorEnvelope } from '../../api/errors';
import type { Job as JobShape } from '../../api/jobs';
import { useJobsStore } from '../../stores/jobsStore';
import { toast } from '../../stores/toastStore';
import ErrorPanel from '../shared/ErrorPanel';
import StepFooter from '../shared/StepFooter';
import { ReadinessPanel } from '../shared/ReadinessPanel';
import ExperimentCompare from './ExperimentCompare';
import HardwareRecommenderModal from './HardwareRecommenderModal';
import type { RecommendationResult } from './HardwareRecommenderModal';
import CloudBurstPlanningSection from './CloudBurstPlanningSection';
import TrainingRunView from './TrainingRunView';
import TrainingRunsList from './TrainingRunsList';
import TrainingValidationSection from './TrainingValidationSection';
import TrainingAdvancedPeftSection from './TrainingAdvancedPeftSection';
import TrainingModelEssentialsSection from './TrainingModelEssentialsSection';
import TrainingModeSection from './TrainingModeSection';
import TrainingMultiSeedSection from './TrainingMultiSeedSection';
import TrainForm, { type TrainReadiness } from './TrainForm';
import { useTrainingConfigForm } from './useTrainingConfigForm';
import PreRunConfirmModal from './PreRunConfirmModal';
import QuickCpuRunCard from './QuickCpuRunCard';
import { buildQuickCpuRunConfig, quickRunEstimateText } from './quickCpuRun';
import { fetchQuickCpuRunPlan, type QuickCpuRunPlan } from '../../api/quickCpuRun';
import { buildWsUrl } from '../../utils/ws';
import {
    fetchOverrides,
    TRAINING_OVERRIDES_APPLIED_EVENT,
    type TrainingOverridesAppliedDetail,
} from '../../api/trainingConfigGaps';
import './TrainingPanel.css';
import './WaveDPanels.css';
import type {
  TrainingPanelProps,
  Experiment,
  TrainingMetric,
  TrainingEffectiveConfigResponse,
  TrainingPreflightReport,
  TrainingPreflightPreviewResponse,
  TrainingExperimentPreflightResponse,
  TrainingPreflightPlanSuggestion,
  TrainingPreflightPlanReport,
  TrainingPreflightPlanResponse,
  TrainingPreferencesResponse,
  TrainingRuntimeCatalogResponse,
  TrainingObservabilitySummary,
  TrainingObservabilityResponse,
  VibeCheckSnapshot,
  VibeCheckTimelineResponse,
  TrainingRecipe,
  TrainingRecipeCatalogResponse,
  TrainingRecipeResolveResponse,
  ModelWizardRecommendation,
  ModelWizardResponse,
  ModelBenchmarkSweepResponse,
  ModelBenchmarkHistoryRun,
  ModelBenchmarkHistoryResponse,
  ModelIntrospectionSummary,
  ModelIntrospectionResponse,
} from './trainingPanelTypes';
import {
  PLAN_PROFILE_STORAGE_PREFIX,
  parseMetricFromLogLine,
  describeWarmStartReason,
  asStringList,
  parseBool,
  type ConfigFieldKey,
  untouchedConfig,
  type ModelSelectionApplySource,
  buildModelSelectionSummary,
  buildPreflightContractDetails,
  hoursFromSeconds,
  timeLimitSecondsFromHours,
  finalizeRunnerLogs,
  metricsAfterHistoryFetch,
} from './trainingPanelUtils';


/** Config keys the backend adds on create (not form fields); they do not block reusing a waiting run. */
const BACKEND_CREATE_STAMPS: ReadonlySet<string> = new Set([
  '_curriculum_auto_defaulted',
  '_auto_rag_auto_defaulted',
  'auto_rag',
  '_output_dir_archived',
]);


/** Unsaved Train form edits per project, this browser tab only (phase 7b, gap N5). Every access is guarded. */
const TRAIN_DRAFT_PREFIX = 'brewslm.trainDraft.';
function readTrainDraft(projectId: number): string | null {
  try {
    return window.sessionStorage.getItem(`${TRAIN_DRAFT_PREFIX}${projectId}`);
  } catch {
    return null;
  }
}
function writeTrainDraft(projectId: number, body: string): void {
  try {
    window.sessionStorage.setItem(`${TRAIN_DRAFT_PREFIX}${projectId}`, body);
  } catch {
    // storage full or blocked: the draft is a convenience
  }
}
function clearTrainDraft(projectId: number): void {
  try {
    window.sessionStorage.removeItem(`${TRAIN_DRAFT_PREFIX}${projectId}`);
  } catch {
    // ignore
  }
}

/** The draft's non-config fields, as keys of ``changedDraftKeys``. */
const DRAFT_NAME_KEY = 'name';
const DRAFT_DEFAULTS_KEY = 'useProfileDefaults';
type TrainDraftShape = {
  values: Record<string, unknown>;
  useProfileDefaults: boolean;
  touched: Record<string, boolean>;
  name: string;
};
function sameValue(a: unknown, b: unknown): boolean {
  return JSON.stringify(a ?? null) === JSON.stringify(b ?? null);
}
/** The fields the user changed between a draft's baseline and the draft itself. */
function changedDraftKeys(baseline: TrainDraftShape, draft: TrainDraftShape): string[] {
  const keys = new Set([...Object.keys(baseline.values), ...Object.keys(draft.values)]);
  // ``auto_epochs`` follows the epochs field (an edit turns it off), so it is never an edit of its own.
  const changed = [...keys].filter((key) => key !== 'auto_epochs' && !sameValue(baseline.values[key], draft.values[key]));
  if ((baseline.name ?? '') !== (draft.name ?? '')) changed.push(DRAFT_NAME_KEY);
  if (baseline.useProfileDefaults !== draft.useProfileDefaults) changed.push(DRAFT_DEFAULTS_KEY);
  return changed;
}
function parseTrainDraft(body: string | null): { baseline: TrainDraftShape; draft: TrainDraftShape } | null {
  if (!body) return null;
  try {
    const parsed = JSON.parse(body) as { v?: unknown; baseline?: unknown; draft?: unknown };
    const valid = (snap: unknown): snap is TrainDraftShape => Boolean(snap) && typeof snap === 'object'
      && typeof (snap as TrainDraftShape).values === 'object' && (snap as TrainDraftShape).values !== null;
    if (parsed?.v !== 2 || !valid(parsed.baseline) || !valid(parsed.draft)) return null;
    const norm = (snap: TrainDraftShape): TrainDraftShape => ({
      values: snap.values,
      useProfileDefaults: snap.useProfileDefaults !== false,
      touched: snap.touched && typeof snap.touched === 'object' ? snap.touched : {},
      name: typeof snap.name === 'string' ? snap.name : '',
    });
    return { baseline: norm(parsed.baseline), draft: norm(parsed.draft) };
  } catch {
    return null;
  }
}
/** A draft key as the notice names it. */
function draftFieldLabel(key: string): string {
  if (key === DRAFT_NAME_KEY) return 'run name';
  if (key === DRAFT_DEFAULTS_KEY) return 'the profile-defaults switch';
  if (key === 'num_epochs') return 'epochs';
  return key.replace(/_/g, ' ');
}

export default function TrainingPanel({
  projectId,
  onNextStep,
  title = 'Training runs',
  hideStepFooter = false,
  moreOptions = [],
  openSection = null,
  taskShapeLabel = 'Not set',
  defaultBaseModel = null,
  afterForm = null,
}: TrainingPanelProps) {
  // Which More-options section the form should open (Browse / Change task /
  // Fix); the nonce re-opens an already-open section.
  const [formOpen, setFormOpen] = useState<{ id: string | null; nonce: number }>({ id: openSection, nonce: 0 });
  const [formCreating, setFormCreating] = useState(false);
  const openFormSection = (id: string) => setFormOpen((prev) => ({ id, nonce: prev.nonce + 1 }));
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [experimentsLoaded, setExperimentsLoaded] = useState(false);
  // Subscribe to the jobs store so each in-flight experiment row
  // can render a live-loss sparkline + kill switch inline (mirrors
  // the bell). The store polls /api/jobs/active every 4s while any
  // training_start job is in-flight; metrics_recent flows through
  // from the experiment's trainer_state.json. Job-by-experiment-id
  // lookup is memoised so per-row render doesn't re-scan the list.
  const allJobs = useJobsStore((s) => s.jobs);
  const jobByExperimentId = useMemo(() => {
    const map = new Map<number, JobShape>();
    for (const j of allJobs) {
      if (j.kind !== 'training_start') continue;
      const expId = (j.params as Record<string, unknown> | undefined)
        ?.experiment_id;
      if (typeof expId === 'number') map.set(expId, j);
    }
    return map;
  }, [allJobs]);
  const [activeExperiment, setActiveExperiment] = useState<Experiment | null>(null);
  const [metrics, setMetrics] = useState<TrainingMetric[]>([]);
  const [trainingLogs, setTrainingLogs] = useState<string[]>([]);
  const [selectedForCompare, setSelectedForCompare] = useState<number[]>([]);
  const [showCompare, setShowCompare] = useState(false);
  const [taskState, setTaskState] = useState<string>('');
  // Diagnostics Intervention B — load-bearing render uses the shared
  // <ErrorPanel>. Some call sites build messages inline (preflight
  // failures with hint lists); those go through ``trainingErrorFromMessage``
  // to wrap as a synthetic envelope.
  const [trainingError, setTrainingError] = useState<ErrorEnvelope | null>(null);

  const [name, setName] = useState('');
  const configForm = useTrainingConfigForm();
  const {
    baseModel,
    setBaseModel,
    trainingMode,
    setTrainingMode,
    trainingRuntimeId,
    setTrainingRuntimeId,
    taskType,
    setTaskType,
    ocrNoiseRate,
    setOcrNoiseRate,
    ocrNoiseCopies,
    setOcrNoiseCopies,
    trainerBackend,
    setTrainerBackend,
    chatTemplate,
    setChatTemplate,
    lr,
    setLr,
    epochs,
    setEpochs,
    batchSize,
    setBatchSize,
    gradientAccumulationSteps,
    setGradientAccumulationSteps,
    maxSeqLength,
    setMaxSeqLength,
    optimizer,
    setOptimizer,
    saveSteps,
    setSaveSteps,
    evalSteps,
    setEvalSteps,
    timeLimitHours,
    setTimeLimitHours,
    sequencePacking,
    setSequencePacking,
    useLora,
    setUseLora,
    curriculum,
    setCurriculum,
    loraR,
    setLoraR,
    loraAlpha,
    setLoraAlpha,
    targetModules,
    setTargetModules,
    fp16,
    setFp16,
    bf16,
    setBf16,
    flashAttention,
    setFlashAttention,
    autoOomRetry,
    setAutoOomRetry,
    maxOomRetries,
    setMaxOomRetries,
    oomRetrySeqShrink,
    setOomRetrySeqShrink,
    gradientCheckpointing,
    setGradientCheckpointing,
    multimodalRequireMedia,
    setMultimodalRequireMedia,
    alignmentAutoFilter,
    setAlignmentAutoFilter,
    alignmentQualityThreshold,
    setAlignmentQualityThreshold,
    alignmentBeta,
    setAlignmentBeta,
    alignmentMaxPromptLength,
    setAlignmentMaxPromptLength,
    alignmentMaxLength,
    setAlignmentMaxLength,
    alignmentMinKeepRatio,
    setAlignmentMinKeepRatio,
    alignmentDatasetPath,
    setAlignmentDatasetPath,
    alignmentIncludePlaygroundFeedback,
    setAlignmentIncludePlaygroundFeedback,
    alignmentPlaygroundMaxPairs,
    setAlignmentPlaygroundMaxPairs,
    observabilityEnabled,
    setObservabilityEnabled,
    observabilityLogSteps,
    setObservabilityLogSteps,
    observabilityMaxLayers,
    setObservabilityMaxLayers,
    observabilityProbeAttention,
    setObservabilityProbeAttention,
    observabilityProbeTopK,
    setObservabilityProbeTopK,
    seed,
    setSeed,
    numSeeds,
    setNumSeeds,
    seedsExplicit,
    setSeedsExplicit,
    parallelSeeds,
    setParallelSeeds,
    setMultiSeedExpanded,
    useProfileDefaults,
    setUseProfileDefaults,
    touchedConfig,
    setTouchedConfig,
    keepAutoEpochs,
    setKeepAutoEpochs,
    autoEpochsOnRef,
    keepAutoEvalCadenceRef,
  } = configForm;
  const [effectivePreview, setEffectivePreview] = useState<TrainingEffectiveConfigResponse | null>(null);
  const [effectivePreviewLoading, setEffectivePreviewLoading] = useState(false);
  const [effectivePreviewError, setEffectivePreviewError] = useState('');
  const [preflightPreview, setPreflightPreview] = useState<TrainingPreflightReport | null>(null);
  const [preflightPreviewLoading, setPreflightPreviewLoading] = useState(false);
  const [preflightPreviewError, setPreflightPreviewError] = useState('');
  const [preflightPlan, setPreflightPlan] = useState<TrainingPreflightPlanReport | null>(null);
  const [preflightPlanLoading, setPreflightPlanLoading] = useState(false);
  const [preflightPlanError, setPreflightPlanError] = useState('');
  const [preferredPlanProfile, setPreferredPlanProfile] = useState('balanced');
  // P20 — pre-run confirm modal state. Holds the experiment whose Start
  // click is awaiting cost-estimate confirmation; cleared on confirm/cancel.
  const [pendingStartExperiment, setPendingStartExperiment] = useState<Experiment | null>(null);
  // Phase 7k: the form's Train opens the launch confirmation on the form's settings; the run is created only
  // on Launch, so Cancel leaves no pending run behind.
  // ``quick``: the Quick real run (CPU) card's launch (phase 7l): created from this exact body, the form is left as it is.
  const [pendingFormLaunch, setPendingFormLaunch] = useState<{ name: string; config: Record<string, unknown>; baseModel: string; quick?: boolean } | null>(null);
  // Phase 7l: what the quick CPU card shows (null until loaded; the card renders only when the server has no CUDA).
  const [quickPlan, setQuickPlan] = useState<QuickCpuRunPlan | null>(null);
  const [trainingWarnings, setTrainingWarnings] = useState<string[]>([]);
  const [runtimeCatalog, setRuntimeCatalog] = useState<TrainingRuntimeCatalogResponse | null>(null);
  const [runtimeCatalogError, setRuntimeCatalogError] = useState('');
  const [trainingRecipes, setTrainingRecipes] = useState<TrainingRecipe[]>([]);
  const [selectedRecipeId, setSelectedRecipeId] = useState('');
  const [recipeResolveLoading, setRecipeResolveLoading] = useState(false);
  const [recipeResolveError, setRecipeResolveError] = useState('');
  const [wizardTargetDevice, setWizardTargetDevice] = useState('laptop');
  const [wizardPrimaryLanguage, setWizardPrimaryLanguage] = useState('english');
  const [wizardVramGb, setWizardVramGb] = useState('8');
  const [wizardTaskProfile, setWizardTaskProfile] = useState('auto');
  const [wizardLoading, setWizardLoading] = useState(false);
  const [wizardError, setWizardError] = useState('');
  const [wizardResult, setWizardResult] = useState<ModelWizardResponse | null>(null);
  const [benchmarkLoading, setBenchmarkLoading] = useState(false);
  const [benchmarkError, setBenchmarkError] = useState('');
  const [benchmarkResult, setBenchmarkResult] = useState<ModelBenchmarkSweepResponse | null>(null);
  const [benchmarkHistory, setBenchmarkHistory] = useState<ModelBenchmarkHistoryRun[]>([]);
  const [baseModelIntrospection, setBaseModelIntrospection] = useState<ModelIntrospectionSummary | null>(null);
  const [baseModelIntrospectionLoading, setBaseModelIntrospectionLoading] = useState(false);
  const [baseModelIntrospectionError, setBaseModelIntrospectionError] = useState('');
  const [observabilitySummary, setObservabilitySummary] = useState<TrainingObservabilitySummary | null>(null);
  const [observabilityRecentCount, setObservabilityRecentCount] = useState(0);
  const [observabilityError, setObservabilityError] = useState('');
  const [observabilityLoading, setObservabilityLoading] = useState(false);
  const [vibeTimeline, setVibeTimeline] = useState<VibeCheckSnapshot[]>([]);
  const [vibeSelectedIndex, setVibeSelectedIndex] = useState(0);
  const [vibeConfig, setVibeConfig] = useState<VibeCheckTimelineResponse['config'] | null>(null);
  const [vibeError, setVibeError] = useState('');
  const [vibeLoading, setVibeLoading] = useState(false);
  const [showHardwareModal, setShowHardwareModal] = useState(false);


  const activeExperimentKey = activeExperiment ? `${activeExperiment.id}:${activeExperiment.status}` : '';
  const isAlignmentMode = trainingMode === 'dpo' || trainingMode === 'orpo';


  const runtimeOptions = Array.isArray(runtimeCatalog?.runtimes) ? runtimeCatalog.runtimes : [];
  const selectedRuntimeCatalogId =
    trainingRuntimeId === 'auto'
      ? String(runtimeCatalog?.default_runtime_id || '').trim().toLowerCase()
      : String(trainingRuntimeId || '').trim().toLowerCase();
  const selectedRuntimeSpec =
    runtimeOptions.find(
      (item) => String(item.runtime_id || '').trim().toLowerCase() === selectedRuntimeCatalogId,
    ) || null;
  const selectedRuntimeModalities = asStringList(selectedRuntimeSpec?.supported_modalities);
  const selectedRuntimeModalitiesDeclared = parseBool(
    selectedRuntimeSpec?.declares_supported_modalities,
  );

  const preflightContractDetails = useMemo(() => buildPreflightContractDetails(preflightPreview), [preflightPreview]);


  const modelSelectionSummary = useMemo(() => buildModelSelectionSummary(wizardResult, benchmarkResult, benchmarkHistory, baseModel), [wizardResult, benchmarkResult, benchmarkHistory, baseModel]);

  /** ``allFields``: every field the form holds, whatever the profile-defaults switch says (the unsaved-edits
   *  draft, phase 7b); the create body never passes it. */
  const buildTrainingConfigPayload = (opts?: { allFields?: boolean }): Record<string, unknown> => {
    const learningRate = Number.parseFloat(lr);
    const retryShrink = Number.parseFloat(oomRetrySeqShrink);
    const alignmentThreshold = Number.parseFloat(alignmentQualityThreshold);
    const alignmentBetaValue = Number.parseFloat(alignmentBeta);
    const alignmentPromptLengthValue = Number.parseInt(alignmentMaxPromptLength, 10);
    const alignmentMaxLengthValue = Number.parseInt(alignmentMaxLength, 10);
    const alignmentKeepRatio = Number.parseFloat(alignmentMinKeepRatio);
    const alignmentFeedbackMaxPairsValue = Number.parseInt(alignmentPlaygroundMaxPairs, 10);
    const parsedTargetModules = targetModules
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);

    const config: Record<string, unknown> = {
      base_model: baseModel,
    };
    const includeField = (key: ConfigFieldKey): boolean => Boolean(opts?.allFields) || !useProfileDefaults || touchedConfig[key];
    if (includeField('training_mode')) config.training_mode = trainingMode;
    if (includeField('training_runtime_id')) config.training_runtime_id = trainingRuntimeId;
    if (includeField('task_type')) config.task_type = taskType;
    if (taskType === 'token_classification' && ocrNoiseRate > 0) {
      config.ocr_noise_augment_rate = ocrNoiseRate;
      config.ocr_noise_augment_copies = ocrNoiseCopies;
    }
    if (includeField('trainer_backend')) config.trainer_backend = trainerBackend;
    if (includeField('chat_template')) config.chat_template = chatTemplate;
    if (includeField('learning_rate')) config.learning_rate = learningRate;
    // An epoch count the user actually sends is explicit; otherwise the
    // trainer scales epochs to the dataset size (backend auto_epochs).
    // A fill from a config with auto epochs on (keepAutoEpochs) keeps it on until the user edits epochs: neither
    // the form's epoch count nor its gradient accumulation (auto shrinks it on small data) is sent then. The
    // all-fields snapshot (draft) records the state as ``auto_epochs`` instead.
    const autoEpochsOn = keepAutoEpochs && !touchedConfig.num_epochs;
    const epochsExplicit = autoEpochsOn ? false : (!useProfileDefaults || touchedConfig.num_epochs);
    if (opts?.allFields) {
      config.num_epochs = epochs;
      config.auto_epochs = !epochsExplicit;
    } else if (epochsExplicit) {
      config.num_epochs = epochs;
      config.auto_epochs = false;
    }
    if (includeField('batch_size')) config.batch_size = batchSize;
    if (opts?.allFields || (autoEpochsOn ? touchedConfig.gradient_accumulation_steps : includeField('gradient_accumulation_steps'))) {
      config.gradient_accumulation_steps = gradientAccumulationSteps;
    }
    if (includeField('max_seq_length')) config.max_seq_length = maxSeqLength;
    if (includeField('optimizer')) config.optimizer = optimizer;
    const autoEvalCadenceOn = !opts?.allFields && keepAutoEvalCadenceRef.current
      && !touchedConfig.save_steps && !touchedConfig.eval_steps;
    if (includeField('save_steps') && !autoEvalCadenceOn) config.save_steps = saveSteps;
    if (includeField('eval_steps') && !autoEvalCadenceOn) config.eval_steps = evalSteps;
    // An explicit per-run time limit is always sent; blank keeps the server's.
    const limitSeconds = timeLimitSecondsFromHours(timeLimitHours);
    if (typeof limitSeconds === 'number') config.external_timeout_seconds = limitSeconds;
    if (includeField('sequence_packing')) config.sequence_packing = sequencePacking;
    if (includeField('use_lora')) config.use_lora = useLora;
    // Phase 6d — only forward curriculum when the user has explicitly
    // touched it. Leaving it unset lets the backend's auto-default
    // heuristic fire (on for thin classification projects, off
    // otherwise); sending false explicitly would clobber that.
    if (includeField('curriculum')) config.curriculum = curriculum;
    if (includeField('lora_r')) config.lora_r = loraR;
    if (includeField('lora_alpha')) config.lora_alpha = loraAlpha;
    // Empty = auto: the trainer adapts every linear layer on small models and
    // q_proj/v_proj on larger ones. "all-linear" / "auto" are sent as keywords.
    if (includeField('target_modules') && parsedTargetModules.length > 0) {
      const keyword = parsedTargetModules.length === 1 ? parsedTargetModules[0].toLowerCase() : '';
      config.target_modules = keyword === 'all-linear' || keyword === 'auto' ? keyword : parsedTargetModules;
    }
    if (includeField('fp16')) config.fp16 = fp16;
    if (includeField('bf16')) config.bf16 = bf16;
    if (includeField('flash_attention')) config.flash_attention = flashAttention;
    if (includeField('auto_oom_retry')) config.auto_oom_retry = autoOomRetry;
    if (includeField('max_oom_retries')) config.max_oom_retries = maxOomRetries;
    if (includeField('oom_retry_seq_shrink') && Number.isFinite(retryShrink)) {
      config.oom_retry_seq_shrink = retryShrink;
    }
    if (includeField('gradient_checkpointing')) config.gradient_checkpointing = gradientCheckpointing;
    if (includeField('multimodal_require_media')) config.multimodal_require_media = multimodalRequireMedia;
    if (includeField('alignment_auto_filter')) config.alignment_auto_filter = alignmentAutoFilter;
    if (includeField('alignment_quality_threshold') && Number.isFinite(alignmentThreshold)) {
      config.alignment_quality_threshold = alignmentThreshold;
    }
    if (includeField('alignment_beta') && Number.isFinite(alignmentBetaValue)) {
      config.alignment_beta = alignmentBetaValue;
    }
    if (includeField('alignment_max_prompt_length') && Number.isFinite(alignmentPromptLengthValue)) {
      config.alignment_max_prompt_length = alignmentPromptLengthValue;
    }
    if (includeField('alignment_max_length') && Number.isFinite(alignmentMaxLengthValue)) {
      config.alignment_max_length = alignmentMaxLengthValue;
    }
    if (includeField('alignment_min_keep_ratio') && Number.isFinite(alignmentKeepRatio)) {
      config.alignment_min_keep_ratio = alignmentKeepRatio;
    }
    if (includeField('alignment_dataset_path')) {
      config.alignment_dataset_path = alignmentDatasetPath.trim();
    }
    if (includeField('alignment_include_playground_feedback')) {
      config.alignment_include_playground_feedback = alignmentIncludePlaygroundFeedback;
    }
    if (includeField('alignment_playground_max_pairs') && Number.isFinite(alignmentFeedbackMaxPairsValue)) {
      config.alignment_playground_max_pairs = alignmentFeedbackMaxPairsValue;
    }
    if (includeField('observability_enabled')) config.observability_enabled = observabilityEnabled;
    if (includeField('observability_log_steps')) config.observability_log_steps = observabilityLogSteps;
    if (includeField('observability_max_layers')) config.observability_max_layers = observabilityMaxLayers;
    if (includeField('observability_probe_attention')) {
      config.observability_probe_attention = observabilityProbeAttention;
    }
    if (includeField('observability_probe_top_k')) config.observability_probe_top_k = observabilityProbeTopK;
    // Quality-Lift phase 7 slice 3 — multi-seed variance reporting.
    // ``seed`` always rides (base PRNG seed; backend defaults to 42
    // matching the schema if we omit it, but explicit keeps the
    // payload deterministic for the user). ``num_seeds`` only when >1
    // — sending 1 every time would clutter the experiment config and
    // confuse drill-down. ``seeds`` (explicit comma list) wins over
    // num_seeds in the backend resolver; only forward when the user
    // typed something parseable. ``parallel_seeds`` only when multi-
    // seed is active — meaningless when num_seeds=1.
    const isMultiSeed = numSeeds > 1;
    const parsedExplicitSeeds = seedsExplicit
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean)
      .map((s) => Number(s))
      .filter((n) => Number.isFinite(n) && Number.isInteger(n));
    if (includeField('seed')) config.seed = seed;
    if (includeField('num_seeds') && isMultiSeed) config.num_seeds = numSeeds;
    if (includeField('seeds') && parsedExplicitSeeds.length > 1) {
      config.seeds = parsedExplicitSeeds;
    }
    if (includeField('parallel_seeds') && (isMultiSeed || parsedExplicitSeeds.length > 1)) {
      config.parallel_seeds = parallelSeeds;
    }
    return config;
  };

  const applySuggestedConfig = (config: Record<string, unknown>) => {
    const parseNumber = (value: unknown, fallback: number): number => {
      const parsed = Number(value);
      return Number.isFinite(parsed) ? parsed : fallback;
    };
    const parseBoolean = (value: unknown, fallback: boolean): boolean => {
      if (typeof value === 'boolean') return value;
      if (typeof value === 'number') return value !== 0;
      if (typeof value === 'string') {
        const token = value.trim().toLowerCase();
        if (['true', '1', 'yes', 'on'].includes(token)) return true;
        if (['false', '0', 'no', 'off', ''].includes(token)) return false;
      }
      return fallback;
    };
    const parseString = (value: unknown, fallback: string): string =>
      typeof value === 'string' && value.trim() ? value : fallback;

    // Phase 7k: only the keys the config names are applied. A field it leaves out keeps the form's value (was:
    // reset to the value this render's closure captured, so a saved override applied a moment earlier, e.g.
    // lora_r 32, went back to 16 when the latest run's config landed next).
    const has = (key: string) => Object.prototype.hasOwnProperty.call(config, key);
    if (typeof config.base_model === 'string' && config.base_model.trim()) setBaseModel(config.base_model);
    if (has('training_mode')) setTrainingMode(parseString(config.training_mode, trainingMode));
    if (has('training_runtime_id')) setTrainingRuntimeId(parseString(config.training_runtime_id, trainingRuntimeId));
    if (has('task_type')) setTaskType(parseString(config.task_type, taskType));
    if (typeof config.ocr_noise_augment_rate === 'number') setOcrNoiseRate(config.ocr_noise_augment_rate);
    if (typeof config.ocr_noise_augment_copies === 'number') setOcrNoiseCopies(config.ocr_noise_augment_copies);
    if (has('trainer_backend')) setTrainerBackend(parseString(config.trainer_backend, trainerBackend));
    if (has('chat_template')) setChatTemplate(parseString(config.chat_template, chatTemplate));
    if (has('learning_rate')) setLr(String(config.learning_rate ?? lr));
    if (has('num_epochs')) setEpochs(Math.max(1, parseNumber(config.num_epochs, epochs)));
    if (has('batch_size')) setBatchSize(Math.max(1, parseNumber(config.batch_size, batchSize)));
    if (has('gradient_accumulation_steps')) setGradientAccumulationSteps(Math.max(1, parseNumber(config.gradient_accumulation_steps, gradientAccumulationSteps)));
    if (has('max_seq_length')) setMaxSeqLength(Math.max(128, parseNumber(config.max_seq_length, maxSeqLength)));
    if (has('optimizer')) setOptimizer(parseString(config.optimizer, optimizer));
    if (has('save_steps')) setSaveSteps(Math.max(1, parseNumber(config.save_steps, saveSteps)));
    if (has('eval_steps')) setEvalSteps(Math.max(1, parseNumber(config.eval_steps, evalSteps)));
    if (has('external_timeout_seconds')) setTimeLimitHours(hoursFromSeconds(config.external_timeout_seconds));
    if (has('sequence_packing')) setSequencePacking(parseBoolean(config.sequence_packing, sequencePacking));
    if (has('use_lora')) setUseLora(parseBoolean(config.use_lora, useLora));
    if (has('curriculum')) setCurriculum(parseBoolean(config.curriculum, curriculum));
    if (has('lora_r')) setLoraR(Math.max(1, parseNumber(config.lora_r, loraR)));
    if (has('lora_alpha')) setLoraAlpha(Math.max(1, parseNumber(config.lora_alpha, loraAlpha)));
    if (typeof config.target_modules === 'string') {
      setTargetModules(config.target_modules === 'auto' ? '' : config.target_modules);
    } else if (Array.isArray(config.target_modules)) {
      setTargetModules(
        config.target_modules
          .map((item) => String(item).trim())
          .filter(Boolean)
          .join(', '),
      );
    }
    const nextFp16 = has('fp16') ? parseBoolean(config.fp16, fp16) : fp16;
    const nextBf16 = has('bf16') ? parseBoolean(config.bf16, bf16) : bf16;
    if (!has('fp16') && !has('bf16')) {
      // Neither precision flag named: leave both as the form has them.
    } else if (nextFp16 && nextBf16) {
      setFp16(false);
      setBf16(true);
    } else {
      setFp16(nextFp16);
      setBf16(nextBf16);
    }
    if (has('flash_attention')) setFlashAttention(parseBoolean(config.flash_attention, flashAttention));
    if (has('auto_oom_retry')) setAutoOomRetry(parseBoolean(config.auto_oom_retry, autoOomRetry));
    if (has('max_oom_retries')) setMaxOomRetries(Math.max(0, Math.min(5, parseNumber(config.max_oom_retries, maxOomRetries))));
    if (has('oom_retry_seq_shrink')) setOomRetrySeqShrink(String(config.oom_retry_seq_shrink ?? oomRetrySeqShrink));
    if (has('gradient_checkpointing')) setGradientCheckpointing(parseBoolean(config.gradient_checkpointing, gradientCheckpointing));
    if (has('multimodal_require_media')) setMultimodalRequireMedia(parseBoolean(config.multimodal_require_media, multimodalRequireMedia));
    if (has('alignment_auto_filter')) setAlignmentAutoFilter(parseBoolean(config.alignment_auto_filter, alignmentAutoFilter));
    if (has('alignment_quality_threshold')) setAlignmentQualityThreshold(String(config.alignment_quality_threshold ?? alignmentQualityThreshold));
    if (has('alignment_beta')) setAlignmentBeta(String(config.alignment_beta ?? alignmentBeta));
    if (has('alignment_max_prompt_length')) setAlignmentMaxPromptLength(String(config.alignment_max_prompt_length ?? alignmentMaxPromptLength));
    if (has('alignment_max_length')) setAlignmentMaxLength(String(config.alignment_max_length ?? alignmentMaxLength));
    if (has('alignment_min_keep_ratio')) setAlignmentMinKeepRatio(String(config.alignment_min_keep_ratio ?? alignmentMinKeepRatio));
    if (has('alignment_dataset_path')) setAlignmentDatasetPath(parseString(config.alignment_dataset_path, alignmentDatasetPath));
    if (has('alignment_include_playground_feedback')) {
      setAlignmentIncludePlaygroundFeedback(
        parseBoolean(config.alignment_include_playground_feedback, alignmentIncludePlaygroundFeedback),
      );
    }
    if (has('alignment_playground_max_pairs')) setAlignmentPlaygroundMaxPairs(String(config.alignment_playground_max_pairs ?? alignmentPlaygroundMaxPairs));
    if (has('observability_enabled')) setObservabilityEnabled(parseBoolean(config.observability_enabled, observabilityEnabled));
    if (has('observability_log_steps')) setObservabilityLogSteps(Math.max(1, parseNumber(config.observability_log_steps, observabilityLogSteps)));
    if (has('observability_max_layers')) setObservabilityMaxLayers(Math.max(1, parseNumber(config.observability_max_layers, observabilityMaxLayers)));
    if (has('observability_probe_attention')) {
      setObservabilityProbeAttention(
        parseBoolean(config.observability_probe_attention, observabilityProbeAttention),
      );
    }
    if (has('observability_probe_top_k')) setObservabilityProbeTopK(Math.max(1, parseNumber(config.observability_probe_top_k, observabilityProbeTopK)));
    // Quality-Lift phase 7 slice 3 — multi-seed.
    if (has('seed')) setSeed(Math.max(0, Math.trunc(parseNumber(config.seed, seed))));
    const suggestedNumSeeds = has('num_seeds')
      ? Math.max(1, Math.min(8, Math.trunc(parseNumber(config.num_seeds, numSeeds))))
      : numSeeds;
    if (has('num_seeds')) setNumSeeds(suggestedNumSeeds);
    if (Array.isArray(config.seeds)) {
      setSeedsExplicit(
        config.seeds
          .map((item) => String(item).trim())
          .filter(Boolean)
          .join(', '),
      );
    }
    if (has('parallel_seeds')) setParallelSeeds(parseBoolean(config.parallel_seeds, parallelSeeds));
    // Auto-expand the multi-seed section so the suggested values are
    // visible — same affordance the coach deep-link uses.
    if (suggestedNumSeeds > 1) {
      setMultiSeedExpanded(true);
    }

    // Auto epochs, read the way train.py reads it: ``auto_epochs`` when the config names it, else on unless the
    // config names ``num_epochs`` (configs from before auto epochs). A config that names neither (an override of
    // other fields) leaves it as the form had it. While it stays on, epochs + gradient accumulation are not
    // marked touched, so the create body leaves them to the trainer (fix pass 7i, A).
    let autoOn: boolean;
    if (has('auto_epochs')) autoOn = parseBoolean(config.auto_epochs, true);
    else if (has('num_epochs')) autoOn = false;
    else autoOn = autoEpochsOnRef.current;
    autoEpochsOnRef.current = autoOn;
    setKeepAutoEpochs(autoOn);
    // App-fix S7-e: the eval / save cadence, read the same way (``eval_steps_auto`` when named; a config that
    // names either step count chose it; one naming neither leaves it as it was).
    let autoEvalCadence: boolean;
    if (has('eval_steps_auto')) autoEvalCadence = parseBoolean(config.eval_steps_auto, false);
    else if (has('eval_steps') || has('save_steps')) autoEvalCadence = false;
    else autoEvalCadence = keepAutoEvalCadenceRef.current;
    keepAutoEvalCadenceRef.current = autoEvalCadence;
    setUseProfileDefaults(false);
    setTouchedConfig((prev) => {
      const next = { ...prev };
      (Object.keys(next) as ConfigFieldKey[]).forEach((key) => {
        if (autoOn && (key === 'num_epochs' || key === 'gradient_accumulation_steps')) return;
        if (autoEvalCadence && (key === 'eval_steps' || key === 'save_steps')) return;
        if (Object.prototype.hasOwnProperty.call(config, key)) {
          next[key] = true;
        }
      });
      return next;
    });
  };

  const previewEffectiveConfig = async () => {
    setEffectivePreviewLoading(true);
    setEffectivePreviewError('');
    try {
      const config = buildTrainingConfigPayload();
      const res = await api.post<TrainingEffectiveConfigResponse>(
        `/projects/${projectId}/training/experiments/effective-config`,
        { config },
      );
      setEffectivePreview(res.data);
    } catch (err: any) {
      setEffectivePreview(null);
      setEffectivePreviewError(err?.response?.data?.detail || 'Failed to preview effective training config');
    } finally {
      setEffectivePreviewLoading(false);
    }
  };

  const runPreflightPreview = async () => {
    setPreflightPreviewLoading(true);
    setPreflightPreviewError('');
    try {
      const config = buildTrainingConfigPayload();
      const res = await api.post<TrainingPreflightPreviewResponse>(
        `/projects/${projectId}/training/experiments/preflight`,
        { config },
      );
      setEffectivePreview({
        domain_pack_applied: res.data?.domain_pack_applied ?? null,
        domain_pack_source: res.data?.domain_pack_source ?? null,
        domain_profile_applied: res.data?.domain_profile_applied ?? null,
        domain_profile_source: res.data?.domain_profile_source ?? null,
        profile_training_defaults: res.data?.profile_training_defaults ?? null,
        resolved_training_config: res.data?.resolved_training_config ?? null,
        resolved_training_mode: res.data?.resolved_training_mode ?? 'sft',
        profile_defaults_applied: res.data?.profile_defaults_applied ?? [],
        warm_start: res.data?.warm_start ?? null,
      });
      setPreflightPreview(res.data?.preflight || null);
    } catch (err: any) {
      setPreflightPreview(null);
      setPreflightPreviewError(err?.response?.data?.detail || 'Failed to run capability preflight');
    } finally {
      setPreflightPreviewLoading(false);
    }
  };

  const runPreflightPlan = async () => {
    setPreflightPlanLoading(true);
    setPreflightPlanError('');
    try {
      const config = buildTrainingConfigPayload();
      const res = await api.post<TrainingPreflightPlanResponse>(
        `/projects/${projectId}/training/experiments/preflight/plan`,
        { config },
      );
      setEffectivePreview({
        domain_pack_applied: res.data?.domain_pack_applied ?? null,
        domain_pack_source: res.data?.domain_pack_source ?? null,
        domain_profile_applied: res.data?.domain_profile_applied ?? null,
        domain_profile_source: res.data?.domain_profile_source ?? null,
        profile_training_defaults: res.data?.profile_training_defaults ?? null,
        resolved_training_config: res.data?.resolved_training_config ?? null,
        resolved_training_mode: res.data?.resolved_training_mode ?? 'sft',
        profile_defaults_applied: res.data?.profile_defaults_applied ?? [],
      });
      const plan = res.data?.plan || null;
      setPreflightPlan(plan);
      setPreflightPreview(plan?.base_preflight || null);
    } catch (err: any) {
      setPreflightPlan(null);
      setPreflightPlanError(err?.response?.data?.detail || 'Failed to generate preflight plan');
    } finally {
      setPreflightPlanLoading(false);
    }
  };

  const loadPreferredPlanProfile = async () => {
    try {
      const res = await api.get<TrainingPreferencesResponse>(`/projects/${projectId}/training/preferences`);
      const preferred = String(res.data?.preferred_plan_profile || '').trim().toLowerCase();
      if (preferred) {
        setPreferredPlanProfile(preferred);
        try {
          window.localStorage.setItem(`${PLAN_PROFILE_STORAGE_PREFIX}:${projectId}`, preferred);
        } catch {
          // no-op for storage failures
        }
        return;
      }
    } catch {
      // fallback to cached local value
    }
    try {
      const stored = window.localStorage.getItem(`${PLAN_PROFILE_STORAGE_PREFIX}:${projectId}`);
      const fallback = String(stored || '').trim().toLowerCase();
      setPreferredPlanProfile(fallback || 'balanced');
    } catch {
      setPreferredPlanProfile('balanced');
    }
  };

  const loadTrainingRuntimes = async () => {
    try {
      const res = await api.get<TrainingRuntimeCatalogResponse>(`/projects/${projectId}/training/runtimes`);
      setRuntimeCatalog(res.data || null);
      setRuntimeCatalogError('');
    } catch (err: any) {
      setRuntimeCatalog(null);
      setRuntimeCatalogError(err?.response?.data?.detail || 'Failed to load runtime catalog');
    }
  };

  const loadObservabilitySummary = async (experimentId: number, options?: { silent?: boolean }) => {
    if (!Number.isFinite(experimentId) || experimentId <= 0) {
      setObservabilitySummary(null);
      setObservabilityRecentCount(0);
      return;
    }
    if (!options?.silent) {
      setObservabilityLoading(true);
    }
    try {
      const res = await api.get<TrainingObservabilityResponse>(
        `/projects/${projectId}/training/observability/telemetry`,
        {
          params: {
            experiment_id: experimentId,
            limit: 100,
          },
        },
      );
      setObservabilitySummary(res.data?.summary || null);
      setObservabilityRecentCount(Number(res.data?.recent?.count || 0));
      setObservabilityError('');
    } catch (err: any) {
      if (!options?.silent) {
        setObservabilityError(err?.response?.data?.detail || 'Failed to load observability telemetry');
      }
    } finally {
      if (!options?.silent) {
        setObservabilityLoading(false);
      }
    }
  };

  const loadVibeTimeline = async (experimentId: number, options?: { silent?: boolean }) => {
    if (!Number.isFinite(experimentId) || experimentId <= 0) {
      setVibeTimeline([]);
      setVibeConfig(null);
      setVibeSelectedIndex(0);
      return;
    }
    if (!options?.silent) {
      setVibeLoading(true);
    }
    try {
      const res = await api.get<VibeCheckTimelineResponse>(
        `/projects/${projectId}/training/experiments/${experimentId}/vibe-check/timeline`,
        { params: { limit: 120 } },
      );
      const rows = Array.isArray(res.data?.snapshots) ? res.data.snapshots : [];
      setVibeTimeline(rows);
      setVibeConfig(res.data?.config || null);
      setVibeSelectedIndex(rows.length > 0 ? rows.length - 1 : 0);
      setVibeError('');
    } catch (err: any) {
      if (!options?.silent) {
        setVibeError(err?.response?.data?.detail || 'Failed to load vibe-check timeline');
      }
    } finally {
      if (!options?.silent) {
        setVibeLoading(false);
      }
    }
  };

  const loadTrainingRecipes = async () => {
    try {
      const res = await api.get<TrainingRecipeCatalogResponse>(`/projects/${projectId}/training/recipes`);
      const items = Array.isArray(res.data?.recipes) ? res.data.recipes : [];
      setTrainingRecipes(items);
      if (!selectedRecipeId && items.length > 0) {
        const balanced = items.find((item) => item.recipe_id === 'recipe.sft.balanced');
        setSelectedRecipeId((balanced || items[0]).recipe_id);
      }
      setRecipeResolveError('');
    } catch (err: any) {
      setTrainingRecipes([]);
      setRecipeResolveError(err?.response?.data?.detail || 'Failed to load training presets');
    }
  };

  const applySelectedRecipe = async () => {
    if (!selectedRecipeId) {
      setRecipeResolveError('Select a training preset first.');
      return;
    }
    setRecipeResolveLoading(true);
    setRecipeResolveError('');
    setTrainingWarnings([]);
    try {
      const baseConfig = buildTrainingConfigPayload();
      const res = await api.post<TrainingRecipeResolveResponse>(
        `/projects/${projectId}/training/recipes/resolve`,
        {
          recipe_id: selectedRecipeId,
          base_config: baseConfig,
          include_preflight: true,
        },
      );
      setEffectivePreview({
        domain_pack_applied: res.data?.domain_pack_applied ?? null,
        domain_pack_source: res.data?.domain_pack_source ?? null,
        domain_profile_applied: res.data?.domain_profile_applied ?? null,
        domain_profile_source: res.data?.domain_profile_source ?? null,
        profile_training_defaults: res.data?.profile_training_defaults ?? null,
        resolved_training_config: res.data?.resolved_training_config ?? null,
        resolved_training_mode: res.data?.resolved_training_mode ?? 'sft',
        profile_defaults_applied: res.data?.profile_defaults_applied ?? [],
        warm_start: res.data?.warm_start ?? null,
      });
      const resolvedCfg =
        (res.data?.resolved_training_config && typeof res.data.resolved_training_config === 'object'
          ? res.data.resolved_training_config
          : res.data?.recipe_config) || {};
      applySuggestedConfig(resolvedCfg);

      const preflight = res.data?.preflight || null;
      setPreflightPreview(preflight);
      const warnings = Array.isArray(preflight?.warnings) ? preflight.warnings.filter(Boolean) : [];
      setTrainingWarnings(warnings);

      const missing = Array.isArray(res.data?.recipe_missing_required_fields)
        ? res.data.recipe_missing_required_fields.filter(Boolean)
        : [];
      if (missing.length > 0) {
        setRecipeResolveError(`Preset applied, but missing required fields: ${missing.join(', ')}`);
      }
    } catch (err: any) {
      setRecipeResolveError(err?.response?.data?.detail || 'Failed to apply preset');
    } finally {
      setRecipeResolveLoading(false);
    }
  };

  const introspectBaseModel = async (options?: { modelId?: string; silent?: boolean }) => {
    const modelId = String(options?.modelId || baseModel || '').trim();
    if (!modelId) {
      if (!options?.silent) {
        setBaseModelIntrospectionError('Enter a model id/path first.');
      }
      return;
    }

    setBaseModelIntrospectionLoading(true);
    if (!options?.silent) {
      setBaseModelIntrospectionError('');
    }
    try {
      const res = await api.post<ModelIntrospectionResponse>(
        `/projects/${projectId}/training/model-selection/introspect`,
        {
          model_id: modelId,
          allow_network: true,
        },
      );
      setBaseModelIntrospection(res.data?.introspection || null);
    } catch (err: any) {
      if (!options?.silent) {
        setBaseModelIntrospectionError(
          err?.response?.data?.detail || 'Failed to introspect base model metadata',
        );
      }
    } finally {
      setBaseModelIntrospectionLoading(false);
    }
  };

  const runModelWizard = async (options?: { silent?: boolean }) => {
    setWizardLoading(true);
    setWizardError('');
    try {
      const vramValue = Number.parseFloat(wizardVramGb);
      const payload = {
        target_device: wizardTargetDevice,
        primary_language: wizardPrimaryLanguage,
        available_vram_gb: Number.isFinite(vramValue) && vramValue > 0 ? vramValue : undefined,
        task_profile: wizardTaskProfile !== 'auto' ? wizardTaskProfile : undefined,
        top_k: 3,
      };
      const res = await api.post<ModelWizardResponse>(
        `/projects/${projectId}/training/model-selection/recommend`,
        payload,
      );
      setWizardResult(res.data || null);
      const rows = Array.isArray(res.data?.recommendations) ? res.data.recommendations : [];
      const recommendationModelIds = rows
        .map((item) => String(item?.model_id || '').trim())
        .filter(Boolean);
      void api
        .post(`/projects/${projectId}/training/model-selection/telemetry`, {
          action: 'recommend',
          source: 'training_setup_wizard',
          auto_run: Boolean(options?.silent),
          target_device: payload.target_device,
          primary_language: payload.primary_language,
          available_vram_gb: payload.available_vram_gb,
          task_profile: payload.task_profile,
          top_k: payload.top_k,
          recommendation_count: recommendationModelIds.length,
          recommendation_model_ids: recommendationModelIds,
        })
        .catch(() => { });
    } catch (err: any) {
      setWizardResult(null);
      if (!options?.silent) {
        setWizardError(err?.response?.data?.detail || 'Failed to load model recommendations');
      }
    } finally {
      setWizardLoading(false);
    }
  };

  const loadModelBenchmarkHistory = async (options?: { silent?: boolean }) => {
    try {
      const res = await api.get<ModelBenchmarkHistoryResponse>(
        `/projects/${projectId}/training/model-selection/benchmark-sweep/history?limit=6`,
      );
      const rows = Array.isArray(res.data?.runs) ? res.data.runs : [];
      setBenchmarkHistory(rows);
    } catch (err: any) {
      if (!options?.silent) {
        setBenchmarkError(err?.response?.data?.detail || 'Failed to load benchmark history');
      }
    }
  };

  const runModelBenchmarkSweep = async () => {
    setBenchmarkLoading(true);
    setBenchmarkError('');
    try {
      const vramValue = Number.parseFloat(wizardVramGb);
      const recommendedModelIds = (Array.isArray(wizardResult?.recommendations)
        ? wizardResult.recommendations
        : []
      )
        .map((item) => String(item?.model_id || '').trim())
        .filter(Boolean);
      const payload = {
        target_device: wizardTargetDevice,
        primary_language: wizardPrimaryLanguage,
        available_vram_gb: Number.isFinite(vramValue) && vramValue > 0 ? vramValue : undefined,
        task_profile: wizardTaskProfile !== 'auto' ? wizardTaskProfile : undefined,
        model_ids: recommendedModelIds,
        max_models: Math.max(1, Math.min(3, recommendedModelIds.length || 3)),
        sample_size: 96,
        persist_run: true,
      };
      const res = await api.post<ModelBenchmarkSweepResponse>(
        `/projects/${projectId}/training/model-selection/benchmark-sweep`,
        payload,
      );
      setBenchmarkResult(res.data || null);
      await loadModelBenchmarkHistory({ silent: true });
    } catch (err: any) {
      setBenchmarkResult(null);
      setBenchmarkError(err?.response?.data?.detail || 'Failed to run benchmark sweep');
    } finally {
      setBenchmarkLoading(false);
    }
  };

  const applyModelSelectionChoice = ({
    modelId,
    rankIndex,
    selectedScore,
    defaults,
    applySource,
  }: {
    modelId: string;
    rankIndex: number;
    selectedScore?: number;
    defaults?: ModelWizardRecommendation['suggested_defaults'];
    applySource?: ModelSelectionApplySource;
  }) => {
    const trimmedModelId = String(modelId || '').trim();
    if (!trimmedModelId) return;
    const nextConfig: Record<string, unknown> = {
      base_model: trimmedModelId,
    };
    const resolvedDefaults = defaults || {};
    if (typeof resolvedDefaults.task_type === 'string' && resolvedDefaults.task_type.trim()) {
      nextConfig.task_type = resolvedDefaults.task_type;
    }
    if (typeof resolvedDefaults.chat_template === 'string' && resolvedDefaults.chat_template.trim()) {
      nextConfig.chat_template = resolvedDefaults.chat_template;
    }
    if (typeof resolvedDefaults.use_lora === 'boolean') {
      nextConfig.use_lora = resolvedDefaults.use_lora;
    }
    if (typeof resolvedDefaults.batch_size === 'number' && Number.isFinite(resolvedDefaults.batch_size)) {
      nextConfig.batch_size = Math.max(1, resolvedDefaults.batch_size);
    }
    if (typeof resolvedDefaults.max_seq_length === 'number' && Number.isFinite(resolvedDefaults.max_seq_length)) {
      nextConfig.max_seq_length = Math.max(128, resolvedDefaults.max_seq_length);
    }
    applySuggestedConfig(nextConfig);
    const vramValue = Number.parseFloat(wizardVramGb);
    const rows = Array.isArray(wizardResult?.recommendations) ? wizardResult.recommendations : [];
    void api
      .post(`/projects/${projectId}/training/model-selection/telemetry`, {
        action: 'apply',
        source: 'training_setup_wizard',
        apply_source: applySource || 'recommendation',
        target_device: wizardTargetDevice,
        primary_language: wizardPrimaryLanguage,
        available_vram_gb: Number.isFinite(vramValue) && vramValue > 0 ? vramValue : undefined,
        task_profile: wizardTaskProfile !== 'auto' ? wizardTaskProfile : undefined,
        recommendation_count: rows.length,
        recommendation_model_ids: rows
          .map((row) => String(row?.model_id || '').trim())
          .filter(Boolean),
        selected_model_id: trimmedModelId,
        selected_rank: Math.max(1, rankIndex + 1),
        selected_score: Number.isFinite(Number(selectedScore))
          ? Number(selectedScore)
          : undefined,
      })
      .catch(() => { });
    void introspectBaseModel({ modelId: trimmedModelId, silent: true });
  };

  const applyModelWizardRecommendation = (item: ModelWizardRecommendation, rankIndex: number) => {
    applyModelSelectionChoice({
      modelId: item.model_id,
      rankIndex,
      selectedScore: Number(item.match_score),
      defaults: item.suggested_defaults,
      applySource: 'recommendation',
    });
  };

  const applyBenchmarkWinner = () => {
    const matrix = Array.isArray(benchmarkResult?.matrix) ? benchmarkResult.matrix : [];
    if (matrix.length === 0) {
      setBenchmarkError('No benchmark winner available yet. Run benchmark sweep first.');
      return;
    }
    const winnerId = String(
      benchmarkResult?.tradeoff_summary?.best_balance_model_id
      || matrix[0]?.model_id
      || '',
    ).trim();
    if (!winnerId) {
      setBenchmarkError('Benchmark winner is unavailable in the current benchmark result.');
      return;
    }
    const winnerIndex = matrix.findIndex((item) => String(item?.model_id || '').trim() === winnerId);
    const winnerRow = winnerIndex >= 0 ? matrix[winnerIndex] : matrix[0];
    const wizardRow = (Array.isArray(wizardResult?.recommendations) ? wizardResult.recommendations : [])
      .find((item) => String(item?.model_id || '').trim() === winnerId);

    applyModelSelectionChoice({
      modelId: winnerId,
      rankIndex: winnerIndex >= 0 ? winnerIndex : 0,
      selectedScore: Number(winnerRow?.estimated_quality_score),
      defaults: wizardRow?.suggested_defaults,
      applySource: 'benchmark',
    });
  };

  const persistPreferredPlanProfile = async (profile: string) => {
    const normalized = String(profile || '').trim().toLowerCase();
    if (!normalized) return;
    setPreferredPlanProfile(normalized);
    try {
      await api.put<TrainingPreferencesResponse>(
        `/projects/${projectId}/training/preferences`,
        { preferred_plan_profile: normalized },
      );
    } catch {
      // Keep local fallback if backend persistence is unavailable.
    }
    try {
      window.localStorage.setItem(`${PLAN_PROFILE_STORAGE_PREFIX}:${projectId}`, normalized);
    } catch {
      // no-op for storage failures
    }
  };

  const applyPlanSuggestion = (suggestion: TrainingPreflightPlanSuggestion) => {
    applySuggestedConfig(suggestion.config || {});
    setPreflightPreview(suggestion.preflight || null);
    const warningItems = Array.isArray(suggestion.preflight?.warnings)
      ? suggestion.preflight.warnings.filter(Boolean)
      : [];
    setTrainingWarnings(warningItems);

    const profile = String(suggestion.profile || '').trim();
    if (profile) {
      void persistPreferredPlanProfile(profile);
    }
  };

  // Story 1.7 — experiment lifecycle recovery actions. All three
  // call into the new /experiments/{id}/{reset,delete} +
  // /experiments/bulk-archive-failed endpoints so the operator never
  // has to hand-craft SQL + mv commands to recover from a chain of
  // stale-checkpoint failures (see the 9/10/11 incident series).
  const handleResetExperiment = async (exp: Experiment) => {
    if (!window.confirm(
      `Reset run "${exp.name}" (#${exp.id})? Status flips back to PENDING, output directory gets archived to .bak.<timestamp>, and stale checkpoints are dropped. You can re-start it after.`,
    )) return;
    try {
      const res = await api.post(
        `/projects/${projectId}/training/experiments/${exp.id}/reset`,
      );
      const data = res.data || {};
      toast.success(
        `Reset run #${exp.id}. `
        + (data.archived_output_dir ? 'Output dir archived. ' : '')
        + (data.checkpoints_deleted ? `${data.checkpoints_deleted} stale checkpoint row(s) cleared.` : ''),
      );
      await refreshExperiments();
    } catch (err: any) {
      toast.error(err?.response?.data?.detail || 'Reset failed');
    }
  };

  const handleDeleteExperiment = async (exp: Experiment) => {
    const typed = window.prompt(
      `Delete run "${exp.name}" (#${exp.id}) — this removes the DB row + output directory PERMANENTLY. Type the run NAME to confirm:`,
    );
    if (typed !== exp.name) {
      if (typed !== null) toast.info('Name did not match — delete cancelled.');
      return;
    }
    try {
      const res = await api.delete(
        `/projects/${projectId}/training/experiments/${exp.id}`,
      );
      const data = res.data || {};
      toast.success(
        `Deleted run "${data.name || exp.name}" (#${exp.id}). `
        + (data.output_dir_removed ? 'Output dir removed. ' : 'No output dir to remove. ')
        + (data.checkpoints_deleted ? `${data.checkpoints_deleted} checkpoint row(s) cleared.` : ''),
      );
      await refreshExperiments();
    } catch (err: any) {
      toast.error(err?.response?.data?.detail || 'Delete failed');
    }
  };

  const handleBulkArchiveFailed = async () => {
    const failedCount = experiments.filter((e) => e.status === 'failed').length;
    if (failedCount === 0) return;
    if (!window.confirm(
      `Archive all ${failedCount} FAILED run(s)? Each one's output dir gets renamed to .bak.<timestamp> and its status flips back to PENDING. RUNNING runs are skipped automatically.`,
    )) return;
    try {
      const res = await api.post(
        `/projects/${projectId}/training/experiments/bulk-archive-failed`,
      );
      const data = res.data || {};
      toast.success(
        `Archived ${data.reset_count || 0} failed run(s)`
        + (data.skipped_count ? `; skipped ${data.skipped_count} (race with RUNNING).` : '.'),
      );
      await refreshExperiments();
    } catch (err: any) {
      toast.error(err?.response?.data?.detail || 'Bulk archive failed');
    }
  };

  const refreshExperiments = async () => {
    const res = await api.get(`/projects/${projectId}/training/experiments`);
    const rows: Experiment[] = res.data || [];
    setExperiments(rows);
    setExperimentsLoaded(true);
    // Functional update: refresh only the run that is open *now*. Reading
    // the closed-over ``activeExperiment`` re-opened a run the user had just
    // left via "Back to Experiments" (it still held the stale value).
    setActiveExperiment((prev) => (prev ? rows.find((e) => e.id === prev.id) ?? prev : prev));
  };

  // Hardening — Coach Mode's "Consider <model>" suggestion in the
  // trainability-forecast warning emits a window CustomEvent with
  // the recommended base model. We listen here and apply via
  // setBaseModel + success toast. We use a window event (not a URL
  // param) because the user is typically already on the training-
  // config page when they click, so react-router's same-path
  // navigate() doesn't re-mount us and a URL-param-on-mount read
  // would never re-fire.
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const handler = (event: Event) => {
      const detail = (event as CustomEvent<{ recommendedBaseModel?: string }>).detail;
      const recommended = detail?.recommendedBaseModel;
      if (typeof recommended === 'string' && recommended.trim()) {
        setBaseModel(recommended);
        toast.success(
          `Base model set to ${recommended} (Coach recommendation applied)`,
          5000,
        );
      }
    };
    window.addEventListener('brewslm:apply-recommended-base-model', handler);
    return () => {
      window.removeEventListener('brewslm:apply-recommended-base-model', handler);
    };
  }, []);

  // Quality-Lift phase 7 slice 3 — Coach Mode's variance nudge deep-
  // links here with ``?expand_multi_seed=1`` (URL fallback for the
  // first mount) AND a window CustomEvent (for the same-page click
  // when the user is already on training-config). The URL path also
  // covers a coach card consumed from a different page that
  // react-router navigates from. ``suggested_num_seeds`` (default 3)
  // sets the count + opens the section so the user lands ready to
  // launch.
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const params = new URLSearchParams(window.location.search);
    if (params.get('expand_multi_seed') === '1') {
      setMultiSeedExpanded(true);
      const sn = Number(params.get('suggested_num_seeds') || '');
      if (Number.isFinite(sn) && sn >= 2 && sn <= 8) {
        setNumSeeds(Math.trunc(sn));
        setTouchedConfig((prev) => ({ ...prev, num_seeds: true }));
      }
    }
  }, []);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const handler = (event: Event) => {
      const detail = (event as CustomEvent<{ suggestedNumSeeds?: number }>).detail;
      setMultiSeedExpanded(true);
      const sn = Number(detail?.suggestedNumSeeds);
      if (Number.isFinite(sn) && sn >= 2 && sn <= 8) {
        setNumSeeds(Math.trunc(sn));
        setTouchedConfig((prev) => ({ ...prev, num_seeds: true }));
      }
    };
    window.addEventListener('brewslm:expand-multi-seed', handler);
    return () => {
      window.removeEventListener('brewslm:expand-multi-seed', handler);
    };
  }, []);

  // Coach-stage-2 phase 2 — Training Config Gap patches persist as a
  // partial dict under project.runtime_config.training_config_overrides.
  // Read them on mount so the form shows the same values the gap
  // scanner reports as effective. Without this, a user who applied
  // `eval_steps=10` from the gap panel + then opened the form would
  // see eval_steps=100 in the field, train with 100, and blow past
  // the fix — credibility-killer.
  // The unsaved-edits draft is restored only once these have landed (review S1), so a late override can
  // neither overwrite a restored edit nor count as one.
  // Phase 7k: the overrides are kept here and applied by the prefill below, on top of the latest run's config
  // (saved overrides > latest run config > profile defaults), so neither can undo the other whichever lands first.
  const [overridesSettledFor, setOverridesSettledFor] = useState<number | null>(null);
  const savedOverridesRef = useRef<{ projectId: number; overrides: Record<string, unknown> } | null>(null);
  useEffect(() => {
    let cancelled = false;
    async function load() {
      try {
        const res = await fetchOverrides(projectId);
        if (cancelled) return;
        const overrides = res.overrides || {};
        savedOverridesRef.current = { projectId, overrides };
      } catch {
        // Endpoint failure is non-fatal — the form just shows defaults.
        // The gap panel surface will still flag the gap, and the
        // existing toast/error stack already covers the rare case
        // where the endpoint itself is broken.
      } finally {
        if (!cancelled) setOverridesSettledFor(projectId);
      }
    }
    void load();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId]);

  // Same-page sync: when the gap panel's apply succeeds it dispatches
  // a DOM event carrying the new overrides dict. Pipe it straight into
  // applySuggestedConfig so the form updates without a re-mount.
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const handler = (event: Event) => {
      const detail = (event as CustomEvent<TrainingOverridesAppliedDetail>)
        .detail;
      if (!detail || detail.projectId !== projectId) return;
      if (!detail.overrides) return;
      autoFillKeysRef.current = Object.keys(detail.overrides);
      applySuggestedConfig(detail.overrides);
    };
    window.addEventListener(TRAINING_OVERRIDES_APPLIED_EVENT, handler);
    return () => {
      window.removeEventListener(TRAINING_OVERRIDES_APPLIED_EVENT, handler);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId]);

  useEffect(() => {
    setExperiments([]);
    setActiveExperiment(null);
    setMetrics([]);
    setTrainingLogs([]);
    setSelectedForCompare([]);
    setShowCompare(false);
    setTaskState('');
    setTrainingError(null);
    setTrainingMode('sft');
    setTrainingRuntimeId('auto');
    setTaskType('causal_lm');
    setTrainerBackend('auto');
    setAlignmentAutoFilter(false);
    setAlignmentQualityThreshold('3.0');
    setAlignmentBeta('0.1');
    setAlignmentMaxPromptLength('1024');
    setAlignmentMaxLength('2048');
    setAlignmentMinKeepRatio('0.4');
    setAlignmentDatasetPath('');
    setAlignmentIncludePlaygroundFeedback(true);
    setAlignmentPlaygroundMaxPairs('5000');
    setObservabilityEnabled(true);
    setObservabilityLogSteps(50);
    setObservabilityMaxLayers(12);
    setObservabilityProbeAttention(true);
    setObservabilityProbeTopK(6);
    setMultimodalRequireMedia(false);
    setUseProfileDefaults(true);
    setKeepAutoEpochs(false);
    autoEpochsOnRef.current = true;
    keepAutoEvalCadenceRef.current = false;
    setTouchedConfig(untouchedConfig());
    setEffectivePreview(null);
    setEffectivePreviewError('');
    setPreflightPreview(null);
    setPreflightPreviewError('');
    setPreflightPlan(null);
    setPreflightPlanError('');
    setTrainingWarnings([]);
    setRuntimeCatalog(null);
    setRuntimeCatalogError('');
    setTrainingRecipes([]);
    setSelectedRecipeId('');
    setRecipeResolveLoading(false);
    setRecipeResolveError('');
    setWizardTargetDevice('laptop');
    setWizardPrimaryLanguage('english');
    setWizardVramGb('8');
    setWizardTaskProfile('auto');
    setWizardLoading(false);
    setWizardError('');
    setWizardResult(null);
    setBenchmarkLoading(false);
    setBenchmarkError('');
    setBenchmarkResult(null);
    setBenchmarkHistory([]);
    setBaseModelIntrospection(null);
    setBaseModelIntrospectionLoading(false);
    setBaseModelIntrospectionError('');
    setObservabilitySummary(null);
    setObservabilityRecentCount(0);
    setObservabilityError('');
    setObservabilityLoading(false);
    void loadPreferredPlanProfile();
    void loadTrainingRuntimes();
    void loadTrainingRecipes();
    void loadModelBenchmarkHistory({ silent: true });
    refreshExperiments().catch((err) => console.error('Failed to load experiments', err));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId]);



  useEffect(() => {
    const currentModel = String(baseModel || '').trim();
    const inspectedModel = String(baseModelIntrospection?.model_id || '').trim();
    if (!currentModel) {
      setBaseModelIntrospection(null);
      setBaseModelIntrospectionError('');
      return;
    }
    if (inspectedModel && inspectedModel !== currentModel) {
      setBaseModelIntrospection(null);
      setBaseModelIntrospectionError('');
    }
  }, [baseModel, baseModelIntrospection?.model_id]);

  useEffect(() => {
    if (!activeExperiment || activeExperiment.status !== 'running') {
      return;
    }
    const experimentId = activeExperiment.id;
    const interval = window.setInterval(() => {
      api
        .get(`/projects/${projectId}/training/experiments/${experimentId}/status`)
        .then((res) => {
          const status = String(res.data?.status || '');
          if (!status) return;
          setActiveExperiment((prev) => {
            if (!prev || prev.id !== experimentId) return prev;
            if (prev.status === status) return prev;
            return { ...prev, status };
          });
          const nextTaskState = String(res.data?.task_status?.state || '').trim();
          if (nextTaskState) {
            setTaskState(nextTaskState);
          }
          if (status !== 'running') {
            refreshExperiments().catch(() => undefined);
          }
        })
        .catch(() => undefined);
    }, 5000);

    return () => window.clearInterval(interval);
  }, [activeExperimentKey, projectId]);

  // A run that is not streaming (completed, failed, cancelled) gets its metric
  // history from its checkpoint rows — the websocket only opens while running,
  // so a finished run's dashboard used to show empty epoch / loss tiles.
  // Completed: replace the stale mid-run progress-bar lines in Runner output.
  useEffect(() => {
    if (activeExperiment?.status === 'completed') {
      setTrainingLogs((prev) => finalizeRunnerLogs(prev));
    }
  }, [activeExperimentKey]);

  useEffect(() => {
    if (!activeExperiment || activeExperiment.status === 'running') {
      return;
    }
    const experimentId = activeExperiment.id;
    let cancelled = false;
    api
      .get(`/projects/${projectId}/training/runs/${experimentId}/checkpoints`)
      .then((res) => {
        if (cancelled) return;
        // A simulate run keeps its full streamed history; fall back to checkpoint rows.
        const history: TrainingMetric[] = Array.isArray(res.data?.metrics_history) ? res.data.metrics_history : [];
        const rows: TrainingMetric[] = history.length > 0
          ? history
          : Array.isArray(res.data?.checkpoints) ? res.data.checkpoints : [];
        const fetched = rows.map((row) => ({
          experiment_id: experimentId,
          epoch: row.epoch,
          step: row.step,
          train_loss: row.train_loss,
          eval_loss: row.eval_loss,
        }));
        // Nothing saved yet (a real run cancelled early): keep what this run streamed live.
        setMetrics((prev) => metricsAfterHistoryFetch(prev, fetched, experimentId));
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [activeExperimentKey, projectId]);

  useEffect(() => {
    if (!activeExperiment || activeExperiment.status !== 'running') {
      return;
    }
    const experimentId = activeExperiment.id;

    const wsUrl = buildWsUrl(`/api/projects/${projectId}/training/ws/${experimentId}`);
    const ws = new WebSocket(wsUrl);

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.type === 'init') {
          setMetrics(Array.isArray(data.metrics) ? data.metrics : []);
          return;
        }
        if (data.type === 'metric' && data.metric) {
          setMetrics((prev) => {
            const nextMetric = data.metric as TrainingMetric;
            const last = prev[prev.length - 1];
            if (
              last &&
              last.step === nextMetric.step &&
              last.epoch === nextMetric.epoch &&
              last.train_loss === nextMetric.train_loss &&
              last.eval_loss === nextMetric.eval_loss
            ) {
              return prev;
            }
            return [...prev.slice(-199), nextMetric];
          });
          return;
        }
        if (data.type === 'vibe_check' && data.snapshot) {
          const snapshot = data.snapshot as VibeCheckSnapshot;
          let nextIndex = 0;
          setVibeTimeline((prev) => {
            const current = prev.filter((item) => Number(item.step || 0) !== Number(snapshot.step || 0));
            const next = [...current, snapshot].sort((a, b) => Number(a.step || 0) - Number(b.step || 0));
            const capped = next.slice(-120);
            nextIndex = capped.length > 0 ? capped.length - 1 : 0;
            return capped;
          });
          setVibeSelectedIndex(nextIndex);
          setVibeError('');
          return;
        }
        if (data.type === 'log' && data.text) {
          const text = String(data.text);
          const metricFromLog = parseMetricFromLogLine(text, experimentId);
          if (metricFromLog) {
            setMetrics((prev) => {
              const last = prev[prev.length - 1];
              if (
                last &&
                last.step === metricFromLog.step &&
                last.epoch === metricFromLog.epoch &&
                last.train_loss === metricFromLog.train_loss &&
                last.eval_loss === metricFromLog.eval_loss
              ) {
                return prev;
              }
              return [...prev.slice(-199), metricFromLog];
            });
          }
          setTrainingLogs((prev) => [...prev.slice(-999), text]);
          return;
        }
        if (data.type === 'epoch_plan' && data.payload && typeof data.payload === 'object') {
          // The trainer's own plan (auto epochs can differ from the form's num_epochs): the epoch counter's total.
          const plan = data.payload as { num_epochs?: unknown; total_steps?: unknown };
          setActiveExperiment((prev) => {
            if (!prev || prev.id !== experimentId) return prev;
            const epochs = Number(plan.num_epochs);
            const steps = Number(plan.total_steps);
            return {
              ...prev,
              // Rounded up to a whole epoch, as the backend stores it (one rule live and after a reload).
              ...(Number.isFinite(epochs) && epochs > 0 ? { total_epochs: Math.ceil(epochs) } : {}),
              ...(Number.isFinite(steps) && steps > 0 ? { total_steps: steps } : {}),
            };
          });
          return;
        }
        if (data.type === 'time_limit_warning' && data.payload && typeof data.payload === 'object') {
          // The worker projects the run will overrun its time limit: show it now.
          setActiveExperiment((prev) => {
            if (!prev) return prev;
            const runtime = (prev.config?._runtime as Record<string, unknown> | undefined) ?? {};
            return {
              ...prev,
              config: { ...(prev.config ?? {}), _runtime: { ...runtime, time_limit_warning: data.payload } },
            } as typeof prev;
          });
          return;
        }
        if (data.type === 'status' && data.status) {
          setActiveExperiment((prev) => (prev ? { ...prev, status: String(data.status) } : prev));
          if (String(data.status) !== 'running') {
            refreshExperiments().catch(() => undefined);
          }
        }
      } catch (err) {
        console.error('WS parse error', err);
      }
    };

    ws.onerror = () => {
      console.error('Training websocket error');
    };

    return () => ws.close();
  }, [activeExperimentKey, projectId]);

  // The form is always visible: resolve the effective config once per project.
  useEffect(() => {
    void previewEffectiveConfig();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [projectId]);

  useEffect(() => {
    if (!activeExperiment) {
      setObservabilitySummary(null);
      setObservabilityRecentCount(0);
      setObservabilityError('');
      setObservabilityLoading(false);
      setVibeTimeline([]);
      setVibeConfig(null);
      setVibeSelectedIndex(0);
      setVibeError('');
      setVibeLoading(false);
      return;
    }
    const experimentId = activeExperiment.id;
    void loadObservabilitySummary(experimentId, { silent: false });
    void loadVibeTimeline(experimentId, { silent: false });
    const pollMs = activeExperiment.status === 'running' ? 7000 : 15000;
    const interval = window.setInterval(() => {
      void loadObservabilitySummary(experimentId, { silent: true });
      void loadVibeTimeline(experimentId, { silent: true });
    }, pollMs);
    return () => window.clearInterval(interval);
  }, [activeExperimentKey, projectId]);

  const handleCreate = async (nameOverride?: string): Promise<Experiment | null> => {
    const runName = (nameOverride ?? name).trim();
    if (!runName) return null;
    setTrainingError(null);
    setTrainingWarnings([]);

    const config = buildTrainingConfigPayload();

    try {
      const res = await api.post<Experiment>(`/projects/${projectId}/training/experiments`, { name: runName, config });
      const created = res.data;
      setExperiments((prev) => [created, ...prev]);
      setName('');
      setTrainingRuntimeId('auto');
      setPreflightPreview(null);
      setPreflightPreviewError('');
      setPreflightPlan(null);
      setPreflightPlanError('');
      setRecipeResolveError('');
      setTouchedConfig(untouchedConfig());
      // The edits are saved in the run now: forget the draft, and the form as it is after this create is
      // the new "unedited" state.
      clearTrainDraft(projectId);
      draftRebaselineRef.current = true;
      formEditedRef.current = false;
      setDraftNotice(null);
      return created;
    } catch (err) {
      setTrainingError(parseErrorEnvelope(err));
      return null;
    }
  };

  /** The form's Train button: open the launch confirmation on the form's settings. The run (named after
   *  the date when the field is blank) is created on Launch, then started (phase 7k: Cancel creates nothing). */
  const handleTrainFromForm = async () => {
    if (formCreating) return;
    // UI simplification pass, phase 4: a run made by an earlier Train that was never launched (the
    // page was reloaded before Launch) goes straight to the confirmation when the form still shows
    // exactly that run's settings, instead of a second identical run. Any edit creates a new run.
    if (waitingFormRun) {
      setPendingStartExperiment(waitingFormRun);
      return;
    }
    const stamp = new Date().toISOString().slice(0, 16).replace('T', '-').replace(':', '');
    setPendingFormLaunch({ name: name.trim() || `run-${stamp}`, config: buildTrainingConfigPayload(), baseModel });
  };

  /** Launch from the confirmation over the form: create the run, then start it. */
  const launchFromForm = async (runName: string) => {
    setFormCreating(true);
    try {
      const created = await handleCreate(runName);
      if (created) await handleStart(created.id, created);
    } finally {
      setFormCreating(false);
    }
  };

  /** Phase 7l: the quick CPU card's run. Created from the confirmed body (form + preset), then started;
   *  the form, its draft and its unsaved edits stay as they are. */
  const launchQuickRun = async (runName: string, config: Record<string, unknown>) => {
    setFormCreating(true);
    setTrainingError(null);
    try {
      const res = await api.post<Experiment>(`/projects/${projectId}/training/experiments`, { name: runName, config });
      const created = res.data;
      setExperiments((prev) => [created, ...prev]);
      await handleStart(created.id, created);
    } catch (err) {
      setTrainingError(parseErrorEnvelope(err));
    } finally {
      setFormCreating(false);
      void loadQuickPlan();
    }
  };

  const loadQuickPlan = async () => {
    try {
      setQuickPlan(await fetchQuickCpuRunPlan(projectId, baseModel));
    } catch {
      setQuickPlan(null);
    }
  };

  const openQuickRunConfirm = () => {
    if (formCreating) return;
    const stamp = new Date().toISOString().slice(0, 16).replace('T', '-').replace(':', '');
    setPendingFormLaunch({
      name: `quick-cpu-${stamp}`,
      config: buildQuickCpuRunConfig(buildTrainingConfigPayload()),
      baseModel,
      quick: true,
    });
  };

  // Prefill from the latest run's config (what the user trained
  // last is the best default), else the project's base model. Once per
  // project, after the runs list has loaded (the stored config carries no
  // base_model — that is a column on the run — so both are applied).
  const [formPrefilledFor, setFormPrefilledFor] = useState<number | null>(null);
  const [prefillSourceId, setPrefillSourceId] = useState<number | null>(null);
  useEffect(() => {
    // Phase 7k: waits for the saved overrides too, and applies them over the latest run's config in one pass.
    if (!experimentsLoaded || overridesSettledFor !== projectId || formPrefilledFor === projectId) return;
    // A quick CPU run (phase 7l) is never the form's source: its preset (60 steps, local runtime) stays on it.
    const latest = experiments.find((exp) => exp.config && typeof exp.config === 'object' && !exp.config.is_baseline && !exp.config.run_preset);
    const saved = savedOverridesRef.current?.projectId === projectId ? savedOverridesRef.current.overrides : {};
    const savedNamesModel = typeof saved.base_model === 'string' && !!saved.base_model.trim();
    if (latest?.config) {
      const merged: Record<string, unknown> = { ...(latest.config as Record<string, unknown>), ...saved };
      // A saved eval / save cadence override is a choice: it ends the latest run's auto cadence.
      if ('eval_steps' in saved || 'save_steps' in saved) merged.eval_steps_auto = false;
      applySuggestedConfig(merged);
      if (latest.base_model && !savedNamesModel) setBaseModel(latest.base_model);
    } else {
      if (Object.keys(saved).length > 0) applySuggestedConfig(saved);
      if (defaultBaseModel && !savedNamesModel) setBaseModel(defaultBaseModel);
    }
    setPrefillSourceId(latest?.config ? latest.id : null);
    setFormPrefilledFor(projectId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [experimentsLoaded, experiments, defaultBaseModel, projectId, formPrefilledFor, overridesSettledFor]);

  /** The newest run, when it is a plain run still waiting to start (never launched). */
  const newestWaitingRun = useMemo((): Experiment | null => {
    const newest = experiments.reduce<Experiment | null>((best, exp) => (!best || exp.id > best.id ? exp : best), null);
    if (!newest || newest.status !== 'pending' || (newest as { started_at?: unknown }).started_at) return null;
    const cfg = (newest.config ?? {}) as Record<string, unknown>;
    if (cfg.is_baseline) return null;
    if (cfg.run_preset) return null;
    if ((newest as { seed_group_id?: unknown }).seed_group_id) return null;
    if (Number(cfg.num_seeds ?? 1) > 1 || Array.isArray(cfg.seeds)) return null;
    return newest;
  }, [experiments]);
  // The create body the form would send right after it was prefilled from a run (the effect runs after
  // the render that applied the prefill). Any later change to the body (a field, the defaults switch,
  // seeds, the base model) makes the form "edited".
  const [prefillSnapshot, setPrefillSnapshot] = useState<{ runId: number; body: string } | null>(null);
  useEffect(() => {
    if (formPrefilledFor !== projectId) return;
    setPrefillSnapshot(prefillSourceId == null
      ? null
      : { runId: prefillSourceId, body: JSON.stringify(buildTrainingConfigPayload()) });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [formPrefilledFor, projectId, prefillSourceId]);
  // Phase 7b (gap N5): unsaved edits on this form survive leaving Train (Phase 7 lost every edit on a
  // Results round trip). Once the user edited something, the draft is kept per project in sessionStorage as
  // {baseline, draft}: the form as it was filled (prefill + saved overrides) and as the user left it. On the
  // next visit, after the prefill AND the saved overrides have landed, only the fields the user changed
  // (draft != its own baseline) are applied on top of the fresh form; a changed field whose saved value
  // also moved since (a newer run, a gap-panel override, another base model) keeps the saved value. The
  // notice names both (review S1). Nothing changes for a form nobody edited.
  type TrainDraftSnapshot = {
    values: Record<string, unknown>;
    useProfileDefaults: boolean;
    touched: Record<ConfigFieldKey, boolean>;
    name: string;
  };
  const snapshotOf = (): TrainDraftSnapshot => ({
    values: buildTrainingConfigPayload({ allFields: true }),
    useProfileDefaults,
    touched: touchedConfig,
    name,
  });
  const draftBaselineRef = useRef<{ projectId: number; snapshot: TrainDraftSnapshot } | null>(null);
  const draftRebaselineRef = useRef(false);
  // Keys an automatic fill (the gap panel's apply event) just set: they move the baseline, not the draft.
  const autoFillKeysRef = useRef<string[]>([]);
  const formEditedRef = useRef(false);
  const [draftNotice, setDraftNotice] = useState<{ kept: string[]; notKept: string[] } | null>(null);
  const applySnapshot = (snap: TrainDraftSnapshot) => {
    applySuggestedConfig(snap.values);
    setName(snap.name);
    // After applySuggestedConfig (which turns the defaults switch off and marks the keys touched).
    setUseProfileDefaults(snap.useProfileDefaults);
    setTouchedConfig({ ...untouchedConfig(), ...snap.touched });
    if (snap.touched.num_epochs) {
      // A kept epochs edit is explicit, as the edit itself was.
      setKeepAutoEpochs(false);
      autoEpochsOnRef.current = false;
    }
  };
  useEffect(() => {
    if (formPrefilledFor !== projectId || overridesSettledFor !== projectId) return;
    const fresh = snapshotOf();
    draftBaselineRef.current = { projectId, snapshot: fresh };
    formEditedRef.current = false;
    const saved = parseTrainDraft(readTrainDraft(projectId));
    if (!saved) {
      clearTrainDraft(projectId);
      setDraftNotice(null);
      return;
    }
    const kept: string[] = [];
    const notKept: string[] = [];
    for (const key of changedDraftKeys(saved.baseline, saved.draft)) {
      if (key === DRAFT_NAME_KEY) kept.push(key);
      else if (key === DRAFT_DEFAULTS_KEY) {
        (fresh.useProfileDefaults === saved.baseline.useProfileDefaults ? kept : notKept).push(key);
      } else {
        (sameValue(fresh.values[key], saved.baseline.values[key]) ? kept : notKept).push(key);
      }
    }
    if (kept.length === 0) {
      clearTrainDraft(projectId);
      setDraftNotice(notKept.length > 0 ? { kept, notKept } : null);
      return;
    }
    const values = { ...fresh.values };
    const touched = { ...fresh.touched };
    for (const key of kept) {
      if (key === DRAFT_NAME_KEY || key === DRAFT_DEFAULTS_KEY) continue;
      values[key] = saved.draft.values[key];
      if (Object.prototype.hasOwnProperty.call(touched, key)) touched[key as ConfigFieldKey] = true;
    }
    applySnapshot({
      values,
      touched,
      name: kept.includes(DRAFT_NAME_KEY) ? saved.draft.name : fresh.name,
      useProfileDefaults: kept.includes(DRAFT_DEFAULTS_KEY) ? saved.draft.useProfileDefaults : fresh.useProfileDefaults,
    });
    formEditedRef.current = true;
    setDraftNotice({ kept, notKept });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [formPrefilledFor, overridesSettledFor, projectId]);
  const draftReady = formPrefilledFor === projectId && overridesSettledFor === projectId;
  const currentSnapshot = draftReady ? snapshotOf() : null;
  const currentDraft = currentSnapshot ? JSON.stringify(currentSnapshot) : null;
  useEffect(() => {
    const baseline = draftBaselineRef.current;
    if (currentSnapshot == null || !baseline || baseline.projectId !== projectId) return;
    if (draftRebaselineRef.current) {
      draftRebaselineRef.current = false;
      draftBaselineRef.current = { projectId, snapshot: currentSnapshot };
      clearTrainDraft(projectId);
      return;
    }
    if (autoFillKeysRef.current.length > 0) {
      const keys = autoFillKeysRef.current;
      autoFillKeysRef.current = [];
      const values = { ...baseline.snapshot.values };
      for (const key of keys) {
        if (Object.prototype.hasOwnProperty.call(currentSnapshot.values, key)) values[key] = currentSnapshot.values[key];
      }
      baseline.snapshot = { ...baseline.snapshot, values };
    }
    // Only what the user changed: an automatic fill is not a draft.
    if (!formEditedRef.current) return;
    if (changedDraftKeys(baseline.snapshot, currentSnapshot).length === 0) clearTrainDraft(projectId);
    else writeTrainDraft(projectId, JSON.stringify({ v: 2, baseline: baseline.snapshot, draft: currentSnapshot }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [currentDraft, projectId]);
  const discardTrainDraft = () => {
    const baseline = draftBaselineRef.current;
    clearTrainDraft(projectId);
    formEditedRef.current = false;
    setDraftNotice(null);
    if (baseline && baseline.projectId === projectId) applySnapshot(baseline.snapshot);
  };

  /** True when every stored config key is one the form can show (a key of the create body it was
   *  prefilled into) or one the backend stamps on create. A run made elsewhere (checkpoint resume,
   *  clone / rerun, workflow run) carries keys the form cannot show, so Train must not launch it. */
  const storedConfigFitsForm = (run: Experiment, snapshotBody: string): boolean => {
    let formKeys: Set<string>;
    try {
      // Plus every field the form can show: with auto epochs kept on, the body leaves out num_epochs /
      // auto_epochs / gradient_accumulation_steps that the stored run config still carries.
      formKeys = new Set([
        ...Object.keys(JSON.parse(snapshotBody) as Record<string, unknown>),
        ...Object.keys(buildTrainingConfigPayload({ allFields: true })),
      ]);
    } catch {
      return false;
    }
    return Object.keys((run.config ?? {}) as Record<string, unknown>).every(
      (key) => formKeys.has(key) || BACKEND_CREATE_STAMPS.has(key),
    );
  };
  /** That run, while the form still shows exactly what it was prefilled with from it (no run name, one
   *  seed, the same create body and base model, and nothing in its stored config the form cannot show). */
  const waitingFormRun = newestWaitingRun
    && prefillSnapshot
    && storedConfigFitsForm(newestWaitingRun, prefillSnapshot.body)
    && prefillSnapshot.runId === newestWaitingRun.id
    && !name.trim()
    && numSeeds <= 1
    && baseModel === newestWaitingRun.base_model
    && JSON.stringify(buildTrainingConfigPayload()) === prefillSnapshot.body
    ? newestWaitingRun
    : null;


  // Check readiness on mount and whenever the base model changes
  // (debounced — the defaults land asynchronously and typing is bursty).
  useEffect(() => {
    const timer = window.setTimeout(() => {
      void runPreflightPreview();
      void loadQuickPlan();
    }, 600);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [baseModel, projectId]);

  const handleStart = async (experimentId: number, createdRun?: Experiment) => {
    setTrainingError(null);
    setTrainingWarnings([]);
    try {
      const preflightRes = await api.get<TrainingExperimentPreflightResponse>(
        `/projects/${projectId}/training/experiments/${experimentId}/preflight`,
      );
      const preflight = preflightRes.data?.preflight;
      if (preflight && !preflight.ok) {
        const errors = Array.isArray(preflight.errors) ? preflight.errors.filter(Boolean) : [];
        const hints = Array.isArray(preflight.hints) ? preflight.hints.filter(Boolean) : [];
        const hintText = hints.length > 0 ? ` Fix hints: ${hints.slice(0, 2).join(' | ')}` : '';
        // Build a synthetic envelope from the preflight result so the
        // shared <ErrorPanel> renders it the same way as backend
        // errors. The hint list lands in metadata so the user can
        // expand "Technical details" to see all of them.
        const msg = errors.length > 0
          ? `Preflight failed: ${errors.join(' | ')}${hintText}`
          : 'Preflight failed due to incompatible configuration.';
        setTrainingError(parseErrorEnvelope(msg));
        return;
      }
      const warnings = Array.isArray(preflight?.warnings) ? preflight.warnings.filter(Boolean) : [];
      setTrainingWarnings(warnings);

      const res = await api.post(`/projects/${projectId}/training/experiments/${experimentId}/start`);
      setExperiments((prev) =>
        prev.map((exp) => (exp.id === experimentId ? { ...exp, status: 'running' } : exp))
      );
      setTaskState(String(res.data?.task_id || '').trim() ? 'queued' : '');
      // A run created a moment ago (Launch over the form) is not in this render's ``experiments`` yet.
      const exp = experiments.find((e) => e.id === experimentId) ?? createdRun;
      if (exp) {
        setActiveExperiment({ ...exp, status: 'running' });
        setMetrics([]);
        setTrainingLogs([]);
        setObservabilitySummary(null);
        setObservabilityRecentCount(0);
        setObservabilityError('');
        void loadObservabilitySummary(experimentId, { silent: true });
      }
    } catch (err) {
      setTrainingError(parseErrorEnvelope(err));
    }
  };

  const handleCancel = async (experimentId: number) => {
    setTrainingError(null);
    try {
      await api.post(`/projects/${projectId}/training/experiments/${experimentId}/cancel`);
      setActiveExperiment((prev) => (prev ? { ...prev, status: 'cancelled' } : prev));
      setTaskState('cancel_requested');
      refreshExperiments().catch(() => undefined);
    } catch (err) {
      setTrainingError(parseErrorEnvelope(err));
    }
  };

  const handleApplyHardwareRecommendation = (rec: RecommendationResult) => {
    setBaseModel(rec.base_model);
    setUseLora(true);
    setLoraR(rec.lora_rank);
    setLoraAlpha(rec.lora_rank * 2);
    setBatchSize(rec.training_batch_size);
    setTouchedConfig((prev) => ({
      ...prev,
      use_lora: true,
      lora_r: true,
      lora_alpha: true,
      batch_size: true,
    }));
    setShowHardwareModal(false);
  };

  const viewDashboard = (exp: Experiment) => {
    // Re-opening the same run keeps its metrics: the effects that load them
    // only re-fire when the run (or its status) changes.
    if (activeExperiment?.id !== exp.id) setMetrics([]);
    setActiveExperiment(exp);
    setTrainingLogs([]);
    setTaskState('');
    setTrainingWarnings([]);
    setObservabilitySummary(null);
    setObservabilityRecentCount(0);
    setObservabilityError('');
    setVibeTimeline([]);
    setVibeConfig(null);
    setVibeSelectedIndex(0);
    setVibeError('');
    void loadObservabilitySummary(exp.id, { silent: true });
    void loadVibeTimeline(exp.id, { silent: true });
  };

  const toggleCompareSelection = (expId: number) => {
    setSelectedForCompare((prev) =>
      prev.includes(expId) ? prev.filter((id) => id !== expId) : [...prev, expId]
    );
  };

  if (showCompare && selectedForCompare.length > 1) {
    return (
      <ExperimentCompare
        experimentIds={selectedForCompare}
        onClose={() => setShowCompare(false)}
        projectId={projectId}
      />
    );
  }

  if (activeExperiment) {
    return (
      <TrainingRunView
        projectId={projectId}
        activeExperiment={activeExperiment}
        metrics={metrics}
        taskState={taskState}
        trainingError={trainingError}
        trainingWarnings={trainingWarnings}
        trainingLogs={trainingLogs}
        observabilitySummary={observabilitySummary}
        observabilityRecentCount={observabilityRecentCount}
        observabilityError={observabilityError}
        observabilityLoading={observabilityLoading}
        vibeTimeline={vibeTimeline}
        vibeSelectedIndex={vibeSelectedIndex}
        vibeConfig={vibeConfig}
        vibeError={vibeError}
        vibeLoading={vibeLoading}
        onBack={() => {
          setActiveExperiment(null);
          setTaskState('');
          setTrainingWarnings([]);
          refreshExperiments().catch(() => undefined);
        }}
        onCancel={(experimentId) => void handleCancel(experimentId)}
        onDismissError={() => setTrainingError(null)}
        onRefreshExperiments={() => void refreshExperiments()}
        onRefreshObservability={(experimentId) => void loadObservabilitySummary(experimentId)}
        onRefreshVibe={(experimentId) => void loadVibeTimeline(experimentId)}
        onSelectVibe={setVibeSelectedIndex}
      />
    );
  }

  {
    const readiness: TrainReadiness = preflightPreviewLoading
      ? { state: 'checking', errors: [], warnings: [] }
      : preflightPreviewError
        ? { state: 'error', errors: [], warnings: [], message: preflightPreviewError }
        : preflightPreview
          ? {
              state: preflightPreview.ok ? 'ready' : 'blocked',
              errors: preflightPreview.errors ?? [],
              warnings: preflightPreview.warnings ?? [],
            }
          : { state: 'idle', errors: [], warnings: [] };

    const presetsSection = (
      <div className="training-form-presets">
        <div className="form-group">
          <label className="form-label">Training preset</label>
          <div className="form-inline-actions">
            <select
              className="input training-recipe-select"
              value={selectedRecipeId}
              onChange={(e) => setSelectedRecipeId(e.target.value)}
              data-testid="train-form-preset"
            >
              <option value="">Select preset</option>
              {trainingRecipes.map((recipe) => (
                <option key={recipe.recipe_id} value={recipe.recipe_id}>
                  {recipe.display_name}
                </option>
              ))}
            </select>
            <button
              className="btn btn-secondary"
              onClick={() => void applySelectedRecipe()}
              disabled={recipeResolveLoading || !selectedRecipeId}
            >
              {recipeResolveLoading ? 'Applying...' : 'Apply preset'}
            </button>
            <button className="btn btn-secondary" onClick={() => setShowHardwareModal(true)} title="Optimize settings for target hardware">
              Hardware auto-tuner
            </button>
          </div>
          <div className="form-hint">
            A training preset applies a domain-agnostic config patch, then runtime/profile defaults and preflight.
          </div>
          {recipeResolveError && (
            <div className="training-alert training-alert--warning training-alert--tight">{recipeResolveError}</div>
          )}
        </div>
        <label className="form-label form-label-inline">
          <input
            type="checkbox"
            checked={useProfileDefaults}
            onChange={(e) => {
              // Turning the switch by hand means "send what the form shows" (or "use the defaults"): auto epochs
              // follows the switch again.
              setKeepAutoEpochs(false);
              autoEpochsOnRef.current = e.target.checked;
              setUseProfileDefaults(e.target.checked);
            }}
          />
          Use domain runtime defaults for untouched fields
        </label>
      </div>
    );

    const ownSections = [
      {
        id: 'model',
        group: 'common' as const,
        title: 'Model and hyperparameters',
        hint: 'epochs, batch size, learning rate, OCR-noise copies, the model recommender',
        render: () => (
          <div className="training-config-grid training-config-grid--essentials">
            <TrainingModelEssentialsSection
              form={configForm}
              applyBenchmarkWinner={applyBenchmarkWinner}
              applyModelSelectionChoice={applyModelSelectionChoice}
              applyModelWizardRecommendation={applyModelWizardRecommendation}
              baseModelIntrospection={baseModelIntrospection}
              baseModelIntrospectionError={baseModelIntrospectionError}
              baseModelIntrospectionLoading={baseModelIntrospectionLoading}
              benchmarkError={benchmarkError}
              benchmarkHistory={benchmarkHistory}
              benchmarkLoading={benchmarkLoading}
              benchmarkResult={benchmarkResult}
              buildTrainingConfigPayload={buildTrainingConfigPayload}
              introspectBaseModel={introspectBaseModel}
              isAlignmentMode={isAlignmentMode}
              projectId={projectId}
              runModelBenchmarkSweep={runModelBenchmarkSweep}
              runModelWizard={runModelWizard}
              runtimeCatalog={runtimeCatalog}
              runtimeCatalogError={runtimeCatalogError}
              selectedRuntimeModalities={selectedRuntimeModalities}
              selectedRuntimeModalitiesDeclared={selectedRuntimeModalitiesDeclared}
              selectedRuntimeSpec={selectedRuntimeSpec}
              setWizardPrimaryLanguage={setWizardPrimaryLanguage}
              setWizardTargetDevice={setWizardTargetDevice}
              setWizardTaskProfile={setWizardTaskProfile}
              setWizardVramGb={setWizardVramGb}
              showSetupConfig
              showSetupPower
              wizardError={wizardError}
              wizardLoading={wizardLoading}
              wizardPrimaryLanguage={wizardPrimaryLanguage}
              wizardResult={wizardResult}
              wizardTargetDevice={wizardTargetDevice}
              wizardTaskProfile={wizardTaskProfile}
              wizardVramGb={wizardVramGb}
            />
          </div>
        ),
      },
      {
        id: 'lora',
        group: 'common' as const,
        title: 'LoRA and advanced training',
        hint: 'PEFT, precision, OOM retry, curriculum, alignment, observability',
        render: () => (
          <div className="training-config-grid training-config-grid--essentials">
            <TrainingAdvancedPeftSection form={configForm} isAlignmentMode={isAlignmentMode} />
          </div>
        ),
      },
      {
        id: 'seeds',
        group: 'common' as const,
        title: 'Seeds',
        hint: 'base seed, explicit seed list, parallel dispatch',
        render: () => <TrainingMultiSeedSection form={configForm} />,
      },
      {
        id: 'mode',
        title: 'Training mode',
        hint: 'continued pretraining on documents, DPO, ORPO (the default is SFT)',
        render: () => <TrainingModeSection form={configForm} />,
      },
      {
        id: 'checks',
        title: 'Checks',
        hint: 'data readiness, the effective config, preflight and its plan',
        render: () => (
          <>
            <ReadinessPanel projectId={projectId} />
            <TrainingValidationSection
              projectId={projectId}
              effectivePreview={effectivePreview}
              effectivePreviewLoading={effectivePreviewLoading}
              effectivePreviewError={effectivePreviewError}
              preflightPreview={preflightPreview}
              preflightPreviewLoading={preflightPreviewLoading}
              preflightPreviewError={preflightPreviewError}
              preflightPlan={preflightPlan}
              preflightPlanLoading={preflightPlanLoading}
              preflightPlanError={preflightPlanError}
              preferredPlanProfile={preferredPlanProfile}
              preflightContractDetails={preflightContractDetails}
              modelSelectionSummary={modelSelectionSummary}
              onPreviewEffectiveConfig={() => void previewEffectiveConfig()}
              onRunPreflightPreview={() => void runPreflightPreview()}
              onRunPreflightPlan={() => void runPreflightPlan()}
              onApplyPlanSuggestion={applyPlanSuggestion}
            />
          </>
        ),
      },
      {
        id: 'cloud',
        title: 'Cloud burst',
        hint: 'plan and run the job on rented GPUs',
        render: () => <CloudBurstPlanningSection key={projectId} projectId={projectId} />,
      },
      {
        id: 'presets',
        title: 'Training presets',
        hint: 'a preset config patch, the hardware auto-tuner, runtime defaults',
        render: () => presetsSection,
      },
    ];

    const notices = (
      <>
        {draftNotice && (
          <div className="training-alert" data-testid="train-form-draft-restored" role="status">
            {draftNotice.kept.length > 0 && (
              <>Kept your unsaved edits from earlier in this session: {draftNotice.kept.map(draftFieldLabel).join(', ')}.{' '}</>
            )}
            {draftNotice.notKept.length > 0 && (
              <span data-testid="train-form-draft-not-kept">
                Not kept, because the saved setting changed since: {draftNotice.notKept.map(draftFieldLabel).join(', ')}.{' '}
              </span>
            )}
            {draftNotice.kept.length > 0 && (
              <button type="button" className="btn btn-ghost btn-sm" data-testid="train-form-draft-discard" onClick={discardTrainDraft}>
                Discard them
              </button>
            )}
          </div>
        )}
        {waitingFormRun && (
          <div className="training-alert" data-testid="train-form-waiting-run">
            Run #{waitingFormRun.id} · {waitingFormRun.name} was created with these settings and has not started: Train
            opens its launch confirmation. Change a setting to create a new run instead.
          </div>
        )}
        {trainingError && (
          <ErrorPanel envelope={trainingError} onDismiss={() => setTrainingError(null)} testIdPrefix="training-error-bottom" />
        )}
        {trainingWarnings.length > 0 && (
          <div className="training-alert training-alert--warning">Preflight warnings: {trainingWarnings.join(' | ')}</div>
        )}
        {effectivePreview?.warm_start && (
          <div className={`training-warm-start training-warm-start--${effectivePreview.warm_start.source === 'checkpoint' ? 'warm' : 'cold'}`}>
            <strong>Starting weights:</strong>{' '}
            {effectivePreview.warm_start.source === 'checkpoint'
              ? effectivePreview.warm_start.checkpoint_name || effectivePreview.warm_start.manifest?.display_name || 'warm start'
              : 'the base model (no earlier checkpoint)'}
            {' — '}
            {describeWarmStartReason(effectivePreview.warm_start.reason)}
          </div>
        )}
      </>
    );

    return (
      <div className="animate-fade-in training-panel-stack">
        <QuickCpuRunCard plan={quickPlan} baseModel={baseModel} busy={formCreating} onStart={openQuickRunConfirm} />
        {/* A change event from any field of the form marks it edited (the unsaved-edits draft, phase 7b). */}
        <div className="training-form-draft-scope" onChangeCapture={() => { formEditedRef.current = true; }}>
        <TrainForm
          runName={name}
          onRunNameChange={setName}
          baseModel={baseModel}
          onBaseModelChange={setBaseModel}
          onBrowseModels={() => openFormSection('models')}
          taskShapeLabel={`${taskShapeLabel} · ${taskType}`}
          onChangeTaskShape={() => openFormSection('task')}
          numSeeds={numSeeds}
          onNumSeedsChange={(value) => {
            setNumSeeds(value);
            setTouchedConfig((prev) => ({ ...prev, num_seeds: true }));
          }}
          readiness={readiness}
          onCheckAgain={() => void runPreflightPreview()}
          onFix={() => openFormSection('checks')}
          onTrain={() => void handleTrainFromForm()}
          trainDisabled={!baseModel.trim() || readiness.state === 'checking'}
          trainBusy={formCreating}
          sections={[...ownSections, ...moreOptions]}
          openSection={formOpen.id}
          openNonce={formOpen.nonce}
          notices={notices}
        />
        </div>

        {afterForm}

        {(
          <div className="card">
            <div className="training-panel-head">
              <h3 className="training-panel-title">{title}</h3>
            </div>
            <TrainingRunsList
              hideCreateControls
              experiments={experiments}
              jobByExperimentId={jobByExperimentId}
              selectedForCompare={selectedForCompare}
              handleBulkArchiveFailed={handleBulkArchiveFailed}
              handleDeleteExperiment={handleDeleteExperiment}
              handleResetExperiment={handleResetExperiment}
              setPendingStartExperiment={setPendingStartExperiment}
              setShowCompare={setShowCompare}
              toggleCompareSelection={toggleCompareSelection}
              viewDashboard={viewDashboard}
            />
          </div>
        )}

        {onNextStep && !hideStepFooter && (
          <StepFooter
            currentStep="Training"
            nextStep="Results"
            nextStepIcon=""
            isComplete={experiments.some((e) => e.status === 'completed')}
            hint="Start and complete a run to proceed"
            onNext={onNextStep}
          />
        )}

        {showHardwareModal && (
          <HardwareRecommenderModal onClose={() => setShowHardwareModal(false)} onApply={handleApplyHardwareRecommendation} />
        )}

        {pendingFormLaunch && (
          <PreRunConfirmModal
            projectId={projectId}
            config={pendingFormLaunch.config}
            baseModel={pendingFormLaunch.baseModel}
            targetProfileId={pendingFormLaunch.config['target_profile_id'] as string | undefined}
            onCancel={() => setPendingFormLaunch(null)}
            onConfirm={() => {
              const launch = pendingFormLaunch;
              setPendingFormLaunch(null);
              if (launch.quick) void launchQuickRun(launch.name, launch.config);
              else void launchFromForm(launch.name);
            }}
            confirmLabel="Launch"
            title={pendingFormLaunch.quick ? 'Confirm quick run (CPU)' : undefined}
            cpuNote={pendingFormLaunch.quick && quickPlan
              ? `Runs on this machine's CPU: ${quickPlan.max_steps} training steps (LoRA), then the base model and the fine-tune are scored on ${quickPlan.scored_rows} test rows. Takes ${quickRunEstimateText(quickPlan.estimate_minutes)}.`
              : undefined}
          />
        )}

        {pendingStartExperiment && (
          <PreRunConfirmModal
            projectId={projectId}
            config={
              pendingStartExperiment.config && typeof pendingStartExperiment.config === 'object'
                ? (pendingStartExperiment.config as Record<string, unknown>)
                : {}
            }
            baseModel={pendingStartExperiment.base_model}
            targetProfileId={
              (pendingStartExperiment.config as Record<string, unknown> | null | undefined)?.['target_profile_id'] as string | undefined
            }
            onCancel={() => setPendingStartExperiment(null)}
            onConfirm={() => {
              const expId = pendingStartExperiment.id;
              setPendingStartExperiment(null);
              void handleStart(expId);
            }}
            confirmLabel="Launch"
          />
        )}
      </div>
    );
  }

  return null;
}
