/**
 * VerdictCard — the top of Results › Verdict (UI simplification pass, phase 1): one card that
 * answers "is the fine-tune better than the base model?" for the selected run.
 *
 * - Score of record per evaluated set (newest result per set): what it was scored as, the value
 *   with a Wilson 95% interval when it is a per-row pass / fail share, rows scored, and a
 *   "Partial" warning when only some of the set's rows were scored.
 * - Base vs fine-tuned per set, from the existing lift summary (one call per set): base → fine-tuned
 *   on the score-of-record metric (the lift row whose metric is the score's key), rows better /
 *   worse, the noise verdict with McNemar, rules that regressed / still fail, and "Open side by
 *   side" (Compare with A = the baseline run, B = this run, pinned to the two cited result ids).
 *   If the summary cites a fine-tuned result another model answered (an explicit model path; servers
 *   before phase 2 could), the line says so instead of passing it off as the fine-tune's lift. When the
 *   two cited results ran with different rows or max new tokens (read from each result's stored
 *   details), the line says "not like for like": the headline subtracts the two results' aggregates.
 *   When the lift check scored the base model both ways (plain decoding and its own settings), a "Base bar"
 *   line says which one set the bar and both scores (phase 7j, ``baseBarText``).
 * - Cross-prompt pairs (phase 7b, gap N3): for a fine-tuned result on one prompt-format variant of an eval-set version
 *   and a base-model result on another variant of the same version (from the eval-sets list's ``last_evals``), a
 *   "Cross-prompt" line from the lift summary with ``base_dataset_name``: labelled "model and prompt both differ",
 *   with the same rows better / worse + McNemar evidence and "Open side by side" as the same-prompt lines. Only
 *   pairs the server pairs (status ok) are shown.
 * - Best format each (phase 7g, gaps 7f G4 / 7d G2): per eval-set version, when the fine-tuned run's best prompt format
 *   (highest pass rate among its own full results) differs from the base model's best format (highest base pass rate
 *   in ``last_evals``, full results only), one more cross-prompt line pairs those two: each model in the format it
 *   does best, so the cross-format lift is on the card without opening Test sets. Row-capped, early-stopped and
 *   other-eval-type results never count; the line shows each side's pass rate and rows. Same evidence, labels and
 *   ids as the other lines.
 * - One line for the pass/fail rules: PASS / FAIL / NOT MEASURED (never folded together) and the
 *   safety risk, with a button that opens the details (rule report, scorecard, runtime) below.
 *
 * Every number carries its provenance: run #id, the set label (version, prompt format), result id.
 * Read-only: it shows what is stored and changes nothing.
 */

import { useEffect, useState } from 'react';

import api from '../../api/client';
import { evalDatasetLabel, evalResultDatasetLabel, evaluatedModelText, isEvalSetName as isEvalSetLabel, type EvalSet, type EvalSetLastEval } from '../../api/evalSets';
import { fetchSftLiftSummary, type SftLiftSummary } from '../../api/sftLift';
import type { BaselineDecodingBar } from '../../api/evalSummary';
import { resultsPath } from '../../utils/workspaceRoutes';
import InAppLink from '../shared/InAppLink';
import { evaluatedOnText, intervalText, isUnproven, metricDisplayName, shortEvidenceText, type GateEvaluatedOn } from './liftEvidence';
import { sliceBreakdownOf } from './SliceBreakdownPanel';
import { ownDecodingText } from './EvalSummaryCard';
import { resultRunSettings, type ResultRunSettings } from './evalRunPayload';
import { quickRunNoteText, type QuickRunInfo } from '../training/quickCpuRun';
import {
    excludedRowsText,
    isOtherModelResult,
    isStringMatchAside,
    liftKeys,
    partialRowsText,
    pct,
    rowsAnswered,
    rowsInSet,
    scoreOfRecord,
    scoreText,
    seedMeanText,
    unscoredRowsText,
    verdictResultsPerSet,
    type VerdictResultLike,
} from './verdictScore';
import './VerdictCard.css';

export type VerdictGateStatus = 'pass' | 'fail' | 'not_measured';

export interface VerdictGate {
    status: VerdictGateStatus;
    /** Measured rules that failed. */
    failed: string[];
    /** Required metrics with no value (not a failure of the model). */
    missing: string[];
    ruleSet?: string | null;
    /** A seed group's rules are measured on one seed run (the gate report's ``evaluated_on``). */
    evaluatedOn?: GateEvaluatedOn | null;
}

/** Same signature as ``fetchSftLiftSummary``; the panel passes a shared one so Details reuses the answer. */
export type LiftFetcher = (
    projectId: number, experimentId?: number | null, datasetName?: string | null, baseDatasetName?: string | null,
) => Promise<SftLiftSummary>;

/** ``eval_set:<slug>@v<N>[+<variant>]`` → its parts (null for anything else). */
function parseSetLabel(label: string): { slug: string; version: number; variant: string } | null {
    const m = /^eval_set:([^@+]+)@v(\d+)(?:\+(.+))?$/.exec(label);
    return m ? { slug: m[1], version: Number(m[2]), variant: m[3] ?? '' } : null;
}

/**
 * Cross-prompt pairs to show (review S2: at most one per fine-tuned label, and none beside a like-for-like line).
 * For an own result on an eval-set version + variant X that has NO same-prompt base-model result
 * (``last_evals[X].base`` of the run's base model), the newest other label of the same set version (variant Y, or
 * the rows as written) that has one. Returned as [fine-tuned label, base label]; every other pairing is in Compare.
 */
export function crossPromptPairs(ownLabels: string[], evalSets: EvalSet[], baseModel?: string | null): Array<[string, string]> {
    const out: Array<[string, string]> = [];
    const baseOf = (ev: EvalSetLastEval | undefined) => {
        const base = ev?.base;
        if (!base) return null;
        if (baseModel && base.base_model && base.base_model !== baseModel) return null;
        return base;
    };
    for (const label of ownLabels) {
        const parts = parseSetLabel(label);
        if (!parts) continue;
        const set = evalSets.find((s) => s.slug === parts.slug);
        const lastEvals = set?.last_evals ?? {};
        if (baseOf(lastEvals[label])) continue;
        let best: [string, number] | null = null;
        for (const [other, ev] of Object.entries(lastEvals)) {
            const o = parseSetLabel(other);
            if (!o || other === label || o.version !== parts.version || o.variant === parts.variant) continue;
            const base = baseOf(ev);
            if (!base) continue;
            if (!best || base.eval_result_id > best[1]) best = [other, base.eval_result_id];
        }
        if (best) out.push([label, best[0]]);
    }
    return out;
}

/** One side of an "Each in its best format" line: the label it scored, its pass rate and rows scored. */
export interface BestFormatSide {
    label: string;
    passRate: number;
    rows: number;
}

export interface BestFormatPair {
    tuned: BestFormatSide;
    base: BestFormatSide;
}

/** An own result scored every row of its set (not row-capped, not stopped early): its row count, else null. */
function fullRows(r: VerdictResultLike): number | null {
    if (stoppedUnansweredText(r) != null) return null;
    const answered = rowsAnswered(r);
    const rows = rowsInSet(r);
    return answered != null && rows != null && answered >= rows ? answered : null;
}

/**
 * "Each in its best format" pairs (phase 7g): per eval-set version, the fine-tuned run's own result with the highest
 * pass rate vs the base-model result (of the run's base model) with the highest pass rate on the same version.
 * Only full results count on both sides (every row of the set scored: never a row-capped or early-stopped one,
 * and never one whose rows are not stored), all of one eval type per version (the type of the run's first full
 * result there), so a 10-row result can never be called a format's best. Returned only when the two formats differ
 * (same format = the like-for-like line already shows it) and the pair is not already a cross-prompt line
 * (``skip``). Ties keep the label that sorts first, so the line does not flip between renders. Results with no
 * pass rate are never picked. Nothing qualifies: no pair, no line.
 */
export function bestFormatPairs(
    own: VerdictResultLike[],
    evalSets: EvalSet[],
    baseModel?: string | null,
    skip: Array<[string, string]> = [],
): BestFormatPair[] {
    const pick = (cands: BestFormatSide[]) => [...cands]
        .sort((a, b) => (b.passRate - a.passRate) || a.label.localeCompare(b.label))[0] ?? null;
    const byVersion = new Map<string, { slug: string; version: number; evalType: string; tuned: BestFormatSide[] }>();
    for (const r of own) {
        const parts = parseSetLabel(r.dataset_name);
        const rows = fullRows(r);
        if (!parts || r.pass_rate == null || rows == null) continue;
        const key = `${parts.slug}@v${parts.version}`;
        const entry = byVersion.get(key) ?? { slug: parts.slug, version: parts.version, evalType: r.eval_type, tuned: [] };
        if (r.eval_type !== entry.evalType) continue;
        if (!entry.tuned.some((c) => c.label === r.dataset_name)) entry.tuned.push({ label: r.dataset_name, passRate: r.pass_rate, rows });
        byVersion.set(key, entry);
    }
    const out: BestFormatPair[] = [];
    for (const { slug, version, evalType, tuned: tunedCands } of byVersion.values()) {
        const set = evalSets.find((s) => s.slug === slug);
        const baseCands: BestFormatSide[] = [];
        for (const [label, ev] of Object.entries(set?.last_evals ?? {})) {
            const o = parseSetLabel(label);
            const base = ev?.base;
            if (!o || o.version !== version || !base || base.pass_rate == null) continue;
            if (baseModel && base.base_model && base.base_model !== baseModel) continue;
            if (base.eval_type !== evalType || base.stopped_unanswered) continue;
            const answered = base.rows_answered;
            const rows = base.rows_in_set;
            if (answered == null || rows == null || answered < rows) continue;
            baseCands.push({ label, passRate: base.pass_rate, rows: answered });
        }
        const tuned = pick(tunedCands);
        const base = pick(baseCands);
        if (!tuned || !base) continue;
        if (parseSetLabel(tuned.label)?.variant === parseSetLabel(base.label)?.variant) continue;
        if (skip.some(([t, b]) => t === tuned.label && b === base.label)) continue;
        out.push({ tuned, base });
    }
    return out;
}

/** Phase 7g (G7): the opt-in early cutoff fired on this result (``metrics.stopped_unanswered``): its note, else null. */
export function stoppedUnansweredText(r: VerdictResultLike): string | null {
    const block = (r.metrics as { stopped_unanswered?: { after_rows?: unknown; note?: unknown } } | null | undefined)?.stopped_unanswered;
    if (!block || typeof block !== 'object') return null;
    if (typeof block.note === 'string' && block.note) return block.note;
    return typeof block.after_rows === 'number'
        ? `The model never answered in this prompt format: stopped after ${block.after_rows} rows with 0 parsable answers.`
        : null;
}

/** A run's stored eval results (``GET /evaluation/results/{run}``): reads the base side's rows / tokens. */
export type ResultsFetcher = (projectId: number, experimentId: number) => Promise<VerdictResultLike[]>;

async function fetchRunResults(projectId: number, experimentId: number): Promise<VerdictResultLike[]> {
    const res = await api.get<VerdictResultLike[]>(`/projects/${projectId}/evaluation/results/${experimentId}`);
    return Array.isArray(res?.data) ? res.data : [];
}

/** "pass 90.5%, 600 rows" (one side of an "Each in its best format" line). */
function sideText(side: BestFormatSide): string {
    return `pass ${(side.passRate * 100).toFixed(1)}%, ${side.rows.toLocaleString('en-US')} ${side.rows === 1 ? 'row' : 'rows'}`;
}

/** "100 rows at 256 max new tokens" (the parts that are stored). */
function settingsText(s: ResultRunSettings): string {
    const rows = s.rowsAnswered != null ? `${s.rowsAnswered.toLocaleString('en-US')} rows` : 'rows not stored';
    return s.tokens != null ? `${rows} at ${s.tokens} max new tokens` : rows;
}

/** The two cited results ran with different rows answered or max new tokens (only where both are stored). */
export function settingsDiffer(base: ResultRunSettings, tuned: ResultRunSettings): boolean {
    const rows = base.rowsAnswered != null && tuned.rowsAnswered != null && base.rowsAnswered !== tuned.rowsAnswered;
    const tokens = base.tokens != null && tuned.tokens != null && base.tokens !== tuned.tokens;
    return rows || tokens;
}

/**
 * Phase 7j: which decoding set the base-model bar, when the lift check scored the base model both ways (plain
 * decoding and the model's own ``generation_config``; the higher score is the bar). Null when only one decoding
 * was scored. ``lineMetric`` is the metric the lift line shows: the bar's metric is named when it differs.
 */
export function baseBarText(bar: BaselineDecodingBar | null | undefined, lineMetric?: string | null): string | null {
    if (!bar || typeof bar.neutral !== 'number' || typeof bar.model !== 'number') return null;
    const own = ownDecodingText(bar.model_settings ?? null);
    const ownSide = own === 'its own settings' ? `the model's own settings` : `the model's own settings (${own})`;
    const plain = `plain decoding at ${bar.neutral.toFixed(3)}`;
    const mine = `${ownSide} at ${bar.model.toFixed(3)}`;
    const on = bar.metric_id && lineMetric && bar.metric_id !== lineMetric ? ` on ${metricDisplayName(bar.metric_id)}` : '';
    if (bar.chosen === 'model') return `Base bar${on}: ${mine} beat ${plain}.`;
    if (bar.model === bar.neutral) return `Base bar${on}: ${plain}; ${mine} scored the same.`;
    return `Base bar${on}: ${plain} beat ${mine}.`;
}

interface VerdictCardProps {
    projectId: number;
    experimentId: number | null;
    /** "Run #21 · exp-21" (picked-data provenance). */
    runLabel: string;
    /** The run is a lift-check baseline (the base model). */
    isBaseline?: boolean;
    /** The selected run's results, newest first. */
    results: VerdictResultLike[];
    gate: VerdictGate | null;
    /** The gate report could not be loaded (its error text). */
    gateError?: string | null;
    /** The safety scorecard's overall risk, when there is one. */
    safetyRisk?: string | null;
    /** Opens the Verdict details (rule report, scorecard, runtime). */
    onOpenDetails?: () => void;
    /** Where "define slices" points (Failures › Advanced). */
    slicesHref?: string;
    /** Lift-summary fetch (defaults to ``fetchSftLiftSummary``). */
    fetchLift?: LiftFetcher;
    /** A run's results (defaults to ``GET /evaluation/results/{run}``): the base side's stored rows / tokens. */
    fetchResults?: ResultsFetcher;
    /** The project's eval sets (their ``last_evals``): which cross-prompt pairs have a base-model side. */
    evalSets?: EvalSet[];
    /** The run's base model (a cross-prompt base side must be this model's). */
    baseModel?: string | null;
    /** Changes when a background eval for this run finished (the lift lines refetch). */
    refreshKey?: string | number;
    /** Phase 7k: the run is a seed-group leader — its seed runs' ids (empty when not known yet); null / absent
     *  for any other run. A leader is never trained itself: its score is the mean over its seeds. */
    seedRuns?: number[] | null;
    /** Phase 7l: the run was made by the quick CPU preset (``quickRunInfo(run.config)``); null / absent otherwise. */
    quickRun?: QuickRunInfo | null;
    /** The run cannot be scored at all (the summary's ``auto_eval_skip_reason``: a simulated run, or one that saved
     *  no model weights); null / absent otherwise. Replaces the "Not scored yet, run an evaluation" hint. */
    notEvaluable?: 'simulated_run' | 'no_model_weights' | null;
}

const NOT_EVALUABLE_TEXT: Record<'simulated_run' | 'no_model_weights', string> = {
    simulated_run: 'Nothing to score: this is a simulated run (a loss curve only, no model weights). Train a real run to score it against the base model.',
    no_model_weights: 'Nothing to score: this run saved no model weights. Train it again (or pick a run that saved weights) to score it against the base model.',
};

const GATE_BADGE: Record<VerdictGateStatus, { label: string; className: string }> = {
    pass: { label: 'PASS', className: 'badge-success' },
    fail: { label: 'FAIL', className: 'badge-error' },
    not_measured: { label: 'NOT MEASURED', className: 'badge-warning' },
};

function signed(value: number): string {
    return `${value >= 0 ? '+' : '−'}${Math.abs(value).toFixed(3)}`;
}

function plural(n: number, one: string, many: string): string {
    return `${n} ${n === 1 ? one : many}`;
}

interface LiftLineProps {
    projectId: number;
    experimentId: number;
    liftKey: string;
    /** A cross-prompt line: the base side's label (another variant of the same set version). */
    baseKey?: string;
    /** A cross-prompt line that pairs each model's best format (``bestFormatPairs``): both sides' pass rate + rows. */
    bestFormat?: BestFormatPair;
    refreshToken: unknown;
    /** The run's own results on this key's set(s): the score of record names the lift row. */
    results: VerdictResultLike[];
    /** Every result of the run (to tell when the summary cites one another model answered). */
    allResults?: VerdictResultLike[];
    fetchLift: LiftFetcher;
    fetchResults: ResultsFetcher;
    onOpenDetails?: () => void;
    /** Phase 7l: a quick CPU run -- the note + the sizing line on the built-in test examples' line. */
    quickRun?: QuickRunInfo | null;
}

function LiftLine({ projectId, experimentId, liftKey, baseKey, bestFormat, refreshToken, results, allResults = [], fetchLift, fetchResults, onOpenDetails, quickRun = null }: LiftLineProps) {
    // The answer for one request (run, set, refresh); a newer request shows "loading" until it lands.
    const token = `${projectId}|${experimentId}|${liftKey}|${baseKey ?? ''}|${String(refreshToken)}`;
    const [loaded, setLoaded] = useState<{ token: string; summary: SftLiftSummary | null; error: boolean } | null>(null);
    const testKey = baseKey ? `${bestFormat ? 'best' : 'cross'}-${liftKey}-vs-${baseKey}` : liftKey || 'builtin';
    const cross = !!baseKey;
    const baseFormat = baseKey ? (parseSetLabel(baseKey)?.variant || 'the rows as written') : '';
    const tunedFormat = liftKey ? (parseSetLabel(liftKey)?.variant || 'the rows as written') : '';

    useEffect(() => {
        let alive = true;
        const request = baseKey
            ? fetchLift(projectId, experimentId, liftKey, baseKey)
            : liftKey ? fetchLift(projectId, experimentId, liftKey) : fetchLift(projectId, experimentId);
        request
            .then((res) => { if (alive) setLoaded({ token, summary: res && typeof res === 'object' && res.status ? res : null, error: false }); })
            .catch(() => { if (alive) setLoaded({ token, summary: null, error: true }); });
        return () => { alive = false; };
    }, [projectId, experimentId, liftKey, baseKey, token, fetchLift]);

    const current = loaded?.token === token ? loaded : null;
    const summary = current?.summary ?? null;
    // The built-in line reads the test split; when the run has only a validation (or other) result the server
    // pairs on that and says so (``eval_split_is_test`` false), and the line names it rather than "test examples".
    const setLabel = liftKey
        ? evalDatasetLabel(liftKey)
        : summary?.eval_split_is_test === false
            ? `the ${summary.eval_split_label || summary.eval_split || 'other'} (not the test split)`
            : 'the built-in test examples';

    // The base side's stored result (filed under the baseline run): its rows / max new tokens.
    const baseRunId = summary?.status === 'ok' ? summary.baseline?.experiment_id ?? null : null;
    const baseResultId = summary?.status === 'ok' ? summary.baseline?.eval_result_id ?? null : null;
    const baseToken = `${projectId}|${baseRunId}|${baseResultId}`;
    const [baseLoaded, setBaseLoaded] = useState<{ token: string; settings: ResultRunSettings | null } | null>(null);
    useEffect(() => {
        if (baseRunId == null || baseResultId == null) return undefined;
        let alive = true;
        fetchResults(projectId, baseRunId)
            .then((rows) => {
                const found = Array.isArray(rows) ? rows.find((r) => r.id === baseResultId) : undefined;
                if (alive) setBaseLoaded({ token: baseToken, settings: found ? resultRunSettings(found) : null });
            })
            .catch(() => { if (alive) setBaseLoaded({ token: baseToken, settings: null }); });
        return () => { alive = false; };
    }, [projectId, baseRunId, baseResultId, baseToken, fetchResults]);
    const baseSettings = baseLoaded?.token === baseToken ? baseLoaded.settings : null;
    // A cross-prompt line shows only a pair the server pairs (no "loading" / "no base" lines for every variant).
    if (cross && (current?.error || !summary || summary.status !== 'ok' || !Array.isArray(summary.metric_lifts) || !summary.cross_variant)) {
        return null;
    }
    if (current?.error) {
        return <li className="verdict-card__lift" data-testid={`verdict-lift-${testKey}`}>Base vs fine-tuned on {setLabel}: could not be loaded.</li>;
    }
    if (!summary) {
        return <li className="verdict-card__lift u-meta" data-testid={`verdict-lift-${testKey}-loading`}>Base vs fine-tuned on {setLabel}: loading…</li>;
    }
    if (summary.status !== 'ok' || !Array.isArray(summary.metric_lifts)) {
        return (
            <li className="verdict-card__lift" data-testid={`verdict-lift-${testKey}`} data-status={summary.status}>
                Base vs fine-tuned on {setLabel}: {summary.message || 'no base-model result to compare with yet.'}
            </li>
        );
    }
    // The fine-tuned result the summary cites (else this set's newest own result) names the score of record;
    // the lift row is the one on that metric, so the line and the score above it agree (strict included).
    const cited = results.find((r) => r.id === summary.trained?.eval_result_id) ?? results[0] ?? null;
    // The server picks the fine-tuned side from results the run's own weights answered; an older server could
    // cite one another model answered (an explicit model path). Never present that as the fine-tune's lift silently.
    const citedAny = allResults.find((r) => r.id === summary.trained?.eval_result_id) ?? null;
    const citedOther = citedAny && isOtherModelResult(citedAny) ? evaluatedModelText(citedAny.metrics ?? null) || 'another model' : '';
    const score = cited ? scoreOfRecord(cited) : null;
    const scoreRow = score?.key ? summary.metric_lifts.find((m) => m.metric_id === score.key) : undefined;
    const row = scoreRow ?? summary.metric_lifts.find((m) => m.is_headline) ?? summary.metric_lifts[0];
    const rowName = row && scoreRow && score ? score.label : row ? metricDisplayName(row.metric_id) : '';
    const evidence = row?.evidence ?? null;
    const tone = citedOther || !row || isUnproven(evidence) || row.direction === 'unchanged'
        ? 'neutral'
        : row.direction === 'improved' ? 'good' : 'bad';
    const baseId = summary.baseline?.experiment_id;
    const tunedId = summary.trained?.experiment_id ?? experimentId;
    const params = new URLSearchParams();
    if (baseId != null) params.set('a', String(baseId));
    params.set('b', String(tunedId));
    if (liftKey) params.set('set', liftKey);
    // Pin Compare to the two results this line cites, so it cannot open a different base result.
    if (summary.baseline?.eval_result_id != null) params.set('eval_a', String(summary.baseline.eval_result_id));
    if (summary.trained?.eval_result_id != null) params.set('eval_b', String(summary.trained.eval_result_id));
    if (summary.cross_variant) params.set('cross', '1');
    const baseModel = summary.baseline?.base_model;
    const tunedSettings = citedAny ? resultRunSettings(citedAny) : null;
    const notLikeForLike = baseSettings && tunedSettings && settingsDiffer(baseSettings, tunedSettings);
    const barText = baseBarText(summary.baseline?.decoding_bar, row?.metric_id);
    const gates = Array.isArray(summary.gate_status) ? summary.gate_status : [];
    // Phase 7l: a quick CPU run's line on the built-in test examples says what it is (rows, tokens) and always
    // shows what that many rows can detect; the verdict wording itself still comes only from the paired evidence.
    const quickNote = quickRun && !cross && !liftKey
        ? quickRunNoteText(quickRun, tunedSettings?.rowsAnswered ?? evidence?.n ?? null, tunedSettings?.tokens ?? null)
        : null;
    const regressed = gates.filter((g) => g.status === 'regressed').length;
    const stillFailing = gates.filter((g) => g.status === 'still_failing').length;
    return (
        <li className="verdict-card__lift" data-testid={`verdict-lift-${testKey}`} data-status="ok" data-metric={row?.metric_id}>
            <div>
                {cross && bestFormat ? (
                    <>
                        <strong>Each in its best format</strong> (model and prompt both differ): fine-tuned on {tunedFormat}{' '}
                        <span data-testid={`verdict-lift-${testKey}-sides`}>
                            ({sideText(bestFormat.tuned)}) vs base on {baseFormat} ({sideText(bestFormat.base)})
                        </span>, {setLabel}
                    </>
                ) : cross ? (
                    <>
                        <strong>Cross-prompt</strong> (model and prompt both differ): fine-tuned on {tunedFormat} vs base on {baseFormat}, {setLabel}
                    </>
                ) : (
                    <>
                        <strong>Base vs fine-tuned</strong> on {setLabel}
                    </>
                )}
                {summary.cross_variant ? ` (${summary.cross_variant.label})` : ''}
                {row && (
                    <>
                        {': '}{rowName}{' '}
                        <code data-testid={`verdict-lift-${testKey}-values`}>
                            {row.baseline_value.toFixed(3)} → {row.trained_value.toFixed(3)}
                        </code>{' '}
                        <span className={`verdict-card__tone--${tone}`} data-testid={`verdict-lift-${testKey}-delta`}>
                            ({signed(row.absolute_delta)})
                        </span>
                    </>
                )}
            </div>
            {quickNote && (
                <div className="u-meta" data-testid={`verdict-lift-${testKey}-quick-run`}>
                    <strong>Quick run:</strong> {quickNote}
                </div>
            )}
            {barText && (
                <div className="u-meta" data-testid={`verdict-lift-${testKey}-base-bar`} data-chosen={summary.baseline?.decoding_bar?.chosen}>
                    {barText}
                </div>
            )}
            {citedOther && (
                <div className="verdict-card__warn" role="status" data-testid={`verdict-lift-${testKey}-other-model`}>
                    Not this run&apos;s own weights: the fine-tuned side is result #{summary.trained?.eval_result_id}, {citedOther}.
                    This is not the fine-tune&apos;s lift; score the set with the run&apos;s own model (Score this run › Fine-tuned).
                </div>
            )}
            {notLikeForLike && baseSettings && tunedSettings && (
                <div className="verdict-card__warn" role="status" data-testid={`verdict-lift-${testKey}-settings-differ`}>
                    Not like for like: the base result #{summary.baseline?.eval_result_id} scored {settingsText(baseSettings)}, the fine-tuned
                    result #{summary.trained?.eval_result_id} {settingsText(tunedSettings)}. The values above are each result&apos;s own
                    average; score again with Score this run › Both (or match the base&apos;s rows and tokens) for a like-for-like line.
                </div>
            )}
            {row && score?.key && !scoreRow && (
                <div className="u-meta" data-testid={`verdict-lift-${testKey}-other-metric`}>
                    {score.label} is not stored on both results, so this line uses {metricDisplayName(row.metric_id)}.
                </div>
            )}
            {evidence && (
                <div className="u-meta" data-testid={`verdict-lift-${testKey}-evidence`} data-verdict={evidence.verdict}>
                    {shortEvidenceText(evidence)}
                    {intervalText(evidence) && (
                        <span data-testid={`verdict-lift-${testKey}-interval`}> · {intervalText(evidence)}</span>
                    )}
                </div>
            )}
            {quickNote && evidence?.sizing?.line && (
                <div className="u-meta" data-testid={`verdict-lift-${testKey}-sizing`}>{evidence.sizing.line}</div>
            )}
            {(regressed > 0 || stillFailing > 0) && (
                <div className="verdict-card__tone--bad" data-testid={`verdict-lift-${testKey}-gates`}>
                    {[
                        regressed > 0 ? `${plural(regressed, 'rule', 'rules')} regressed` : '',
                        stillFailing > 0 ? `${plural(stillFailing, 'rule', 'rules')} still failing` : '',
                    ].filter(Boolean).join(' / ')}
                    {onOpenDetails && (
                        <>
                            {' · '}
                            <button type="button" className="btn btn-link" onClick={onOpenDetails} data-testid={`verdict-lift-${testKey}-gates-details`}>
                                details
                            </button>
                        </>
                    )}
                </div>
            )}
            <div className="u-meta" data-testid={`verdict-lift-${testKey}-provenance`}>
                Base: run #{baseId ?? '?'}{baseModel ? ` (${baseModel})` : ''}
                {summary.baseline?.eval_result_id != null ? `, result #${summary.baseline.eval_result_id}` : ''}
                {' · '}fine-tuned: run #{tunedId}
                {summary.trained?.eval_result_id != null ? `, result #${summary.trained.eval_result_id}` : ''}
                {baseId != null && (
                    <>
                        {' · '}
                        <InAppLink href={resultsPath(projectId, 'compare', params.toString())} data-testid={`verdict-lift-${testKey}-side-by-side`}>
                            Open side by side
                        </InAppLink>
                    </>
                )}
            </div>
        </li>
    );
}

export default function VerdictCard({
    projectId,
    experimentId,
    runLabel,
    isBaseline = false,
    results,
    gate,
    gateError = null,
    safetyRisk = null,
    onOpenDetails,
    slicesHref,
    fetchLift = fetchSftLiftSummary,
    fetchResults = fetchRunResults,
    evalSets = [],
    baseModel = null,
    refreshKey = '',
    seedRuns = null,
    quickRun = null,
    notEvaluable = null,
}: VerdictCardProps) {
    const perSet = verdictResultsPerSet(results);
    const shown = perSet.filter((r) => !isStringMatchAside(r, perSet));
    const asideCount = perSet.length - shown.length;
    // A lift line only for a set whose score is shown (never one whose score moved aside).
    const keys = experimentId != null && !isBaseline ? liftKeys(shown) : [];
    const ownShown = shown.filter((r) => !isOtherModelResult(r));
    const crossPairs = experimentId != null && !isBaseline
        ? crossPromptPairs(ownShown.map((r) => r.dataset_name).filter((n) => isEvalSetLabel(n)), evalSets, baseModel)
        : [];
    const bestPairs = experimentId != null && !isBaseline
        ? bestFormatPairs(ownShown.filter((r) => isEvalSetLabel(r.dataset_name)), evalSets, baseModel, crossPairs)
        : [];
    // Every shown score is on an eval set: the rules (which read the built-in test examples) have no value from them.
    const onlyEvalSets = shown.length > 0 && shown.every((r) => isEvalSetLabel(r.dataset_name));

    return (
        <section className="card verdict-card" data-testid="verdict-card">
            <h3 className="verdict-card__title">Is the fine-tune better than the base model?</h3>
            <p className="u-meta u-m0" data-testid="verdict-card-run">
                {experimentId != null ? runLabel : 'No run selected'}
                {isBaseline ? ' · this run is the base model (a lift-check baseline): pick a fine-tuned run for base vs fine-tuned' : ''}
            </p>

            {experimentId != null && shown.length === 0 && seedRuns !== null && (
                <p className="u-hint" data-testid="verdict-card-seed-group">
                    A seed group is not trained itself: its scores are on each seed
                    {seedRuns.length ? ` (${seedRuns.map((id) => `#${id}`).join(', ')})` : ''}. The automatic check writes
                    their mean here once it has scored every seed; open a seed run for its own score.
                </p>
            )}

            {experimentId != null && shown.length === 0 && seedRuns === null && notEvaluable !== null && (
                <p className="u-hint" data-testid="verdict-card-not-evaluable">{NOT_EVALUABLE_TEXT[notEvaluable]}</p>
            )}

            {experimentId != null && shown.length === 0 && seedRuns === null && notEvaluable === null && (
                <p className="u-hint" data-testid="verdict-card-not-scored">
                    Not scored yet. Run an evaluation below; the automatic base-vs-fine-tuned check (when it is on) scores the test
                    examples after training.
                </p>
            )}

            {shown.length > 0 && (
                <ul className="verdict-card__scores" data-testid="verdict-card-scores">
                    {shown.map((r) => {
                        const score = scoreOfRecord(r);
                        const partial = partialRowsText(r);
                        const excluded = excludedRowsText(r, score);
                        const unscored = unscoredRowsText(r);
                        const noSlices = !sliceBreakdownOf(r.metrics ?? null);
                        const otherModel = isOtherModelResult(r) ? evaluatedModelText(r.metrics ?? null) : '';
                        return (
                            <li key={r.id} className="verdict-card__score" data-testid={`verdict-score-${r.id}`} data-metric={score.key ?? ''}>
                                <div className="verdict-card__score-head">
                                    <span className="verdict-card__score-value" data-testid={`verdict-score-value-${r.id}`}>
                                        {scoreText(score)}
                                    </span>
                                    <span className="verdict-card__score-name" data-testid={`verdict-score-name-${r.id}`}>
                                        {score.label}
                                        {score.pass !== null && score.scored !== null ? ` · ${score.pass} of ${score.scored} rows pass` : score.scored !== null ? ` · ${score.scored} rows scored` : ''}
                                    </span>
                                </div>
                                {otherModel && (
                                    <div className="verdict-card__warn" role="status" data-testid={`verdict-other-model-${r.id}`}>
                                        Not this run's own weights: {otherModel}. Filed under this run; no base vs fine-tuned line for it.
                                    </div>
                                )}
                                <div className="u-meta" data-testid={`verdict-score-provenance-${r.id}`}>
                                    {runLabel} · {evalResultDatasetLabel(r as Parameters<typeof evalResultDatasetLabel>[0])} · result #{r.id} · scored as {score.scoredAs}
                                </div>
                                {seedMeanText(r) && (
                                    <div className="u-meta" data-testid={`verdict-seed-mean-${r.id}`}>{seedMeanText(r)}</div>
                                )}
                                {score.ci === null && score.value !== null && (
                                    <div className="u-meta" data-testid={`verdict-score-no-interval-${r.id}`}>
                                        {score.share && score.pass === null
                                            ? 'No interval: the passing-row count is not stored.'
                                            : 'No interval: this score is not a share of passing rows.'}
                                    </div>
                                )}
                                {score.other && (
                                    <div className="u-meta" data-testid={`verdict-score-other-${r.id}`}>
                                        Also stored: {score.other.label} {pct(score.other.value)}
                                    </div>
                                )}
                                {partial && (
                                    <div className="verdict-card__warn" role="status" data-testid={`verdict-partial-${r.id}`}>{partial}</div>
                                )}
                                {stoppedUnansweredText(r) && (
                                    <div className="verdict-card__warn" role="status" data-testid={`verdict-stopped-unanswered-${r.id}`}>
                                        {stoppedUnansweredText(r)}
                                    </div>
                                )}
                                {excluded && (
                                    <div className="u-meta" data-testid={`verdict-excluded-${r.id}`}>{excluded}</div>
                                )}
                                {unscored && (
                                    <div className="verdict-card__warn" role="status" data-testid={`verdict-unscored-${r.id}`}>{unscored}</div>
                                )}
                                {noSlices && (
                                    <div className="u-meta" data-testid={`verdict-slices-hint-${r.id}`}>
                                        No slices: tag rows with <code>slice</code>, or{' '}
                                        {slicesHref ? <InAppLink href={slicesHref}>define project slices</InAppLink> : 'define project slices'}{' '}
                                        (Failures › Advanced › Pass/fail rules). Slices apply to evals run after they exist.
                                    </div>
                                )}
                            </li>
                        );
                    })}
                </ul>
            )}
            {asideCount > 0 && (
                <p className="u-meta" data-testid="verdict-card-string-match-aside">
                    {asideCount} plain string-match result{asideCount === 1 ? '' : 's'} on this run{' '}
                    {asideCount === 1 ? 'is' : 'are'} listed under Scores › Other stored metrics (string match).
                </p>
            )}

            {(keys.length > 0 || crossPairs.length > 0 || bestPairs.length > 0) && experimentId != null && (
                <ul className="verdict-card__lifts" data-testid="verdict-card-lifts">
                    {keys.map((key) => (
                        <LiftLine
                            key={key || 'builtin'}
                            projectId={projectId}
                            experimentId={experimentId}
                            liftKey={key}
                            refreshToken={`${results.length}|${refreshKey}`}
                            results={ownShown.filter((r) => (key ? r.dataset_name === key : !isEvalSetLabel(r.dataset_name)))}
                            allResults={results}
                            fetchLift={fetchLift}
                            fetchResults={fetchResults}
                            onOpenDetails={onOpenDetails}
                            quickRun={quickRun}
                        />
                    ))}
                    {crossPairs.map(([key, baseKey]) => (
                        <LiftLine
                            key={`cross:${key}:${baseKey}`}
                            projectId={projectId}
                            experimentId={experimentId}
                            liftKey={key}
                            baseKey={baseKey}
                            refreshToken={`${results.length}|${refreshKey}`}
                            results={ownShown.filter((r) => r.dataset_name === key)}
                            allResults={results}
                            fetchLift={fetchLift}
                            fetchResults={fetchResults}
                            onOpenDetails={onOpenDetails}
                        />
                    ))}
                    {bestPairs.map((pair) => (
                        <LiftLine
                            key={`best:${pair.tuned.label}:${pair.base.label}`}
                            projectId={projectId}
                            experimentId={experimentId}
                            liftKey={pair.tuned.label}
                            baseKey={pair.base.label}
                            bestFormat={pair}
                            refreshToken={`${results.length}|${refreshKey}`}
                            results={ownShown.filter((r) => r.dataset_name === pair.tuned.label)}
                            allResults={results}
                            fetchLift={fetchLift}
                            fetchResults={fetchResults}
                            onOpenDetails={onOpenDetails}
                        />
                    ))}
                </ul>
            )}

            {experimentId != null && (
                <div className="verdict-card__rules" data-testid="verdict-rules">
                    <span>Pass/fail rules{gate?.ruleSet ? ` (${gate.ruleSet})` : ''}:</span>
                    {gate ? (
                        <>
                            <span className={`badge ${GATE_BADGE[gate.status].className}`} data-testid="verdict-rules-status">
                                {GATE_BADGE[gate.status].label}
                            </span>
                            {gate.failed.length > 0 && (
                                <span className="verdict-card__tone--bad" data-testid="verdict-rules-failed">
                                    failed: {gate.failed.join(', ')}
                                </span>
                            )}
                            {gate.missing.length > 0 && (
                                <span className="u-meta" data-testid="verdict-rules-missing">
                                    not measured: {gate.missing.join(', ')} (
                                    {onlyEvalSets
                                        ? 'the rules read the test examples; this run was scored on eval sets only'
                                        : 'no value on this run'}, not a failure of the model)
                                </span>
                            )}
                            {gate.evaluatedOn && (
                                <span className="u-meta" data-testid="verdict-rules-evaluated-on">
                                    {evaluatedOnText(gate.evaluatedOn)}
                                </span>
                            )}
                        </>
                    ) : gateError ? (
                        <span className="u-meta" data-testid="verdict-rules-status">could not be loaded</span>
                    ) : (
                        <span className="u-meta" data-testid="verdict-rules-status">not checked yet</span>
                    )}
                    {safetyRisk && (
                        <span className="u-meta" data-testid="verdict-safety">· safety risk: {safetyRisk}</span>
                    )}
                    {onOpenDetails && (
                        <button type="button" className="btn btn-link" onClick={onOpenDetails} data-testid="verdict-rules-details">
                            details
                        </button>
                    )}
                </div>
            )}
        </section>
    );
}
