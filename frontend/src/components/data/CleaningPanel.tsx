/**
 * Panel for async batch document cleaning with progress tracking and quality scoring.
 */

import { useState, useCallback, useEffect } from 'react';
import { useSearchParams } from 'react-router-dom';
import api from '../../api/client';
import StepFooter from '../shared/StepFooter';
import LabelNoiseReviewPanel from './LabelNoiseReviewPanel';
import './CleaningPanel.css';
import DetailsDrawer, { type DetailSection } from '../shared/DetailsDrawer';
import { piiText, toxicityText } from './intakeText';

interface CleaningPanelProps {
    projectId: number;
    /** Extra Details sections appended after the panel's own (Epic U). */
    extraDetails?: DetailSection[];
    /** The Details section to open (``?open=``). */
    openSection?: string | null;
    onNextStep?: () => void;
}

interface DocToClean {
    id: number;
    filename: string;
    status: string;
    quality_score: number | null;
    chunk_count: number;
}

interface CleaningResult {
    document_id: number;
    quality_score: number;
    pii_findings?: unknown[];
    toxicity_findings?: unknown[];
    /** What cleaning actually did with what it found (absent on older results). */
    pii_redacted?: boolean;
    pii_redacted_types?: string[];
    pii_kept_types?: string[];
    toxicity_masked?: boolean;
    chunk_count: number;
    original_chars: number;
    cleaned_chars: number;
    /** Repeated page headers / footers / page numbers dropped (documents with pages). */
    furniture_lines_removed?: number;
    page_furniture?: {
        enabled?: boolean;
        pages?: number;
        furniture_lines_removed?: number;
        furniture_segments_trimmed?: number;
        examples?: string[];
    };
}

/** One line on what page-furniture removal did to a cleaned document. */
function furnitureText(r: CleaningResult): string | null {
    const pf = r.page_furniture;
    if (!pf || !pf.pages || pf.pages < 2) return null;
    if (!pf.enabled) return `${pf.pages} pages · headers and footers kept`;
    const lines = pf.furniture_lines_removed ?? r.furniture_lines_removed ?? 0;
    const trimmed = pf.furniture_segments_trimmed ?? 0;
    const parts = [`${lines.toLocaleString()} header/footer line${lines === 1 ? '' : 's'} removed`];
    if (trimmed > 0) parts.push(`${trimmed.toLocaleString()} trimmed off body lines`);
    return `${pf.pages} pages · ${parts.join(' · ')}`;
}

interface RedactionPreview {
    documents_changed: number;
    fields_changed: number;
    rows_changed: number;
    rows_scanned: number;
    matches: number;
    by_type: Record<string, number>;
    examples: Array<{
        document_id: number;
        filename: string;
        field: string | null;
        row_index: number | null;
        before: string;
        after: string;
    }>;
    documents?: Array<{ document_id: number; filename?: string; status: string }>;
}

const PII_TYPE_LABEL: Record<string, string> = {
    email: 'Email addresses',
    phone: 'Phone numbers',
    ssn: 'Social security numbers',
    credit_card: 'Card numbers',
    ip_address: 'IP addresses',
    api_key: 'API keys and tokens',
    aws_key: 'Cloud access keys',
};

interface CleaningBatchError {
    document_id: number;
    error: string;
}

interface CleaningTaskStatus {
    task_id: string;
    project_id: number;
    status: 'pending' | 'running' | 'completed' | 'failed' | string;
    total: number;
    completed: number;
    current_document_id: number | null;
    results: CleaningResult[];
    errors: CleaningBatchError[];
    error: string | null;
    started_at: string;
    updated_at: string;
    finished_at: string | null;
}

// Long-running cleaning jobs (e.g. 100K-row HF imports cleaning a
// multi-megabyte extracted text dump) blow past the dev proxy's
// 10-minute timeout, so we use the backgrounded variant:
//   POST .../clean-batch-async   → returns task_id (202)
//   GET  .../cleaning/tasks/{id} → progress + final results
// The request never stays open long enough for the proxy to sever it.
const TASK_POLL_INTERVAL_MS = 1500;

function extractErrorMessage(error: unknown): string {
    if (typeof error === 'object' && error !== null) {
        const detail = (error as { response?: { data?: { detail?: unknown } } }).response?.data?.detail;
        if (typeof detail === 'string' && detail.trim()) {
            return detail;
        }
        if (Array.isArray(detail)) {
            return detail
                .map((item) => {
                    if (typeof item === 'string') return item;
                    if (typeof item === 'object' && item !== null) {
                        const msg = (item as { msg?: unknown }).msg;
                        return typeof msg === 'string' ? msg : '';
                    }
                    return '';
                })
                .filter(Boolean)
                .join('; ');
        }
    }
    if (error instanceof Error) return error.message;
    return 'Operation failed';
}

export default function CleaningPanel({ projectId, onNextStep , extraDetails = [], openSection = null }: CleaningPanelProps) {
    const [documents, setDocuments] = useState<DocToClean[]>([]);
    const [chunkSize, setChunkSize] = useState(1000);
    const [redactPii, setRedactPii] = useState(true);
    const [redactToxicity, setRedactToxicity] = useState(false);
    const [removePageFurniture, setRemovePageFurniture] = useState(true);
    const [cleaningResults, setCleaningResults] = useState<CleaningResult[]>([]);
    const [cleaningErrors, setCleaningErrors] = useState<CleaningBatchError[]>([]);
    const [isCleaning, setIsCleaning] = useState(false);
    const [cleaningStatus, setCleaningStatus] = useState('');
    // PII redaction is on by default but never silent: before it rewrites
    // anything the user sees what it would change and confirms (or keeps types).
    const [preview, setPreview] = useState<RedactionPreview | null>(null);
    const [previewTypes, setPreviewTypes] = useState<string[]>([]);

    // Quality-Lift phase 4 slice 3 — Read the scan_id query param the
    // Coach nudges (slice 2) deep-link to. When absent, the review
    // panel falls back to /latest. ``auto_start_scan`` is forwarded
    // from the scan-ready nudge — slice 3 doesn't auto-trigger yet
    // (defer until the user clicks "Apply" UI feels natural), but we
    // read it so the URL parses cleanly.
    const [searchParams] = useSearchParams();
    const scanIdParam = searchParams.get('scan_id');
    const scanId = scanIdParam ? Number(scanIdParam) : null;
    const scanIdForPanel = scanId !== null && Number.isFinite(scanId) ? scanId : null;

    const fetchDocs = useCallback(async () => {
        const res = await api.get(`/projects/${projectId}/ingestion/documents`);
        setDocuments(res.data);
    }, [projectId]);

    useEffect(() => {
        fetchDocs();
    }, [fetchDocs]);

    const acceptedDocsNow = () => documents.filter((d) => d.status === 'accepted');

    const handleCleanAll = async () => {
        const acceptedDocs = acceptedDocsNow();
        if (!acceptedDocs.length) {
            setCleaningStatus('No accepted documents found. Process pending documents in Ingestion first.');
            setCleaningErrors([]);
            setCleaningResults([]);
            return;
        }
        if (!redactPii) {
            await runCleaning(false, null);
            return;
        }
        setIsCleaning(true);
        setCleaningStatus('Checking what PII redaction would change…');
        try {
            const res = await api.post<RedactionPreview>(
                `/projects/${projectId}/cleaning/redaction-preview`,
                { document_ids: acceptedDocs.map((d) => d.id), remove_page_furniture: removePageFurniture },
            );
            const found = res.data;
            if (!found || !found.matches) {
                setIsCleaning(false);
                await runCleaning(true, []);
                return;
            }
            setPreview(found);
            setPreviewTypes(Object.keys(found.by_type));
            setCleaningStatus('Review what PII redaction would change, then confirm.');
        } catch (err) {
            setCleaningStatus(`Could not preview PII redaction: ${extractErrorMessage(err)}. Nothing was cleaned.`);
        } finally {
            setIsCleaning(false);
        }
    };

    const confirmPreview = async (withRedaction: boolean) => {
        const ticked = previewTypes;
        // Send the UNTICKED types as the exclusion: every other type is
        // redacted, including one the preview did not see (a document it
        // could not read yet, a match it did not show).
        const kept = preview ? Object.keys(preview.by_type).filter((t) => !ticked.includes(t)) : [];
        setPreview(null);
        if (!withRedaction || ticked.length === 0) {
            setRedactPii(false);
            await runCleaning(false, null);
            return;
        }
        await runCleaning(true, kept);
    };

    /** ``keep``: PII types left as they are (the rest are redacted); null when redaction is off. */
    const runCleaning = async (redact: boolean, keep: string[] | null) => {
        const acceptedDocs = acceptedDocsNow();
        const skippedDocs = documents.length - acceptedDocs.length;
        setIsCleaning(true);
        setCleaningStatus(`Starting cleaning for ${acceptedDocs.length} document(s)…`);
        setCleaningErrors([]);
        setCleaningResults([]);
        try {
            // Start the background task — returns 202 within ms.
            const start = await api.post<CleaningTaskStatus>(
                `/projects/${projectId}/cleaning/clean-batch-async`,
                {
                    document_ids: acceptedDocs.map((d) => d.id),
                    chunk_size: chunkSize,
                    redact_pii: redact,
                    ...(redact && keep ? { keep_pii_types: keep } : {}),
                    redact_toxicity: redactToxicity,
                    remove_page_furniture: removePageFurniture,
                },
            );
            const taskId = start.data.task_id;

            // Poll for progress. We update setCleaningStatus on every
            // poll so the user sees movement; on completion or failure
            // we materialize the final results + errors and stop.
            // eslint-disable-next-line no-constant-condition
            while (true) {
                await new Promise((resolve) =>
                    setTimeout(resolve, TASK_POLL_INTERVAL_MS),
                );
                const poll = await api.get<CleaningTaskStatus>(
                    `/projects/${projectId}/cleaning/tasks/${taskId}`,
                );
                const t = poll.data;

                if (t.status === 'running' || t.status === 'pending') {
                    const where =
                        t.current_document_id !== null
                            ? ` (currently #${t.current_document_id})`
                            : '';
                    setCleaningStatus(
                        `Cleaning ${t.completed}/${t.total} document(s)${where}…`,
                    );
                    continue;
                }

                // Terminal state: completed or failed.
                setCleaningResults(t.results || []);
                setCleaningErrors(t.errors || []);

                if (t.status === 'failed') {
                    setCleaningStatus(
                        `Cleaning failed: ${t.error ?? 'unknown error'}`,
                    );
                } else {
                    let summary = `Cleaned ${(t.results || []).length}/${acceptedDocs.length} accepted document(s)`;
                    if ((t.errors || []).length > 0) {
                        summary += ` with ${t.errors.length} error(s)`;
                    }
                    if (skippedDocs > 0) {
                        summary += ` (${skippedDocs} non-accepted skipped)`;
                    }
                    setCleaningStatus(summary);
                }
                await fetchDocs();
                break;
            }
        } catch (err) {
            setCleaningStatus(`Cleaning failed: ${extractErrorMessage(err)}`);
            console.error('Cleaning failed', err);
        } finally {
            setIsCleaning(false);
        }
    };

    return (
        <div className="cleaning-panel animate-fade-in">
            <div className="card cleaning-config">
                <h3>Cleaning Configuration</h3>
                <div className="config-grid">
                    <div className="form-group">
                        <label className="form-label">Chunk Size (chars)</label>
                        <input className="input" type="number" value={chunkSize} onChange={e => setChunkSize(+e.target.value)} min={100} max={10000} />
                    </div>
                    <div className="form-group">
                        <label className="form-label">
                            <input type="checkbox" checked={redactPii} onChange={e => setRedactPii(e.target.checked)} />
                            {' '}Redact PII & Secrets
                        </label>
                    </div>
                    <div className="form-group">
                        <label className="form-label">
                            <input
                                type="checkbox"
                                checked={redactToxicity}
                                onChange={e => setRedactToxicity(e.target.checked)}
                            />
                            {' '}Mask Toxic Language
                        </label>
                    </div>
                    <div className="form-group">
                        <label className="form-label">
                            <input
                                type="checkbox"
                                data-testid="cleaning-remove-page-furniture"
                                checked={removePageFurniture}
                                onChange={e => setRemovePageFurniture(e.target.checked)}
                            />
                            {' '}Remove repeated page headers and footers
                        </label>
                        <div className="form-hint">
                            Lines that repeat at the top or bottom of most pages of a PDF, and page numbers.
                            Turn off to keep the page layout (e.g. for a tagger that must read letterheads).
                        </div>
                    </div>
                </div>
                <div className="form-hint">
                    {redactPii
                        ? 'PII redaction is on: you will see what it changes before anything is rewritten.'
                        : 'PII redaction is off: rows are kept as they are (PII is still counted).'}
                </div>
                <button className="btn btn-primary" onClick={handleCleanAll} disabled={!documents.length || isCleaning || preview !== null}>
                    {isCleaning ? 'Cleaning...' : 'Clean All Documents'}
                </button>
                {preview && (
                    <div className="cleaning-preview u-mt-sm" data-testid="cleaning-redaction-preview">
                        <h4>PII redaction would change {preview.fields_changed.toLocaleString()} field{preview.fields_changed === 1 ? '' : 's'}</h4>
                        <p className="form-hint">
                            {preview.rows_changed > 0 && `${preview.rows_changed.toLocaleString()} of ${preview.rows_scanned.toLocaleString()} rows · `}
                            {preview.documents_changed} document{preview.documents_changed === 1 ? '' : 's'} · {preview.matches.toLocaleString()} match{preview.matches === 1 ? '' : 'es'}.
                            Untick a type to keep it as it is.
                        </p>
                        <ul className="cleaning-preview__types">
                            {Object.entries(preview.by_type).map(([type, count]) => (
                                <li key={type}>
                                    <label className="form-label">
                                        <input
                                            type="checkbox"
                                            data-testid={`cleaning-preview-type-${type}`}
                                            checked={previewTypes.includes(type)}
                                            onChange={(e) => setPreviewTypes((prev) => (
                                                e.target.checked ? [...prev, type] : prev.filter((t) => t !== type)
                                            ))}
                                        />
                                        {' '}{PII_TYPE_LABEL[type] ?? type.replace(/_/g, ' ')} ({count.toLocaleString()})
                                    </label>
                                </li>
                            ))}
                        </ul>
                        {(preview.documents ?? []).some((d) => d.status === 'not_processed') && (
                            <p className="form-hint" data-testid="cleaning-preview-unread">
                                Not scanned (no text yet), redacted with every type when cleaned:{' '}
                                {(preview.documents ?? [])
                                    .filter((d) => d.status === 'not_processed')
                                    .map((d) => d.filename ?? `#${d.document_id}`)
                                    .join(', ')}
                            </p>
                        )}
                        {preview.examples.length > 0 && (
                            <ul className="cleaning-preview__examples">
                                {preview.examples.map((ex, i) => (
                                    <li key={`${ex.document_id}-${ex.row_index ?? 'text'}-${ex.field ?? ''}-${i}`}>
                                        <div className="u-meta">
                                            {ex.filename}
                                            {ex.row_index !== null && ` · row ${ex.row_index + 1}`}
                                            {ex.field && ` · ${ex.field}`}
                                        </div>
                                        <div className="cleaning-preview__before">{ex.before}</div>
                                        <div className="cleaning-preview__after">{ex.after}</div>
                                    </li>
                                ))}
                            </ul>
                        )}
                        <div className="cleaning-preview__actions">
                            <button type="button" className="btn btn-primary" onClick={() => void confirmPreview(true)} disabled={previewTypes.length === 0}>
                                Clean and redact {previewTypes.length === Object.keys(preview.by_type).length ? 'all' : 'selected'}
                            </button>
                            <button type="button" className="btn btn-secondary" onClick={() => void confirmPreview(false)}>
                                Clean without redaction
                            </button>
                            <button type="button" className="btn btn-ghost" onClick={() => { setPreview(null); setCleaningStatus('Cleaning cancelled. Nothing was changed.'); }}>
                                Cancel
                            </button>
                        </div>
                    </div>
                )}
                {cleaningStatus && (
                    <div className="u-hint u-mt-sm">
                        {cleaningStatus}
                    </div>
                )}
            </div>

            <DetailsDrawer
                    testId="data-details"
                    openSection={openSection}
                    sections={[
                        {
                            id: 'results',
                            title: 'Cleaning results',
                            hint: cleaningResults.length ? `${cleaningResults.length} document${cleaningResults.length === 1 ? '' : 's'} cleaned` : 'nothing cleaned yet',
                            render: () => (cleaningResults.length > 0 ? (
                <div className="card">
                    <h3>Cleaning Results</h3>
                    <div className="results-grid">
                        {cleaningResults.map((r, i) => (
                            <div key={i} className="result-card">
                                <div className="result-header">
                                    <span className="badge badge-success">Doc #{r.document_id}</span>
                                    <span className="quality-score">Quality: {(r.quality_score * 100).toFixed(0)}%</span>
                                </div>
                                <div className="result-stats">
                                    <div><strong>{r.chunk_count}</strong> chunks</div>
                                    <div data-testid={`cleaning-pii-${r.document_id}`}>{piiText(r)}</div>
                                    <div data-testid={`cleaning-toxicity-${r.document_id}`}>{toxicityText(r)}</div>
                                    <div>{r.original_chars?.toLocaleString()} → {r.cleaned_chars?.toLocaleString()} chars</div>
                                    {furnitureText(r) && (
                                        <div data-testid={`cleaning-furniture-${r.document_id}`}>{furnitureText(r)}</div>
                                    )}
                                </div>
                                {r.page_furniture?.enabled && (r.page_furniture.examples?.length ?? 0) > 0 && (
                                    <details className="u-mt-sm">
                                        <summary className="u-meta">Removed, for example</summary>
                                        <ul className="u-m0">
                                            {r.page_furniture.examples!.map((ex) => (
                                                <li key={ex} className="u-meta">{ex}</li>
                                            ))}
                                        </ul>
                                    </details>
                                )}
                            </div>
                        ))}
                    </div>
                </div>
                            ) : <p className="form-hint">Nothing cleaned yet.</p>),
                        },
                        {
                            id: 'errors',
                            title: 'Cleaning errors',
                            hint: cleaningErrors.length ? String(cleaningErrors.length) : 'none',
                            render: () => (cleaningErrors.length > 0 ? (
                <div className="card">
                    <h3>Cleaning Errors</h3>
                    <div className="results-grid">
                        {cleaningErrors.map((err) => (
                            <div key={`${err.document_id}-${err.error}`} className="result-card">
                                <div className="result-header">
                                    <span className="badge badge-error">Doc #{err.document_id}</span>
                                </div>
                                <div className="result-stats">
                                    <div>{err.error}</div>
                                </div>
                            </div>
                        ))}
                    </div>
                </div>
                            ) : <p className="form-hint">No errors.</p>),
                        },
                        {
                            id: 'label-noise',
                            title: 'Label-noise review',
                            hint: 'rows whose labels look wrong',
                            render: () => (
            <div id="label-noise-review">
                <LabelNoiseReviewPanel projectId={projectId} scanId={scanIdForPanel} />
            </div>
                            ),
                        },
                        ...extraDetails,
                    ]}
                />
            {onNextStep && (
                <StepFooter
                    currentStep="Prepare"
                    nextStep="Labels"
                    nextStepIcon=""
                    isComplete={cleaningResults.length > 0 && cleaningErrors.length === 0}
                    hint="Run cleaning on your documents to proceed"
                    onNext={onNextStep}
                />
            )}
        </div>
    );
}
