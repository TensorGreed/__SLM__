/**
 * Opt-in smoke test of a completed GGUF export: the backend loads the package into the Ollama BrewSLM is
 * configured with (OLLAMA_HOST) as a temporary model, asks one prompt, checks the answer is not empty and
 * removes the model. Never runs by itself. Runs as an `export_smoke_test` Job
 * (`POST /projects/{id}/export/{export_id}/smoke-test?async_job=true`): the bell shows its progress, and this card
 * polls the Job, then reads the recorded result from the export manifest (`smoke_test`, pass or fail).
 */
import { useEffect, useRef, useState } from 'react';
import api from '../../api/client';
import { getJob, type Job } from '../../api/jobs';

const POLL_MS = 2000;
const TERMINAL = new Set(['succeeded', 'failed', 'cancelled']);

export interface SmokeTestResult {
    ok: boolean;
    stage?: string;
    host?: string;
    model?: string;
    prompt?: string;
    answer_excerpt?: string | null;
    answer_chars?: number;
    tokens_generated?: number;
    timings?: Record<string, number>;
    deleted?: boolean | null;
    message?: string;
    ran_at?: string;
    export_id?: number;
}

interface Props {
    projectId: number;
    exportId: number;
    runId?: number | null;
    initial?: SmokeTestResult | null;
}

function timingText(timings: Record<string, number> | undefined): string {
    if (!timings) return '';
    const parts: string[] = [];
    if (typeof timings.generate_s === 'number') parts.push(`answer ${timings.generate_s} s`);
    if (typeof timings.create_s === 'number') parts.push(`load ${timings.create_s} s`);
    if (typeof timings.total_s === 'number') parts.push(`total ${timings.total_s} s`);
    return parts.join(' · ');
}

export default function ExportSmokeTest({ projectId, exportId, runId, initial }: Props) {
    const [prompt, setPrompt] = useState('');
    const [running, setRunning] = useState(false);
    const [result, setResult] = useState<SmokeTestResult | null>(initial || null);
    const [error, setError] = useState('');
    const [progress, setProgress] = useState('');
    const alive = useRef(true);
    useEffect(() => () => { alive.current = false; }, []);

    const recordedResult = async (): Promise<SmokeTestResult | null> => {
        const res = await api.get<Array<{ id: number; manifest?: { smoke_test?: SmokeTestResult } | null }>>(
            `/projects/${projectId}/export/list`,
        );
        const row = (res.data || []).find((e) => e.id === exportId);
        return row?.manifest?.smoke_test ?? null;
    };

    const waitForJob = async (jobId: number): Promise<Job> => {
        for (;;) {
            const job = await getJob(jobId);
            if (TERMINAL.has(job.status) || !alive.current) return job;
            setProgress(job.progress_message || 'Running…');
            await new Promise((resolve) => setTimeout(resolve, POLL_MS));
        }
    };

    const run = async () => {
        setRunning(true);
        setError('');
        setProgress('Starting…');
        try {
            const res = await api.post<Job>(`/projects/${projectId}/export/${exportId}/smoke-test?async_job=true`, {
                prompt: prompt.trim() || null,
            });
            const job = await waitForJob(res.data.id);
            if (!alive.current) return;
            const recorded = await recordedResult();
            if (recorded && job.status !== 'cancelled') {
                setResult(recorded);
            } else {
                setError(`Smoke test ${job.status}: ${job.error || 'no result was recorded'}`);
            }
        } catch (err: unknown) {
            const detail = (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail;
            setError(`Smoke test could not run: ${detail || (err as Error)?.message || 'unknown error'}`);
        } finally {
            if (alive.current) {
                setRunning(false);
                setProgress('');
            }
        }
    };

    return (
        <div className="export-smoke-test" data-testid={`export-smoke-test-${exportId}`}>
            <div className="manifest-title">Smoke test (Ollama)</div>
            <p className="form-hint u-mt0">
                Loads this GGUF into the Ollama BrewSLM is configured with (OLLAMA_HOST, the same one synthetic data and the
                judge use) as a temporary model, asks one prompt, checks the answer is not empty, then removes the model.
                Runs only when you click, as a background job (the bell shows it).
            </p>
            <div className="u-row">
                <input
                    className="input"
                    type="text"
                    aria-label="Smoke test prompt"
                    placeholder="Prompt (optional; a short default question otherwise)"
                    value={prompt}
                    onChange={(e) => setPrompt(e.target.value)}
                    disabled={running}
                />
                <button type="button" className="btn btn-secondary btn-sm" onClick={() => void run()} disabled={running}>
                    {running ? 'Running smoke test…' : 'Run smoke test'}
                </button>
            </div>
            {running && progress && <p className="form-hint u-mt-md" data-testid={`export-smoke-progress-${exportId}`}>{progress}</p>}
            {error && <p className="u-mt-md u-text-error">{error}</p>}
            {result && (
                <div className="u-mt-md" data-testid={`export-smoke-result-${exportId}`}>
                    <p className={`u-mt0 ${result.ok ? 'u-text-success' : 'u-text-error'}`}>
                        {result.ok ? 'Passed' : 'Failed'}: {result.message}
                    </p>
                    <p className="form-hint u-mt0">
                        Export #{result.export_id ?? exportId}
                        {runId ? ` · run #${runId}` : ''}
                        {result.host ? ` · ${result.host}` : ''}
                        {result.ran_at ? ` · ${new Date(result.ran_at).toLocaleString()}` : ''}
                        {timingText(result.timings) ? ` · ${timingText(result.timings)}` : ''}
                    </p>
                    {result.prompt && (
                        <p className="u-mt0">
                            <span className="u-text-tertiary">Prompt:</span> {result.prompt}
                        </p>
                    )}
                    {result.answer_excerpt && (
                        <p className="u-mt0" data-testid={`export-smoke-answer-${exportId}`}>
                            <span className="u-text-tertiary">Answer:</span> {result.answer_excerpt}
                            {(result.answer_chars || 0) > result.answer_excerpt.length ? ' …' : ''}
                        </p>
                    )}
                </div>
            )}
        </div>
    );
}
