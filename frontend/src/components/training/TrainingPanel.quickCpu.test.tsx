/**
 * Phase 7l: the "Quick real run (CPU)" card on Train.
 *
 * - shown only when the server reports no CUDA (``GET .../training/quick-cpu-run``);
 * - Start opens the launch confirmation; Launch creates ONE run whose body is the form's own body plus exactly the
 *   preset keys (snapshot), then starts it; the form's own Train body is unchanged (no preset key);
 * - a too-large base model blocks the button with the reason.
 */

import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const { apiMock } = vi.hoisted(() => ({
    apiMock: { get: vi.fn(), post: vi.fn(), put: vi.fn(), delete: vi.fn() },
}));

vi.mock('../../api/client', () => ({ default: apiMock }));
vi.mock('./PreRunConfirmModal', () => ({
    default: ({ onConfirm, title, cpuNote }: { onConfirm: () => void; title?: string; cpuNote?: string }) => (
        <div data-testid="pre-run-modal">
            <span data-testid="pre-run-title">{title ?? 'Confirm training launch'}</span>
            <span data-testid="pre-run-cpu-note">{cpuNote ?? ''}</span>
            <button type="button" onClick={onConfirm}>Launch</button>
        </div>
    ),
}));
vi.mock('./CloudBurstPlanningSection', () => ({ default: () => <div data-testid="cloud-burst" /> }));
vi.mock('./WhyThisPlanPanel', () => ({ default: () => <div data-testid="why-this-plan" /> }));
vi.mock('../shared/ReadinessPanel', () => ({ ReadinessPanel: () => <div data-testid="readiness-panel" /> }));

import TrainingPanel from './TrainingPanel';
import { QUICK_CPU_PRESET } from './quickCpuRun';

const PLAN = {
    preset_id: 'quick_cpu',
    torch_available: true,
    cuda_available: false,
    base_model: 'HuggingFaceTB/SmolLM2-135M-Instruct',
    params_b: 0.135,
    params_source: 'config',
    max_params_b: 0.5,
    too_large: false,
    max_steps: 60,
    test_rows: 21,
    scored_rows: 21,
    max_new_tokens: 64,
    estimate_minutes: { low: 4, high: 9, basis: 'estimate' },
    default_runtime_id: 'builtin.external_celery',
    local_run_in_progress: [] as number[],
};

function installApi(plan: Record<string, unknown> | null) {
    apiMock.get.mockReset();
    apiMock.post.mockReset();
    apiMock.get.mockImplementation(async (url: string) => {
        if (url.includes('/training/quick-cpu-run')) {
            if (!plan) throw new Error('no plan');
            return { data: plan };
        }
        if (url.includes('/training/runtimes')) return { data: { project_id: 1, default_runtime_id: 'auto', runtimes: [] } };
        if (url.endsWith('/training/experiments')) return { data: [] };
        if (url.includes('/preflight')) return { data: { preflight: { ok: true, errors: [], warnings: [] } } };
        return { data: {} };
    });
    apiMock.post.mockImplementation(async (url: string, body?: { name?: string; config?: Record<string, unknown> }) => {
        if (url.endsWith('/training/experiments/preflight')) {
            return { data: { preflight: { ok: true, errors: [], warnings: [] }, resolved_training_config: {}, profile_defaults_applied: [] } };
        }
        if (url.endsWith('/training/experiments')) {
            return { data: { id: 77, name: body?.name, status: 'pending', base_model: body?.config?.base_model ?? 'x', config: body?.config ?? {} } };
        }
        if (url.endsWith('/start')) return { data: { status: 'running', runtime_id: 'builtin.local_process' } };
        return { data: {} };
    });
}

async function ready() {
    await waitFor(() => expect(screen.getByTestId('train-form-readiness')).toHaveTextContent('Ready to train.'));
}

function createCalls() {
    return apiMock.post.mock.calls.filter(([url]) => url === '/projects/1/training/experiments');
}

describe('Quick real run (CPU) card', () => {
    beforeEach(() => {
        window.history.replaceState({}, '', '/');
        try { window.localStorage.clear(); } catch { /* storage unavailable */ }
    });

    it('is hidden when the server has CUDA', async () => {
        installApi({ ...PLAN, cuda_available: true });
        render(<TrainingPanel projectId={1} defaultBaseModel="HuggingFaceTB/SmolLM2-135M-Instruct" />);
        await ready();
        await waitFor(() => expect(apiMock.get.mock.calls.some(([url]) => String(url).includes('/quick-cpu-run'))).toBe(true));
        expect(screen.queryByTestId('quick-cpu-run-card')).not.toBeInTheDocument();
    });

    it('is hidden when the plan cannot be loaded', async () => {
        installApi(null);
        render(<TrainingPanel projectId={1} defaultBaseModel="HuggingFaceTB/SmolLM2-135M-Instruct" />);
        await ready();
        expect(screen.queryByTestId('quick-cpu-run-card')).not.toBeInTheDocument();
    });

    it('without CUDA: shows an estimate, and Launch creates one run with exactly the preset keys on the form body', async () => {
        installApi(PLAN);
        const user = userEvent.setup();
        render(<TrainingPanel projectId={1} defaultBaseModel="HuggingFaceTB/SmolLM2-135M-Instruct" />);
        await ready();
        const card = await screen.findByTestId('quick-cpu-run-card');
        expect(card).toHaveTextContent('Quick real run (CPU)');
        expect(screen.getByTestId('quick-cpu-run-estimate')).toHaveTextContent('about 4–9 min on a laptop (estimate)');
        expect(card).toHaveTextContent('21 test rows');

        await user.click(screen.getByTestId('quick-cpu-run-start'));
        await waitFor(() => expect(screen.getByTestId('pre-run-modal')).toBeInTheDocument());
        expect(createCalls()).toHaveLength(0);
        expect(screen.getByTestId('pre-run-title')).toHaveTextContent('Confirm quick run (CPU)');
        expect(screen.getByTestId('pre-run-cpu-note')).toHaveTextContent('60 training steps');
        await user.click(screen.getByRole('button', { name: 'Launch' }));
        await waitFor(() => expect(createCalls()).toHaveLength(1));
        const body = createCalls()[0][1] as { name: string; config: Record<string, unknown> };
        expect(body.name).toMatch(/^quick-cpu-\d{4}-\d{2}-\d{2}-\d{4}$/);
        for (const [key, value] of Object.entries(QUICK_CPU_PRESET)) expect(body.config[key]).toEqual(value);
        expect(body.config).toMatchSnapshot();
        await waitFor(() => expect(apiMock.post.mock.calls.some(([url]) => url === '/projects/1/training/experiments/77/start')).toBe(true));

    });

    it("with the card shown, the form's own Train body carries none of the preset keys (opt-in only)", async () => {
        installApi(PLAN);
        const user = userEvent.setup();
        render(<TrainingPanel projectId={1} defaultBaseModel="HuggingFaceTB/SmolLM2-135M-Instruct" />);
        await ready();
        await screen.findByTestId('quick-cpu-run-card');
        await user.click(screen.getByTestId('train-form-train'));
        await waitFor(() => expect(screen.getByTestId('pre-run-modal')).toBeInTheDocument());
        expect(screen.getByTestId('pre-run-title')).toHaveTextContent('Confirm training launch');
        await user.click(screen.getByRole('button', { name: 'Launch' }));
        await waitFor(() => expect(createCalls()).toHaveLength(1));
        const formBody = createCalls()[0][1] as { config: Record<string, unknown> };
        for (const key of ['run_preset', 'max_steps', 'auto_lift_max_new_tokens']) expect(formBody.config).not.toHaveProperty(key);
        expect(formBody.config.training_runtime_id).not.toBe('builtin.local_process');
    });

    it('a base model over the size limit blocks the button with the reason', async () => {
        installApi({ ...PLAN, params_b: 1.5, too_large: true });
        render(<TrainingPanel projectId={1} defaultBaseModel="Qwen/Qwen2.5-1.5B-Instruct" />);
        await ready();
        await screen.findByTestId('quick-cpu-run-card');
        expect(screen.getByTestId('quick-cpu-run-blocked')).toHaveTextContent('about 1.5B parameters');
        expect(screen.getByTestId('quick-cpu-run-start')).toBeDisabled();
    });
});
