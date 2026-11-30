/**
 * App-fix S7-e: the eval / save cadence nobody chose follows the run. Run create marks ``eval_steps_auto`` when
 * the body names neither ``eval_steps`` nor ``save_steps``, and the trainer checks about 10 times over its plan.
 * The prefill from such a run keeps leaving both out (it used to mark every stored key touched and send the
 * stored 100 as if typed); a run with an explicit cadence, a saved override, or an edit keeps the exact value.
 */

import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const { apiMock } = vi.hoisted(() => ({
    apiMock: { get: vi.fn(), post: vi.fn(), put: vi.fn(), delete: vi.fn() },
}));

vi.mock('../../api/client', () => ({ default: apiMock }));
vi.mock('./PreRunConfirmModal', () => ({
    default: ({ onConfirm }: { onConfirm: () => void }) => (
        <div data-testid="pre-run-modal">
            <button type="button" onClick={onConfirm}>Launch</button>
        </div>
    ),
}));
vi.mock('./CloudBurstPlanningSection', () => ({ default: () => <div data-testid="cloud-burst" /> }));
vi.mock('./WhyThisPlanPanel', () => ({ default: () => <div data-testid="why-this-plan" /> }));
vi.mock('../shared/ReadinessPanel', () => ({ ReadinessPanel: () => <div data-testid="readiness-panel" /> }));

import TrainingPanel from './TrainingPanel';

type User = ReturnType<typeof userEvent.setup>;
const BASE = 'HuggingFaceTB/SmolLM2-135M-Instruct';

/** A run config as the backend stores it (the full schema dump: num_epochs 3 + auto_epochs true). */
function storedRun(config: Record<string, unknown>) {
    return {
        id: 41, name: 'old-run', status: 'completed', base_model: BASE, created_at: '2026-11-20T00:00:00Z',
        config: { learning_rate: 0.0002, batch_size: 4, gradient_accumulation_steps: 4, optimizer: 'adamw_torch', ...config },
    };
}

function installApi(opts: { runs?: unknown[]; overrides?: Record<string, unknown> } = {}) {
    apiMock.get.mockReset();
    apiMock.post.mockReset();
    apiMock.get.mockImplementation(async (url: string) => {
        if (url.includes('/training/runtimes')) return { data: { project_id: 1, default_runtime_id: 'auto', runtimes: [] } };
        if (url.endsWith('/training/experiments')) return { data: opts.runs ?? [] };
        if (url.endsWith('/training-config-gaps/overrides')) return { data: { project_id: 1, overrides: opts.overrides ?? {} } };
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
        return { data: {} };
    });
}

async function ready() {
    await waitFor(() => expect(screen.getByTestId('train-form-readiness')).toHaveTextContent('Ready to train.'));
}

async function openModelSection(user: User) {
    if (!screen.queryByTestId('train-section-model')) await user.click(screen.getByTestId('train-form-more'));
    const toggle = screen.getByTestId('train-section-model');
    if (toggle.getAttribute('aria-expanded') !== 'true') await user.click(toggle);
}

async function createBody(user: User): Promise<Record<string, unknown>> {
    apiMock.post.mockClear();
    await user.click(screen.getByTestId('train-form-train'));
    await waitFor(() => expect(screen.getByTestId('pre-run-modal')).toBeInTheDocument());
    // Phase 7k: the confirmation opens on the form's settings; nothing is created until Launch.
    expect(apiMock.post.mock.calls.some(([url]) => url === '/projects/1/training/experiments')).toBe(false);
    await user.click(screen.getByRole('button', { name: 'Launch' }));
    await waitFor(() => expect(apiMock.post.mock.calls.some(([url]) => url === '/projects/1/training/experiments')).toBe(true));
    const call = apiMock.post.mock.calls.find(([url]) => url === '/projects/1/training/experiments');
    return (call![1] as { config: Record<string, unknown> }).config;
}

describe('Train form keeps the auto eval cadence through the prefill (app-fix S7-e)', () => {
    beforeEach(() => {
        window.history.replaceState({}, '', '/');
        try { window.localStorage.clear(); window.sessionStorage.clear(); } catch { /* storage unavailable */ }
    });

    it('a fresh form sends no eval / save steps and says the cadence is automatic', async () => {
        installApi({ runs: [] });
        const user = userEvent.setup();
        render(<TrainingPanel projectId={1} />);
        await ready();
        await openModelSection(user);
        expect(screen.getByTestId('eval-cadence-auto-hint')).toBeInTheDocument();
        const config = await createBody(user);
        expect(config).not.toHaveProperty('eval_steps');
        expect(config).not.toHaveProperty('save_steps');
    });

    it('prefill from a run with the auto cadence still leaves eval / save steps out', async () => {
        installApi({ runs: [storedRun({ num_epochs: 3, auto_epochs: true, eval_steps: 100, save_steps: 100, eval_steps_auto: true })] });
        const user = userEvent.setup();
        render(<TrainingPanel projectId={1} />);
        await screen.findByText('old-run');
        await ready();
        await openModelSection(user);
        expect(screen.getByTestId('eval-cadence-auto-hint')).toBeInTheDocument();
        const config = await createBody(user);
        expect(config).not.toHaveProperty('eval_steps');
        expect(config).not.toHaveProperty('save_steps');
        expect(config.optimizer).toBe('adamw_torch');
    });

    it('prefill from a run with an explicit cadence keeps the exact values', async () => {
        installApi({ runs: [storedRun({ num_epochs: 3, auto_epochs: true, eval_steps: 100, save_steps: 100 })] });
        const user = userEvent.setup();
        render(<TrainingPanel projectId={1} />);
        await screen.findByText('old-run');
        await ready();
        await openModelSection(user);
        expect(screen.queryByTestId('eval-cadence-auto-hint')).not.toBeInTheDocument();
        const config = await createBody(user);
        expect(config.eval_steps).toBe(100);
        expect(config.save_steps).toBe(100);
    });

    it('a saved eval_steps override wins over the latest run\'s auto cadence', async () => {
        installApi({
            runs: [storedRun({ num_epochs: 3, auto_epochs: true, eval_steps: 100, save_steps: 100, eval_steps_auto: true })],
            overrides: { eval_steps: 10 },
        });
        const user = userEvent.setup();
        render(<TrainingPanel projectId={1} />);
        await screen.findByText('old-run');
        await ready();
        const config = await createBody(user);
        expect(config.eval_steps).toBe(10);
    });

    it('an eval steps edit is sent exactly as typed', async () => {
        installApi({ runs: [storedRun({ num_epochs: 3, auto_epochs: true, eval_steps: 100, save_steps: 100, eval_steps_auto: true })] });
        const user = userEvent.setup();
        render(<TrainingPanel projectId={1} />);
        await screen.findByText('old-run');
        await ready();
        await openModelSection(user);
        const input = screen.getAllByText('Eval Steps', { selector: 'label' })[0].parentElement!.querySelector('input')!;
        fireEvent.change(input, { target: { value: '25' } });
        expect(screen.queryByTestId('eval-cadence-auto-hint')).not.toBeInTheDocument();
        const config = await createBody(user);
        expect(config.eval_steps).toBe(25);
    });
});
