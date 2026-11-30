import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const { apiMock } = vi.hoisted(() => ({
    apiMock: {
        get: vi.fn(),
        post: vi.fn(),
        patch: vi.fn(),
        put: vi.fn(),
        delete: vi.fn(),
    },
}));

vi.mock('../../api/client', () => ({ default: apiMock }));

import WhyThisPlanPanel from './WhyThisPlanPanel';

const ESTIMATED_COST = {
    gpu_hours: 0.45,
    usd: 0.27,
    co2_kg: 0.054,
    provenance: 'estimated',
    confidence: 0.30,
    confidence_band: 'low',
    calibration: {
        cohort: 'none',
        sample_count: 0,
        median_cohort_seconds: null,
        variability_cv: null,
        heuristic_seconds: 1620,
        fallback_used: true,
        planned_total_steps: 300,
        planned_gpu_count: 1,
        planned_size_bucket: 'medium',
        training_mode: 'sft',
        target_profile_id: 'vllm_server',
    },
    pricing: { hourly_rate_usd: 0.85, source: 'cloud_burst_catalog_avg' },
    co2: { power_kw: 0.3, grid_intensity_g_per_kwh: 400, intensity_source: 'global_average' },
};

const MEASURED_COST = {
    ...ESTIMATED_COST,
    gpu_hours: 0.28,
    usd: 0.24,
    co2_kg: 0.034,
    provenance: 'measured',
    confidence: 0.78,
    confidence_band: 'medium',
    calibration: {
        ...ESTIMATED_COST.calibration,
        cohort: 'mode+model_size',
        sample_count: 3,
        median_cohort_seconds: 1000,
        variability_cv: 0.05,
        fallback_used: false,
    },
};

const EXPERIMENT = {
    id: 7,
    name: 'phi-2 sft',
    base_model: 'microsoft/phi-2',
    training_mode: 'sft',
    status: 'pending',
    config: {
        recipe: 'recipe.pipeline.sft_default',
        training_runtime_id: 'builtin.simulate',
        num_epochs: 3,
        batch_size: 4,
        gradient_accumulation_steps: 4,
        max_seq_length: 2048,
        use_lora: true,
        gradient_checkpointing: true,
    },
};

describe('WhyThisPlanPanel', () => {
    beforeEach(() => {
        apiMock.get.mockReset();
        apiMock.post.mockReset();
    });

    it('posts the planned config to the cost estimator and renders the estimated badge', async () => {
        apiMock.post.mockResolvedValueOnce({ data: ESTIMATED_COST });

        render(<WhyThisPlanPanel projectId={5} experiment={EXPERIMENT} />);

        await waitFor(() => {
            expect(apiMock.post).toHaveBeenCalledWith(
                '/projects/5/training/plan/estimate-cost',
                expect.objectContaining({
                    base_model: 'microsoft/phi-2',
                    target_profile_id: 'vllm_server',
                    config: expect.objectContaining({ training_mode: 'sft' }),
                }),
            );
        });

        // Provenance badge present, marked estimated.
        const badge = await screen.findByText('estimated');
        expect(badge.className).toMatch(/provenance--estimated/);

        // Strategy + Memory budget reflect the experiment's config.
        expect(screen.getByText('recipe.pipeline.sft_default')).toBeInTheDocument();
        expect(screen.getByText('builtin.simulate')).toBeInTheDocument();
        expect(screen.getByText('4 × 4')).toBeInTheDocument();
        expect(screen.getByText('2048')).toBeInTheDocument();

        // Cost numbers rendered.
        expect(screen.getByText('$0.27')).toBeInTheDocument();
        expect(screen.getByText('0.054 kg')).toBeInTheDocument();
    });

    it('renders the measured badge with the cohort + sample count when calibration kicks in', async () => {
        apiMock.post.mockResolvedValueOnce({ data: MEASURED_COST });

        render(<WhyThisPlanPanel projectId={5} experiment={EXPERIMENT} />);

        const badge = await screen.findByText('measured');
        expect(badge.className).toMatch(/provenance--measured/);
        // The cohort-meta line shows the cohort + sample size.
        expect(screen.getByText('mode+model_size (n=3)')).toBeInTheDocument();
    });

    it('lazy-fetches the manifest only when the operator expands "Show the manifest"', async () => {
        apiMock.post.mockResolvedValueOnce({ data: ESTIMATED_COST });
        apiMock.get.mockResolvedValueOnce({
            data: { experiment_id: 7, git_sha: 'abc123', env_digest: 'xyz789' },
        });

        const user = userEvent.setup();
        render(<WhyThisPlanPanel projectId={5} experiment={EXPERIMENT} />);
        await waitFor(() => expect(apiMock.post).toHaveBeenCalled());
        // Manifest endpoint not called until the operator toggles expand.
        expect(apiMock.get).not.toHaveBeenCalled();

        await user.click(screen.getByRole('button', { name: /Show the manifest/i }));
        await waitFor(() => {
            expect(apiMock.get).toHaveBeenCalledWith(
                '/projects/5/training/runs/7/manifest',
            );
        });
        expect(await screen.findByText(/abc123/)).toBeInTheDocument();
    });

    it('surfaces a friendly error when the manifest is not yet captured', async () => {
        apiMock.post.mockResolvedValueOnce({ data: ESTIMATED_COST });
        apiMock.get.mockRejectedValueOnce({
            response: { data: { detail: 'manifest_not_captured' } },
        });

        const user = userEvent.setup();
        render(<WhyThisPlanPanel projectId={5} experiment={EXPERIMENT} />);
        await waitFor(() => expect(apiMock.post).toHaveBeenCalled());

        await user.click(screen.getByRole('button', { name: /Show the manifest/i }));
        await waitFor(() => {
            expect(apiMock.get).toHaveBeenCalled();
        });
        expect(await screen.findByText('manifest_not_captured')).toBeInTheDocument();
    });

    it('shows the cold-start fallback in Strategy when warm start was planned', async () => {
        apiMock.post.mockResolvedValueOnce({ data: ESTIMATED_COST });
        const coldExperiment = {
            ...EXPERIMENT,
            config: {
                ...EXPERIMENT.config,
                recommended_starting_checkpoint: 'qa-base-135m',
                _runtime: {
                    warm_start: {
                        source: 'base_model',
                        effective_base_model: 'microsoft/phi-2',
                        checkpoint_name: 'qa-base-135m',
                        reason: 'checkpoint_planned:qa-base-135m',
                    },
                },
            },
        };
        render(<WhyThisPlanPanel projectId={5} experiment={coldExperiment} />);
        await waitFor(() => expect(apiMock.post).toHaveBeenCalled());

        expect(screen.getByText('the base model (no earlier checkpoint)')).toBeInTheDocument();
        expect(
            screen.getByText(/starting checkpoint "qa-base-135m" is planned, not built yet/i),
        ).toBeInTheDocument();
    });

    it('reads warm start from the stable _warm_start block (preferred over _runtime)', async () => {
        apiMock.post.mockResolvedValueOnce({ data: ESTIMATED_COST });
        const exp = {
            ...EXPERIMENT,
            config: {
                ...EXPERIMENT.config,
                // Stable block says checkpoint; legacy _runtime says cold start —
                // the stable block must win.
                _warm_start: {
                    source: 'checkpoint',
                    checkpoint_name: 'qa-base-135m',
                    reason: 'warm_start:qa-base-135m',
                },
                _runtime: {
                    warm_start: { source: 'base_model', reason: 'no_checkpoint_recommended' },
                },
            },
        };
        render(<WhyThisPlanPanel projectId={5} experiment={exp} />);
        await waitFor(() => expect(apiMock.post).toHaveBeenCalled());
        expect(screen.getByText('qa-base-135m')).toBeInTheDocument();
        expect(screen.getByText(/Starts from the checkpoint qa-base-135m/i)).toBeInTheDocument();
    });

    it('shows the warm-start checkpoint in Strategy when one was used', async () => {
        apiMock.post.mockResolvedValueOnce({ data: ESTIMATED_COST });
        const warmExperiment = {
            ...EXPERIMENT,
            config: {
                ...EXPERIMENT.config,
                _runtime: {
                    warm_start: {
                        source: 'checkpoint',
                        effective_base_model: '/weights/qa-base-135m',
                        checkpoint_name: 'qa-base-135m',
                        reason: 'warm_start:qa-base-135m',
                    },
                },
            },
        };
        render(<WhyThisPlanPanel projectId={5} experiment={warmExperiment} />);
        await waitFor(() => expect(apiMock.post).toHaveBeenCalled());

        expect(screen.getByText('qa-base-135m')).toBeInTheDocument();
        expect(screen.getByText(/Starts from the checkpoint qa-base-135m/i)).toBeInTheDocument();
    });

    it('renders the warm-start summary inside the expanded manifest', async () => {
        apiMock.post.mockResolvedValueOnce({ data: ESTIMATED_COST });
        apiMock.get.mockResolvedValueOnce({
            data: {
                experiment_id: 7,
                warm_start: {
                    source: 'base_model',
                    effective_base_model: 'microsoft/phi-2',
                    checkpoint_name: 'qa-base-135m',
                    reason: 'checkpoint_planned:qa-base-135m',
                },
            },
        });

        const user = userEvent.setup();
        render(<WhyThisPlanPanel projectId={5} experiment={EXPERIMENT} />);
        await waitFor(() => expect(apiMock.post).toHaveBeenCalled());

        await user.click(screen.getByRole('button', { name: /Show the manifest/i }));
        await waitFor(() => expect(apiMock.get).toHaveBeenCalled());
        expect(await screen.findByText(/Starting weights:/i)).toBeInTheDocument();
    });
    it('shows the batch settings the trainer reported over the form values (app-fix I)', async () => {
        apiMock.post.mockResolvedValueOnce({ data: ESTIMATED_COST });
        const exp = {
            ...EXPERIMENT,
            config: {
                ...EXPERIMENT.config,
                gradient_checkpointing: 'auto',
                _runtime: {
                    trainer_plan: { batch_size: 4, gradient_accumulation_steps: 1, gradient_checkpointing: false },
                },
            },
        };
        render(<WhyThisPlanPanel projectId={5} experiment={exp} />);
        await waitFor(() => expect(apiMock.post).toHaveBeenCalled());
        expect(screen.getByText('4 × 1')).toBeInTheDocument();
        expect(screen.queryByText('4 × 4')).not.toBeInTheDocument();
        expect(screen.getByText('off')).toBeInTheDocument();
        expect(screen.getByText('as trained')).toBeInTheDocument();
    });

    it('says "auto" for grad checkpointing before the trainer reports (app-fix I)', async () => {
        apiMock.post.mockResolvedValueOnce({ data: ESTIMATED_COST });
        const exp = { ...EXPERIMENT, config: { ...EXPERIMENT.config, gradient_checkpointing: 'auto' } };
        render(<WhyThisPlanPanel projectId={5} experiment={exp} />);
        await waitFor(() => expect(apiMock.post).toHaveBeenCalled());
        expect(screen.getByText('auto')).toBeInTheDocument();
        expect(screen.getByText('from the form')).toBeInTheDocument();
    });

    it('hides the cost for a simulated run and prices local runs at $0 (app-fix A + B)', async () => {
        apiMock.post.mockResolvedValueOnce({
            data: { ...ESTIMATED_COST, gpu_hours: 0, usd: 0, co2_kg: 0, runtime_id: 'builtin.simulate', simulated: true },
        });
        const { unmount } = render(<WhyThisPlanPanel projectId={5} experiment={EXPERIMENT} />);
        expect(await screen.findByText('Simulated: no GPU used')).toBeInTheDocument();
        expect(screen.queryByText('USD')).not.toBeInTheDocument();
        expect(screen.queryByText('estimated')).not.toBeInTheDocument();
        unmount();

        apiMock.post.mockResolvedValueOnce({
            data: { ...ESTIMATED_COST, usd: 0, pricing: { hourly_rate_usd: 0, source: 'local_hardware' }, simulated: false },
        });
        render(<WhyThisPlanPanel projectId={5} experiment={EXPERIMENT} />);
        expect(await screen.findByText('$0 · local hardware')).toBeInTheDocument();
    });
});
