import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import QuickCpuRunCard, { quickRunBlocker } from './QuickCpuRunCard';
import type { QuickCpuRunPlan } from '../../api/quickCpuRun';

const PLAN: QuickCpuRunPlan = {
    preset_id: 'quick_cpu', torch_available: true, cuda_available: false, base_model: 'm', params_b: 0.135,
    params_source: 'config', max_params_b: 0.5, too_large: false, max_steps: 60, test_rows: 21, scored_rows: 21,
    max_new_tokens: 64, estimate_minutes: { low: 4, high: 9, basis: 'estimate' }, default_runtime_id: 'builtin.external_celery',
    local_run_in_progress: [],
};

describe('QuickCpuRunCard (phase 7l)', () => {
    it('renders nothing with CUDA or without a plan', () => {
        const { container, rerender } = render(<QuickCpuRunCard plan={{ ...PLAN, cuda_available: true }} baseModel="m" onStart={vi.fn()} />);
        expect(container).toBeEmptyDOMElement();
        rerender(<QuickCpuRunCard plan={null} baseModel="m" onStart={vi.fn()} />);
        expect(container).toBeEmptyDOMElement();
    });

    it('says what blocks it', () => {
        expect(quickRunBlocker(PLAN, 'm')).toBeNull();
        expect(quickRunBlocker({ ...PLAN, torch_available: false }, 'm')).toContain('PyTorch is not installed');
        expect(quickRunBlocker({ ...PLAN, local_run_in_progress: [12] }, 'm')).toContain('Run #12 is training on this machine');
        expect(quickRunBlocker({ ...PLAN, test_rows: 0 }, 'm')).toContain('no test split yet');
        expect(quickRunBlocker(PLAN, ' ')).toBe('Pick a base model first.');
    });

    it('starts through onStart', () => {
        const onStart = vi.fn();
        render(<QuickCpuRunCard plan={PLAN} baseModel="m" onStart={onStart} />);
        screen.getByTestId('quick-cpu-run-start').click();
        expect(onStart).toHaveBeenCalledTimes(1);
        expect(screen.getByTestId('quick-cpu-run-card')).toHaveTextContent('60 steps, LoRA');
    });
});
