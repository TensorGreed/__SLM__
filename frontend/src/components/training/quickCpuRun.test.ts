import { describe, expect, it } from 'vitest';

import { buildQuickCpuRunConfig, QUICK_CPU_PRESET, quickRunBellLabel, quickRunEstimateText, quickRunInfo, quickRunNoteText } from './quickCpuRun';
import { jobOutcomeSummary } from '../layout/NotificationBell';

describe('quick CPU run helpers (phase 7l)', () => {
    it('the preset is exactly these keys, laid over the form body', () => {
        expect(QUICK_CPU_PRESET).toEqual({
            run_preset: 'quick_cpu',
            training_mode: 'sft',
            max_steps: 60,
            use_lora: true,
            optimizer: 'adamw_torch',
            num_seeds: 1,
            seeds: null,
            training_runtime_id: 'builtin.local_process',
            auto_lift_max_new_tokens: 'auto',
        });
        expect(buildQuickCpuRunConfig({ base_model: 'm', task_type: 'causal_lm', use_lora: false })).toEqual({
            base_model: 'm', task_type: 'causal_lm', ...QUICK_CPU_PRESET,
        });
        // A seed group / another mode on the form never reaches a quick run (one LoRA SFT run).
        const fromSeeds = buildQuickCpuRunConfig({
            base_model: 'm', num_seeds: 3, seeds: [1, 2, 3], parallel_seeds: true, training_mode: 'dpo', lora_r: 32,
        });
        expect(fromSeeds).toEqual({ base_model: 'm', lora_r: 32, ...QUICK_CPU_PRESET });
        expect(fromSeeds).not.toHaveProperty('parallel_seeds');
    });

    it('reads a stored run config', () => {
        expect(quickRunInfo({ run_preset: 'quick_cpu', max_steps: 40 })).toEqual({ steps: 40 });
        expect(quickRunInfo({ run_preset: 'quick_cpu' })).toEqual({ steps: 60 });
        expect(quickRunInfo({ max_steps: 40 })).toBeNull();
        expect(quickRunInfo(null)).toBeNull();
    });

    it('wording', () => {
        expect(quickRunEstimateText({ low: 4, high: 9 })).toBe('about 4–9 min on a laptop (estimate)');
        expect(quickRunNoteText({ steps: 60 }, 1, null)).toBe(
            '60 steps on CPU, scored on 1 test row. A real before/after on a small set: it shows direction; the line below says what 1 row can detect.',
        );
        expect(quickRunBellLabel({ run_preset: 'quick_cpu', max_steps: 60 })).toBe('Quick run (60 steps on CPU)');
        expect(quickRunBellLabel({})).toBeNull();
    });

    it("the bell prefixes a quick run's training and lift-check outcomes", () => {
        const training = jobOutcomeSummary({
            id: 1, kind: 'training_start', status: 'succeeded', title: 't', project_id: 1,
            result: { final_train_loss: 1.2345, total_steps: 60, terminal_status: 'completed', run_preset: 'quick_cpu', max_steps: 60 },
        } as never);
        expect(training).toBe('Quick run (60 steps on CPU) · final loss 1.2345 · 60 steps');
        const lift = jobOutcomeSummary({
            id: 2, kind: 'post_training_lift_eval', status: 'succeeded', title: 'l', project_id: 1,
            result: {
                run_preset: 'quick_cpu', max_steps: 60,
                headline: { metric_id: 'f1', baseline_value: 0.1, trained_value: 0.22, direction: 'improved' },
                evidence: { verdict: 'within_noise', better: 5, worse: 3 },
            },
        } as never);
        expect(lift).toMatch(/^Quick run \(60 steps on CPU\) · /);
        expect(lift).toContain('within noise');
        const plain = jobOutcomeSummary({
            id: 3, kind: 'training_start', status: 'succeeded', title: 't', project_id: 1,
            result: { final_train_loss: 1.2345, total_steps: 216, terminal_status: 'completed' },
        } as never);
        expect(plain).toBe('final loss 1.2345 · 216 steps');
    });
});
