/**
 * Phase 7l: "Quick real run (CPU)" on Train, shown only when the server has no CUDA.
 *
 * A short real LoRA run (60 steps) on this machine's CPU through the local runtime (no Redis, no worker),
 * then the automatic before/after check with a token budget sized from the test answers. Opt-in: the card
 * only opens the launch confirmation; nothing is created until Launch there. GPU servers never see it.
 */

import { Cpu } from 'lucide-react';

import type { QuickCpuRunPlan } from '../../api/quickCpuRun';
import { quickRunEstimateText } from './quickCpuRun';
import './QuickCpuRunCard.css';

interface QuickCpuRunCardProps {
    plan: QuickCpuRunPlan | null;
    baseModel: string;
    busy?: boolean;
    onStart: () => void;
}

function sizeText(paramsB: number): string {
    return paramsB >= 1 ? `${paramsB.toFixed(1)}B` : `${Math.round(paramsB * 1000)}M`;
}

/** Why the quick run cannot start now, or null. */
export function quickRunBlocker(plan: QuickCpuRunPlan, baseModel: string): string | null {
    if (!plan.torch_available) {
        return 'PyTorch is not installed on the server, so no real training can run here. Install the backend requirements first.';
    }
    if (!baseModel.trim()) return 'Pick a base model first.';
    if (plan.too_large && plan.params_b != null) {
        return `${baseModel} has about ${sizeText(plan.params_b)} parameters; the quick run is for models of about ${sizeText(plan.max_params_b)} or fewer. Pick a smaller base model (for example HuggingFaceTB/SmolLM2-135M-Instruct).`;
    }
    if (plan.local_run_in_progress.length > 0) {
        return `Run #${plan.local_run_in_progress[0]} is training on this machine; the local runtime trains one run at a time.`;
    }
    if (plan.test_rows === 0 || plan.test_rows == null) {
        return 'There is no test split yet: prepare the train / validation / test splits first, so the run can be checked against the base model.';
    }
    return null;
}

export default function QuickCpuRunCard({ plan, baseModel, busy = false, onStart }: QuickCpuRunCardProps) {
    if (!plan || plan.cuda_available) return null;
    const blocker = quickRunBlocker(plan, baseModel);
    const rows = plan.scored_rows;
    return (
        <section className="card quick-cpu-run" data-testid="quick-cpu-run-card">
            <div className="quick-cpu-run__head">
                <Cpu className="u-icon" aria-hidden="true" />
                <h3 className="quick-cpu-run__title">Quick real run (CPU)</h3>
            </div>
            <p className="u-m0">
                No GPU on this server. Get a real before/after in one sitting: a short fine-tune ({plan.max_steps} steps, LoRA)
                on this machine&apos;s CPU, then the automatic check of the base model against the fine-tune on {rows} test{' '}
                {rows === 1 ? 'row' : 'rows'} (up to {plan.max_new_tokens} new tokens each).
            </p>
            <p className="u-meta u-m0" data-testid="quick-cpu-run-estimate">
                Takes {quickRunEstimateText(plan.estimate_minutes)}, for {baseModel || 'the base model'}. Runs inside the server process:
                no Redis or worker needed.
            </p>
            {blocker && (
                <div className="training-alert training-alert--warning training-alert--tight" role="status" data-testid="quick-cpu-run-blocked">
                    {blocker}
                </div>
            )}
            <div className="quick-cpu-run__actions">
                <button
                    type="button"
                    className="btn btn-primary"
                    onClick={onStart}
                    disabled={busy || !!blocker}
                    data-testid="quick-cpu-run-start"
                >
                    Start quick run
                </button>
                <span className="u-hint">
                    A small set shows direction, not a final score. Train with the form below for a full run.
                </span>
            </div>
        </section>
    );
}
