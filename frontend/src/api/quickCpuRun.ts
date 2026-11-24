/**
 * Phase 7l: the quick real run on CPU (no GPU). GET /api/projects/{id}/training/quick-cpu-run?base_model=
 * says what the Train page's "Quick real run (CPU)" card shows before the run exists. Read-only.
 */

import api from './client';

export interface QuickCpuRunPlan {
    preset_id: string;
    torch_available: boolean;
    cuda_available: boolean;
    base_model: string | null;
    /** Billions of parameters (from the model's config on disk, else its name); null = unknown. */
    params_b: number | null;
    params_source: 'config' | 'name' | 'unknown';
    max_params_b: number;
    too_large: boolean;
    max_steps: number;
    test_rows: number | null;
    /** Test rows the lift check scores (the split, up to the lift row cap). */
    scored_rows: number;
    /** The lift check's max new tokens per row, sized from the longest test answer (64 to 256). */
    max_new_tokens: number;
    estimate_minutes: { low: number; high: number; basis: string };
    default_runtime_id: string;
    /** Runs training on this machine right now (the local runtime trains one at a time). */
    local_run_in_progress: number[];
}

export async function fetchQuickCpuRunPlan(projectId: number, baseModel: string): Promise<QuickCpuRunPlan> {
    const res = await api.get<QuickCpuRunPlan>(`/projects/${projectId}/training/quick-cpu-run`, {
        params: baseModel.trim() ? { base_model: baseModel.trim() } : undefined,
    });
    return res.data;
}
