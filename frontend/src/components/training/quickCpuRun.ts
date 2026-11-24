/**
 * Phase 7l: the "Quick real run (CPU)" preset and its wording, shared by the Train card, the launch
 * confirmation, the Verdict card and the bell. Opt-in only: nothing here changes a run without the preset.
 */

/** The keys the quick preset adds to the form's create body (and nothing else). */
export const QUICK_CPU_PRESET = {
    run_preset: 'quick_cpu',
    // A LoRA SFT quick run: one run (the local runtime trains one at a time, so no seed group).
    training_mode: 'sft',
    max_steps: 60,
    use_lora: true,
    optimizer: 'adamw_torch',
    num_seeds: 1,
    seeds: null,
    training_runtime_id: 'builtin.local_process',
    auto_lift_max_new_tokens: 'auto',
} as const;

export const QUICK_CPU_PRESET_ID = QUICK_CPU_PRESET.run_preset;

/** The create body of a quick run: the form's body (task shape, base model, profile defaults) + the preset. */
export function buildQuickCpuRunConfig(formConfig: Record<string, unknown>): Record<string, unknown> {
    const body: Record<string, unknown> = { ...formConfig, ...QUICK_CPU_PRESET };
    delete body.parallel_seeds;
    return body;
}

export interface QuickRunInfo {
    steps: number;
}

/** ``{steps}`` for a run made by the quick CPU preset (its stored config), else null. */
export function quickRunInfo(config: Record<string, unknown> | null | undefined): QuickRunInfo | null {
    if (!config || config.run_preset !== QUICK_CPU_PRESET_ID) return null;
    const steps = typeof config.max_steps === 'number' && config.max_steps > 0 ? config.max_steps : QUICK_CPU_PRESET.max_steps;
    return { steps };
}

/** "about 5–9 min on a laptop (estimate)". */
export function quickRunEstimateText(estimate: { low: number; high: number } | null | undefined): string {
    if (!estimate) return 'a few minutes (estimate)';
    return `about ${estimate.low}–${estimate.high} min on a laptop (estimate)`;
}

/** The Verdict / bell note: "60 steps on CPU, scored on 21 test rows (max 64 new tokens). A real before/after on a
 *  small set: it shows direction; the line below says what 21 rows can detect." Rows / tokens unknown → left out. */
export function quickRunNoteText(info: QuickRunInfo, rows: number | null, tokens: number | null): string {
    const scored = rows != null ? `, scored on ${rows} test ${rows === 1 ? 'row' : 'rows'}` : '';
    const budget = tokens != null ? ` (max ${tokens} new tokens)` : '';
    const detect = rows != null ? `what ${rows} ${rows === 1 ? 'row' : 'rows'} can detect` : 'what this many rows can detect';
    return `${info.steps} steps on CPU${scored}${budget}. A real before/after on a small set: it shows direction; the line below says ${detect}.`;
}

/** The bell's short label: "Quick run (60 steps on CPU)". */
export function quickRunBellLabel(result: Record<string, unknown> | null | undefined): string | null {
    if (!result || result.run_preset !== QUICK_CPU_PRESET_ID) return null;
    const steps = typeof result.max_steps === 'number' && result.max_steps > 0 ? result.max_steps : QUICK_CPU_PRESET.max_steps;
    return `Quick run (${steps} steps on CPU)`;
}
