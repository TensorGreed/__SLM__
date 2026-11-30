import { describe, expect, it } from 'vitest';

import { clippedRange, evidenceNote, heldBackByMcNemar, intervalText, liftDisplay, mcnemarText, preGuardNote, shortEvidenceText, vsCurrentText, type LiftEvidence } from './liftEvidence';

// 4 better / 0 worse on 50 correct / incorrect rows: the interval alone excludes 0, exact McNemar p = 0.125.
const fourOh: LiftEvidence = {
    n: 50, better: 4, worse: 0, same: 46, mean_diff: 0.08, ci_low: 0.002, ci_high: 0.158,
    mcnemar_p: 0.125, verdict: 'within_noise',
};

describe('McNemar guard wording', () => {
    it('formats the p-value', () => {
        expect(mcnemarText(0.125)).toBe('p = 0.125');
        expect(mcnemarText(0.0001)).toBe('p < 0.001');
        expect(mcnemarText(null)).toBeNull();
        expect(mcnemarText(undefined)).toBeNull();
    });

    it('explains a lift the interval would call but McNemar holds back', () => {
        expect(heldBackByMcNemar(fourOh)).toBe(true);
        const note = evidenceNote(fourOh, { trained: true, unit: 'exact match' });
        expect(note.label).toBe('Within noise');
        expect(note.text).toContain('only 4 rows changed (4 better, 0 worse)');
        expect(note.text).toContain('exact McNemar p = 0.125');
        expect(note.text).toContain('at least 6 changed rows');
    });

    it('keeps the plain within-noise text when the interval includes zero', () => {
        const ev = { ...fourOh, ci_low: -0.01, mcnemar_p: 0.5 };
        expect(heldBackByMcNemar(ev)).toBe(false);
        expect(evidenceNote(ev, { trained: false, unit: 'exact match' }).text).toContain('it includes zero');
    });

    it('shows p next to a gain', () => {
        const ev: LiftEvidence = { ...fourOh, better: 6, same: 44, mcnemar_p: 0.03125, verdict: 'better' };
        const note = evidenceNote(ev, { trained: false, unit: 'exact match' });
        expect(note.label).toBe('Gain on these rows');
        expect(note.text).toContain('(exact McNemar p = 0.031)');
        expect(shortEvidenceText(ev)).toBe('beyond row noise · 6 rows better, 0 worse (McNemar p = 0.031)');
    });

    it('continuous scores (no p) read as before', () => {
        const ev: LiftEvidence = { ...fourOh, mcnemar_p: null, verdict: 'better' };
        expect(evidenceNote(ev, { trained: false, unit: 'F1' }).text).not.toContain('McNemar');
        expect(shortEvidenceText({ verdict: 'within_noise', better: 3, worse: 1 })).toBe('within noise · 3 rows better, 1 worse');
    });
});

describe('vsCurrentText', () => {
    it('shows the McNemar p and why a one-way change is held back', () => {
        const text = vsCurrentText({ verdict: 'within_noise', n: 30, better: 5, worse: 0, same: 25, mean_diff: 0.167, ci_low: 0.02, ci_high: 0.31, mcnemar_p: 0.0625 });
        expect(text).toBe('within noise · 5 better, 0 worse (McNemar p = 0.063: too few changed rows to count)');
    });

    it('an older stored win without p is labelled as recorded before the check', () => {
        expect(vsCurrentText({ verdict: 'better', n: 46, better: 9, worse: 2, same: 35 }))
            .toBe('beats current · 9 better, 2 worse · recorded before the McNemar check');
        expect(vsCurrentText({ verdict: 'within_noise', n: 46, better: 6, worse: 4, same: 36 })).toBe('within noise · 6 better, 4 worse');
    });

    it('a gain shows its p without the held-back reason', () => {
        expect(vsCurrentText({ verdict: 'better', n: 46, better: 9, worse: 0, same: 37, ci_low: 0.1, ci_high: 0.3, mcnemar_p: 0.0039 }))
            .toBe('beats current · 9 better, 0 worse (McNemar p = 0.004)');
    });
});

describe('preGuardNote', () => {
    it('labels only stored better / worse verdicts that predate mcnemar_p', () => {
        expect(preGuardNote({ verdict: 'better' })).toBe(' · recorded before the McNemar check');
        expect(preGuardNote({ verdict: 'worse', mcnemar_p: null })).toBe('');
        expect(preGuardNote({ verdict: 'better', mcnemar_p: 0.01 })).toBe('');
        expect(preGuardNote({ verdict: 'within_noise' })).toBe('');
        expect(preGuardNote(null)).toBe('');
    });
});

describe('intervalText (phase 7i)', () => {
    it('states the 95% range in per-row units, for gains and noise alike', () => {
        expect(intervalText({ verdict: 'better', ci_low: 0.06, ci_high: 0.16 })).toBe('95% range +0.060 to +0.160');
        expect(intervalText({ verdict: 'within_noise', ci_low: -0.02, ci_high: 0.05 })).toBe('95% range −0.020 to +0.050');
    });

    it('says nothing without an interval or with too few rows', () => {
        expect(intervalText({ verdict: 'too_few_rows', ci_low: 0.1, ci_high: 0.2 })).toBe('');
        expect(intervalText({ verdict: 'better', ci_low: null, ci_high: 0.2 })).toBe('');
    });
});

describe('interval clipping (app fixes slice 1)', () => {
    it('never shows a change past +1 / −1 on a 0–1 score, even from stored evidence', () => {
        expect(intervalText({ verdict: 'better', ci_low: 0.612, ci_high: 1.051 })).toBe('95% range +0.612 to +1.000');
        expect(intervalText({ verdict: 'worse', ci_low: -1.2, ci_high: -0.3 })).toBe('95% range −1.000 to −0.300');
        expect(intervalText({ verdict: 'better', ci_low: 0.612, ci_high: 1.0, ci_clipped: true })).toBe('95% range +0.612 to +1.000');
    });

    it('leaves an interval the server marked unclipped as sent (a score not on 0–1)', () => {
        expect(intervalText({ verdict: 'better', ci_low: 0.5, ci_high: 2.25, ci_clipped: false })).toBe('95% range +0.500 to +2.250');
        expect(clippedRange(-3, 1.5, false)).toBe('−3.000 to +1.500');
        expect(clippedRange(-3, 1.5)).toBe('−1.000 to +1.000');
    });
});

describe('liftDisplay (app fixes slice 1)', () => {
    it('shows the absolute change, not a huge %, off a near-zero base', () => {
        expect(liftDisplay(0.056, 0.727, 1198.9, 'F1')).toEqual({ text: '+0.671 F1', kind: 'absolute' });
        expect(liftDisplay(0, 0.4, null, 'F1')).toEqual({ text: '+0.400 F1', kind: 'absolute' });
    });
    it('keeps the relative lift on a real base', () => {
        expect(liftDisplay(0.4, 0.5, 25, 'F1')).toEqual({ text: '+25.0%', kind: 'relative' });
        expect(liftDisplay(null, null, null, 'F1')).toEqual({ text: '—', kind: 'none' });
    });
});
