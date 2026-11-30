import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import TrainingValidationSection from './TrainingValidationSection';
import { buildModelSelectionSummary, buildPreflightContractDetails } from './trainingPanelUtils';
import type { TrainingPreflightReport } from './trainingPanelTypes';

function renderSection(report: TrainingPreflightReport) {
    const noop = () => {};
    return render(
        <TrainingValidationSection
            projectId={1}
            effectivePreview={null}
            effectivePreviewLoading={false}
            effectivePreviewError=""
            preflightPreview={report}
            preflightPreviewLoading={false}
            preflightPreviewError=""
            preflightPlan={null}
            preflightPlanLoading={false}
            preflightPlanError=""
            preferredPlanProfile="balanced"
            preflightContractDetails={buildPreflightContractDetails(report)}
            modelSelectionSummary={buildModelSelectionSummary(null, null, [], '')}
            onPreviewEffectiveConfig={noop}
            onRunPreflightPreview={noop}
            onRunPreflightPlan={noop}
            onApplyPlanSuggestion={noop}
        />,
    );
}

describe('TrainingValidationSection (app fixes slice 3, C)', () => {
    it('shows a fallback note under Notes, not under Warnings', () => {
        renderSection({
            ok: true,
            errors: [],
            warnings: [],
            notes: ['Optimizer: paged_adamw_8bit needs bitsandbytes, which is not installed here; the trainer uses adamw_torch instead (no action needed).'],
        });
        expect(screen.getByTestId('training-preflight-notes')).toHaveTextContent('the trainer uses adamw_torch instead');
        expect(screen.queryByText('Warnings')).toBeNull();
    });

    it('renders no Notes section when there are none', () => {
        renderSection({ ok: true, errors: [], warnings: [] });
        expect(screen.queryByTestId('training-preflight-notes')).toBeNull();
    });
});
