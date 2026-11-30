/**
 * Data → Prepare: the "Remove repeated page headers and footers" option is
 * on by default, is sent with the cleaning request, and the result says
 * how many furniture lines a document lost. PII redaction (on by default)
 * previews what it would change and waits for a confirm; results say what
 * was actually redacted / masked.
 */

import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const { apiMock } = vi.hoisted(() => ({
    apiMock: { get: vi.fn(), post: vi.fn(), put: vi.fn(), delete: vi.fn() },
}));
vi.mock('../../api/client', () => ({ default: apiMock }));
vi.mock('./LabelNoiseReviewPanel', () => ({ default: () => <div data-testid="label-noise" /> }));

import CleaningPanel from './CleaningPanel';
import { piiText, toxicityText } from './intakeText';

const RESULT = {
    document_id: 7,
    quality_score: 0.8,
    chunk_count: 12,
    original_chars: 20000,
    cleaned_chars: 18000,
    furniture_lines_removed: 301,
    page_furniture: {
        enabled: true,
        pages: 142,
        furniture_lines_removed: 301,
        furniture_segments_trimmed: 209,
        examples: ['Page 9 of 142 13:47 - 20-Jan-2026'],
    },
};

beforeEach(() => {
    apiMock.get.mockReset();
    apiMock.post.mockReset();
    apiMock.get.mockImplementation(async (url: string) => {
        if (url.includes('/ingestion/documents')) {
            return { data: [{ id: 7, filename: 'p17.pdf', status: 'accepted', quality_score: null, chunk_count: 0 }] };
        }
        if (url.includes('/cleaning/tasks/')) {
            return { data: { task_id: 't1', project_id: 1, status: 'completed', total: 1, completed: 1, current_document_id: null, results: [RESULT], errors: [], error: null } };
        }
        return { data: {} };
    });
    apiMock.post.mockImplementation(async (url: string) => {
        if (url.includes('/redaction-preview')) return { data: { matches: 0, by_type: {}, examples: [] } };
        return { data: { task_id: 't1', status: 'pending' } };
    });
});

/** The body of the clean-batch-async call (the preview call comes first). */
function cleanCall(): Record<string, unknown> | undefined {
    const call = apiMock.post.mock.calls.find((c) => String(c[0]).includes('/clean-batch-async'));
    return call?.[1] as Record<string, unknown> | undefined;
}

describe('CleaningPanel — page furniture option', () => {
    it('is on by default and sent with the request', async () => {
        const user = userEvent.setup();
        render(<MemoryRouter><CleaningPanel projectId={1} /></MemoryRouter>);
        const box = screen.getByTestId('cleaning-remove-page-furniture') as HTMLInputElement;
        expect(box.checked).toBe(true);
        expect(screen.getByText(/Remove repeated page headers and footers/)).toBeInTheDocument();
        await waitFor(() => expect(screen.getByRole('button', { name: 'Clean All Documents' })).toBeEnabled());
        await user.click(screen.getByRole('button', { name: 'Clean All Documents' }));
        await waitFor(() => expect(cleanCall()).toBeDefined());
        expect(cleanCall()).toMatchObject({ document_ids: [7], remove_page_furniture: true, redact_pii: true });

        await waitFor(() => expect(screen.getByText(/Cleaned 1\/1/)).toBeInTheDocument(), { timeout: 4000 });
        await user.click(screen.getByTestId('data-details-toggle'));
        await user.click(screen.getByTestId('data-details-section-results'));
        expect(screen.getByTestId('cleaning-furniture-7')).toHaveTextContent(
            '142 pages · 301 header/footer lines removed · 209 trimmed off body lines',
        );
        expect(screen.getByText('Page 9 of 142 13:47 - 20-Jan-2026')).toBeInTheDocument();
    });

    it('can be turned off to keep page layout', async () => {
        const user = userEvent.setup();
        render(<MemoryRouter><CleaningPanel projectId={1} /></MemoryRouter>);
        await user.click(screen.getByTestId('cleaning-remove-page-furniture'));
        await waitFor(() => expect(screen.getByRole('button', { name: 'Clean All Documents' })).toBeEnabled());
        await user.click(screen.getByRole('button', { name: 'Clean All Documents' }));
        await waitFor(() => expect(cleanCall()).toBeDefined());
        expect(cleanCall()).toMatchObject({ remove_page_furniture: false });
    });
});

const PREVIEW = {
    documents_changed: 1,
    fields_changed: 3,
    rows_changed: 2,
    rows_scanned: 40,
    matches: 3,
    by_type: { email: 1, phone: 2 },
    examples: [
        { document_id: 7, filename: 'faq.jsonl', field: 'answer', row_index: 4, before: 'mail help@example.com', after: 'mail [REDACTED_EMAIL]' },
    ],
};

describe('CleaningPanel — PII redaction preview', () => {
    beforeEach(() => {
        apiMock.post.mockImplementation(async (url: string) => {
            if (url.includes('/redaction-preview')) return { data: PREVIEW };
            return { data: { task_id: 't1', status: 'pending' } };
        });
    });

    it('shows what redaction would change and cleans nothing until confirmed', async () => {
        const user = userEvent.setup();
        render(<MemoryRouter><CleaningPanel projectId={1} /></MemoryRouter>);
        await waitFor(() => expect(screen.getByRole('button', { name: 'Clean All Documents' })).toBeEnabled());
        await user.click(screen.getByRole('button', { name: 'Clean All Documents' }));
        const box = await screen.findByTestId('cleaning-redaction-preview');
        expect(box).toHaveTextContent('PII redaction would change 3 fields');
        expect(box).toHaveTextContent('2 of 40 rows');
        expect(box).toHaveTextContent('faq.jsonl · row 5 · answer');
        expect(box).toHaveTextContent('mail [REDACTED_EMAIL]');
        expect(cleanCall()).toBeUndefined();

        await user.click(screen.getByTestId('cleaning-preview-type-phone'));
        await user.click(screen.getByRole('button', { name: 'Clean and redact selected' }));
        await waitFor(() => expect(cleanCall()).toBeDefined());
        expect(cleanCall()).toMatchObject({ redact_pii: true, keep_pii_types: ['phone'] });
        expect(cleanCall()).not.toHaveProperty('redact_pii_types');
    });

    it('can clean without redaction from the preview', async () => {
        const user = userEvent.setup();
        render(<MemoryRouter><CleaningPanel projectId={1} /></MemoryRouter>);
        await waitFor(() => expect(screen.getByRole('button', { name: 'Clean All Documents' })).toBeEnabled());
        await user.click(screen.getByRole('button', { name: 'Clean All Documents' }));
        await screen.findByTestId('cleaning-redaction-preview');
        await user.click(screen.getByRole('button', { name: 'Clean without redaction' }));
        await waitFor(() => expect(cleanCall()).toBeDefined());
        expect(cleanCall()).toMatchObject({ redact_pii: false });
        expect(cleanCall()).not.toHaveProperty('keep_pii_types');
    });

    it('redact all keeps nothing, and lists documents the preview could not read', async () => {
        apiMock.post.mockImplementation(async (url: string) => {
            if (url.includes('/redaction-preview')) {
                return { data: { ...PREVIEW, documents: [{ document_id: 9, filename: 'scan.pdf', status: 'not_processed' }] } };
            }
            return { data: { task_id: 't1', status: 'pending' } };
        });
        const user = userEvent.setup();
        render(<MemoryRouter><CleaningPanel projectId={1} /></MemoryRouter>);
        await waitFor(() => expect(screen.getByRole('button', { name: 'Clean All Documents' })).toBeEnabled());
        await user.click(screen.getByRole('button', { name: 'Clean All Documents' }));
        expect(await screen.findByTestId('cleaning-preview-unread')).toHaveTextContent('scan.pdf');
        await user.click(screen.getByRole('button', { name: 'Clean and redact all' }));
        await waitFor(() => expect(cleanCall()).toBeDefined());
        expect(cleanCall()).toMatchObject({ redact_pii: true, keep_pii_types: [] });
    });

    it('cancel leaves everything as it was', async () => {
        const user = userEvent.setup();
        render(<MemoryRouter><CleaningPanel projectId={1} /></MemoryRouter>);
        await waitFor(() => expect(screen.getByRole('button', { name: 'Clean All Documents' })).toBeEnabled());
        await user.click(screen.getByRole('button', { name: 'Clean All Documents' }));
        await screen.findByTestId('cleaning-redaction-preview');
        await user.click(screen.getByRole('button', { name: 'Cancel' }));
        expect(screen.queryByTestId('cleaning-redaction-preview')).not.toBeInTheDocument();
        expect(screen.getByText(/Nothing was changed/)).toBeInTheDocument();
        expect(cleanCall()).toBeUndefined();
    });
});

describe('CleaningPanel — result wording', () => {
    it('says found-but-kept, never masked, when masking was off', () => {
        const base = { document_id: 1, quality_score: 1, chunk_count: 1, original_chars: 1, cleaned_chars: 1 };
        expect(toxicityText({ ...base, toxicity_findings: [{}, {}], toxicity_masked: false })).toBe('2 toxicity spans found, not masked');
        expect(toxicityText({ ...base, toxicity_findings: [{}], toxicity_masked: true })).toBe('1 toxicity spans masked');
        expect(piiText({ ...base, pii_findings: [{}, {}], pii_redacted: false })).toBe('2 PII found, not redacted');
        expect(piiText({
            ...base, pii_findings: [{}, {}], pii_redacted: true, pii_redacted_types: ['email'], pii_kept_types: ['phone'],
        })).toBe('2 PII found, redacted email; kept phone');
    });
});
