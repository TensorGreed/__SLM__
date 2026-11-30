/**
 * Sources step honesty: the footer says "complete" only once a document is
 * accepted (a lone pending upload is not usable data), and a finished import
 * says whether rows were fetched, served from the local cache, or reused.
 */

import { describe, expect, it } from 'vitest';

import { importDoneMessage, sourcesStepState } from './intakeText';

describe('sourcesStepState', () => {
    it('is not complete while the only upload is pending', () => {
        const state = sourcesStepState([{ status: 'pending' }]);
        expect(state.complete).toBe(false);
        expect(state.hint).toMatch(/1 document is still pending or processing/);
    });

    it('is complete once any document is accepted', () => {
        expect(sourcesStepState([{ status: 'pending' }, { status: 'accepted' }]).complete).toBe(true);
    });

    it('says when nothing was accepted and when nothing was added', () => {
        expect(sourcesStepState([{ status: 'error' }]).hint).toMatch(/No document was accepted/);
        expect(sourcesStepState([]).hint).toBe('Upload files or import a dataset to continue');
    });
});

describe('importDoneMessage', () => {
    it('names a reused earlier import', () => {
        expect(importDoneMessage({ samples_ingested: 12, source_type: 'huggingface', identifier: 'toy/a', already_exists: true, reused_document_id: 4, source_mode: 'cached' }, 'huggingface', 'x'))
            .toBe('Reused the earlier import of 12 samples from huggingface:toy/a (document #4); nothing new was fetched.');
    });

    it('names a local-cache import', () => {
        expect(importDoneMessage({ samples_ingested: 5, source_type: 'huggingface', identifier: 'toy/b', source_mode: 'cached' }, 'huggingface', 'x'))
            .toMatch(/out of the local cache/);
    });

    it('keeps the plain message for a live import', () => {
        expect(importDoneMessage({ samples_ingested: 5, source_type: 'huggingface', identifier: 'toy/c', source_mode: 'live' }, 'huggingface', 'x'))
            .toBe('Imported 5 samples from huggingface:toy/c');
    });
});
