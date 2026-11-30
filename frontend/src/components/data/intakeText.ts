/**
 * Intake wording helpers: what cleaning and imports actually did (redacted vs only
 * counted, fetched vs cached vs reused) and when the Sources step is really done.
 */

/** The cleaning-result fields the wording reads. */
export interface CleaningOutcome {
    pii_findings?: unknown[];
    toxicity_findings?: unknown[];
    /** What cleaning actually did with what it found (absent on older results). */
    pii_redacted?: boolean;
    pii_redacted_types?: string[];
    pii_kept_types?: string[];
    toxicity_masked?: boolean;
}

/** One line on the PII a cleaned document had, and whether it was redacted. */
export function piiText(r: CleaningOutcome): string {
    const found = r.pii_findings?.length || 0;
    if (!found) return '0 PII found';
    if (r.pii_redacted === undefined) return `${found} PII found`;
    if (!r.pii_redacted) return `${found} PII found, not redacted`;
    const kept = r.pii_kept_types?.length ? `; kept ${r.pii_kept_types.join(', ')}` : '';
    return `${found} PII found, redacted ${(r.pii_redacted_types ?? []).join(', ')}${kept}`;
}

/** One line on toxic spans: "masked" only when masking was on and ran. */
export function toxicityText(r: CleaningOutcome): string {
    const found = r.toxicity_findings?.length || 0;
    if (!found) return '0 toxicity spans';
    if (r.toxicity_masked === undefined) return `${found} toxicity spans`;
    return r.toxicity_masked ? `${found} toxicity spans masked` : `${found} toxicity spans found, not masked`;
}

export interface RemoteImportResult {
    samples_ingested?: number;
    source_type?: string;
    identifier?: string;
    /** ``live`` / ``live_hub_files`` (fetched now), ``cached`` (local cache or an earlier import reused). */
    source_mode?: string;
    already_exists?: boolean;
    reused_document_id?: number;
}

/** What a finished remote import actually did: fetched now, served from the local
 *  cache, or the earlier import reused (nothing fetched). */
export function importDoneMessage(result: RemoteImportResult | undefined, fallbackSource: string, fallbackId: string): string {
    const imported = result?.samples_ingested ?? 0;
    const where = `${result?.source_type ?? fallbackSource}:${result?.identifier ?? fallbackId}`;
    if (result?.already_exists) {
        const doc = result.reused_document_id ? ` (document #${result.reused_document_id})` : '';
        return `Reused the earlier import of ${imported} samples from ${where}${doc}; nothing new was fetched.`;
    }
    if (result?.source_mode === 'cached') {
        return `Imported ${imported} samples from ${where} out of the local cache (the hub was not reached).`;
    }
    return `Imported ${imported} samples from ${where}`;
}

/** The Sources step is done once a document is accepted: an upload still pending
 *  (not yet processed) is not usable data, so the footer must not say "complete". */
export function sourcesStepState(docs: Array<{ status: string }>): { complete: boolean; hint: string } {
    if (docs.some((d) => d.status === 'accepted')) return { complete: true, hint: '' };
    const inFlight = docs.filter((d) => d.status === 'pending' || d.status === 'processing').length;
    if (inFlight > 0) {
        return {
            complete: false,
            hint: `${inFlight} document${inFlight === 1 ? ' is' : 's are'} still pending or processing. Process ${inFlight === 1 ? 'it' : 'them'} (the gear button in the list) to continue`,
        };
    }
    if (docs.length > 0) {
        return { complete: false, hint: 'No document was accepted. Fix or replace the failed ones to continue' };
    }
    return { complete: false, hint: 'Upload files or import a dataset to continue' };
}
