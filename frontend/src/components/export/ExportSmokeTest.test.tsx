import { fireEvent, render, screen } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

const { apiMock } = vi.hoisted(() => ({
    apiMock: { get: vi.fn(), post: vi.fn(), put: vi.fn(), delete: vi.fn() },
}));
vi.mock('../../api/client', () => ({ default: apiMock }));

import ExportSmokeTest from './ExportSmokeTest';

describe('ExportSmokeTest', () => {
    beforeEach(() => {
        apiMock.post.mockReset();
    });

    it('runs only on click and shows the prompt, answer excerpt and timing', async () => {
        apiMock.post.mockResolvedValue({
            data: {
                ok: true, export_id: 7, host: 'http://localhost:11434', prompt: 'Say hi', answer_excerpt: 'Hi there.',
                answer_chars: 9, timings: { generate_s: 1.2, create_s: 3.4, total_s: 5 }, message: 'The model loaded in Ollama and answered the prompt.',
            },
        });
        render(<ExportSmokeTest projectId={3} exportId={7} runId={12} />);
        expect(apiMock.post).not.toHaveBeenCalled();
        fireEvent.change(screen.getByLabelText('Smoke test prompt'), { target: { value: 'Say hi' } });
        fireEvent.click(screen.getByRole('button', { name: 'Run smoke test' }));
        expect(await screen.findByTestId('export-smoke-answer-7')).toBeTruthy();
        expect(apiMock.post).toHaveBeenCalledWith('/projects/3/export/7/smoke-test', { prompt: 'Say hi' });
        const box = screen.getByTestId('export-smoke-result-7').textContent || '';
        expect(box).toContain('Passed: The model loaded in Ollama');
        expect(box).toContain('Export #7 · run #12 · http://localhost:11434');
        expect(box).toContain('answer 1.2 s · load 3.4 s · total 5 s');
        expect(box).toContain('Prompt: Say hi');
        expect(box).toContain('Answer: Hi there.');
    });

    it('shows a failed result (no Ollama reachable) and the last stored result', async () => {
        apiMock.post.mockResolvedValue({
            data: { ok: false, stage: 'connect', prompt: 'p', message: 'No Ollama reachable at http://localhost:11434 (ConnectError).' },
        });
        render(<ExportSmokeTest projectId={3} exportId={8} initial={{ ok: true, message: 'earlier pass', export_id: 8 }} />);
        expect(screen.getByTestId('export-smoke-result-8').textContent).toContain('Passed: earlier pass');
        fireEvent.click(screen.getByRole('button', { name: 'Run smoke test' }));
        expect(await screen.findByText(/Failed: No Ollama reachable/)).toBeTruthy();
        expect(apiMock.post).toHaveBeenCalledWith('/projects/3/export/8/smoke-test', { prompt: null });
    });
});
