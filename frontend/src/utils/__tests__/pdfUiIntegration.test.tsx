import React from 'react';
import { describe, it, expect } from 'vitest';
import { renderToStaticMarkup } from 'react-dom/server';
import App from '../../App';
import { GeminiInsightsPanel } from '../../components/GeminiInsightsPanel';
import { ClassroomMetrics } from '../../types/analytics';

const sampleMetrics: ClassroomMetrics = {
  eci_score: 76.5,
  eci_status: 'High Engagement',
  avg_attention: 78.2,
  avg_engagement: 75.4,
  avg_participation: 62.0,
  avg_confusion: 14.0,
  drowsy_count: 0,
  hand_raise_count: 1,
  phone_distraction_count: 0,
  live_detected_persons: 2,
  valid_face_count: 2,
  active_tracks: 2,
  students: [],
  recommendations: [],
};

describe('EduSense PDF Report UI Integration', () => {
  it('renders Download PDF Report button in both dashboard toolbar and Gemini reports panel', () => {
    const html = renderToStaticMarkup(<App />);
    const matches = html.match(/Download PDF Report/g) || [];
    expect(matches.length).toBeGreaterThanOrEqual(2);
    // Ensure mobile-friendly wrapping classes are present on action containers
    expect(html).toContain('flex-wrap items-center');
    expect(html).toContain('sm:flex-row');
  });

  it('renders GeminiInsightsPanel with Download PDF Report button and loading label state', () => {
    const idleHtml = renderToStaticMarkup(
      <GeminiInsightsPanel
        metrics={sampleMetrics}
        backendOnline={true}
        onDownloadPdf={() => {}}
        downloadingPdf={false}
      />
    );
    expect(idleHtml).toContain('Download PDF Report');
    expect(idleHtml).toContain('Generate Insight');

    const busyHtml = renderToStaticMarkup(
      <GeminiInsightsPanel
        metrics={sampleMetrics}
        backendOnline={true}
        onDownloadPdf={() => {}}
        downloadingPdf={true}
      />
    );
    expect(busyHtml).toContain('Generating PDF...');
  });
});
