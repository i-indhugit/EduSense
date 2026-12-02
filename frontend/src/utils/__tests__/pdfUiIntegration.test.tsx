import React from 'react';
import { describe, it, expect } from 'vitest';
import { renderToStaticMarkup } from 'react-dom/server';
import App from '../../App';
import { GeminiInsightsPanel } from '../../components/GeminiInsightsPanel';
import { ClassroomMetrics, ClassroomSessionSummary } from '../../types/analytics';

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

const sampleSummary: ClassroomSessionSummary = {
  sessionId: 'session-ui-test',
  sessionStartMs: Date.now() - 30000,
  sessionEndMs: Date.now(),
  totalUniqueStudents: 2,
  activeStudentCount: 2,
  totalObservationsRecorded: 8,
  validObservationsRecorded: 8,
  insufficientObservationsRecorded: 0,
  gazeDistribution: { 'Looking at Board': 8 },
  headPoseDistribution: { Forward: 8 },
  postureDistribution: { Upright: 8 },
  eyeClosureDistribution: { 'Alert (Eyes Open)': 8 },
  stateDistribution: { ATTENTIVE: 8 },
  expressionDistribution: { Neutral: 2 },
  students: [],
  classroomTimeline: [],
  faceSnapshotsPermitted: true,
};

describe('EduSense PDF Report & Gemini UI Integration', () => {
  it('renders Download PDF Report, Face Snapshots consent toggle, Clear Session, and Refresh AI Insights buttons', () => {
    const html = renderToStaticMarkup(<App />);
    const pdfMatches = html.match(/Download PDF Report/g) || [];
    expect(pdfMatches.length).toBeGreaterThanOrEqual(2);
    expect(html).toContain('Face Snapshots: On');
    expect(html).toContain('Clear Session');
    expect(html).toContain('Refresh AI Insights');
    expect(html).toContain('Last AI Analysis:');
    expect(html).toContain('Auto-Refresh');
    expect(html).toContain('flex-wrap items-center');
  });

  it('renders structured GeminiInsightsPanel states cleanly', () => {
    const idleHtml = renderToStaticMarkup(
      <GeminiInsightsPanel
        metrics={sampleMetrics}
        sessionSummary={sampleSummary}
        backendOnline={true}
        onDownloadPdf={() => {}}
        downloadingPdf={false}
      />
    );
    expect(idleHtml).toContain('Download PDF Report');
    expect(idleHtml).toContain('Refresh AI Insights');
    expect(idleHtml).toContain('2 unique student(s), 8 observations');

    const busyHtml = renderToStaticMarkup(
      <GeminiInsightsPanel
        metrics={sampleMetrics}
        sessionSummary={sampleSummary}
        backendOnline={true}
        onDownloadPdf={() => {}}
        downloadingPdf={true}
      />
    );
    expect(busyHtml).toContain('Generating PDF...');
  });
});
