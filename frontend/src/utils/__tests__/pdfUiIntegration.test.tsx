import React from 'react';
import { describe, it, expect } from 'vitest';
import { renderToStaticMarkup } from 'react-dom/server';
import App from '../../App';
import { GeminiInsightsPanel } from '../../components/GeminiInsightsPanel';
import { ReportsExportPanel } from '../../components/ReportsExportPanel';
import { SingleStudentView } from '../../components/SingleStudentView';
import { ClassroomMetrics, ClassroomSessionSummary, StudentAnalytics } from '../../types/analytics';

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

  it('renders ReportsExportPanel with all 3 report download actions and live status', () => {
    const html = renderToStaticMarkup(
      <ReportsExportPanel
        sessionSummary={{
          ...sampleSummary,
          students: [
            {
              studentId: 'Student 01',
              firstSeenMs: sampleSummary.sessionStartMs,
              lastSeenMs: sampleSummary.sessionEndMs,
              firstSeenLabel: '10:00:00',
              lastSeenLabel: '10:00:30',
              totalObservations: 8,
              validObservations: 8,
              insufficientObservations: 0,
              latestSnapshot: {
                student_id: 'Student 01',
                face_detected: true,
                face_quality: 0.9,
                confidence_pct: 90,
                attention_pct: 80,
                attention_status: 'Focused Behavior',
                final_state: 'ATTENTIVE',
                gaze_direction: 'Looking at Board',
                head_pose: 'Forward',
                pitch_deg: 0,
                yaw_deg: 0,
                roll_deg: 0,
                emotion: 'Neutral',
                is_drowsy: false,
                is_yawning: false,
                hand_raised: false,
                posture: 'Upright',
                pose_visible: true,
                participation_pct: 50,
                engagement_pct: 80,
                confusion_index: 10,
                confusion_level: 'Low',
                esi_score: 80,
                status: 'ATTENTIVE',
                ear_value: 0.28,
                perclos_pct: 3,
                reason_for_state: 'Focused',
              },
              faceSnapshot: null,
              timeline: [],
            },
          ],
        }}
        geminiReport={null}
        downloadingType={null}
        lastExportStatus={{ success: true, message: 'Downloaded EduSense_Overall_Report.pdf' }}
        onDownloadOverall={() => {}}
        onDownloadIndividual={() => {}}
        onDownloadAllStudents={() => {}}
      />
    );
    expect(html).toContain('Download Overall Classroom Report');
    expect(html).toContain('Download Individual Report');
    expect(html).toContain('Download All Student Reports');
    expect(html).toContain('Downloaded EduSense_Overall_Report.pdf');
    expect(html).toContain('Student 01');
  });

  it('renders SingleStudentView isolated to selected student and handles temporary unavailability without substitution', () => {
    const student03: StudentAnalytics = {
      student_id: 'Student 03',
      face_detected: true,
      face_quality: 0.9,
      confidence_pct: 91,
      attention_pct: 82,
      attention_status: 'Focused Behavior',
      final_state: 'ATTENTIVE',
      gaze_direction: 'Looking at Board',
      head_pose: 'Forward',
      pitch_deg: 1,
      yaw_deg: 2,
      roll_deg: 0,
      emotion: 'Neutral',
      is_drowsy: false,
      is_yawning: false,
      hand_raised: false,
      posture: 'Upright',
      pose_visible: true,
      participation_pct: 55,
      engagement_pct: 80,
      confusion_index: 10,
      confusion_level: 'Low',
      esi_score: 81,
      status: 'ATTENTIVE',
      ear_value: 0.29,
      perclos_pct: 3,
      reason_for_state: 'Sustained forward gaze.',
    };

    const activeHtml = renderToStaticMarkup(
      <SingleStudentView
        focusedStudentId="Student 03"
        student={student03}
        sessionRecord={{
          studentId: 'Student 03',
          firstSeenMs: sampleSummary.sessionStartMs,
          lastSeenMs: sampleSummary.sessionEndMs,
          firstSeenLabel: '10:00:00',
          lastSeenLabel: '10:00:12',
          totalObservations: 1,
          validObservations: 1,
          insufficientObservations: 0,
          latestSnapshot: student03,
          faceSnapshot: null,
          timeline: [
            {
              startTimestampMs: sampleSummary.sessionEndMs,
              endTimestampMs: sampleSummary.sessionEndMs,
              startTimeLabel: '10:00:12',
              endTimeLabel: '10:00:12',
              gaze: 'Looking at Board',
              headPose: 'Forward',
              posture: 'Upright',
              eyeClosure: 'Alert (Eyes Open)',
              isDrowsy: false,
              engagementState: 'ATTENTIVE',
              engagementPct: 80,
              attentionPct: 82,
              status: 'Observed',
              confidencePct: 91,
              phoneDetected: false,
              handRaised: false,
              observationCount: 1,
            },
          ],
        }}
        faceSnapshotsPermitted={true}
        isTemporarilyUnavailable={false}
        onBackToClassroom={() => {}}
        onDownloadIndividualPdf={() => {}}
      />
    );
    expect(activeHtml).toContain('Student 03');
    expect(activeHtml).toContain('Back to Classroom View');
    expect(activeHtml).toContain('Download Student 03 PDF Report');
    expect(activeHtml).toContain('Image Not Available');
    expect(activeHtml).not.toContain('Student 01');

    const unavailableHtml = renderToStaticMarkup(
      <SingleStudentView
        focusedStudentId="Student 03"
        student={null}
        sessionRecord={null}
        faceSnapshotsPermitted={true}
        isTemporarilyUnavailable={true}
        onBackToClassroom={() => {}}
      />
    );
    expect(unavailableHtml).toContain('Student 03');
    expect(unavailableHtml).toContain('Student temporarily unavailable');
    expect(unavailableHtml).toContain('Back to Classroom View');
  });
});
