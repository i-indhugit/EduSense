import { describe, it, expect, vi } from 'vitest';
import { jsPDF } from 'jspdf';
import {
  buildPdfReportDocument,
  downloadClassroomPdfReport,
  buildOverallClassroomPdfDocument,
  downloadOverallReport,
  buildIndividualStudentPdfDocument,
  downloadIndividualStudentReport,
  buildAllStudentsPdfDocument,
  downloadAllStudentsReport,
} from '../pdfReportGenerator';
import { ClassroomSessionRecorder } from '../../ai/sessionRecorder';
import { ClassroomMetrics, StudentAnalytics, TimelinePoint } from '../../types/analytics';
import { GeminiReportData } from '../../components/GeminiInsightsPanel';

function extractPdfText(doc: jsPDF): string {
  const internal = (doc as unknown as { internal: { pages: string[][] } }).internal;
  return internal.pages
    .slice(1)
    .map((p) => (Array.isArray(p) ? p.join('\n') : String(p)))
    .join('\n')
    .replace(/\\\(/g, '(')
    .replace(/\\\)/g, ')')
    .replace(/\\\\/g, '\\');
}

// Valid minimal 1x1 JPEG data URL for verifying real face snapshot embedding without canvas
const TINY_JPEG_DATA_URL =
  'data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP//////////////////////////////////////////////////////////////////////////////////////wgALCAABAAEBAREA/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPxA=';

function makeStudent(overrides: Partial<StudentAnalytics> = {}): StudentAnalytics {
  return {
    student_id: 'Student 01',
    face_detected: true,
    face_quality: 0.85,
    confidence_pct: 92.4,
    attention_pct: 84.5,
    attention_status: 'Focused Behavior',
    final_state: 'ATTENTIVE',
    gaze_direction: 'Looking at Board',
    gaze_vector: 'Forward',
    head_pose: 'Forward',
    pitch_deg: 2.5,
    yaw_deg: -1.8,
    roll_deg: 0.4,
    emotion: 'Neutral',
    is_drowsy: false,
    is_yawning: false,
    hand_raised: false,
    posture: 'Upright',
    pose_visible: true,
    participation_pct: 60.0,
    engagement_pct: 81.2,
    confusion_index: 12.0,
    confusion_level: 'Low',
    esi_score: 82.0,
    status: 'ATTENTIVE',
    ear_value: 0.295,
    perclos_pct: 4.0,
    phone_detected: false,
    screen_glow_detected: false,
    reason_for_state: 'Forward head pose and steady board gaze.',
    ...overrides,
  };
}

function makeMetrics(students: StudentAnalytics[], overrides: Partial<ClassroomMetrics> = {}): ClassroomMetrics {
  return {
    eci_score: 74.2,
    eci_status: 'Moderate Engagement',
    avg_attention: 71.5,
    avg_engagement: 69.8,
    avg_participation: 55.0,
    avg_confusion: 24.3,
    drowsy_count: students.filter((s) => s.is_drowsy).length,
    hand_raise_count: students.filter((s) => s.hand_raised).length,
    phone_distraction_count: students.filter((s) => Boolean(s.phone_detected)).length,
    live_detected_persons: students.length,
    valid_face_count: students.filter((s) => Boolean(s.face_detected)).length,
    active_tracks: students.length,
    camera_connected: true,
    students,
    ...overrides,
  };
}

describe('EduSense Advanced PDF Report Generator', () => {
  it('1. Generates complete Classroom Overview, separate Student Profiles, face snapshots, timelines & live Gemini insights', () => {
    const startMs = new Date('2026-12-02T10:00:00Z').getTime();
    const recorder = new ClassroomSessionRecorder('session-adv-01', startMs);

    const s1 = makeStudent({ student_id: 'Student 01', final_state: 'ATTENTIVE', hand_raised: true });
    const s2 = makeStudent({
      student_id: 'Student 02',
      final_state: 'DROWSY',
      is_drowsy: true,
      ear_value: 0.165,
      perclos_pct: 42.0,
      attention_pct: 22.0,
      engagement_pct: 25.0,
      gaze_direction: 'Looking Down / Away',
      head_pose: 'Looking Down',
      posture: 'Slouching',
      emotion: 'Sleepy',
    });

    recorder.recordMetrics(makeMetrics([s1, s2]), startMs);
    recorder.recordMetrics(
      makeMetrics([
        makeStudent({ student_id: 'Student 01', gaze_direction: 'Looking Left', final_state: 'MODERATE', engagement_pct: 64.0 }),
        s2,
      ]),
      startMs + 8000
    );

    const summary = recorder.getSessionSummary(makeMetrics([s1, s2]));
    // Attach real valid face crop for Student 01 and leave Student 02 without image
    summary.students[0].faceSnapshot = {
      dataUrl: TINY_JPEG_DATA_URL,
      quality: 0.88,
      confidencePct: 92.4,
      capturedAtMs: startMs,
      capturedAtLabel: '10:00:00',
      width: 64,
      height: 64,
    };

    const geminiReport: GeminiReportData = {
      available: true,
      source: 'Google Gemini (gemini-2.5-flash)',
      analyzed_at: '2026-12-02T10:00:15Z',
      headline: 'Attention Shift Detected',
      observations_summary: '2 unique students observed.',
      session_summary: '2 unique students tracked across 8 seconds; Student 02 exhibited persistent drowsiness cues.',
      classroom_observations: ['Gaze shifted briefly on Student 01; sustained drowsiness on Student 02.'],
      observed_trends: ['Student 01 transitioned from board gaze to left gaze at 10:00:08.'],
      supporting_timestamps: ['10:00:00', '10:00:08'],
      student_insights: [
        {
          student_id: 'Student 01',
          summary: 'Mostly board-focused with brief lateral gaze.',
          observed_pattern: 'Forward -> Left',
          cautious_suggestion: 'Check clarity with a quick question.',
        },
      ],
      recommendations: [
        {
          recommendation: 'Run a brief stretch or active check-in.',
          rationale: 'Student 02 showed sustained eyelid closure cues.',
          supporting_evidence: 'drowsy_count=1 at 10:00:00',
        },
      ],
      pedagogical_recommendations: ['Run a brief stretch or active check-in.'],
      limitations_and_uncertainty: 'Visual cues do not measure cognitive comprehension.',
      limitations: 'Visual cues do not measure cognitive comprehension.',
      confidence_and_data_quality: 'Mean confidence > 90%.',
    };

    const doc = buildPdfReportDocument({
      metrics: makeMetrics([s1, s2]),
      timelineHistory: [
        { time: '10:00:00', attention: 78, engagement: 74, confusion: 15 },
        { time: '10:00:08', attention: 71.5, engagement: 69.8, confusion: 24.3 },
      ],
      geminiReport,
      sessionSummary: summary,
      sessionId: 'session-adv-01',
      sessionStartedAt: new Date(startMs),
      generatedAt: new Date(startMs + 10000),
      mediaSourceLabel: 'Browser Camera (Front)',
    });

    expect(doc.output().startsWith('%PDF-')).toBe(true);
    const text = extractPdfText(doc);
    expect(text).toContain('1. Classroom Overview & Session Summary');
    expect(text).toContain('2. Classroom Analytics & Session Trends');
    expect(text).toContain('3. Individual Student Reports & Chronological Timelines');
    expect(text).toContain('4. Gemini AI Pedagogical Insights');
    expect(text).toContain('Student Profile: Student 01');
    expect(text).toContain('Student Profile: Student 02');
    expect(text).toContain('Face Crop @ 10:00:00');
    expect(text).toContain('Image Not');
    expect(text).toContain('Available');
    expect(text).toContain('Student 02 exhibited persistent drowsiness cues');
    expect(text).toContain('Page 1 of');
  });

  it('2. Shows AI Insights Not Available when Gemini is unavailable/fallback and handles disabled face privacy setting', () => {
    const startMs = new Date('2026-12-02T10:00:00Z').getTime();
    const recorder = new ClassroomSessionRecorder('sess-priv', startMs);
    recorder.setFaceSnapshotsPermitted(false);

    const occluded = makeStudent({
      student_id: 'Student 01',
      face_detected: false,
      final_state: 'UNABLE TO DETERMINE',
      gaze_direction: 'Unable to Determine',
      head_pose: 'Unknown',
      posture: 'Upright',
      confidence_pct: 0,
      engagement_pct: 0,
      attention_pct: 0,
    });
    recorder.recordMetrics(makeMetrics([occluded]), startMs);
    const summary = recorder.getSessionSummary(makeMetrics([occluded]));

    const fallbackGemini: GeminiReportData = {
      available: false,
      source: 'Telemetry Fallback (Gemini API key not configured)',
      headline: 'Telemetry Summary',
      observations_summary: 'Fallback',
      pedagogical_recommendations: ['None'],
      limitations_and_uncertainty: 'Visual cues only.',
      fallback_guidance: {
        is_fallback: true,
        fallback_reason: 'Gemini API key not configured',
      },
    };

    const doc = buildPdfReportDocument({
      metrics: makeMetrics([occluded], { eci_score: 0, valid_face_count: 0, avg_attention: 0, avg_engagement: 0 }),
      timelineHistory: [],
      geminiReport: fallbackGemini,
      sessionSummary: summary,
      sessionId: 'sess-priv',
      sessionStartedAt: new Date(startMs),
      generatedAt: new Date(startMs + 5000),
    });

    const text = extractPdfText(doc);
    expect(text).toContain('AI Insights Not Available (Gemini API key not configured)');
    expect(text).toContain('Face Images');
    expect(text).toContain('Privacy Setting');
    expect(text).toContain('Insufficient Evidence');
    expect(text).toContain('N/A');
  });

  it('3. Handles empty classroom session cleanly without fabricated statistics', () => {
    const startMs = new Date('2026-12-02T10:00:00Z').getTime();
    const recorder = new ClassroomSessionRecorder('sess-empty', startMs);
    const emptyMetrics = makeMetrics([], {
      eci_score: 0,
      eci_status: 'No Face Detected',
      avg_attention: 0,
      avg_engagement: 0,
      avg_participation: 0,
      avg_confusion: 0,
    });
    const summary = recorder.getSessionSummary(emptyMetrics);

    const doc = buildPdfReportDocument({
      metrics: emptyMetrics,
      timelineHistory: [],
      geminiReport: null,
      sessionSummary: summary,
      sessionId: 'sess-empty',
      sessionStartedAt: new Date(startMs),
      generatedAt: new Date(startMs + 5000),
    });

    const text = extractPdfText(doc);
    expect(text).toContain('Zero students were detected during this classroom session');
    expect(text).toContain('AI Insights Not Available');
  });

  it('4. Continues large chronological observation timelines cleanly across multiple pages with repeated headers', () => {
    const startMs = new Date('2026-12-02T10:00:00Z').getTime();
    const recorder = new ClassroomSessionRecorder('sess-large', startMs, {
      observationIntervalMs: 1000,
    });

    for (let i = 0; i < 36; i++) {
      const s1 = makeStudent({
        student_id: 'Student 01',
        gaze_direction: i % 2 === 0 ? 'Looking at Board' : 'Looking Left',
        head_pose: i % 2 === 0 ? 'Forward' : 'Looking Left',
        final_state: i % 2 === 0 ? 'ATTENTIVE' : 'MODERATE',
      });
      const s2 = makeStudent({
        student_id: 'Student 02',
        gaze_direction: i % 3 === 0 ? 'Looking Down / Away' : 'Looking at Board',
        phone_detected: i % 3 === 0,
        final_state: i % 3 === 0 ? 'PHONE DISTRACTED' : 'ATTENTIVE',
      });
      recorder.recordMetrics(makeMetrics([s1, s2]), startMs + i * 2000);
    }

    const summary = recorder.getSessionSummary(makeMetrics([makeStudent({ student_id: 'Student 01' }), makeStudent({ student_id: 'Student 02' })]));
    const timeline: TimelinePoint[] = Array.from({ length: 12 }, (_, idx) => ({
      time: `10:0${Math.floor(idx / 6)}:${String((idx * 10) % 60).padStart(2, '0')}`,
      attention: 75 - idx,
      engagement: 72 - idx,
      confusion: 15 + idx,
    }));

    const doc = buildPdfReportDocument({
      metrics: makeMetrics([makeStudent({ student_id: 'Student 01' }), makeStudent({ student_id: 'Student 02' })]),
      timelineHistory: timeline,
      geminiReport: null,
      sessionSummary: summary,
      sessionId: 'sess-large',
      sessionStartedAt: new Date(startMs),
      generatedAt: new Date(startMs + 80000),
    });

    const pages = doc.getNumberOfPages();
    expect(pages).toBeGreaterThanOrEqual(3);
    const text = extractPdfText(doc);
    expect(text).toContain(`Page 1 of ${pages}`);
    expect(text).toContain(`Page ${pages} of ${pages}`);
    expect(text).toContain('Student Profile: Student 01');
    expect(text).toContain('Student Profile: Student 02');
  });

  it('5. Returns success/error metadata gracefully from downloadClassroomPdfReport', () => {
    const saveMock = vi.fn();
    const okRes = downloadClassroomPdfReport({
      metrics: makeMetrics([makeStudent()]),
      timelineHistory: [],
      geminiReport: null,
      sessionId: 'sess-save',
      sessionStartedAt: new Date('2026-12-02T10:00:00Z'),
      saveHandler: saveMock,
    });
    expect(okRes.success).toBe(true);
    expect(okRes.filename).toMatch(/^EduSense_Classroom_Report_.*\.pdf$/);
    expect(saveMock).toHaveBeenCalledTimes(1);

    const failRes = downloadClassroomPdfReport({
      metrics: makeMetrics([makeStudent()]),
      timelineHistory: [],
      geminiReport: null,
      sessionId: 'sess-fail',
      sessionStartedAt: new Date('2026-12-02T10:00:00Z'),
      saveHandler: () => {
        throw new Error('Disk write blocked');
      },
    });
    expect(failRes.success).toBe(false);
    expect(failRes.error).toContain('Disk write blocked');
  });

  it('6. Builds Overall Classroom PDF without individual student per-row timelines', () => {
    const startMs = new Date('2026-12-02T10:00:00Z').getTime();
    const recorder = new ClassroomSessionRecorder('sess-overall', startMs);
    const s1 = makeStudent({ student_id: 'Student 01', final_state: 'ATTENTIVE' });
    const s2 = makeStudent({ student_id: 'Student 02', final_state: 'CONFUSED', emotion: 'Confused' });
    recorder.recordMetrics(makeMetrics([s1, s2]), startMs);
    const summary = recorder.getSessionSummary(makeMetrics([s1, s2]));

    const input = {
      metrics: makeMetrics([s1, s2]),
      timelineHistory: [{ time: '10:00:00', attention: 71.5, engagement: 69.8, confusion: 24.3 }],
      geminiReport: null,
      sessionSummary: summary,
      sessionId: 'sess-overall',
      sessionStartedAt: new Date(startMs),
      generatedAt: new Date(startMs + 5000),
    };

    const doc = buildOverallClassroomPdfDocument(input);
    const text = extractPdfText(doc);
    expect(text).toContain('EduSense Overall Classroom Observation Report');
    expect(text).toContain('Student-Wise Session Summary Table');
    expect(text).toContain('Student 01');
    expect(text).toContain('Student 02');
    expect(text).not.toContain('Student Profile: Student 01');

    const saveMock = vi.fn();
    const res = downloadOverallReport({ ...input, saveHandler: saveMock });
    expect(res.success).toBe(true);
    expect(res.filename).toMatch(/^EduSense_Overall_Report_.*\.pdf$/);
    expect(saveMock).toHaveBeenCalledTimes(1);
  });

  it('7. Builds Individual Student PDF strictly isolated to the chosen tracking ID', () => {
    const startMs = new Date('2026-12-02T10:00:00Z').getTime();
    const recorder = new ClassroomSessionRecorder('sess-indiv', startMs);
    const s1 = makeStudent({ student_id: 'Student 01', gaze_direction: 'Looking at Board', final_state: 'ATTENTIVE' });
    const s2 = makeStudent({ student_id: 'Student 02', gaze_direction: 'Looking Down / Away', phone_detected: true, final_state: 'PHONE DISTRACTED' });
    recorder.recordMetrics(makeMetrics([s1, s2]), startMs);
    const summary = recorder.getSessionSummary(makeMetrics([s1, s2]));
    summary.students[0].faceSnapshot = {
      dataUrl: TINY_JPEG_DATA_URL,
      quality: 0.9,
      confidencePct: 92,
      capturedAtMs: startMs,
      capturedAtLabel: '10:00:00',
      width: 64,
      height: 64,
    };

    const input = {
      metrics: makeMetrics([s1, s2]),
      timelineHistory: [],
      geminiReport: null,
      sessionSummary: summary,
      sessionId: 'sess-indiv',
      sessionStartedAt: new Date(startMs),
      generatedAt: new Date(startMs + 5000),
    };

    const doc = buildIndividualStudentPdfDocument(input, 'Student 01');
    const text = extractPdfText(doc);
    expect(text).toContain('Individual Report (Student 01)');
    expect(text).toContain('Student Profile: Student 01');
    expect(text).not.toContain('Student Profile: Student 02');
    expect(text).not.toContain('PHONE DISTRACTED');

    const saveMock = vi.fn();
    const res = downloadIndividualStudentReport({ ...input, saveHandler: saveMock }, 'Student 01');
    expect(res.success).toBe(true);
    expect(res.filename).toMatch(/^EduSense_Student_01_Report_.*\.pdf$/);
  });

  it('8. Builds All Students Bundle PDF separating each student without mixing images or timestamps', () => {
    const startMs = new Date('2026-12-02T10:00:00Z').getTime();
    const recorder = new ClassroomSessionRecorder('sess-all', startMs);
    const s1 = makeStudent({ student_id: 'Student 01', gaze_direction: 'Looking at Board', final_state: 'ATTENTIVE' });
    const s2 = makeStudent({ student_id: 'Student 02', gaze_direction: 'Looking Right', final_state: 'DROWSY', is_drowsy: true });
    recorder.recordMetrics(makeMetrics([s1]), startMs);
    recorder.recordMetrics(makeMetrics([s2]), startMs + 9000);
    const summary = recorder.getSessionSummary(makeMetrics([s2]));
    summary.students[0].faceSnapshot = {
      dataUrl: TINY_JPEG_DATA_URL,
      quality: 0.9,
      confidencePct: 90,
      capturedAtMs: startMs,
      capturedAtLabel: '10:00:00',
      width: 64,
      height: 64,
    };

    const input = {
      metrics: makeMetrics([s2]),
      timelineHistory: [],
      geminiReport: null,
      sessionSummary: summary,
      sessionId: 'sess-all',
      sessionStartedAt: new Date(startMs),
      generatedAt: new Date(startMs + 12000),
    };

    const doc = buildAllStudentsPdfDocument(input);
    const text = extractPdfText(doc);
    expect(text).toContain('EduSense Individual Student Reports Bundle');
    expect(text).toContain('Student Profile: Student 01');
    expect(text).toContain('Student Profile: Student 02');
    expect(text).toContain('Face Crop @ 10:00:00');
    expect(text).toContain('Image Not');
    expect(text).toContain('Available');

    const saveMock = vi.fn();
    const res = downloadAllStudentsReport({ ...input, saveHandler: saveMock });
    expect(res.success).toBe(true);
    expect(res.filename).toMatch(/^EduSense_All_Students_Report_.*\.pdf$/);
  });
});
