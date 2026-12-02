import { describe, it, expect, vi } from 'vitest';
import { jsPDF } from 'jspdf';
import { buildPdfReportDocument, downloadClassroomPdfReport } from '../pdfReportGenerator';
import { ClassroomMetrics, StudentAnalytics, TimelinePoint } from '../../types/analytics';
import { GeminiReportData } from '../../components/GeminiInsightsPanel';

function extractPdfText(doc: jsPDF): string {
  const internal = (doc as unknown as { internal: { pages: string[][] } }).internal;
  return internal.pages
    .slice(1)
    .map((p) => (Array.isArray(p) ? p.join('\n') : String(p)))
    .join('\n');
}

function makeStudent(overrides: Partial<StudentAnalytics> = {}): StudentAnalytics {
  return {
    student_id: 'Student 01',
    face_detected: true,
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
    recommendations: [
      {
        id: 'rec-1',
        timestamp: '2026-12-02T14:30:00Z',
        type: 'DROWSINESS',
        severity: 'HIGH',
        title: 'Observable Drowsiness Detected',
        message: '1 student(s) showing sustained eye-closure cues.',
        action: 'Consider an active learning prompt.',
      },
    ],
    ...overrides,
  };
}

describe('EduSense PDF Report Generator', () => {
  it('generates valid multi-section PDF with exact classroom & student data', () => {
    const students = [
      makeStudent({ student_id: 'Student 01', final_state: 'ATTENTIVE', hand_raised: true }),
      makeStudent({
        student_id: 'Student 02',
        final_state: 'DROWSY',
        is_drowsy: true,
        ear_value: 0.165,
        perclos_pct: 42.0,
        attention_pct: 22.0,
        engagement_pct: 25.0,
        gaze_direction: 'Looking Down / Away',
        gaze_vector: 'Down',
        head_pose: 'Looking Down',
        pitch_deg: 18.4,
        yaw_deg: 4.1,
        posture: 'Slouching',
        emotion: 'Sleepy',
        reason_for_state: 'Sustained eye closure and downward head pitch.',
      }),
      makeStudent({
        student_id: 'Student 03',
        final_state: 'PHONE DISTRACTED',
        phone_detected: true,
        screen_glow_detected: true,
        attention_pct: 19.0,
        engagement_pct: 21.0,
        gaze_direction: 'Looking Down / Away',
        posture: 'Leaning',
        reason_for_state: 'Phone screen light reflection with downward gaze.',
      }),
    ];

    const timeline: TimelinePoint[] = [
      { time: '14:20:00', attention: 78, engagement: 74, confusion: 18 },
      { time: '14:20:10', attention: 71.5, engagement: 69.8, confusion: 24.3 },
    ];

    const geminiReport: GeminiReportData = {
      available: true,
      source: 'Google Gemini (gemini-2.5-flash)',
      headline: 'Moderate Engagement with Device Distraction',
      observations_summary: '2 of 3 students show reduced engagement cues; 1 phone distraction and 1 drowsy cue observed.',
      pedagogical_recommendations: ['Run a brief comprehension poll.', 'Use proximity check near Student 03.'],
      limitations_and_uncertainty: 'Visual cues do not measure cognitive comprehension directly.',
      answer_to_query: 'Engage the class with an interactive pair question.',
    };

    const doc = buildPdfReportDocument({
      metrics: makeMetrics(students),
      timelineHistory: timeline,
      geminiReport,
      sessionId: 'session-test-001',
      sessionStartedAt: new Date('2026-12-02T14:15:00Z'),
      generatedAt: new Date('2026-12-02T14:25:00Z'),
      mediaSourceLabel: 'Browser Camera (Front)',
    });

    const output = doc.output();
    expect(output.startsWith('%PDF-')).toBe(true);

    const text = extractPdfText(doc);
    expect(text).toContain('EduSense Classroom Engagement & Observation Report');
    expect(text).toContain('session-test-001');
    expect(text).toContain('74.2');
    expect(text).toContain('71.5%');
    expect(text).toContain('69.8%');
    expect(text).toContain('Student 01');
    expect(text).toContain('Student 02');
    expect(text).toContain('Student 03');
    expect(text).toContain('Screen Glow');
    expect(text).toContain('0.165');
    expect(text).toContain('42.0%');
    expect(text).toContain('Moderate Engagement with Device Distraction');
    expect(text).toContain('Page 1 of');
    expect(text).toContain('not definitive psychological attention measurements');
  });

  it('displays Insufficient Evidence and Not Available when student face or observations are unavailable', () => {
    const partialStudent = makeStudent({
      student_id: 'Student 04',
      face_detected: false,
      final_state: 'UNABLE TO DETERMINE',
      status: 'Unavailable',
      attention_pct: 0,
      engagement_pct: 0,
      gaze_direction: 'Unable to Determine',
      head_pose: 'Unknown',
      pitch_deg: null,
      yaw_deg: null,
      roll_deg: null,
      emotion: 'Unable to Determine',
      posture: 'Upright',
      pose_visible: true,
      ear_value: 0,
      perclos_pct: 0,
      confidence_pct: 0,
      reason_for_state: 'Facial region occluded or turned away.',
    });

    const doc = buildPdfReportDocument({
      metrics: makeMetrics([partialStudent], {
        eci_score: 0,
        eci_status: 'No Face Detected',
        avg_attention: 0,
        avg_engagement: 0,
        avg_confusion: 0,
        valid_face_count: 0,
      }),
      timelineHistory: [],
      geminiReport: null,
      sessionId: 'session-partial-002',
      sessionStartedAt: new Date('2026-12-02T14:00:00Z'),
      generatedAt: new Date('2026-12-02T14:05:00Z'),
    });

    const text = extractPdfText(doc);
    expect(text).toContain('Student 04');
    expect(text).toContain('Insufficient Evidence');
    expect(text).toContain('Not Available');
    expect(text).toContain('Upright');
    expect(text).toContain('AI-Generated Summary: Not Available');
  });

  it('handles zero detected students cleanly without fabricated statistics', () => {
    const doc = buildPdfReportDocument({
      metrics: makeMetrics([], {
        eci_score: 0,
        eci_status: 'No Face Detected',
        avg_attention: 0,
        avg_engagement: 0,
        avg_participation: 0,
        avg_confusion: 0,
        drowsy_count: 0,
        hand_raise_count: 0,
        phone_distraction_count: 0,
        live_detected_persons: 0,
        valid_face_count: 0,
        active_tracks: 0,
        recommendations: [],
      }),
      timelineHistory: [],
      geminiReport: null,
      sessionId: 'session-empty-003',
      sessionStartedAt: new Date('2026-12-02T14:00:00Z'),
      generatedAt: new Date('2026-12-02T14:01:00Z'),
    });

    expect(doc.output().startsWith('%PDF-')).toBe(true);
    const text = extractPdfText(doc);
    expect(text).toContain('Zero students are currently detected');
    expect(text).toContain('Not Available');
    expect(text).toContain('recorded 0 active student tracks');
  });

  it('paginates cleanly across multiple pages with running header and page numbers when many students are tracked', () => {
    const manyStudents = Array.from({ length: 16 }, (_, idx) =>
      makeStudent({
        student_id: `Student ${String(idx + 1).padStart(2, '0')}`,
        attention_pct: 70 + (idx % 20),
        engagement_pct: 68 + (idx % 20),
      })
    );

    const doc = buildPdfReportDocument({
      metrics: makeMetrics(manyStudents),
      timelineHistory: [
        { time: '14:00:00', attention: 75, engagement: 72, confusion: 15 },
        { time: '14:01:00', attention: 79, engagement: 76, confusion: 14 },
        { time: '14:02:00', attention: 77, engagement: 74, confusion: 16 },
      ],
      geminiReport: null,
      sessionId: 'session-multi-004',
      sessionStartedAt: new Date('2026-12-02T14:00:00Z'),
      generatedAt: new Date('2026-12-02T14:03:00Z'),
    });

    const pages = doc.getNumberOfPages();
    expect(pages).toBeGreaterThanOrEqual(2);
    const text = extractPdfText(doc);
    expect(text).toContain(`Page 1 of ${pages}`);
    expect(text).toContain(`Page ${pages} of ${pages}`);
    expect(text).toContain('Student 16');
  });

  it('returns success/error metadata gracefully from downloadClassroomPdfReport', () => {
    const saveMock = vi.fn();

    const okRes = downloadClassroomPdfReport({
      metrics: makeMetrics([makeStudent()]),
      timelineHistory: [],
      geminiReport: null,
      sessionId: 'session-save-005',
      sessionStartedAt: new Date('2026-12-02T14:00:00Z'),
      generatedAt: new Date('2026-12-02T14:05:00Z'),
      saveHandler: saveMock,
    });
    expect(okRes.success).toBe(true);
    expect(okRes.filename).toMatch(/^EduSense_Classroom_Report_.*\.pdf$/);
    expect(okRes.pageCount).toBeGreaterThanOrEqual(1);
    expect(saveMock).toHaveBeenCalledTimes(1);

    const failRes = downloadClassroomPdfReport({
      metrics: makeMetrics([makeStudent()]),
      timelineHistory: [],
      geminiReport: null,
      sessionId: 'session-save-006',
      sessionStartedAt: new Date('2026-12-02T14:00:00Z'),
      saveHandler: () => {
        throw new Error('Disk write blocked');
      },
    });
    expect(failRes.success).toBe(false);
    expect(failRes.error).toContain('Disk write blocked');
  });
});
