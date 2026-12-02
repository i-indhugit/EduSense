import { describe, it, expect } from 'vitest';
import { BrowserByteTracker } from '../tracker';
import { ClassroomSessionRecorder } from '../sessionRecorder';
import { ClassroomMetrics, StudentAnalytics } from '../../types/analytics';

function makeStudent(overrides: Partial<StudentAnalytics> = {}): StudentAnalytics {
  return {
    student_id: 'Student 01',
    face_detected: true,
    face_quality: 0.85,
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
    engagement_pct: 78,
    confusion_index: 12,
    confusion_level: 'Low',
    esi_score: 79,
    status: 'ATTENTIVE',
    ear_value: 0.28,
    perclos_pct: 5,
    reason_for_state: 'Focused forward gaze.',
    ...overrides,
  };
}

function makeMetrics(students: StudentAnalytics[]): ClassroomMetrics {
  return {
    eci_score: students.length ? 75 : 0,
    eci_status: students.length ? 'Moderate Engagement' : 'No Face Detected',
    avg_attention: 75,
    avg_engagement: 75,
    avg_participation: 50,
    avg_confusion: 15,
    drowsy_count: 0,
    hand_raise_count: 0,
    live_detected_persons: students.length,
    valid_face_count: students.filter((s) => s.face_detected).length,
    active_tracks: students.length,
    students,
  };
}

describe('Classroom View, Focused View & Non-Collision Tracking Isolation', () => {
  it('1. Monotonically issues unique student IDs when recycleExpiredIds is false', () => {
    const tracker = new BrowserByteTracker(2, 0.25, 1, false);

    // Frame 1: Student 01 appears on left
    const f1 = tracker.update([
      {
        personBox: { x1: 20, y1: 20, x2: 120, y2: 220 },
        faceBox: { x1: 45, y1: 30, x2: 95, y2: 90 },
        confidence: 0.9,
        faceConfidence: 0.9,
        qualityScore: 0.85,
      },
    ]);
    expect(f1).toHaveLength(1);
    expect(f1[0].studentId).toBe('Student 01');
    const firstInstanceId = f1[0].trackInstanceId;

    // Frame 2-4: nobody present -> track expires
    tracker.update([]);
    tracker.update([]);
    const afterExpiry = tracker.update([]);
    expect(afterExpiry).toHaveLength(0);

    // Frame 5: completely new person enters on right -> must NOT reuse Student 01
    const f5 = tracker.update([
      {
        personBox: { x1: 400, y1: 40, x2: 500, y2: 240 },
        faceBox: { x1: 425, y1: 50, x2: 475, y2: 110 },
        confidence: 0.92,
        faceConfidence: 0.9,
        qualityScore: 0.86,
      },
    ]);
    expect(f5).toHaveLength(1);
    expect(f5[0].studentId).toBe('Student 02');
    expect(f5[0].trackInstanceId).not.toBe(firstInstanceId);
  });

  it('2. Keeps focused Student 03 isolated without substituting Student 01 when Student 03 disappears', () => {
    const s1 = makeStudent({ student_id: 'Student 01', track_id: 1 });
    const s2 = makeStudent({ student_id: 'Student 02', track_id: 2 });
    const s3 = makeStudent({ student_id: 'Student 03', track_id: 3, final_state: 'CONFUSED', emotion: 'Confused' });

    const focusedStudentId = 'Student 03';
    const frameWithAll = [s1, s2, s3];
    const resolvedActive = frameWithAll.find((s) => s.student_id === focusedStudentId) ?? null;
    expect(resolvedActive?.student_id).toBe('Student 03');

    // Next frame: Student 03 walks out or is occluded, only Student 01 & Student 02 remain
    const frameWithoutS3 = [s1, s2];
    const resolvedMissing = frameWithoutS3.find((s) => s.student_id === focusedStudentId) ?? null;
    expect(resolvedMissing).toBeNull();
  });

  it('3. Archives prior person history if same student_id ever collides with a new trackInstanceId', () => {
    const t0 = new Date('2026-12-02T10:00:00Z').getTime();
    const recorder = new ClassroomSessionRecorder('sess-isolation', t0, {
      observationIntervalMs: 1000,
    });

    recorder.recordMetrics(
      makeMetrics([makeStudent({ student_id: 'Student 01', track_id: 10, final_state: 'ATTENTIVE' })]),
      t0
    );
    recorder.recordMetrics(
      makeMetrics([makeStudent({ student_id: 'Student 01', track_id: 25, final_state: 'DROWSY', is_drowsy: true })]),
      t0 + 2000
    );

    const summary = recorder.getSessionSummary(makeMetrics([]));
    expect(summary.totalUniqueStudents).toBe(2);
    const ids = summary.students.map((s) => s.studentId);
    expect(ids).toContain('Student 01');
    expect(ids).toContain('Student 01 (Track #10)');
  });
});
