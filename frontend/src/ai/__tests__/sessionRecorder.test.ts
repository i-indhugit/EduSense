import { describe, it, expect } from 'vitest';
import { BrowserByteTracker } from '../tracker';
import { ClassroomSessionRecorder, formatDuration } from '../sessionRecorder';
import { ClassroomMetrics, StudentAnalytics } from '../../types/analytics';

function makeStudent(overrides: Partial<StudentAnalytics> = {}): StudentAnalytics {
  return {
    student_id: 'Student 01',
    face_detected: true,
    face_quality: 0.85,
    confidence_pct: 91.0,
    attention_pct: 82.0,
    engagement_pct: 79.0,
    participation_pct: 60.0,
    confusion_index: 12.0,
    confusion_level: 'Low',
    esi_score: 80.0,
    status: 'ATTENTIVE',
    final_state: 'ATTENTIVE',
    gaze_direction: 'Looking at Board',
    head_pose: 'Forward',
    posture: 'Upright',
    emotion: 'Neutral',
    is_drowsy: false,
    is_yawning: false,
    ear_value: 0.29,
    perclos_pct: 3.0,
    hand_raised: false,
    phone_detected: false,
    bbox: [100, 80, 180, 170],
    ...overrides,
  };
}

function makeMetrics(students: StudentAnalytics[]): ClassroomMetrics {
  return {
    eci_score: students.length ? 78 : 0,
    eci_status: students.length ? 'High Engagement' : 'No Face Detected',
    avg_attention: students.length ? 80 : 0,
    avg_engagement: students.length ? 78 : 0,
    avg_participation: students.length ? 60 : 0,
    avg_confusion: students.length ? 12 : 0,
    drowsy_count: students.filter((s) => s.is_drowsy).length,
    hand_raise_count: students.filter((s) => s.hand_raised).length,
    phone_distraction_count: students.filter((s) => Boolean(s.phone_detected)).length,
    live_detected_persons: students.length,
    valid_face_count: students.filter((s) => Boolean(s.face_detected)).length,
    active_tracks: students.length,
    students,
  };
}

describe('ClassroomSessionRecorder & Monotonic Tracker', () => {
  it('1. Preserves historical records even when a track expires from active ByteTracker and handles return cleanly', () => {
    const tracker = new BrowserByteTracker(2, 0.25, 1);
    const recorder = new ClassroomSessionRecorder('sess-expire', 1000);
    const p1 = { x1: 50, y1: 60, x2: 180, y2: 380 };
    const f1 = { x1: 85, y1: 80, x2: 145, y2: 150 };
    const p2 = { x1: 350, y1: 60, x2: 480, y2: 380 };
    const f2 = { x1: 385, y1: 80, x2: 445, y2: 150 };

    const t1 = tracker.update([
      { personBox: p1, faceBox: f1, confidence: 0.9, faceConfidence: 0.88, qualityScore: 0.85 },
      { personBox: p2, faceBox: f2, confidence: 0.9, faceConfidence: 0.88, qualityScore: 0.85 },
    ]);
    expect(t1.map((t) => t.studentId)).toEqual(['Student 01', 'Student 02']);
    recorder.recordMetrics(
      makeMetrics([makeStudent({ student_id: 'Student 01' }), makeStudent({ student_id: 'Student 02' })]),
      1000
    );

    // Expire Student 02 after > 2 missing frames
    tracker.update([{ personBox: p1, faceBox: f1, confidence: 0.9, faceConfidence: 0.88, qualityScore: 0.85 }]);
    tracker.update([{ personBox: p1, faceBox: f1, confidence: 0.9, faceConfidence: 0.88, qualityScore: 0.85 }]);
    const afterExpire = tracker.update([
      { personBox: p1, faceBox: f1, confidence: 0.9, faceConfidence: 0.88, qualityScore: 0.85 },
    ]);
    expect(afterExpire.map((t) => t.studentId)).toEqual(['Student 01']);
    recorder.recordMetrics(makeMetrics([makeStudent({ student_id: 'Student 01' })]), 8000);

    // SessionRecorder keeps Student 02's recorded history even after track expires from active view!
    const summary = recorder.getSessionSummary(makeMetrics([makeStudent({ student_id: 'Student 01' })]));
    expect(summary.totalUniqueStudents).toBe(2);
    expect(summary.activeStudentCount).toBe(1);
    expect(summary.students.map((s) => s.studentId)).toEqual(['Student 01', 'Student 02']);
  });

  it('2. Isolates multiple students, merges repeated identical observations, and splits on change or disappearance gap', () => {
    const start = new Date('2026-12-02T10:00:00Z').getTime();
    const recorder = new ClassroomSessionRecorder('sess-1', start, {
      observationIntervalMs: 5000,
      disappearGapMs: 12000,
    });

    const s1 = makeStudent({ student_id: 'Student 01', gaze_direction: 'Looking at Board' });
    const s2 = makeStudent({ student_id: 'Student 02', gaze_direction: 'Looking Down / Away', phone_detected: true, final_state: 'PHONE DISTRACTED' });

    // t = 0s
    recorder.recordMetrics(makeMetrics([s1, s2]), start);
    // t = 6s identical observation -> merges into interval [0s - 6s]
    recorder.recordMetrics(makeMetrics([s1, s2]), start + 6000);
    // t = 9s Student 01 looks down -> new timeline entry for Student 01, Student 02 unchanged
    const s1Down = makeStudent({ student_id: 'Student 01', gaze_direction: 'Looking Down / Away', head_pose: 'Looking Down', final_state: 'MODERATE' });
    recorder.recordMetrics(makeMetrics([s1Down, s2]), start + 9000);

    // t = 25s Student 01 returns after >12s gap -> creates new entry instead of merging across gap
    recorder.recordMetrics(makeMetrics([s1Down]), start + 25000);

    const summary = recorder.getSessionSummary(makeMetrics([s1Down]));
    expect(summary.totalUniqueStudents).toBe(2);
    expect(summary.activeStudentCount).toBe(1);

    const rec1 = summary.students.find((r) => r.studentId === 'Student 01')!;
    const rec2 = summary.students.find((r) => r.studentId === 'Student 02')!;

    expect(rec1.timeline).toHaveLength(3);
    expect(rec1.timeline[0].observationCount).toBe(2);
    expect(rec1.timeline[1].gaze).toBe('Looking Down / Away');
    expect(rec1.timeline[2].startTimestampMs).toBe(start + 25000);

    // Student 02 never mixed with Student 01's observations; identical observations merged into 1 clean interval
    expect(rec2.timeline).toHaveLength(1);
    expect(rec2.timeline[0].observationCount).toBe(2);
    expect(rec2.timeline.every((e) => e.engagementState === 'PHONE DISTRACTED')).toBe(true);
    expect(formatDuration(rec1.lastSeenMs - rec1.firstSeenMs)).toBe('25s');
  });

  it('3. Records Insufficient Evidence entries without fabricating metrics and enforces selective snapshot consent', () => {
    const start = Date.now();
    const recorder = new ClassroomSessionRecorder('sess-privacy', start);

    const occluded = makeStudent({
      student_id: 'Student 01',
      face_detected: false,
      face_quality: 0,
      confidence_pct: 0,
      final_state: 'UNABLE TO DETERMINE',
      gaze_direction: 'Unable to Determine',
      head_pose: 'Unknown',
      bbox: [],
    });

    expect(recorder.needsFaceSnapshot(occluded)).toBe(false);
    recorder.recordMetrics(makeMetrics([occluded]), start);

    const summary = recorder.getSessionSummary(makeMetrics([occluded]));
    expect(summary.insufficientObservationsRecorded).toBe(1);
    expect(summary.students[0].timeline[0].status).toBe('Insufficient Evidence');
    expect(summary.students[0].timeline[0].confidencePct).toBeNull();
    expect(summary.students[0].timeline[0].engagementPct).toBeNull();

    // Verify selective capture eligibility threshold for valid face
    const lowQualFace = makeStudent({ face_quality: 0.30, confidence_pct: 30 });
    const goodFace = makeStudent({ face_quality: 0.85, confidence_pct: 90 });
    expect(recorder.needsFaceSnapshot(lowQualFace)).toBe(false);
    expect(recorder.needsFaceSnapshot(goodFace)).toBe(true);

    // Privacy off -> immediately blocks snapshot eligibility & clears any snapshots
    recorder.setFaceSnapshotsPermitted(false);
    expect(recorder.needsFaceSnapshot(goodFace)).toBe(false);
    expect(recorder.getSessionSummary(makeMetrics([goodFace])).faceSnapshotsPermitted).toBe(false);
  });
});
