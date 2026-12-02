import {
  ClassroomMetrics,
  ClassroomSessionSummary,
  StudentAnalytics,
  StudentFaceSnapshot,
  StudentSessionRecord,
  StudentTimelineEntry,
  TimelinePoint,
} from '../types/analytics';

export interface SessionRecorderConfig {
  observationIntervalMs?: number;
  disappearGapMs?: number;
  maxTimelineEntriesPerStudent?: number;
  maxStudents?: number;
  maxClassroomTimelinePoints?: number;
  minFaceQualityForSnapshot?: number;
  minConfidenceForSnapshot?: number;
}

export function formatClockTime(ms: number): string {
  try {
    return new Date(ms).toLocaleTimeString([], {
      hour12: false,
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
  } catch {
    return new Date(ms).toISOString().slice(11, 19);
  }
}

export function formatDuration(ms: number): string {
  const totalSec = Math.max(0, Math.round(ms / 1000));
  const hrs = Math.floor(totalSec / 3600);
  const mins = Math.floor((totalSec % 3600) / 60);
  const secs = totalSec % 60;
  if (hrs > 0) return `${hrs}h ${mins}m ${secs}s`;
  if (mins > 0) return `${mins}m ${secs}s`;
  return `${secs}s`;
}

export function formatTimelineTimestamp(entry: StudentTimelineEntry): string {
  if (entry.endTimeLabel && entry.endTimeLabel !== entry.startTimeLabel) {
    return `${entry.startTimeLabel} - ${entry.endTimeLabel}`;
  }
  return entry.startTimeLabel;
}

function isValidObservation(s: StudentAnalytics): boolean {
  return Boolean(s.face_detected) && s.final_state !== 'UNABLE TO DETERMINE';
}

function normalizeGaze(s: StudentAnalytics, valid: boolean): string {
  if (!valid || !s.gaze_direction || s.gaze_direction === 'Unable to Determine') {
    return 'Not Available';
  }
  return s.gaze_direction;
}

function normalizeHeadPose(s: StudentAnalytics, valid: boolean): string {
  if (!valid || !s.head_pose || s.head_pose === 'Unknown') {
    return 'Not Available';
  }
  return s.head_pose;
}

function normalizePosture(s: StudentAnalytics): string {
  if (!s.posture || s.posture === 'Unknown') {
    return 'Not Available';
  }
  return s.posture;
}

function normalizeEyeClosure(s: StudentAnalytics, valid: boolean): string {
  if (!valid) return 'Not Available';
  if (s.is_drowsy) return 'Drowsy (Closed/Droop)';
  if (s.ear_value != null && s.ear_value > 0 && s.ear_value < 0.23) return 'Drooping Eyelids';
  return 'Alert (Eyes Open)';
}

function entrySignature(entry: Omit<StudentTimelineEntry, 'startTimestampMs' | 'endTimestampMs' | 'startTimeLabel' | 'endTimeLabel' | 'observationCount' | 'engagementPct' | 'attentionPct' | 'confidencePct'>): string {
  return [
    entry.status,
    entry.engagementState,
    entry.gaze,
    entry.headPose,
    entry.posture,
    entry.eyeClosure,
    entry.phoneDetected ? 'P1' : 'P0',
    entry.handRaised ? 'H1' : 'H0',
  ].join('|');
}

export class ClassroomSessionRecorder {
  private sessionId: string;
  private sessionStartMs: number;
  private sessionEndMs: number;
  private students: Map<string, StudentSessionRecord> = new Map();
  private lastSignatures: Map<string, string> = new Map();
  private classroomTimeline: TimelinePoint[] = [];
  private lastClassroomSampleMs = 0;
  private faceSnapshotsPermitted = true;
  private cropCanvas: HTMLCanvasElement | null = null;
  private fallbackFrameCanvas: HTMLCanvasElement | null = null;

  private readonly observationIntervalMs: number;
  private readonly disappearGapMs: number;
  private readonly maxTimelineEntriesPerStudent: number;
  private readonly maxStudents: number;
  private readonly maxClassroomTimelinePoints: number;
  private readonly minFaceQualityForSnapshot: number;
  private readonly minConfidenceForSnapshot: number;

  constructor(
    sessionId = `session-${Date.now()}`,
    nowMs = Date.now(),
    config: SessionRecorderConfig = {}
  ) {
    this.sessionId = sessionId;
    this.sessionStartMs = nowMs;
    this.sessionEndMs = nowMs;
    this.observationIntervalMs = config.observationIntervalMs ?? 5000;
    this.disappearGapMs = config.disappearGapMs ?? 12000;
    this.maxTimelineEntriesPerStudent = config.maxTimelineEntriesPerStudent ?? 150;
    this.maxStudents = config.maxStudents ?? 100;
    this.maxClassroomTimelinePoints = config.maxClassroomTimelinePoints ?? 180;
    this.minFaceQualityForSnapshot = config.minFaceQualityForSnapshot ?? 0.40;
    this.minConfidenceForSnapshot = config.minConfidenceForSnapshot ?? 40;
  }

  public getSessionId(): string {
    return this.sessionId;
  }

  public getFaceSnapshotsPermitted(): boolean {
    return this.faceSnapshotsPermitted;
  }

  public setFaceSnapshotsPermitted(permitted: boolean): void {
    this.faceSnapshotsPermitted = permitted;
    if (!permitted) {
      this.clearAllFaceSnapshots();
    }
  }

  public clearAllFaceSnapshots(): void {
    for (const rec of this.students.values()) {
      rec.faceSnapshot = null;
    }
  }

  public reset(newSessionId = `session-${Date.now()}`, nowMs = Date.now()): void {
    this.sessionId = newSessionId;
    this.sessionStartMs = nowMs;
    this.sessionEndMs = nowMs;
    this.students.clear();
    this.lastSignatures.clear();
    this.classroomTimeline = [];
    this.lastClassroomSampleMs = 0;
  }

  public needsFaceSnapshot(student: StudentAnalytics): boolean {
    if (!this.faceSnapshotsPermitted) return false;
    if (!isValidObservation(student)) return false;
    if (!student.bbox || student.bbox.length !== 4) return false;

    const quality = student.face_quality ?? 0;
    const conf = student.confidence_pct ?? 0;
    if (quality < this.minFaceQualityForSnapshot || conf < this.minConfidenceForSnapshot) {
      return false;
    }

    const [x1, y1, x2, y2] = student.bbox;
    if (x2 - x1 < 16 || y2 - y1 < 16) return false;

    const existing = this.students.get(student.student_id)?.faceSnapshot;
    if (!existing) return true;
    // Allow at most one significant quality upgrade if initial snapshot was borderline
    if (existing.quality < 0.72 && quality >= existing.quality + 0.15) {
      return true;
    }
    return false;
  }

  private checkCropHasVisiblePixels(ctx: CanvasRenderingContext2D, w: number, h: number): boolean {
    try {
      const data = ctx.getImageData(0, 0, w, h).data;
      if (!data || data.length === 0) return false;
      let sumLum = 0;
      let sumAlpha = 0;
      let count = 0;
      for (let i = 0; i < data.length; i += 16) {
        const lum = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
        sumLum += lum;
        sumAlpha += data[i + 3];
        count += 1;
      }
      if (count === 0) return false;
      return sumAlpha / count > 10 && sumLum / count >= 12;
    } catch {
      return true;
    }
  }

  public captureFaceSnapshotIfEligible(
    source: HTMLVideoElement | HTMLCanvasElement | HTMLImageElement,
    student: StudentAnalytics,
    imgW: number,
    imgH: number,
    nowMs = Date.now()
  ): void {
    if (!this.needsFaceSnapshot(student) || !student.bbox || student.bbox.length !== 4) return;
    if (typeof document === 'undefined' || imgW <= 0 || imgH <= 0) return;

    try {
      const [rx1, ry1, rx2, ry2] = student.bbox;
      const bw = Math.max(1, rx2 - rx1);
      const bh = Math.max(1, ry2 - ry1);
      // Small tight padding around face only (never full body)
      const padX = bw * 0.14;
      const padY = bh * 0.16;
      const sx = Math.max(0, Math.floor(rx1 - padX));
      const sy = Math.max(0, Math.floor(ry1 - padY));
      const ex = Math.min(imgW, Math.ceil(rx2 + padX));
      const ey = Math.min(imgH, Math.ceil(ry2 + padY));
      const sw = ex - sx;
      const sh = ey - sy;
      if (sw < 16 || sh < 16) return;

      // Preserve aspect ratio, cap thumbnail dimension at 128px without upscaling
      const maxDim = 128;
      const scale = Math.min(1, maxDim / Math.max(sw, sh));
      const tw = Math.max(24, Math.round(sw * scale));
      const th = Math.max(24, Math.round(sh * scale));

      if (!this.cropCanvas) {
        this.cropCanvas = document.createElement('canvas');
      }
      this.cropCanvas.width = tw;
      this.cropCanvas.height = th;
      const ctx = this.cropCanvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) return;

      ctx.clearRect(0, 0, tw, th);
      ctx.drawImage(source as CanvasImageSource, sx, sy, sw, sh, 0, 0, tw, th);

      // Fallback for GPU-backed HTMLVideoElement sub-rect draw quirks or black warmup frames:
      // draw full video frame to a scratch 2D canvas, then crop from it.
      if (!this.checkCropHasVisiblePixels(ctx, tw, th)) {
        if (!this.fallbackFrameCanvas) {
          this.fallbackFrameCanvas = document.createElement('canvas');
        }
        this.fallbackFrameCanvas.width = imgW;
        this.fallbackFrameCanvas.height = imgH;
        const fctx = this.fallbackFrameCanvas.getContext('2d', { willReadFrequently: true });
        if (fctx) {
          fctx.clearRect(0, 0, imgW, imgH);
          fctx.drawImage(source as CanvasImageSource, 0, 0, imgW, imgH);
          ctx.clearRect(0, 0, tw, th);
          ctx.drawImage(this.fallbackFrameCanvas, sx, sy, sw, sh, 0, 0, tw, th);
        }
      }

      if (!this.checkCropHasVisiblePixels(ctx, tw, th)) {
        // Still dark/blank warmup frame -> wait for next properly illuminated frame
        return;
      }

      const dataUrl = this.cropCanvas.toDataURL('image/jpeg', 0.85);
      if (!dataUrl || !dataUrl.startsWith('data:image/')) return;

      const rec = this.students.get(student.student_id);
      if (rec) {
        rec.faceSnapshot = {
          dataUrl,
          quality: Number((student.face_quality ?? 0).toFixed(2)),
          confidencePct: Number((student.confidence_pct ?? 0).toFixed(1)),
          capturedAtMs: nowMs,
          capturedAtLabel: formatClockTime(nowMs),
          width: tw,
          height: th,
        };
      }
    } catch {
      // Ignore canvas security/taint errors safely; faceSnapshot stays null
    }
  }

  public recordMetrics(
    metrics: ClassroomMetrics,
    nowMs = Date.now(),
    source?: HTMLVideoElement | HTMLCanvasElement | HTMLImageElement,
    imgW = 0,
    imgH = 0
  ): void {
    if (nowMs > this.sessionEndMs) {
      this.sessionEndMs = nowMs;
    }

    const activeStudents = metrics.students || [];

    for (const s of activeStudents) {
      if (!this.students.has(s.student_id) && this.students.size >= this.maxStudents) {
        continue;
      }

      const valid = isValidObservation(s);
      const timeLabel = formatClockTime(nowMs);
      let rec = this.students.get(s.student_id);

      if (
        rec &&
        s.track_id != null &&
        rec.trackInstanceId != null &&
        rec.trackInstanceId !== s.track_id
      ) {
        // Track ID was recycled onto a new lifecycle instance; archive previous instance safely so
        // photos & timelines never bleed between different people.
        const archiveKey = `${s.student_id} (Track #${rec.trackInstanceId})`;
        if (!this.students.has(archiveKey)) {
          this.students.set(archiveKey, { ...rec, studentId: archiveKey });
        }
        this.students.delete(s.student_id);
        this.lastSignatures.delete(s.student_id);
        rec = undefined;
      }

      if (!rec) {
        rec = {
          studentId: s.student_id,
          trackInstanceId: s.track_id,
          firstSeenMs: nowMs,
          lastSeenMs: nowMs,
          firstSeenLabel: timeLabel,
          lastSeenLabel: timeLabel,
          totalObservations: 0,
          validObservations: 0,
          insufficientObservations: 0,
          latestSnapshot: s,
          faceSnapshot: null,
          timeline: [],
        };
        this.students.set(s.student_id, rec);
      } else if (s.track_id != null && rec.trackInstanceId == null) {
        rec.trackInstanceId = s.track_id;
      }

      const prevSeenMs = rec.lastSeenMs;
      rec.lastSeenMs = Math.max(rec.lastSeenMs, nowMs);
      rec.lastSeenLabel = formatClockTime(rec.lastSeenMs);
      rec.latestSnapshot = s;

      // Capture face-only thumbnail selectively when eligible
      if (source && imgW > 0 && imgH > 0) {
        this.captureFaceSnapshotIfEligible(source, s, imgW, imgH, nowMs);
      }

      const gaze = normalizeGaze(s, valid);
      const headPose = normalizeHeadPose(s, valid);
      const posture = normalizePosture(s);
      const eyeClosure = normalizeEyeClosure(s, valid);
      const engagementState = s.final_state || s.status || (valid ? 'ATTENTIVE' : 'UNABLE TO DETERMINE');
      const status: 'Observed' | 'Insufficient Evidence' = valid ? 'Observed' : 'Insufficient Evidence';
      const engagementPct = valid ? Number(s.engagement_pct.toFixed(1)) : null;
      const attentionPct = valid ? Number(s.attention_pct.toFixed(1)) : null;
      const confidencePct =
        valid && s.confidence_pct != null ? Number(s.confidence_pct.toFixed(1)) : null;

      const sig = entrySignature({
        gaze,
        headPose,
        posture,
        eyeClosure,
        isDrowsy: Boolean(s.is_drowsy && valid),
        engagementState,
        status,
        phoneDetected: Boolean(s.phone_detected),
        handRaised: Boolean(s.hand_raised),
      });

      const lastEntry = rec.timeline[rec.timeline.length - 1];
      const prevSig = this.lastSignatures.get(s.student_id);
      const returnedAfterAbsence = lastEntry != null && nowMs - prevSeenMs >= this.disappearGapMs;
      const changed = prevSig !== sig;

      if (!lastEntry || returnedAfterAbsence) {
        // First observation or returned after gap -> create new timeline entry
        rec.timeline.push({
          startTimestampMs: nowMs,
          endTimestampMs: nowMs,
          startTimeLabel: timeLabel,
          endTimeLabel: timeLabel,
          gaze,
          headPose,
          posture,
          eyeClosure,
          isDrowsy: Boolean(s.is_drowsy && valid),
          engagementState,
          engagementPct,
          attentionPct,
          confidencePct,
          status,
          phoneDetected: Boolean(s.phone_detected),
          handRaised: Boolean(s.hand_raised),
          observationCount: 1,
        });
        this.lastSignatures.set(s.student_id, sig);
        this.incrementObsCounts(rec, valid);
      } else if (changed) {
        const isCriticalTransition =
          lastEntry.status !== status ||
          engagementState === 'DROWSY' ||
          engagementState === 'PHONE DISTRACTED' ||
          lastEntry.engagementState === 'DROWSY' ||
          lastEntry.engagementState === 'PHONE DISTRACTED';
        const elapsedSinceLastStart = nowMs - lastEntry.startTimestampMs;

        if (isCriticalTransition || elapsedSinceLastStart >= 1000) {
          rec.timeline.push({
            startTimestampMs: nowMs,
            endTimestampMs: nowMs,
            startTimeLabel: timeLabel,
            endTimeLabel: timeLabel,
            gaze,
            headPose,
            posture,
            eyeClosure,
            isDrowsy: Boolean(s.is_drowsy && valid),
            engagementState,
            engagementPct,
            attentionPct,
            confidencePct,
            status,
            phoneDetected: Boolean(s.phone_detected),
            handRaised: Boolean(s.hand_raised),
            observationCount: 1,
          });
          this.lastSignatures.set(s.student_id, sig);
          this.incrementObsCounts(rec, valid);
        }
      } else if (nowMs - lastEntry.endTimestampMs >= this.observationIntervalMs) {
        // Combine repeated identical observations over an interval cleanly
        const n = lastEntry.observationCount;
        lastEntry.endTimestampMs = nowMs;
        lastEntry.endTimeLabel = timeLabel;
        lastEntry.observationCount = n + 1;
        if (engagementPct != null && lastEntry.engagementPct != null) {
          lastEntry.engagementPct = Number(((lastEntry.engagementPct * n + engagementPct) / (n + 1)).toFixed(1));
        }
        if (attentionPct != null && lastEntry.attentionPct != null) {
          lastEntry.attentionPct = Number(((lastEntry.attentionPct * n + attentionPct) / (n + 1)).toFixed(1));
        }
        if (confidencePct != null && lastEntry.confidencePct != null) {
          lastEntry.confidencePct = Number(((lastEntry.confidencePct * n + confidencePct) / (n + 1)).toFixed(1));
        }
        this.incrementObsCounts(rec, valid);
      }

      // Enforce chronological sort & bounded timeline capacity
      if (rec.timeline.length > 1) {
        const len = rec.timeline.length;
        if (rec.timeline[len - 1].startTimestampMs < rec.timeline[len - 2].startTimestampMs) {
          rec.timeline.sort((a, b) => a.startTimestampMs - b.startTimestampMs);
        }
      }
      if (rec.timeline.length > this.maxTimelineEntriesPerStudent) {
        // Preserve earliest entry + most recent entries
        const first = rec.timeline[0];
        const tail = rec.timeline.slice(-(this.maxTimelineEntriesPerStudent - 1));
        rec.timeline = [first, ...tail];
      }
    }

    // Record classroom-level timeline point when valid faces exist and interval elapsed
    const validFaces = metrics.valid_face_count ?? activeStudents.filter((s) => s.face_detected).length;
    if (
      validFaces > 0 &&
      (this.classroomTimeline.length === 0 || nowMs - this.lastClassroomSampleMs >= 2000)
    ) {
      this.lastClassroomSampleMs = nowMs;
      this.classroomTimeline.push({
        time: formatClockTime(nowMs),
        timestampMs: nowMs,
        attention: metrics.avg_attention ?? 0,
        engagement: metrics.avg_engagement ?? 0,
        confusion: metrics.avg_confusion ?? 0,
        activeStudents: metrics.active_tracks ?? activeStudents.length,
        validFaces,
      });
      if (this.classroomTimeline.length > this.maxClassroomTimelinePoints) {
        this.classroomTimeline.shift();
      }
    }
  }

  private incrementObsCounts(rec: StudentSessionRecord, valid: boolean): void {
    rec.totalObservations += 1;
    if (valid) rec.validObservations += 1;
    else rec.insufficientObservations += 1;
  }

  public getSessionSummary(currentMetrics: ClassroomMetrics): ClassroomSessionSummary {
    const records = Array.from(this.students.values()).sort((a, b) =>
      a.studentId.localeCompare(b.studentId, undefined, { numeric: true })
    );

    const gazeDist: Record<string, number> = {};
    const headDist: Record<string, number> = {};
    const postureDist: Record<string, number> = {};
    const eyeDist: Record<string, number> = {};
    const stateDist: Record<string, number> = {};
    const exprDist: Record<string, number> = {};

    let totalObs = 0;
    let validObs = 0;
    let insufficientObs = 0;

    for (const rec of records) {
      totalObs += rec.totalObservations;
      validObs += rec.validObservations;
      insufficientObs += rec.insufficientObservations;

      for (const entry of rec.timeline) {
        const weight = Math.max(1, entry.observationCount);
        gazeDist[entry.gaze] = (gazeDist[entry.gaze] ?? 0) + weight;
        headDist[entry.headPose] = (headDist[entry.headPose] ?? 0) + weight;
        postureDist[entry.posture] = (postureDist[entry.posture] ?? 0) + weight;
        eyeDist[entry.eyeClosure] = (eyeDist[entry.eyeClosure] ?? 0) + weight;
        stateDist[entry.engagementState] = (stateDist[entry.engagementState] ?? 0) + weight;
      }

      const expr =
        isValidObservation(rec.latestSnapshot) &&
        rec.latestSnapshot.emotion &&
        rec.latestSnapshot.emotion !== 'Unable to Determine'
          ? rec.latestSnapshot.emotion
          : 'Not Available';
      exprDist[expr] = (exprDist[expr] ?? 0) + 1;
    }

    const activeCount = currentMetrics.active_tracks ?? (currentMetrics.students?.length ?? 0);

    return {
      sessionId: this.sessionId,
      sessionStartMs: this.sessionStartMs,
      sessionEndMs: Math.max(this.sessionStartMs, this.sessionEndMs),
      totalUniqueStudents: records.length,
      activeStudentCount: activeCount,
      totalObservationsRecorded: totalObs,
      validObservationsRecorded: validObs,
      insufficientObservationsRecorded: insufficientObs,
      gazeDistribution: gazeDist,
      headPoseDistribution: headDist,
      postureDistribution: postureDist,
      eyeClosureDistribution: eyeDist,
      stateDistribution: stateDist,
      expressionDistribution: exprDist,
      students: records.map((r) => ({
        ...r,
        timeline: [...r.timeline].sort((a, b) => a.startTimestampMs - b.startTimestampMs),
      })),
      classroomTimeline: [...this.classroomTimeline],
      faceSnapshotsPermitted: this.faceSnapshotsPermitted,
    };
  }
}
