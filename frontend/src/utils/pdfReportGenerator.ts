import { jsPDF } from 'jspdf';
import autoTable from 'jspdf-autotable';
import {
  ClassroomMetrics,
  ClassroomSessionSummary,
  StudentAnalytics,
  StudentSessionRecord,
  TimelinePoint,
} from '../types/analytics';
import { GeminiReportData } from '../components/GeminiInsightsPanel';
import {
  formatClockTime,
  formatDuration,
  formatTimelineTimestamp,
} from '../ai/sessionRecorder';

export interface PdfReportInput {
  metrics: ClassroomMetrics;
  timelineHistory: TimelinePoint[];
  geminiReport: GeminiReportData | null;
  sessionSummary?: ClassroomSessionSummary;
  sessionId: string;
  sessionStartedAt: Date;
  generatedAt?: Date;
  mediaSourceLabel?: string;
  saveHandler?: (doc: jsPDF, filename: string) => void;
}

export interface PdfDownloadResult {
  success: boolean;
  filename: string;
  pageCount: number;
  reportType: 'overall' | 'individual' | 'all_students' | 'combined';
  error?: string;
}

const PAGE_WIDTH = 210;
const PAGE_HEIGHT = 297;
const MARGIN_LEFT = 14;
const MARGIN_RIGHT = 14;
const MARGIN_TOP = 22;
const MARGIN_BOTTOM = 22;
const CONTENT_WIDTH = PAGE_WIDTH - MARGIN_LEFT - MARGIN_RIGHT;

function formatDateTime(date: Date): string {
  try {
    return date.toLocaleString(undefined, {
      year: 'numeric',
      month: 'short',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
      hour12: false,
    });
  } catch {
    return date.toISOString();
  }
}

function formatDateStamp(date: Date): string {
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}_${pad(
    date.getHours()
  )}-${pad(date.getMinutes())}-${pad(date.getSeconds())}`;
}

function buildFilename(prefix: string, date: Date): string {
  return `${prefix}_${formatDateStamp(date)}.pdf`;
}

function hasValidFaceObservation(s: StudentAnalytics): boolean {
  return Boolean(s.face_detected) && s.final_state !== 'UNABLE TO DETERMINE';
}

function formatDistributionMap(dist: Record<string, number>): string {
  const entries = Object.entries(dist).sort((a, b) => b[1] - a[1]);
  const total = entries.reduce((acc, [, v]) => acc + v, 0);
  if (total === 0 || entries.length === 0) return 'Not Available';
  return entries
    .map(([k, v]) => `${k}: ${v} (${Math.round((v / total) * 100)}%)`)
    .join(' | ');
}

function getLastAutoTableY(doc: jsPDF, fallbackY: number): number {
  const last = (doc as unknown as { lastAutoTable?: { finalY?: number } }).lastAutoTable;
  return last && typeof last.finalY === 'number' ? last.finalY : fallbackY;
}

function synthesizeSummaryFromMetrics(
  metrics: ClassroomMetrics,
  timeline: TimelinePoint[],
  sessionId: string,
  startedAt: Date,
  generatedAt: Date
): ClassroomSessionSummary {
  const startMs = startedAt.getTime();
  const endMs = Math.max(startMs, generatedAt.getTime());
  const timeLabel = formatClockTime(endMs);
  const students = metrics.students || [];

  const gazeDist: Record<string, number> = {};
  const headDist: Record<string, number> = {};
  const postureDist: Record<string, number> = {};
  const eyeDist: Record<string, number> = {};
  const stateDist: Record<string, number> = {};
  const exprDist: Record<string, number> = {};

  let validObs = 0;
  let insufficientObs = 0;

  const records: StudentSessionRecord[] = students.map((s) => {
    const valid = hasValidFaceObservation(s);
    if (valid) validObs += 1;
    else insufficientObs += 1;

    const gaze =
      valid && s.gaze_direction && s.gaze_direction !== 'Unable to Determine'
        ? s.gaze_direction
        : 'Not Available';
    const head = valid && s.head_pose && s.head_pose !== 'Unknown' ? s.head_pose : 'Not Available';
    const posture = s.posture && s.posture !== 'Unknown' ? s.posture : 'Not Available';
    const eyeClosure = !valid
      ? 'Not Available'
      : s.is_drowsy
      ? 'Drowsy (Closed/Droop)'
      : 'Alert (Eyes Open)';
    const state = s.final_state || s.status || (valid ? 'ATTENTIVE' : 'UNABLE TO DETERMINE');
    const expr =
      valid && s.emotion && s.emotion !== 'Unable to Determine' ? s.emotion : 'Not Available';

    gazeDist[gaze] = (gazeDist[gaze] ?? 0) + 1;
    headDist[head] = (headDist[head] ?? 0) + 1;
    postureDist[posture] = (postureDist[posture] ?? 0) + 1;
    eyeDist[eyeClosure] = (eyeDist[eyeClosure] ?? 0) + 1;
    stateDist[state] = (stateDist[state] ?? 0) + 1;
    exprDist[expr] = (exprDist[expr] ?? 0) + 1;

    return {
      studentId: s.student_id,
      trackInstanceId: s.track_id,
      firstSeenMs: endMs,
      lastSeenMs: endMs,
      firstSeenLabel: timeLabel,
      lastSeenLabel: timeLabel,
      totalObservations: 1,
      validObservations: valid ? 1 : 0,
      insufficientObservations: valid ? 0 : 1,
      latestSnapshot: s,
      faceSnapshot: null,
      timeline: [
        {
          startTimestampMs: endMs,
          endTimestampMs: endMs,
          startTimeLabel: timeLabel,
          endTimeLabel: timeLabel,
          gaze,
          headPose: head,
          posture,
          eyeClosure,
          isDrowsy: Boolean(s.is_drowsy && valid),
          engagementState: state,
          engagementPct: valid ? Number(s.engagement_pct.toFixed(1)) : null,
          attentionPct: valid ? Number(s.attention_pct.toFixed(1)) : null,
          confidencePct:
            valid && s.confidence_pct != null ? Number(s.confidence_pct.toFixed(1)) : null,
          status: valid ? 'Observed' : 'Insufficient Evidence',
          phoneDetected: Boolean(s.phone_detected),
          handRaised: Boolean(s.hand_raised),
          observationCount: 1,
        },
      ],
    };
  });

  return {
    sessionId,
    sessionStartMs: startMs,
    sessionEndMs: endMs,
    totalUniqueStudents: records.length,
    activeStudentCount: metrics.active_tracks ?? records.length,
    totalObservationsRecorded: records.length,
    validObservationsRecorded: validObs,
    insufficientObservationsRecorded: insufficientObs,
    gazeDistribution: gazeDist,
    headPoseDistribution: headDist,
    postureDistribution: postureDist,
    eyeClosureDistribution: eyeDist,
    stateDistribution: stateDist,
    expressionDistribution: exprDist,
    students: records,
    classroomTimeline: timeline,
    faceSnapshotsPermitted: true,
  };
}

function resolveSummary(input: PdfReportInput, generatedAt: Date): ClassroomSessionSummary {
  return (
    input.sessionSummary ??
    synthesizeSummaryFromMetrics(
      input.metrics,
      input.timelineHistory,
      input.sessionId,
      input.sessionStartedAt,
      generatedAt
    )
  );
}

function createDocContext() {
  const doc = new jsPDF({
    orientation: 'portrait',
    unit: 'mm',
    format: 'a4',
    compress: true,
  });
  let y = MARGIN_TOP;
  const ensureSpace = (neededHeight: number): number => {
    if (y + neededHeight > PAGE_HEIGHT - MARGIN_BOTTOM) {
      doc.addPage();
      y = MARGIN_TOP;
    }
    return y;
  };
  const setY = (nextY: number) => {
    y = nextY;
    return y;
  };
  const getY = () => y;
  return { doc, ensureSpace, setY, getY };
}

function drawReportTitle(
  doc: jsPDF,
  title: string,
  subtitle: string,
  y: number
): number {
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(15.5);
  doc.setTextColor(17, 17, 17);
  doc.text(title, MARGIN_LEFT, y);

  let nextY = y + 5.3;
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(8.8);
  doc.setTextColor(75, 75, 75);
  doc.text(subtitle, MARGIN_LEFT, nextY);

  nextY += 3;
  doc.setDrawColor(17, 17, 17);
  doc.setLineWidth(0.6);
  doc.line(MARGIN_LEFT, nextY, MARGIN_LEFT + CONTENT_WIDTH, nextY);
  return nextY + 5;
}

function drawSectionHeading(
  doc: jsPDF,
  title: string,
  subtitle: string | null,
  ensureSpace: (h: number) => number,
  minFollowUpHeight = 24
): number {
  const needed = (subtitle ? 16 : 11) + minFollowUpHeight;
  let curY = ensureSpace(needed);

  doc.setFont('helvetica', 'bold');
  doc.setFontSize(11);
  doc.setTextColor(17, 17, 17);
  doc.text(title, MARGIN_LEFT, curY);

  curY += 1.8;
  doc.setDrawColor(50, 50, 50);
  doc.setLineWidth(0.35);
  doc.line(MARGIN_LEFT, curY, MARGIN_LEFT + CONTENT_WIDTH, curY);

  if (subtitle) {
    curY += 4.5;
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8.2);
    doc.setTextColor(85, 85, 85);
    doc.text(subtitle, MARGIN_LEFT, curY);
  }

  return curY + 5;
}

function drawNoticeBox(
  doc: jsPDF,
  message: string,
  ensureSpace: (h: number) => number
): number {
  const curY = ensureSpace(14);
  doc.setDrawColor(180, 180, 180);
  doc.setFillColor(247, 247, 247);
  doc.rect(MARGIN_LEFT, curY, CONTENT_WIDTH, 11, 'FD');

  doc.setFont('helvetica', 'italic');
  doc.setFontSize(8.4);
  doc.setTextColor(75, 75, 75);
  doc.text(message, MARGIN_LEFT + 3, curY + 6.8);
  return curY + 15;
}

function drawScopeDisclaimer(doc: jsPDF, ensureSpace: (h: number) => number): number {
  const disclaimerText =
    'Methodological Scope & Privacy Notice: EduSense processes camera frames locally in the browser. Metrics represent automated estimates of observable visual cues (gaze direction, head orientation, posture, eye-closure metrics, and device proximity) and do NOT constitute definitive psychological, cognitive, or medical measurements. Face snapshots (if permitted) remain strictly local and are never transmitted to Gemini or uploaded to external servers.';
  doc.setFont('helvetica', 'italic');
  doc.setFontSize(7.8);
  const discLines: string[] = doc.splitTextToSize(disclaimerText, CONTENT_WIDTH - 6);
  const discBoxH = discLines.length * 3.8 + 5;
  const curY = ensureSpace(discBoxH + 2);

  doc.setDrawColor(160, 160, 160);
  doc.setFillColor(245, 245, 245);
  doc.rect(MARGIN_LEFT, curY, CONTENT_WIDTH, discBoxH, 'FD');
  doc.setTextColor(65, 65, 65);
  doc.text(discLines, MARGIN_LEFT + 3, curY + 4.3);
  return curY + discBoxH + 4;
}

function applyHeadersAndFooters(
  doc: jsPDF,
  headerLabel: string,
  generatedAt: Date
): void {
  const totalPages = doc.getNumberOfPages();
  const headerStamp = formatDateTime(generatedAt);

  for (let p = 1; p <= totalPages; p++) {
    doc.setPage(p);

    doc.setFont('helvetica', 'bold');
    doc.setFontSize(9);
    doc.setTextColor(17, 17, 17);
    doc.text('EduSense', MARGIN_LEFT, 11);

    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8);
    doc.setTextColor(90, 90, 90);
    doc.text(headerLabel, MARGIN_LEFT + 18, 11);
    doc.text(`Generated: ${headerStamp}`, PAGE_WIDTH - MARGIN_RIGHT, 11, { align: 'right' });

    doc.setDrawColor(180, 180, 180);
    doc.setLineWidth(0.25);
    doc.line(MARGIN_LEFT, 14, PAGE_WIDTH - MARGIN_RIGHT, 14);

    doc.setDrawColor(180, 180, 180);
    doc.setLineWidth(0.25);
    doc.line(MARGIN_LEFT, PAGE_HEIGHT - 15, PAGE_WIDTH - MARGIN_RIGHT, PAGE_HEIGHT - 15);

    doc.setFont('helvetica', 'normal');
    doc.setFontSize(7.1);
    doc.setTextColor(100, 100, 100);
    doc.text(
      'Observable visual cues only — not definitive psychological attention measurements.',
      MARGIN_LEFT,
      PAGE_HEIGHT - 10
    );

    doc.setFont('helvetica', 'bold');
    doc.setFontSize(7.8);
    doc.setTextColor(40, 40, 40);
    doc.text(`Page ${p} of ${totalPages}`, PAGE_WIDTH - MARGIN_RIGHT, PAGE_HEIGHT - 10, {
      align: 'right',
    });
  }
}

function drawTrendChart(
  doc: jsPDF,
  timeline: TimelinePoint[],
  ensureSpace: (h: number) => number
): number {
  const boxHeight = 64;
  const curY = ensureSpace(boxHeight + 6);

  doc.setDrawColor(170, 170, 170);
  doc.setFillColor(255, 255, 255);
  doc.rect(MARGIN_LEFT, curY, CONTENT_WIDTH, boxHeight, 'FD');

  doc.setFont('helvetica', 'bold');
  doc.setFontSize(8.8);
  doc.setTextColor(20, 20, 20);
  doc.text(
    'Figure 1. Live Session Trend (Observed Attention Est. & Engagement Est. %)',
    MARGIN_LEFT + 3,
    curY + 5.5
  );

  if (timeline.length === 0) {
    doc.setFont('helvetica', 'italic');
    doc.setFontSize(8.3);
    doc.setTextColor(100, 100, 100);
    doc.text(
      'Not Available — No multi-point session trend samples recorded yet.',
      MARGIN_LEFT + CONTENT_WIDTH / 2,
      curY + boxHeight / 2 + 2,
      { align: 'center' }
    );
    return curY + boxHeight + 5;
  }

  const legendY = curY + 10.5;
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(7.4);
  doc.setTextColor(40, 40, 40);

  const legX = MARGIN_LEFT + 3;
  doc.setDrawColor(17, 17, 17);
  doc.setLineWidth(0.6);
  doc.line(legX, legendY - 1, legX + 7, legendY - 1);
  doc.text('Attention Est. %', legX + 9, legendY);

  doc.setDrawColor(110, 110, 110);
  doc.setLineWidth(0.5);
  doc.setLineDashPattern([1.5, 1.2], 0);
  doc.line(legX + 38, legendY - 1, legX + 45, legendY - 1);
  doc.setLineDashPattern([], 0);
  doc.text('Engagement Est. %', legX + 47, legendY);

  const plotX = MARGIN_LEFT + 14;
  const plotY = curY + 15.5;
  const plotW = CONTENT_WIDTH - 20;
  const plotH = boxHeight - 26;

  doc.setFontSize(6.8);
  doc.setTextColor(90, 90, 90);
  for (const pct of [0, 25, 50, 75, 100]) {
    const gy = plotY + plotH - (pct / 100) * plotH;
    doc.setDrawColor(pct === 0 ? 120 : 215, pct === 0 ? 120 : 215, pct === 0 ? 120 : 215);
    doc.setLineWidth(pct === 0 ? 0.35 : 0.2);
    doc.line(plotX, gy, plotX + plotW, gy);
    doc.text(`${pct}%`, plotX - 2, gy + 1, { align: 'right' });
  }

  doc.setDrawColor(120, 120, 120);
  doc.setLineWidth(0.35);
  doc.line(plotX, plotY, plotX, plotY + plotH);

  const n = timeline.length;
  const xForIdx = (idx: number) => (n === 1 ? plotX + plotW / 2 : plotX + (idx / (n - 1)) * plotW);
  const yForPct = (val: number) => plotY + plotH - (Math.max(0, Math.min(100, val)) / 100) * plotH;

  doc.setDrawColor(110, 110, 110);
  doc.setLineWidth(0.5);
  doc.setLineDashPattern([1.6, 1.2], 0);
  if (n > 1) {
    for (let i = 0; i < n - 1; i++) {
      doc.line(
        xForIdx(i),
        yForPct(timeline[i].engagement),
        xForIdx(i + 1),
        yForPct(timeline[i + 1].engagement)
      );
    }
  }
  doc.setLineDashPattern([], 0);
  doc.setFillColor(120, 120, 120);
  for (let i = 0; i < n; i++) {
    const px = xForIdx(i);
    const py = yForPct(timeline[i].engagement);
    doc.rect(px - 0.8, py - 0.8, 1.6, 1.6, 'F');
  }

  doc.setDrawColor(17, 17, 17);
  doc.setLineWidth(0.6);
  if (n > 1) {
    for (let i = 0; i < n - 1; i++) {
      doc.line(
        xForIdx(i),
        yForPct(timeline[i].attention),
        xForIdx(i + 1),
        yForPct(timeline[i + 1].attention)
      );
    }
  }
  doc.setFillColor(17, 17, 17);
  for (let i = 0; i < n; i++) {
    doc.circle(xForIdx(i), yForPct(timeline[i].attention), 0.9, 'F');
  }

  doc.setFontSize(6.8);
  doc.setTextColor(80, 80, 80);
  const labelIndices = n === 1 ? [0] : n === 2 ? [0, 1] : [0, Math.floor((n - 1) / 2), n - 1];
  for (const idx of labelIndices) {
    const align = idx === 0 && n > 1 ? 'left' : idx === n - 1 && n > 1 ? 'right' : 'center';
    doc.text(timeline[idx].time || '', xForIdx(idx), plotY + plotH + 4.5, { align });
  }
  doc.text(`Samples: ${n}`, plotX + plotW, plotY + plotH + 8.2, { align: 'right' });

  return curY + boxHeight + 5;
}

function drawDistributionChart(
  doc: jsPDF,
  summary: ClassroomSessionSummary,
  ensureSpace: (h: number) => number
): number {
  const states = Object.entries(summary.stateDistribution)
    .map(([label, count]) => ({ label, count }))
    .sort((a, b) => b.count - a.count);
  const gazes = Object.entries(summary.gazeDistribution)
    .map(([label, count]) => ({ label, count }))
    .sort((a, b) => b.count - a.count);

  const hasData = states.length > 0 || gazes.length > 0;
  const maxRows = Math.max(1, Math.min(6, Math.max(states.length, gazes.length)));
  const boxHeight = !hasData ? 32 : 20 + maxRows * 7.2;
  const curY = ensureSpace(boxHeight + 6);

  doc.setDrawColor(170, 170, 170);
  doc.setFillColor(255, 255, 255);
  doc.rect(MARGIN_LEFT, curY, CONTENT_WIDTH, boxHeight, 'FD');

  doc.setFont('helvetica', 'bold');
  doc.setFontSize(8.8);
  doc.setTextColor(20, 20, 20);
  doc.text(
    'Figure 2. Session Behavioral State & Gaze Direction Breakdown',
    MARGIN_LEFT + 3,
    curY + 5.8
  );

  if (!hasData) {
    doc.setFont('helvetica', 'italic');
    doc.setFontSize(8.3);
    doc.setTextColor(100, 100, 100);
    doc.text(
      'Not Available — No student observations recorded in this session.',
      MARGIN_LEFT + CONTENT_WIDTH / 2,
      curY + 20,
      { align: 'center' }
    );
    return curY + boxHeight + 5;
  }

  const drawCol = (
    colTitle: string,
    items: Array<{ label: string; count: number }>,
    colX: number,
    colW: number
  ) => {
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(7.8);
    doc.setTextColor(50, 50, 50);
    doc.text(colTitle, colX, curY + 12.2);

    const total = Math.max(1, items.reduce((a, b) => a + b.count, 0));
    const maxCount = Math.max(1, ...items.map((i) => i.count));
    const labelW = 39;
    const barMaxW = colW - labelW - 16;
    let ry = curY + 17.8;

    for (const item of items.slice(0, 6)) {
      const pct = Math.round((item.count / total) * 100);
      const shortLabel = item.label.length > 20 ? `${item.label.slice(0, 18)}..` : item.label;

      doc.setFont('helvetica', 'normal');
      doc.setFontSize(7.0);
      doc.setTextColor(30, 30, 30);
      doc.text(shortLabel, colX, ry);

      const bx = colX + labelW;
      doc.setDrawColor(215, 215, 215);
      doc.setFillColor(244, 244, 244);
      doc.rect(bx, ry - 3.0, barMaxW, 3.6, 'FD');

      const bw = Math.max(1.5, (item.count / maxCount) * barMaxW);
      doc.setFillColor(50, 50, 50);
      doc.rect(bx, ry - 3.0, bw, 3.6, 'F');

      doc.setFont('helvetica', 'bold');
      doc.setFontSize(6.8);
      doc.text(`${item.count} (${pct}%)`, bx + barMaxW + 2, ry);
      ry += 7.0;
    }
  };

  const halfW = (CONTENT_WIDTH - 12) / 2;
  drawCol('Behavioral States (Obs. Intervals)', states, MARGIN_LEFT + 3, halfW);
  drawCol('Gaze Directions (Obs. Intervals)', gazes, MARGIN_LEFT + 6 + halfW, halfW);

  return curY + boxHeight + 5;
}

function drawStudentProfileSection(
  doc: jsPDF,
  rec: StudentSessionRecord,
  faceSnapshotsPermitted: boolean,
  ensureSpace: (h: number) => number,
  geminiReport?: GeminiReportData | null
): number {
  const cardH = 44;
  let curY = ensureSpace(cardH + 34);

  doc.setFillColor(30, 30, 30);
  doc.rect(MARGIN_LEFT, curY, CONTENT_WIDTH, 7.2, 'F');
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(9.5);
  doc.setTextColor(255, 255, 255);
  doc.text(`Student Profile: ${rec.studentId}`, MARGIN_LEFT + 3, curY + 5);

  const durationStr = formatDuration(rec.lastSeenMs - rec.firstSeenMs);
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(7.8);
  doc.text(
    `Tracked: ${rec.firstSeenLabel} to ${rec.lastSeenLabel} (${durationStr})`,
    MARGIN_LEFT + CONTENT_WIDTH - 3,
    curY + 5,
    { align: 'right' }
  );
  curY += 8.2;

  doc.setDrawColor(180, 180, 180);
  doc.setFillColor(250, 250, 250);
  doc.rect(MARGIN_LEFT, curY, CONTENT_WIDTH, cardH, 'FD');

  const snapSize = 33;
  const snapX = MARGIN_LEFT + CONTENT_WIDTH - snapSize - 4;
  const snapY = curY + 3.5;

  doc.setDrawColor(150, 150, 150);
  doc.setFillColor(240, 240, 240);
  doc.rect(snapX, snapY, snapSize, snapSize, 'FD');

  if (!faceSnapshotsPermitted) {
    doc.setFont('helvetica', 'italic');
    doc.setFontSize(6.8);
    doc.setTextColor(80, 80, 80);
    doc.text(['Face Images', 'Disabled by', 'Privacy Setting'], snapX + snapSize / 2, snapY + 13, {
      align: 'center',
    });
  } else if (rec.faceSnapshot && rec.faceSnapshot.dataUrl) {
    try {
      const aspect = rec.faceSnapshot.width / Math.max(1, rec.faceSnapshot.height);
      const innerMax = snapSize - 2;
      let drawW = innerMax;
      let drawH = innerMax / Math.max(0.4, aspect);
      if (drawH > innerMax) {
        drawH = innerMax;
        drawW = innerMax * aspect;
      }
      const imgX = snapX + (snapSize - drawW) / 2;
      const imgY = snapY + (snapSize - drawH) / 2;
      const imgFormat = rec.faceSnapshot.dataUrl.startsWith('data:image/png')
        ? 'PNG'
        : rec.faceSnapshot.dataUrl.startsWith('data:image/webp')
        ? 'WEBP'
        : 'JPEG';
      doc.addImage(rec.faceSnapshot.dataUrl, imgFormat, imgX, imgY, drawW, drawH);

      doc.setFont('helvetica', 'normal');
      doc.setFontSize(6.2);
      doc.setTextColor(90, 90, 90);
      doc.text(
        `Face Crop @ ${rec.faceSnapshot.capturedAtLabel}`,
        snapX + snapSize / 2,
        snapY + snapSize + 3.2,
        { align: 'center' }
      );
    } catch {
      doc.setFont('helvetica', 'italic');
      doc.setFontSize(6.8);
      doc.setTextColor(90, 90, 90);
      doc.text(['Image Not', 'Available'], snapX + snapSize / 2, snapY + 15, {
        align: 'center',
      });
    }
  } else {
    doc.setFont('helvetica', 'italic');
    doc.setFontSize(6.8);
    doc.setTextColor(90, 90, 90);
    doc.text(['Image Not', 'Available'], snapX + snapSize / 2, snapY + 15, {
      align: 'center',
    });
  }

  const infoX = MARGIN_LEFT + 3.5;
  const infoW = CONTENT_WIDTH - snapSize - 12;
  const latest = rec.latestSnapshot;
  const latestValid = hasValidFaceObservation(latest);

  const avgConfList = rec.timeline
    .map((e) => e.confidencePct)
    .filter((v): v is number => v != null);
  const avgConf =
    avgConfList.length > 0
      ? `${(avgConfList.reduce((a, b) => a + b, 0) / avgConfList.length).toFixed(1)}%`
      : 'Not Available';

  const metaPairs: Array<[string, string]> = [
    ['Tracking ID', `${rec.studentId} (Anonymous)`],
    ['First / Last Detected', `${rec.firstSeenLabel} / ${rec.lastSeenLabel} (Duration: ${durationStr})`],
    [
      'Recorded Observations',
      `${rec.totalObservations} total (${rec.validObservations} valid, ${rec.insufficientObservations} insufficient)`,
    ],
    [
      'Latest Gaze & Head Pose',
      latestValid
        ? `${latest.gaze_direction} | ${latest.head_pose || 'Not Available'}`
        : 'Insufficient Evidence | Not Available',
    ],
    [
      'Posture & Eye Closure',
      `${latest.posture && latest.posture !== 'Unknown' ? latest.posture : 'Not Available'} | ${
        !latestValid
          ? 'Not Available'
          : latest.is_drowsy
          ? `Drowsy (PERCLOS ${latest.perclos_pct ?? 0}%)`
          : `Alert (EAR ${latest.ear_value ? latest.ear_value.toFixed(2) : 'N/A'})`
      }`,
    ],
    [
      'Data Quality & Status',
      `${latest.final_state || 'UNABLE TO DETERMINE'}${
        latestValid ? ` (${latest.engagement_pct.toFixed(1)}% eng.)` : ''
      } | Mean Conf.: ${avgConf}`,
    ],
  ];

  let ly = curY + 5.5;
  for (const [k, v] of metaPairs) {
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(7.4);
    doc.setTextColor(40, 40, 40);
    doc.text(`${k}:`, infoX, ly);

    doc.setFont('helvetica', 'normal');
    doc.setTextColor(20, 20, 20);
    const valLines = doc.splitTextToSize(v, infoW - 38);
    doc.text(valLines[0] || '', infoX + 38, ly);
    ly += 6.1;
  }

  curY += cardH + 3;

  // Chronological Timestamp-Wise Timeline Table for this student ONLY
  const sortedTimeline = [...rec.timeline].sort(
    (a, b) => a.startTimestampMs - b.startTimestampMs
  );

  if (sortedTimeline.length === 0) {
    curY = drawNoticeBox(
      doc,
      `No chronological observation records captured for ${rec.studentId}.`,
      ensureSpace
    );
  } else {
    autoTable(doc, {
      startY: curY,
      margin: { top: MARGIN_TOP, right: MARGIN_RIGHT, bottom: MARGIN_BOTTOM, left: MARGIN_LEFT },
      theme: 'grid',
      showHead: 'everyPage',
      headStyles: {
        fillColor: [45, 45, 45],
        textColor: [255, 255, 255],
        fontStyle: 'bold',
        fontSize: 7.4,
      },
      styles: {
        font: 'helvetica',
        fontSize: 7.2,
        textColor: [25, 25, 25],
        lineColor: [195, 195, 195],
        lineWidth: 0.2,
        cellPadding: 1.8,
        overflow: 'linebreak',
      },
      columnStyles: {
        0: { cellWidth: 27 },
        1: { cellWidth: 28 },
        2: { cellWidth: 24 },
        3: { cellWidth: 20 },
        4: { cellWidth: 27 },
        5: { cellWidth: 38 },
        6: { cellWidth: 18 },
      },
      head: [['Timestamp', 'Gaze', 'Head Pose', 'Posture', 'Eye Closure', 'Observation / State', 'Confidence']],
      body: sortedTimeline.map((ev) => {
        const tsStr = formatTimelineTimestamp(ev);
        const obsText =
          ev.status === 'Observed'
            ? `${ev.engagementState}${
                ev.engagementPct != null ? ` (${ev.engagementPct.toFixed(0)}%)` : ''
              }${ev.phoneDetected ? ' [Phone]' : ''}${ev.handRaised ? ' [Hand]' : ''}`
            : 'Insufficient Evidence';
        const confText =
          ev.status === 'Observed' && ev.confidencePct != null
            ? `${ev.confidencePct.toFixed(1)}%`
            : 'N/A';

        return [
          tsStr,
          ev.gaze || 'Not Available',
          ev.headPose || 'Not Available',
          ev.posture || 'Not Available',
          ev.eyeClosure || 'Not Available',
          obsText,
          confText,
        ];
      }),
    });
    curY = getLastAutoTableY(doc, curY) + 5;
  }

  // Optional student-specific Gemini AI insights (only if valid & present for this exact ID)
  const validGemini = Boolean(
    geminiReport && geminiReport.available && !geminiReport.fallback_guidance?.is_fallback
  );
  const matchingInsight = validGemini
    ? geminiReport?.student_insights?.find((si) => si.student_id === rec.studentId)
    : undefined;

  if (matchingInsight) {
    autoTable(doc, {
      startY: curY,
      margin: { top: MARGIN_TOP, right: MARGIN_RIGHT, bottom: MARGIN_BOTTOM, left: MARGIN_LEFT },
      theme: 'grid',
      styles: {
        font: 'helvetica',
        fontSize: 7.4,
        textColor: [25, 25, 25],
        lineColor: [190, 190, 190],
        lineWidth: 0.2,
        cellPadding: 1.9,
        overflow: 'linebreak',
      },
      columnStyles: {
        0: { fontStyle: 'bold', fillColor: [243, 244, 246], cellWidth: 42 },
        1: { cellWidth: 140 },
      },
      body: [
        [`Gemini Insight (${rec.studentId})`, matchingInsight.summary],
        ['Observed Pattern', matchingInsight.observed_pattern || 'Not Available'],
        ['Cautious Suggestion', matchingInsight.cautious_suggestion || 'Not Available'],
      ],
    });
    curY = getLastAutoTableY(doc, curY) + 7;
  } else {
    curY += 2;
  }

  return curY;
}

function drawClassroomOverviewAndAnalytics(
  doc: jsPDF,
  input: PdfReportInput,
  summary: ClassroomSessionSummary,
  generatedAt: Date,
  ensureSpace: (h: number) => number,
  setY: (nextY: number) => number,
  includeStudentSummaryTable: boolean
): void {
  const { metrics, timelineHistory, mediaSourceLabel = 'Browser Camera / Local Feed' } = input;
  const activeStudents = metrics.students || [];
  const validCurrentFaces =
    metrics.valid_face_count ?? activeStudents.filter((s) => s.face_detected).length;
  const phoneCount =
    metrics.phone_distraction_count ?? activeStudents.filter((s) => Boolean(s.phone_detected)).length;

  // --- 1. Classroom Overview ---
  let y = drawSectionHeading(
    doc,
    '1. Classroom Overview & Session Summary',
    'Overview of recorded classroom session metadata, unique student tracks, and live dashboard metrics.',
    ensureSpace,
    38
  );

  autoTable(doc, {
    startY: y,
    margin: { top: MARGIN_TOP, right: MARGIN_RIGHT, bottom: MARGIN_BOTTOM, left: MARGIN_LEFT },
    theme: 'grid',
    styles: {
      font: 'helvetica',
      fontSize: 8.0,
      textColor: [25, 25, 25],
      lineColor: [190, 190, 190],
      lineWidth: 0.2,
      cellPadding: 2.1,
    },
    columnStyles: {
      0: { fontStyle: 'bold', fillColor: [243, 244, 246], cellWidth: 44 },
      1: { cellWidth: 47 },
      2: { fontStyle: 'bold', fillColor: [243, 244, 246], cellWidth: 45 },
      3: { cellWidth: 46 },
    },
    body: [
      ['Session ID', summary.sessionId, 'Report Generated', formatDateTime(generatedAt)],
      [
        'Session Start Time',
        formatDateTime(new Date(summary.sessionStartMs)),
        'Session End Time',
        formatDateTime(new Date(summary.sessionEndMs)),
      ],
      [
        'Total Unique Students',
        String(summary.totalUniqueStudents),
        'Current / Final Active',
        String(summary.activeStudentCount),
      ],
      [
        'Total Valid Observations',
        `${summary.validObservationsRecorded} / ${summary.totalObservationsRecorded} total`,
        'Media Input Source',
        mediaSourceLabel,
      ],
    ],
  });
  y = setY(getLastAutoTableY(doc, y) + 4);

  const hasCurrentValid = validCurrentFaces > 0;
  autoTable(doc, {
    startY: y,
    margin: { top: MARGIN_TOP, right: MARGIN_RIGHT, bottom: MARGIN_BOTTOM, left: MARGIN_LEFT },
    theme: 'grid',
    showHead: 'everyPage',
    headStyles: {
      fillColor: [30, 30, 30],
      textColor: [255, 255, 255],
      fontStyle: 'bold',
      fontSize: 8.0,
    },
    styles: {
      font: 'helvetica',
      fontSize: 8.0,
      textColor: [25, 25, 25],
      lineColor: [190, 190, 190],
      lineWidth: 0.2,
      cellPadding: 2.1,
    },
    head: [['Classroom Metric', 'Current Value', 'Classroom Metric', 'Current Value']],
    body: [
      [
        'EduSense Classroom Index (ECI)',
        `${metrics.eci_score.toFixed(1)} (${metrics.eci_status})`,
        'Raised Hands Count',
        `${metrics.hand_raise_count} student(s)`,
      ],
      [
        'Average Attention Est.',
        hasCurrentValid
          ? `${metrics.avg_attention.toFixed(1)}%`
          : `Not Available (Dashboard: ${metrics.avg_attention.toFixed(1)}%)`,
        'Drowsiness Flagged Count',
        hasCurrentValid ? `${metrics.drowsy_count} student(s)` : 'Not Available',
      ],
      [
        'Average Engagement Est.',
        hasCurrentValid
          ? `${metrics.avg_engagement.toFixed(1)}%`
          : `Not Available (Dashboard: ${metrics.avg_engagement.toFixed(1)}%)`,
        'Phone / Device Distraction',
        activeStudents.length > 0 ? `${phoneCount} student(s)` : 'Not Available',
      ],
      [
        'Average Participation Est.',
        activeStudents.length > 0
          ? `${metrics.avg_participation.toFixed(1)}%`
          : `Not Available (Dashboard: ${metrics.avg_participation.toFixed(1)}%)`,
        'Average Confusion Index',
        hasCurrentValid
          ? `${metrics.avg_confusion.toFixed(1)} / 100`
          : `Not Available (Dashboard: ${metrics.avg_confusion.toFixed(1)})`,
      ],
    ],
  });
  y = setY(getLastAutoTableY(doc, y) + 4);

  const sessionDuration = formatDuration(summary.sessionEndMs - summary.sessionStartMs);
  const overviewText =
    summary.totalUniqueStudents === 0
      ? `Final Session Summary: Session ${summary.sessionId} ran for ${sessionDuration} with 0 detected students. No facial, gaze, posture, or engagement statistics were recorded.`
      : `Final Session Summary: Over ${sessionDuration}, EduSense tracked ${summary.totalUniqueStudents} unique anonymous student(s) (${summary.activeStudentCount} currently active) and recorded ${summary.totalObservationsRecorded} timestamped observation interval(s) (${summary.validObservationsRecorded} valid, ${summary.insufficientObservationsRecorded} insufficient evidence). Current classroom ECI is ${metrics.eci_score.toFixed(
          1
        )} (${metrics.eci_status}).`;

  doc.setFont('helvetica', 'normal');
  doc.setFontSize(8.4);
  const overviewLines: string[] = doc.splitTextToSize(overviewText, CONTENT_WIDTH);
  y = ensureSpace(overviewLines.length * 4.2 + 5);
  doc.setTextColor(30, 30, 30);
  doc.text(overviewLines, MARGIN_LEFT, y);
  y = setY(y + overviewLines.length * 4.2 + 5);

  // --- 2. Classroom Analytics & Charts ---
  y = drawSectionHeading(
    doc,
    '2. Classroom Analytics & Session Trends',
    'Visual observation distributions and trend charts derived strictly from recorded session data.',
    ensureSpace,
    40
  );

  autoTable(doc, {
    startY: y,
    margin: { top: MARGIN_TOP, right: MARGIN_RIGHT, bottom: MARGIN_BOTTOM, left: MARGIN_LEFT },
    theme: 'grid',
    styles: {
      font: 'helvetica',
      fontSize: 7.6,
      textColor: [25, 25, 25],
      lineColor: [190, 190, 190],
      lineWidth: 0.2,
      cellPadding: 2.0,
      overflow: 'linebreak',
    },
    columnStyles: {
      0: { fontStyle: 'bold', fillColor: [243, 244, 246], cellWidth: 46 },
      1: { cellWidth: 136 },
    },
    body: [
      [
        'Detection Statistics',
        `${summary.totalUniqueStudents} unique track(s) | ${summary.validObservationsRecorded} valid obs. | ${summary.insufficientObservationsRecorded} insufficient obs.`,
      ],
      ['Gaze Distribution', formatDistributionMap(summary.gazeDistribution)],
      ['Head Pose Distribution', formatDistributionMap(summary.headPoseDistribution)],
      ['Posture Distribution', formatDistributionMap(summary.postureDistribution)],
      ['Eye-Closure Observations', formatDistributionMap(summary.eyeClosureDistribution)],
      ['Expression Distribution', formatDistributionMap(summary.expressionDistribution)],
    ],
  });
  y = setY(getLastAutoTableY(doc, y) + 5);

  const chartTimeline =
    summary.classroomTimeline.length > 0 ? summary.classroomTimeline : timelineHistory;
  y = setY(drawTrendChart(doc, chartTimeline, ensureSpace));
  y = setY(drawDistributionChart(doc, summary, ensureSpace));

  if (includeStudentSummaryTable) {
    y = drawSectionHeading(
      doc,
      '3. Student-Wise Session Summary Table',
      'Summary of every unique anonymous student detected during this session.',
      ensureSpace,
      26
    );
    if (summary.students.length === 0) {
      y = setY(
        drawNoticeBox(
          doc,
          'Not Available — Zero students were detected during this session.',
          ensureSpace
        )
      );
    } else {
      autoTable(doc, {
        startY: y,
        margin: { top: MARGIN_TOP, right: MARGIN_RIGHT, bottom: MARGIN_BOTTOM, left: MARGIN_LEFT },
        theme: 'grid',
        showHead: 'everyPage',
        headStyles: {
          fillColor: [30, 30, 30],
          textColor: [255, 255, 255],
          fontStyle: 'bold',
          fontSize: 7.4,
        },
        styles: {
          font: 'helvetica',
          fontSize: 7.2,
          textColor: [25, 25, 25],
          lineColor: [190, 190, 190],
          lineWidth: 0.2,
          cellPadding: 1.8,
          overflow: 'linebreak',
        },
        head: [
          [
            'Student ID',
            'First - Last Seen',
            'Duration',
            'Valid / Total Obs.',
            'Latest Gaze',
            'Head / Posture',
            'Latest State',
            'Mean Conf.',
          ],
        ],
        body: summary.students.map((rec) => {
          const snap = rec.latestSnapshot;
          const valid = hasValidFaceObservation(snap);
          const confList = rec.timeline
            .map((e) => e.confidencePct)
            .filter((v): v is number => v != null);
          const meanConf =
            confList.length > 0
              ? `${(confList.reduce((a, b) => a + b, 0) / confList.length).toFixed(1)}%`
              : 'N/A';

          return [
            rec.studentId,
            `${rec.firstSeenLabel} - ${rec.lastSeenLabel}`,
            formatDuration(rec.lastSeenMs - rec.firstSeenMs),
            `${rec.validObservations} / ${rec.totalObservations}`,
            valid && snap.gaze_direction !== 'Unable to Determine'
              ? snap.gaze_direction
              : 'Insufficient Evidence',
            `${valid && snap.head_pose && snap.head_pose !== 'Unknown' ? snap.head_pose : 'N/A'} / ${
              snap.posture && snap.posture !== 'Unknown' ? snap.posture : 'N/A'
            }`,
            snap.final_state || 'UNABLE TO DETERMINE',
            meanConf,
          ];
        }),
      });
      setY(getLastAutoTableY(doc, y) + 6);
    }
  }
}

function drawGeminiInsightsSection(
  doc: jsPDF,
  sectionNum: number,
  geminiReport: GeminiReportData | null,
  ensureSpace: (h: number) => number,
  setY: (nextY: number) => number
): number {
  let y = drawSectionHeading(
    doc,
    `${sectionNum}. Gemini AI Pedagogical Insights & Recommendations`,
    'Included only when a validated Gemini AI response is available; never fabricated locally.',
    ensureSpace,
    26
  );

  const hasValidGemini = Boolean(
    geminiReport && geminiReport.available && !geminiReport.fallback_guidance?.is_fallback
  );

  if (!hasValidGemini || !geminiReport) {
    return setY(
      drawNoticeBox(
        doc,
        `AI Insights Not Available${
          geminiReport?.fallback_guidance?.fallback_reason
            ? ` (${geminiReport.fallback_guidance.fallback_reason})`
            : ' — No validated Gemini AI analysis was generated in this session.'
        }`,
        ensureSpace
      )
    );
  }

  const aiRows: Array<[string, string]> = [
    [
      'Engine & Timestamp',
      `${geminiReport.source}${
        geminiReport.analyzed_at ? ` | Analyzed: ${geminiReport.analyzed_at}` : ''
      }`,
    ],
    [
      'Session Summary',
      geminiReport.session_summary || geminiReport.observations_summary || 'Not Available',
    ],
  ];
  if (geminiReport.classroom_observations && geminiReport.classroom_observations.length > 0) {
    aiRows.push([
      'Classroom Observations',
      geminiReport.classroom_observations.map((o) => `- ${o}`).join('\n'),
    ]);
  }
  if (geminiReport.observed_trends && geminiReport.observed_trends.length > 0) {
    aiRows.push([
      'Observed Trends',
      geminiReport.observed_trends.map((t) => `- ${t}`).join('\n'),
    ]);
  }
  if (geminiReport.supporting_timestamps && geminiReport.supporting_timestamps.length > 0) {
    aiRows.push(['Supporting Timestamps', geminiReport.supporting_timestamps.join(', ')]);
  }
  if (geminiReport.student_insights && geminiReport.student_insights.length > 0) {
    aiRows.push([
      'Individual Insights',
      geminiReport.student_insights
        .map(
          (si) =>
            `${si.student_id}: ${si.summary}${
              si.cautious_suggestion ? ` (Suggestion: ${si.cautious_suggestion})` : ''
            }`
        )
        .join('\n'),
    ]);
  }
  if (geminiReport.recommendations && geminiReport.recommendations.length > 0) {
    aiRows.push([
      'Evidence-Based Recommendations',
      geminiReport.recommendations
        .map((r, idx) => {
          const parts = [`${idx + 1}. Action: ${r.recommendation}`];
          if (r.observation) parts.push(`   Observed: ${r.observation}`);
          if (r.supporting_evidence) parts.push(`   Evidence/Time: ${r.supporting_evidence}`);
          if (r.rationale) parts.push(`   Why: ${r.rationale}`);
          if (r.limitation) parts.push(`   Uncertainty: ${r.limitation}`);
          return parts.join('\n');
        })
        .join('\n\n'),
    ]);
  } else if (geminiReport.pedagogical_recommendations?.length > 0) {
    aiRows.push([
      'AI Recommendations',
      geminiReport.pedagogical_recommendations.map((r, i) => `${i + 1}. ${r}`).join('\n'),
    ]);
  }
  if (geminiReport.answer_to_query) {
    aiRows.push(['Answer to Query', geminiReport.answer_to_query]);
  }
  if (geminiReport.confidence_and_data_quality) {
    aiRows.push(['Data Quality & Confidence', geminiReport.confidence_and_data_quality]);
  }
  aiRows.push([
    'AI Limitations',
    geminiReport.limitations || geminiReport.limitations_and_uncertainty || 'Not Available',
  ]);

  autoTable(doc, {
    startY: y,
    margin: { top: MARGIN_TOP, right: MARGIN_RIGHT, bottom: MARGIN_BOTTOM, left: MARGIN_LEFT },
    theme: 'grid',
    showHead: 'everyPage',
    styles: {
      font: 'helvetica',
      fontSize: 7.7,
      textColor: [25, 25, 25],
      lineColor: [190, 190, 190],
      lineWidth: 0.2,
      cellPadding: 2.1,
      overflow: 'linebreak',
    },
    columnStyles: {
      0: { fontStyle: 'bold', fillColor: [243, 244, 246], cellWidth: 46 },
      1: { cellWidth: 136 },
    },
    body: aiRows,
  });
  return setY(getLastAutoTableY(doc, y) + 6);
}

/**
 * Option 1: Overall Classroom Report (Classroom Overview, Analytics Charts,
 * Student-Wise Summary Table, Gemini Classroom Insights, Recommendations & Limitations).
 */
export function buildOverallClassroomPdfDocument(input: PdfReportInput): jsPDF {
  const generatedAt = input.generatedAt ?? new Date();
  const summary = resolveSummary(input, generatedAt);
  const { doc, ensureSpace, setY, getY } = createDocContext();

  setY(
    drawReportTitle(
      doc,
      'EduSense Overall Classroom Observation Report',
      'Classroom Session Telemetry, Trend Analytics & Pedagogical Insights',
      getY()
    )
  );

  drawClassroomOverviewAndAnalytics(doc, input, summary, generatedAt, ensureSpace, setY, true);
  setY(drawGeminiInsightsSection(doc, 4, input.geminiReport, ensureSpace, setY));
  drawScopeDisclaimer(doc, ensureSpace);
  applyHeadersAndFooters(doc, 'Overall Classroom Report', generatedAt);
  return doc;
}

/**
 * Option 2: Individual Student Report for a single specific Student ID.
 */
export function buildIndividualStudentPdfDocument(
  input: PdfReportInput,
  studentId: string
): jsPDF {
  const generatedAt = input.generatedAt ?? new Date();
  const summary = resolveSummary(input, generatedAt);
  const { doc, ensureSpace, setY, getY } = createDocContext();

  setY(
    drawReportTitle(
      doc,
      `EduSense Individual Student Report — ${studentId}`,
      `Session ID: ${summary.sessionId} | Recorded Observation Profile & Chronological Timeline`,
      getY()
    )
  );

  const rec = summary.students.find((s) => s.studentId === studentId);
  if (!rec) {
    setY(
      drawNoticeBox(
        doc,
        `Not Available — No session records found for ${studentId}.`,
        ensureSpace
      )
    );
  } else {
    setY(
      drawStudentProfileSection(
        doc,
        rec,
        summary.faceSnapshotsPermitted,
        ensureSpace,
        input.geminiReport
      )
    );
  }

  drawScopeDisclaimer(doc, ensureSpace);
  applyHeadersAndFooters(doc, `Individual Report (${studentId})`, generatedAt);
  return doc;
}

/**
 * Option 3: All Individual Student Reports Combined (1 dedicated section per student).
 */
export function buildAllStudentsPdfDocument(input: PdfReportInput): jsPDF {
  const generatedAt = input.generatedAt ?? new Date();
  const summary = resolveSummary(input, generatedAt);
  const { doc, ensureSpace, setY, getY } = createDocContext();

  setY(
    drawReportTitle(
      doc,
      'EduSense Individual Student Reports Bundle',
      `Session ${summary.sessionId} | ${summary.totalUniqueStudents} Tracked Student(s)`,
      getY()
    )
  );

  if (summary.students.length === 0) {
    setY(
      drawNoticeBox(
        doc,
        'Not Available — Zero students were detected during this classroom session.',
        ensureSpace
      )
    );
  } else {
    summary.students.forEach((rec, idx) => {
      if (idx > 0) {
        doc.addPage();
        setY(MARGIN_TOP);
      }
      setY(
        drawStudentProfileSection(
          doc,
          rec,
          summary.faceSnapshotsPermitted,
          ensureSpace,
          input.geminiReport
        )
      );
    });
  }

  drawScopeDisclaimer(doc, ensureSpace);
  applyHeadersAndFooters(doc, 'All Individual Student Reports', generatedAt);
  return doc;
}

/**
 * Comprehensive combined report (Classroom Overview + Analytics + Per-Student Profiles & Timelines + Gemini).
 */
export function buildPdfReportDocument(input: PdfReportInput): jsPDF {
  const generatedAt = input.generatedAt ?? new Date();
  const summary = resolveSummary(input, generatedAt);
  const { doc, ensureSpace, setY, getY } = createDocContext();

  setY(
    drawReportTitle(
      doc,
      'EduSense Classroom Engagement & Observation Report',
      'Session Telemetry, Per-Student Chronological Timelines & Multimodal Analytics',
      getY()
    )
  );

  drawClassroomOverviewAndAnalytics(doc, input, summary, generatedAt, ensureSpace, setY, false);

  let y = drawSectionHeading(
    doc,
    '3. Individual Student Reports & Chronological Timelines',
    'Separate anonymous profile, representative face snapshot (when permitted), and timestamped timeline for every student.',
    ensureSpace,
    30
  );
  setY(y);

  if (summary.students.length === 0) {
    setY(
      drawNoticeBox(
        doc,
        'Not Available — Zero students were detected during this classroom session.',
        ensureSpace
      )
    );
  } else {
    for (const rec of summary.students) {
      setY(
        drawStudentProfileSection(
          doc,
          rec,
          summary.faceSnapshotsPermitted,
          ensureSpace,
          input.geminiReport
        )
      );
    }
  }

  setY(drawGeminiInsightsSection(doc, 4, input.geminiReport, ensureSpace, setY));
  drawScopeDisclaimer(doc, ensureSpace);
  applyHeadersAndFooters(doc, 'Classroom Engagement & Observation Report', generatedAt);
  return doc;
}

function saveBuiltPdf(
  docBuilder: () => jsPDF,
  filename: string,
  reportType: PdfDownloadResult['reportType'],
  saveHandler?: (doc: jsPDF, filename: string) => void
): PdfDownloadResult {
  try {
    const doc = docBuilder();
    const pageCount = doc.getNumberOfPages();
    if (saveHandler) {
      saveHandler(doc, filename);
    } else {
      doc.save(filename);
    }
    return { success: true, filename, pageCount, reportType };
  } catch (err) {
    return {
      success: false,
      filename,
      pageCount: 0,
      reportType,
      error: err instanceof Error ? err.message : 'Unknown error while generating PDF report.',
    };
  }
}

export function downloadOverallReport(input: PdfReportInput): PdfDownloadResult {
  const generatedAt = input.generatedAt ?? new Date();
  return saveBuiltPdf(
    () => buildOverallClassroomPdfDocument({ ...input, generatedAt }),
    buildFilename('EduSense_Overall_Report', generatedAt),
    'overall',
    input.saveHandler
  );
}

export function downloadIndividualStudentReport(
  input: PdfReportInput,
  studentId: string
): PdfDownloadResult {
  const generatedAt = input.generatedAt ?? new Date();
  const safeId = studentId.replace(/[^A-Za-z0-9_-]+/g, '_');
  return saveBuiltPdf(
    () => buildIndividualStudentPdfDocument({ ...input, generatedAt }, studentId),
    buildFilename(`EduSense_${safeId}_Report`, generatedAt),
    'individual',
    input.saveHandler
  );
}

export function downloadAllStudentsReport(input: PdfReportInput): PdfDownloadResult {
  const generatedAt = input.generatedAt ?? new Date();
  return saveBuiltPdf(
    () => buildAllStudentsPdfDocument({ ...input, generatedAt }),
    buildFilename('EduSense_All_Students_Report', generatedAt),
    'all_students',
    input.saveHandler
  );
}

export function downloadClassroomPdfReport(input: PdfReportInput): PdfDownloadResult {
  const generatedAt = input.generatedAt ?? new Date();
  return saveBuiltPdf(
    () => buildPdfReportDocument({ ...input, generatedAt }),
    buildFilename('EduSense_Classroom_Report', generatedAt),
    'combined',
    input.saveHandler
  );
}
