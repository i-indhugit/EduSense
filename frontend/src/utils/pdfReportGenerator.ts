import { jsPDF } from 'jspdf';
import autoTable from 'jspdf-autotable';
import { ClassroomMetrics, StudentAnalytics, TimelinePoint } from '../types/analytics';
import { GeminiReportData } from '../components/GeminiInsightsPanel';

export interface PdfReportInput {
  metrics: ClassroomMetrics;
  timelineHistory: TimelinePoint[];
  geminiReport: GeminiReportData | null;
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

function buildFilename(date: Date): string {
  const pad = (n: number) => String(n).padStart(2, '0');
  const y = date.getFullYear();
  const m = pad(date.getMonth() + 1);
  const d = pad(date.getDate());
  const hh = pad(date.getHours());
  const mm = pad(date.getMinutes());
  const ss = pad(date.getSeconds());
  return `EduSense_Classroom_Report_${y}-${m}-${d}_${hh}-${mm}-${ss}.pdf`;
}

function hasValidFaceObservation(s: StudentAnalytics): boolean {
  return Boolean(s.face_detected) && s.final_state !== 'UNABLE TO DETERMINE';
}

function countByCategory(items: string[]): Array<{ label: string; count: number }> {
  const map = new Map<string, number>();
  for (const item of items) {
    const key = item && item.trim() ? item.trim() : 'Not Available';
    map.set(key, (map.get(key) ?? 0) + 1);
  }
  return Array.from(map.entries())
    .map(([label, count]) => ({ label, count }))
    .sort((a, b) => b.count - a.count);
}

function formatBreakdownSummary(entries: Array<{ label: string; count: number }>, total: number): string {
  if (total === 0 || entries.length === 0) return 'Not Available';
  return entries
    .map((e) => `${e.label}: ${e.count} (${Math.round((e.count / total) * 100)}%)`)
    .join(' | ');
}

function getLastAutoTableY(doc: jsPDF, fallbackY: number): number {
  const last = (doc as unknown as { lastAutoTable?: { finalY?: number } }).lastAutoTable;
  return last && typeof last.finalY === 'number' ? last.finalY : fallbackY;
}

function drawSectionHeading(
  doc: jsPDF,
  title: string,
  subtitle: string | null,
  y: number,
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
  doc.setDrawColor(60, 60, 60);
  doc.setLineWidth(0.35);
  doc.line(MARGIN_LEFT, curY, MARGIN_LEFT + CONTENT_WIDTH, curY);

  if (subtitle) {
    curY += 4.5;
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8.5);
    doc.setTextColor(85, 85, 85);
    doc.text(subtitle, MARGIN_LEFT, curY);
  }

  return curY + 5;
}

function drawUnavailableBox(doc: jsPDF, message: string, y: number, ensureSpace: (h: number) => number): number {
  const curY = ensureSpace(14);
  doc.setDrawColor(180, 180, 180);
  doc.setFillColor(247, 247, 247);
  doc.rect(MARGIN_LEFT, curY, CONTENT_WIDTH, 11, 'FD');

  doc.setFont('helvetica', 'italic');
  doc.setFontSize(8.5);
  doc.setTextColor(80, 80, 80);
  doc.text(message, MARGIN_LEFT + 3, curY + 6.8);
  return curY + 15;
}

function drawTrendChart(
  doc: jsPDF,
  timeline: TimelinePoint[],
  startY: number,
  ensureSpace: (h: number) => number
): number {
  const boxHeight = 66;
  const curY = ensureSpace(boxHeight + 6);

  doc.setDrawColor(170, 170, 170);
  doc.setFillColor(255, 255, 255);
  doc.rect(MARGIN_LEFT, curY, CONTENT_WIDTH, boxHeight, 'FD');

  doc.setFont('helvetica', 'bold');
  doc.setFontSize(9);
  doc.setTextColor(20, 20, 20);
  doc.text('Figure 1. Live Session Trend (Observed Attention Est. & Engagement Est. %)', MARGIN_LEFT + 3, curY + 5.5);

  if (timeline.length === 0) {
    doc.setFont('helvetica', 'italic');
    doc.setFontSize(8.5);
    doc.setTextColor(100, 100, 100);
    doc.text(
      'Not Available — Insufficient live classroom trend samples recorded during this session.',
      MARGIN_LEFT + CONTENT_WIDTH / 2,
      curY + boxHeight / 2 + 2,
      { align: 'center' }
    );
    return curY + boxHeight + 5;
  }

  // Legend on dedicated sub-row so it never collides with title
  const legendY = curY + 10.5;
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(7.5);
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

  // Plot area
  const plotX = MARGIN_LEFT + 14;
  const plotY = curY + 15.5;
  const plotW = CONTENT_WIDTH - 20;
  const plotH = boxHeight - 26.5;

  // Grid lines and Y labels
  doc.setFontSize(7);
  doc.setTextColor(90, 90, 90);
  for (const pct of [0, 25, 50, 75, 100]) {
    const gy = plotY + plotH - (pct / 100) * plotH;
    doc.setDrawColor(pct === 0 ? 120 : 215, pct === 0 ? 120 : 215, pct === 0 ? 120 : 215);
    doc.setLineWidth(pct === 0 ? 0.35 : 0.2);
    doc.line(plotX, gy, plotX + plotW, gy);
    doc.text(`${pct}%`, plotX - 2, gy + 1, { align: 'right' });
  }

  // Y axis
  doc.setDrawColor(120, 120, 120);
  doc.setLineWidth(0.35);
  doc.line(plotX, plotY, plotX, plotY + plotH);

  const n = timeline.length;
  const xForIdx = (idx: number) => (n === 1 ? plotX + plotW / 2 : plotX + (idx / (n - 1)) * plotW);
  const yForPct = (val: number) => plotY + plotH - (Math.max(0, Math.min(100, val)) / 100) * plotH;

  // Engagement dashed line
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

  // Attention solid black line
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

  // X-axis timestamp labels (first, middle, last)
  doc.setFontSize(7);
  doc.setTextColor(80, 80, 80);
  const labelIndices = n === 1 ? [0] : n === 2 ? [0, 1] : [0, Math.floor((n - 1) / 2), n - 1];
  for (const idx of labelIndices) {
    const align = idx === 0 && n > 1 ? 'left' : idx === n - 1 && n > 1 ? 'right' : 'center';
    doc.text(timeline[idx].time || '', xForIdx(idx), plotY + plotH + 4.8, { align });
  }
  doc.text(`Samples: ${n}`, plotX + plotW, plotY + plotH + 8.5, { align: 'right' });

  return curY + boxHeight + 5;
}

function drawDistributionChart(
  doc: jsPDF,
  students: StudentAnalytics[],
  startY: number,
  ensureSpace: (h: number) => number
): number {
  const states = countByCategory(students.map((s) => s.final_state || s.status || 'UNABLE TO DETERMINE'));
  const expressions = countByCategory(students.map((s) => s.emotion || 'Unable to Determine'));

  const maxRows = Math.max(1, Math.min(6, Math.max(states.length, expressions.length)));
  const boxHeight = students.length === 0 ? 32 : 20 + maxRows * 7.5;
  const curY = ensureSpace(boxHeight + 6);

  doc.setDrawColor(170, 170, 170);
  doc.setFillColor(255, 255, 255);
  doc.rect(MARGIN_LEFT, curY, CONTENT_WIDTH, boxHeight, 'FD');

  doc.setFont('helvetica', 'bold');
  doc.setFontSize(9);
  doc.setTextColor(20, 20, 20);
  doc.text(
    'Figure 2. Behavioral State & Observed Facial Expression Distribution',
    MARGIN_LEFT + 3,
    curY + 6
  );

  if (students.length === 0) {
    doc.setFont('helvetica', 'italic');
    doc.setFontSize(8.5);
    doc.setTextColor(100, 100, 100);
    doc.text(
      'Not Available — No active student tracks detected in current frame.',
      MARGIN_LEFT + CONTENT_WIDTH / 2,
      curY + 20,
      { align: 'center' }
    );
    return curY + boxHeight + 5;
  }

  const drawBarColumn = (
    colTitle: string,
    items: Array<{ label: string; count: number }>,
    colX: number,
    colW: number
  ) => {
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(8);
    doc.setTextColor(50, 50, 50);
    doc.text(colTitle, colX, curY + 12.5);

      const maxCount = Math.max(1, ...items.map((i) => i.count));
    const labelW = 39;
    const barMaxW = colW - labelW - 15;
    let ry = curY + 18;

    for (const item of items.slice(0, 6)) {
      const pct = Math.round((item.count / students.length) * 100);
      const shortLabel = item.label.length > 20 ? `${item.label.slice(0, 18)}..` : item.label;

      doc.setFont('helvetica', 'normal');
      doc.setFontSize(7.2);
      doc.setTextColor(30, 30, 30);
      doc.text(shortLabel, colX, ry);

      // Bar background track
      const bx = colX + labelW;
      doc.setDrawColor(215, 215, 215);
      doc.setFillColor(244, 244, 244);
      doc.rect(bx, ry - 3.2, barMaxW, 3.8, 'FD');

      // Actual count bar
      const bw = Math.max(1.5, (item.count / maxCount) * barMaxW);
      doc.setFillColor(55, 55, 55);
      doc.rect(bx, ry - 3.2, bw, 3.8, 'F');

      doc.setFont('helvetica', 'bold');
      doc.setFontSize(7);
      doc.text(`${item.count} (${pct}%)`, bx + barMaxW + 2, ry);
      ry += 7.2;
    }
  };

  const halfW = (CONTENT_WIDTH - 12) / 2;
  drawBarColumn('Engagement States', states, MARGIN_LEFT + 3, halfW);
  drawBarColumn('Facial Expressions', expressions, MARGIN_LEFT + 6 + halfW, halfW);

  return curY + boxHeight + 5;
}

export function buildPdfReportDocument(input: PdfReportInput): jsPDF {
  const {
    metrics,
    timelineHistory,
    geminiReport,
    sessionId,
    sessionStartedAt,
    generatedAt = new Date(),
    mediaSourceLabel = 'Browser Camera / Local Feed',
  } = input;

  const doc = new jsPDF({
    orientation: 'portrait',
    unit: 'mm',
    format: 'a4',
    compress: true,
  });

  const students: StudentAnalytics[] = metrics.students || [];
  const activeTracks = metrics.active_tracks ?? students.length;
  const detectedPersons = metrics.live_detected_persons ?? students.length;
  const validFaces = metrics.valid_face_count ?? students.filter((s) => s.face_detected).length;
  const insufficientCount = Math.max(0, activeTracks - validFaces);
  const phoneCount =
    metrics.phone_distraction_count ?? students.filter((s) => Boolean(s.phone_detected)).length;

  let y = MARGIN_TOP;

  const ensureSpace = (neededHeight: number): number => {
    if (y + neededHeight > PAGE_HEIGHT - MARGIN_BOTTOM) {
      doc.addPage();
      y = MARGIN_TOP;
    }
    return y;
  };

  // --- Title Block ---
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(16);
  doc.setTextColor(17, 17, 17);
  doc.text('EduSense Classroom Engagement & Observation Report', MARGIN_LEFT, y);

  y += 5.5;
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(9);
  doc.setTextColor(75, 75, 75);
  doc.text(
    'Automated Browser-Side Multimodal Telemetry Summary (Privacy-Preserving Anonymous Tracking)',
    MARGIN_LEFT,
    y
  );

  y += 3;
  doc.setDrawColor(17, 17, 17);
  doc.setLineWidth(0.6);
  doc.line(MARGIN_LEFT, y, MARGIN_LEFT + CONTENT_WIDTH, y);
  y += 5;

  // --- Session & Cohort Metadata Table ---
  autoTable(doc, {
    startY: y,
    margin: { top: MARGIN_TOP, right: MARGIN_RIGHT, bottom: MARGIN_BOTTOM, left: MARGIN_LEFT },
    theme: 'grid',
    styles: {
      font: 'helvetica',
      fontSize: 8.2,
      textColor: [25, 25, 25],
      lineColor: [190, 190, 190],
      lineWidth: 0.2,
      cellPadding: 2.2,
    },
    columnStyles: {
      0: { fontStyle: 'bold', fillColor: [243, 244, 246], cellWidth: 42 },
      1: { cellWidth: 49 },
      2: { fontStyle: 'bold', fillColor: [243, 244, 246], cellWidth: 45 },
      3: { cellWidth: 46 },
    },
    body: [
      ['Session ID', sessionId, 'Report Generated', formatDateTime(generatedAt)],
      ['Session Date & Time', formatDateTime(sessionStartedAt), 'Input Source', mediaSourceLabel],
      ['Detected Persons', String(detectedPersons), 'Active Student Tracks', String(activeTracks)],
      [
        'Valid Face Observations',
        String(validFaces),
        'Insufficient Evidence',
        String(insufficientCount),
      ],
    ],
  });
  y = getLastAutoTableY(doc, y) + 7;

  // --- 1. Classroom Engagement-Related Statistics ---
  y = drawSectionHeading(
    doc,
    '1. Classroom Engagement-Related Statistics',
    'Aggregate metrics matching live dashboard telemetry. Unavailable observations are marked explicitly.',
    y,
    ensureSpace
  );

  const hasClassroomFaceObs = validFaces > 0;
  const attDisplay = hasClassroomFaceObs
    ? `${metrics.avg_attention.toFixed(1)}%`
    : `Not Available (Dashboard: ${metrics.avg_attention.toFixed(1)}%)`;
  const engDisplay = hasClassroomFaceObs
    ? `${metrics.avg_engagement.toFixed(1)}%`
    : `Not Available (Dashboard: ${metrics.avg_engagement.toFixed(1)}%)`;
  const partDisplay =
    students.length > 0
      ? `${metrics.avg_participation.toFixed(1)}%`
      : `Not Available (Dashboard: ${metrics.avg_participation.toFixed(1)}%)`;
  const confDisplay = hasClassroomFaceObs
    ? `${metrics.avg_confusion.toFixed(1)} / 100`
    : `Not Available (Dashboard: ${metrics.avg_confusion.toFixed(1)})`;

  autoTable(doc, {
    startY: y,
    margin: { top: MARGIN_TOP, right: MARGIN_RIGHT, bottom: MARGIN_BOTTOM, left: MARGIN_LEFT },
    theme: 'grid',
    headStyles: {
      fillColor: [30, 30, 30],
      textColor: [255, 255, 255],
      fontStyle: 'bold',
      fontSize: 8.2,
    },
    styles: {
      font: 'helvetica',
      fontSize: 8.2,
      textColor: [25, 25, 25],
      lineColor: [190, 190, 190],
      lineWidth: 0.2,
      cellPadding: 2.2,
    },
    head: [['Classroom Metric', 'Observed Value', 'Classroom Metric', 'Observed Value']],
    body: [
      [
        'EduSense Classroom Index (ECI)',
        `${metrics.eci_score.toFixed(1)} (${metrics.eci_status})`,
        'Raised Hands Count',
        `${metrics.hand_raise_count} student(s)`,
      ],
      [
        'Average Attention Est.',
        attDisplay,
        'Drowsiness Flagged Count',
        hasClassroomFaceObs ? `${metrics.drowsy_count} student(s)` : 'Not Available',
      ],
      [
        'Average Engagement Est.',
        engDisplay,
        'Phone / Device Distraction',
        students.length > 0 ? `${phoneCount} student(s)` : 'Not Available',
      ],
      [
        'Average Participation Est.',
        partDisplay,
        'Average Confusion Index',
        confDisplay,
      ],
    ],
  });
  y = getLastAutoTableY(doc, y) + 7;

  // --- 2. Individual Student Observations ---
  y = drawSectionHeading(
    doc,
    '2. Individual Student Observations & Tracking IDs',
    'Per-student anonymous track measurements from the active observation snapshot.',
    y,
    ensureSpace
  );

  if (students.length === 0) {
    y = drawUnavailableBox(
      doc,
      'Not Available — Zero students are currently detected in the classroom feed.',
      y,
      ensureSpace
    );
  } else {
    autoTable(doc, {
      startY: y,
      margin: { top: MARGIN_TOP, right: MARGIN_RIGHT, bottom: MARGIN_BOTTOM, left: MARGIN_LEFT },
      theme: 'grid',
      headStyles: {
        fillColor: [30, 30, 30],
        textColor: [255, 255, 255],
        fontStyle: 'bold',
        fontSize: 7.8,
      },
      styles: {
        font: 'helvetica',
        fontSize: 7.5,
        textColor: [25, 25, 25],
        lineColor: [190, 190, 190],
        lineWidth: 0.2,
        cellPadding: 2,
        overflow: 'linebreak',
      },
      columnStyles: {
        0: { cellWidth: 21 },
        1: { cellWidth: 33 },
      },
      head: [
        [
          'Track ID',
          'Observed State',
          'Attention Est.',
          'Engagement Est.',
          'Expression',
          'Hand Raised',
          'Phone / Screen',
          'Conf.',
        ],
      ],
      body: students.map((s) => {
        const valid = hasValidFaceObservation(s);
        const stateText = s.final_state || s.status || 'UNABLE TO DETERMINE';
        const attText = valid ? `${s.attention_pct.toFixed(1)}%` : 'Insufficient Evidence';
        const engText = valid ? `${s.engagement_pct.toFixed(1)}%` : 'Insufficient Evidence';
        const exprText =
          valid && s.emotion && s.emotion !== 'Unable to Determine' ? s.emotion : 'Not Available';
        const handText =
          s.pose_visible === false && !s.hand_raised
            ? 'Not Available'
            : s.hand_raised
            ? 'Yes'
            : 'No';
        const phoneText = s.phone_detected
          ? s.screen_glow_detected
            ? 'Screen Glow'
            : 'Detected'
          : valid
          ? 'None'
          : 'Not Available';
        const confText =
          valid && s.confidence_pct != null ? `${s.confidence_pct.toFixed(1)}%` : 'Not Available';

        return [
          s.student_id,
          stateText,
          attText,
          engText,
          exprText,
          handText,
          phoneText,
          confText,
        ];
      }),
    });
    y = getLastAutoTableY(doc, y) + 7;
  }

  // --- 3. Gaze Direction, Head Pose & Posture Analysis ---
  y = drawSectionHeading(
    doc,
    '3. Gaze Direction, Head Pose & Posture Analysis',
    'Spatial orientation and upper-body posture observations per tracked student.',
    y,
    ensureSpace
  );

  if (students.length === 0) {
    y = drawUnavailableBox(
      doc,
      'Not Available — Gaze, head pose, and posture observations require detected students.',
      y,
      ensureSpace
    );
  } else {
    const gazeSummary = formatBreakdownSummary(
      countByCategory(
        students.map((s) =>
          hasValidFaceObservation(s) && s.gaze_direction !== 'Unable to Determine'
            ? s.gaze_direction
            : 'Insufficient Evidence'
        )
      ),
      students.length
    );
    const headSummary = formatBreakdownSummary(
      countByCategory(
        students.map((s) =>
          hasValidFaceObservation(s) && s.head_pose && s.head_pose !== 'Unknown'
            ? s.head_pose
            : 'Not Available'
        )
      ),
      students.length
    );
    const postureSummary = formatBreakdownSummary(
      countByCategory(
        students.map((s) => (s.posture && s.posture !== 'Unknown' ? s.posture : 'Not Available'))
      ),
      students.length
    );

    autoTable(doc, {
      startY: y,
      margin: { top: MARGIN_TOP, right: MARGIN_RIGHT, bottom: MARGIN_BOTTOM, left: MARGIN_LEFT },
      theme: 'grid',
      styles: {
        font: 'helvetica',
        fontSize: 7.8,
        textColor: [25, 25, 25],
        lineColor: [190, 190, 190],
        lineWidth: 0.2,
        cellPadding: 2,
        overflow: 'linebreak',
      },
      columnStyles: {
        0: { fontStyle: 'bold', fillColor: [243, 244, 246], cellWidth: 46 },
        1: { cellWidth: 136 },
      },
      body: [
        ['Gaze Distribution', gazeSummary],
        ['Head Pose Distribution', headSummary],
        ['Posture Distribution', postureSummary],
      ],
    });
    y = getLastAutoTableY(doc, y) + 4;

    autoTable(doc, {
      startY: y,
      margin: { top: MARGIN_TOP, right: MARGIN_RIGHT, bottom: MARGIN_BOTTOM, left: MARGIN_LEFT },
      theme: 'grid',
      headStyles: {
        fillColor: [30, 30, 30],
        textColor: [255, 255, 255],
        fontStyle: 'bold',
        fontSize: 7.8,
      },
      styles: {
        font: 'helvetica',
        fontSize: 7.5,
        textColor: [25, 25, 25],
        lineColor: [190, 190, 190],
        lineWidth: 0.2,
        cellPadding: 2,
        overflow: 'linebreak',
      },
      columnStyles: {
        0: { cellWidth: 22 },
      },
      head: [
        [
          'Track ID',
          'Gaze Direction',
          'Gaze Vector',
          'Head Pose',
          'Head Angles (Pitch / Yaw / Roll)',
          'Posture',
        ],
      ],
      body: students.map((s) => {
        const valid = hasValidFaceObservation(s);
        const gazeDir =
          valid && s.gaze_direction && s.gaze_direction !== 'Unable to Determine'
            ? s.gaze_direction
            : 'Insufficient Evidence';
        const gazeVec = valid && s.gaze_vector ? s.gaze_vector : 'Not Available';
        const headPose =
          valid && s.head_pose && s.head_pose !== 'Unknown' ? s.head_pose : 'Not Available';
        const angles =
          valid && s.pitch_deg != null && s.yaw_deg != null
            ? `${s.pitch_deg.toFixed(1)}° / ${s.yaw_deg.toFixed(1)}° / ${(s.roll_deg ?? 0).toFixed(1)}°`
            : 'Not Available';
        const posture = s.posture && s.posture !== 'Unknown' ? s.posture : 'Not Available';
        return [s.student_id, gazeDir, gazeVec, headPose, angles, posture];
      }),
    });
    y = getLastAutoTableY(doc, y) + 7;
  }

  // --- 4. Drowsiness-Related Observations ---
  y = drawSectionHeading(
    doc,
    '4. Drowsiness-Related Observations',
    'Eye Aspect Ratio (EAR), PERCLOS eyelid closure ratio, and observable yawning indicators.',
    y,
    ensureSpace
  );

  if (students.length === 0) {
    y = drawUnavailableBox(
      doc,
      'Not Available — Drowsiness telemetry requires active student face observations.',
      y,
      ensureSpace
    );
  } else {
    autoTable(doc, {
      startY: y,
      margin: { top: MARGIN_TOP, right: MARGIN_RIGHT, bottom: MARGIN_BOTTOM, left: MARGIN_LEFT },
      theme: 'grid',
      headStyles: {
        fillColor: [30, 30, 30],
        textColor: [255, 255, 255],
        fontStyle: 'bold',
        fontSize: 7.8,
      },
      styles: {
        font: 'helvetica',
        fontSize: 7.5,
        textColor: [25, 25, 25],
        lineColor: [190, 190, 190],
        lineWidth: 0.2,
        cellPadding: 2,
        overflow: 'linebreak',
      },
      columnStyles: {
        0: { cellWidth: 21 },
        1: { cellWidth: 33 },
      },
      head: [['Track ID', 'Drowsiness Status', 'EAR Value', 'PERCLOS', 'Yawning', 'Behavioral Rationale']],
      body: students.map((s) => {
        const valid = hasValidFaceObservation(s);
        const status = !valid
          ? 'Insufficient Evidence'
          : s.is_drowsy
          ? 'Drowsy (Flagged)'
          : 'Alert (Eyes Open)';
        const ear = valid && s.ear_value != null && s.ear_value > 0 ? s.ear_value.toFixed(3) : 'Not Available';
        const perclos = valid && s.perclos_pct != null ? `${s.perclos_pct.toFixed(1)}%` : 'Not Available';
        const yawn = !valid ? 'Not Available' : s.is_yawning ? 'Observed' : 'None';
        const rationale = s.reason_for_state || 'Not Available';
        return [s.student_id, status, ear, perclos, yawn, rationale];
      }),
    });
    y = getLastAutoTableY(doc, y) + 7;
  }

  // --- 5. Classroom Analytics Charts & Graphs ---
  y = drawSectionHeading(
    doc,
    '5. Classroom Analytics Charts & Graphs',
    'Visual representation of actual session trend history and cohort state distribution.',
    y,
    ensureSpace,
    68
  );
  y = drawTrendChart(doc, timelineHistory, y, ensureSpace);
  y = drawDistributionChart(doc, students, y, ensureSpace);
  y += 2;

  // --- 6. AI-Generated Classroom Summary & Pedagogical Recommendations ---
  y = drawSectionHeading(
    doc,
    '6. AI-Generated Classroom Summary & Pedagogical Insights',
    'Aggregated teacher insights and real-time classroom recommendations.',
    y,
    ensureSpace
  );

  const activeRecs = metrics.recommendations || [];
  if (activeRecs.length > 0) {
    autoTable(doc, {
      startY: y,
      margin: { top: MARGIN_TOP, right: MARGIN_RIGHT, bottom: MARGIN_BOTTOM, left: MARGIN_LEFT },
      theme: 'grid',
      headStyles: {
        fillColor: [30, 30, 30],
        textColor: [255, 255, 255],
        fontStyle: 'bold',
        fontSize: 7.8,
      },
      styles: {
        font: 'helvetica',
        fontSize: 7.5,
        textColor: [25, 25, 25],
        lineColor: [190, 190, 190],
        lineWidth: 0.2,
        cellPadding: 2,
        overflow: 'linebreak',
      },
      columnStyles: {
        0: { cellWidth: 18 },
        1: { cellWidth: 38 },
      },
      head: [['Priority', 'Alert Title', 'Observed Message', 'Suggested Action']],
      body: activeRecs.map((r) => [r.severity, r.title, r.message, r.action]),
    });
    y = getLastAutoTableY(doc, y) + 5;
  }

  if (geminiReport) {
    const aiRows: Array<[string, string]> = [
      ['Headline', geminiReport.headline || 'Not Available'],
      ['Engine Source', geminiReport.source || 'Not Available'],
      ['Observations Summary', geminiReport.observations_summary || 'Not Available'],
    ];
    if (geminiReport.answer_to_query) {
      aiRows.push(['Answer to Teacher Query', geminiReport.answer_to_query]);
    }
    if (geminiReport.pedagogical_recommendations?.length > 0) {
      aiRows.push([
        'Pedagogical Recommendations',
        geminiReport.pedagogical_recommendations.map((r, i) => `${i + 1}. ${r}`).join('\n'),
      ]);
    }
    aiRows.push([
      'AI Limitations Note',
      geminiReport.limitations_and_uncertainty || 'Not Available',
    ]);

    autoTable(doc, {
      startY: y,
      margin: { top: MARGIN_TOP, right: MARGIN_RIGHT, bottom: MARGIN_BOTTOM, left: MARGIN_LEFT },
      theme: 'grid',
      styles: {
        font: 'helvetica',
        fontSize: 7.8,
        textColor: [25, 25, 25],
        lineColor: [190, 190, 190],
        lineWidth: 0.2,
        cellPadding: 2.2,
        overflow: 'linebreak',
      },
      columnStyles: {
        0: { fontStyle: 'bold', fillColor: [243, 244, 246], cellWidth: 46 },
        1: { cellWidth: 136 },
      },
      body: aiRows,
    });
    y = getLastAutoTableY(doc, y) + 7;
  } else {
    y = drawUnavailableBox(
      doc,
      'AI-Generated Summary: Not Available (Click "Generate Insight" in Gemini Insights before export to include).',
      y,
      ensureSpace
    );
  }

  // --- 7. Overall Session Summary & Methodology Disclaimer ---
  y = drawSectionHeading(
    doc,
    '7. Overall Session Summary & Scope Disclaimer',
    null,
    y,
    ensureSpace
  );

  const summaryParagraph =
    students.length === 0
      ? `Session ${sessionId} recorded 0 active student tracks at report generation time (${formatDateTime(
          generatedAt
        )}). No facial or behavioral metrics were available to compute classroom engagement aggregates.`
      : validFaces === 0
      ? `Session ${sessionId} tracked ${activeTracks} student(s) (${detectedPersons} detected person(s)), with 0 valid facial observations due to occlusion, camera angle, or lighting constraints. Quantitative attention, gaze, and drowsiness metrics are marked as Insufficient Evidence.`
      : `Session ${sessionId} tracked ${activeTracks} student(s) with ${validFaces} valid facial observation(s) and ${insufficientCount} track(s) lacking sufficient visual evidence. Across valid observations, the EduSense Classroom Index (ECI) was ${metrics.eci_score.toFixed(
          1
        )} (${metrics.eci_status}), with mean observed attention behavior of ${metrics.avg_attention.toFixed(
          1
        )}%, mean engagement estimate of ${metrics.avg_engagement.toFixed(
          1
        )}%, confusion index of ${metrics.avg_confusion.toFixed(1)}, ${metrics.drowsy_count} drowsiness cue(s), ${phoneCount} phone distraction cue(s), and ${metrics.hand_raise_count} raised hand(s).`;

  const disclaimerText =
    'Methodological Scope & Ethical Notice: EduSense metrics represent automated estimations of observable visual cues (gaze direction, head orientation, upper-body posture, facial landmarks, and device proximity) processed locally in the browser. These behavioral cues do NOT represent definitive measurements of psychological attention, cognitive learning, or academic comprehension.';

  doc.setFont('helvetica', 'normal');
  doc.setFontSize(8.5);
  const summaryLines: string[] = doc.splitTextToSize(summaryParagraph, CONTENT_WIDTH - 4);
  const disclaimerLines: string[] = doc.splitTextToSize(disclaimerText, CONTENT_WIDTH - 6);
  const blockH = summaryLines.length * 4.2 + disclaimerLines.length * 4.0 + 12;

  y = ensureSpace(blockH);
  doc.setTextColor(25, 25, 25);
  doc.text(summaryLines, MARGIN_LEFT, y);
  y += summaryLines.length * 4.2 + 3;

  const discBoxH = disclaimerLines.length * 4.0 + 5;
  doc.setDrawColor(160, 160, 160);
  doc.setFillColor(245, 245, 245);
  doc.rect(MARGIN_LEFT, y, CONTENT_WIDTH, discBoxH, 'FD');
  doc.setFont('helvetica', 'italic');
  doc.setFontSize(8);
  doc.setTextColor(65, 65, 65);
  doc.text(disclaimerLines, MARGIN_LEFT + 3, y + 4.5);

  // --- Running Header & Footer with Page Numbers across ALL pages ---
  const totalPages = doc.getNumberOfPages();
  const headerStamp = formatDateTime(generatedAt);

  for (let p = 1; p <= totalPages; p++) {
    doc.setPage(p);

    // Header
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(9);
    doc.setTextColor(17, 17, 17);
    doc.text('EduSense', MARGIN_LEFT, 11);

    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8);
    doc.setTextColor(90, 90, 90);
    doc.text('Classroom Engagement & Observation Report', MARGIN_LEFT + 18, 11);
    doc.text(`Generated: ${headerStamp}`, PAGE_WIDTH - MARGIN_RIGHT, 11, { align: 'right' });

    doc.setDrawColor(180, 180, 180);
    doc.setLineWidth(0.25);
    doc.line(MARGIN_LEFT, 14, PAGE_WIDTH - MARGIN_RIGHT, 14);

    // Footer
    doc.setDrawColor(180, 180, 180);
    doc.setLineWidth(0.25);
    doc.line(MARGIN_LEFT, PAGE_HEIGHT - 15, PAGE_WIDTH - MARGIN_RIGHT, PAGE_HEIGHT - 15);

    doc.setFont('helvetica', 'normal');
    doc.setFontSize(7.2);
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

  return doc;
}

export function downloadClassroomPdfReport(input: PdfReportInput): PdfDownloadResult {
  const generatedAt = input.generatedAt ?? new Date();
  const filename = buildFilename(generatedAt);

  try {
    const doc = buildPdfReportDocument({ ...input, generatedAt });
    const pageCount = doc.getNumberOfPages();
    if (input.saveHandler) {
      input.saveHandler(doc, filename);
    } else {
      doc.save(filename);
    }
    return {
      success: true,
      filename,
      pageCount,
    };
  } catch (err) {
    return {
      success: false,
      filename,
      pageCount: 0,
      error: err instanceof Error ? err.message : 'Unknown error while generating PDF report.',
    };
  }
}
