import React from 'react';
import { StudentAnalytics, StudentSessionRecord } from '../types/analytics';
import {
  ShieldCheck,
  Brain,
  Sparkles,
  CheckCircle2,
  Compass,
  ArrowLeft,
  User,
  FileDown,
  Clock,
  AlertTriangle,
} from 'lucide-react';
import { formatDuration, formatTimelineTimestamp } from '../ai/sessionRecorder';

interface SingleStudentViewProps {
  focusedStudentId: string | null;
  student: StudentAnalytics | null;
  sessionRecord?: StudentSessionRecord | null;
  faceSnapshotsPermitted?: boolean;
  isTemporarilyUnavailable?: boolean;
  onBackToClassroom?: () => void;
  onDownloadIndividualPdf?: (studentId: string) => void;
  downloadingPdf?: boolean;
  frame?: string;
}

export const SingleStudentView: React.FC<SingleStudentViewProps> = ({
  focusedStudentId,
  student,
  sessionRecord = null,
  faceSnapshotsPermitted = true,
  isTemporarilyUnavailable = false,
  onBackToClassroom,
  onDownloadIndividualPdf,
  downloadingPdf = false,
  frame,
}) => {
  const displayStudentId = focusedStudentId || student?.student_id || sessionRecord?.studentId || null;
  const activeOrHistorical = student || sessionRecord?.latestSnapshot || null;

  // Empty state: genuinely no student selected yet
  if (!displayStudentId) {
    return (
      <div className="panel-card rounded-xl p-8 border border-zinc-800 text-center space-y-4">
        <div className="mx-auto w-12 h-12 rounded-full bg-zinc-900 border border-zinc-700 flex items-center justify-center">
          <User className="w-6 h-6 text-zinc-400" />
        </div>
        <div className="space-y-1">
          <h3 className="text-sm font-bold text-white">No Student Selected or Currently Detected</h3>
          <p className="text-xs text-zinc-400 max-w-md mx-auto">
            Start the camera or upload media in Classroom View, then click any student card to inspect their live observations, snapshot, and timeline here.
          </p>
        </div>
        {onBackToClassroom && (
          <button
            type="button"
            onClick={onBackToClassroom}
            className="px-4 py-2 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-white text-xs font-semibold border border-zinc-700 inline-flex items-center gap-1.5 cursor-pointer transition-all"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            <span>Back to Classroom View</span>
          </button>
        )}
      </div>
    );
  }

  // Focused student ID is pinned, but neither live telemetry nor session history exists yet
  if (!activeOrHistorical) {
    return (
      <div className="panel-card rounded-xl p-8 border border-amber-800/70 bg-amber-950/20 text-center space-y-4">
        <div className="mx-auto w-12 h-12 rounded-full bg-amber-950/70 border border-amber-700 flex items-center justify-center">
          <AlertTriangle className="w-6 h-6 text-amber-400" />
        </div>
        <div className="space-y-1">
          <h3 className="text-sm font-bold text-white font-mono">Focused Student: {displayStudentId}</h3>
          <p className="text-xs font-semibold text-amber-300">Student temporarily unavailable</p>
          <p className="text-xs text-zinc-400 max-w-md mx-auto">
            {displayStudentId} is currently out of frame or has no recorded observations in this session. Selection remains locked without substituting another student.
          </p>
        </div>
        {onBackToClassroom && (
          <button
            type="button"
            onClick={onBackToClassroom}
            className="px-4 py-2 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-white text-xs font-semibold border border-zinc-700 inline-flex items-center gap-1.5 cursor-pointer transition-all"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            <span>Back to Classroom View</span>
          </button>
        )}
      </div>
    );
  }

  const conf = activeOrHistorical.confidence_pct ?? 0;
  const isLivePresent = Boolean(student) && !isTemporarilyUnavailable;
  const isFaceUnavailable =
    !isLivePresent ||
    !activeOrHistorical.face_detected ||
    activeOrHistorical.final_state === 'UNABLE TO DETERMINE';

  const stateColor = !isLivePresent
    ? 'text-amber-300 bg-amber-950/60 border-amber-700'
    : activeOrHistorical.final_state === 'DROWSY'
    ? 'text-rose-400 bg-rose-950/60 border-rose-800'
    : activeOrHistorical.final_state === 'PHONE DISTRACTED' || activeOrHistorical.phone_detected
    ? 'text-purple-400 bg-purple-950/60 border-purple-800'
    : activeOrHistorical.final_state === 'ATTENTIVE'
    ? 'text-emerald-400 bg-emerald-950/60 border-emerald-800'
    : activeOrHistorical.final_state === 'MODERATE'
    ? 'text-amber-400 bg-amber-950/60 border-amber-800'
    : 'text-zinc-400 bg-zinc-900 border-zinc-800';

  const faceSnap = faceSnapshotsPermitted ? sessionRecord?.faceSnapshot : null;
  const timeline = sessionRecord?.timeline
    ? [...sessionRecord.timeline].sort((a, b) => a.startTimestampMs - b.startTimestampMs)
    : [];
  const trackingDuration = sessionRecord
    ? formatDuration(sessionRecord.lastSeenMs - sessionRecord.firstSeenMs)
    : '0s';

  return (
    <div className="space-y-4">
      {/* Focused View Action & Status Header */}
      <div className="panel-card rounded-xl p-3 border border-zinc-800 flex flex-wrap items-center justify-between gap-2.5 bg-zinc-900/50">
        <div className="flex flex-wrap items-center gap-2.5">
          {onBackToClassroom && (
            <button
              type="button"
              onClick={onBackToClassroom}
              className="px-3 py-1.5 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-white text-xs font-semibold border border-zinc-700 flex items-center gap-1.5 cursor-pointer transition-all"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              <span>Back to Classroom View</span>
            </button>
          )}
          <div className="flex items-center gap-2">
            <span
              className={`h-2.5 w-2.5 rounded-full ${
                isLivePresent ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'
              }`}
            ></span>
            <h3 className="text-sm font-bold text-white font-mono">
              Focused Student: {displayStudentId}
            </h3>
            <span
              className={`text-[10px] font-mono px-2 py-0.5 rounded border ${
                isLivePresent
                  ? 'bg-emerald-950/70 text-emerald-300 border-emerald-700'
                  : 'bg-amber-950/70 text-amber-300 border-amber-700'
              }`}
            >
              {isLivePresent ? 'ACTIVE IN FRAME' : 'TEMPORARILY UNAVAILABLE'}
            </span>
          </div>
        </div>

        {onDownloadIndividualPdf && (
          <button
            type="button"
            onClick={() => onDownloadIndividualPdf(displayStudentId)}
            disabled={downloadingPdf}
            className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold border border-emerald-500 flex items-center gap-1.5 cursor-pointer transition-all disabled:opacity-50"
          >
            <FileDown className="w-3.5 h-3.5" />
            <span>
              {downloadingPdf
                ? 'Generating PDF...'
                : `Download ${displayStudentId} PDF Report`}
            </span>
          </button>
        )}
      </div>

      {/* Disappeared / Temporarily Unavailable Warning */}
      {isTemporarilyUnavailable && (
        <div className="p-3 rounded-xl border border-amber-700/80 bg-amber-950/30 text-amber-200 text-xs flex items-start gap-2">
          <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
          <div>
            <strong className="block text-amber-300">
              {displayStudentId}: Student temporarily unavailable
            </strong>
            <span>
              This student is not currently visible in the camera frame. Focused View remains locked on{' '}
              <strong>{displayStudentId}</strong> and will resume live updates automatically if they reappear. Last recorded session data and timeline remain preserved below.
            </span>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {/* Left: Matched Face Snapshot + Identity & Session Tracking Card */}
        <div className="lg:col-span-1 panel-card rounded-xl p-4 border border-zinc-800 space-y-4">
          <div className="flex items-center justify-between">
            <h4 className="text-xs font-bold text-white uppercase tracking-wider">
              Student Identity &amp; Snapshot
            </h4>
            <span className="text-[10px] font-mono text-zinc-400 bg-zinc-900 px-2 py-0.5 rounded border border-zinc-800">
              <ShieldCheck className="h-3 w-3 inline mr-1 text-emerald-400" />
              Conf: {isFaceUnavailable ? 'N/A' : `${conf.toFixed(1)}%`}
            </span>
          </div>

          <div className="aspect-square max-w-[200px] mx-auto w-full rounded-xl bg-zinc-950 border border-zinc-800 overflow-hidden flex flex-col items-center justify-center p-2">
            {!faceSnapshotsPermitted ? (
              <div className="text-center text-xs text-zinc-400 space-y-1 px-2">
                <User className="w-8 h-8 text-zinc-600 mx-auto" />
                <span className="block font-semibold text-amber-300">
                  Face Images Disabled by Privacy Setting
                </span>
              </div>
            ) : faceSnap?.dataUrl ? (
              <>
                <img
                  src={faceSnap.dataUrl}
                  alt={`${displayStudentId} representative face crop`}
                  className="w-full h-full object-contain rounded-lg"
                />
                <span className="text-[10px] font-mono text-zinc-400 mt-1">
                  Captured @ {faceSnap.capturedAtLabel} (Q: {Math.round(faceSnap.quality * 100)}%)
                </span>
              </>
            ) : frame ? (
              <img src={frame} alt="Student Feed" className="w-full h-full object-contain" />
            ) : (
              <div className="text-center text-xs text-zinc-500 space-y-1 px-2">
                <User className="w-8 h-8 text-zinc-600 mx-auto" />
                <span className="block font-mono">Image Not Available</span>
                <span className="text-[10px] block text-zinc-500">
                  Awaiting clear validated face crop for {displayStudentId}
                </span>
              </div>
            )}
          </div>

          {/* Tracking Duration & Data Quality Metadata */}
          <div className="space-y-1.5 text-xs border-t border-zinc-800 pt-3">
            <div className="flex justify-between">
              <span className="text-zinc-400">Tracking ID:</span>
              <span className="font-mono font-bold text-white">{displayStudentId}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-zinc-400">First Detected:</span>
              <span className="font-mono text-zinc-200">
                {sessionRecord ? sessionRecord.firstSeenLabel : 'Live Frame'}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-zinc-400">Last Detected:</span>
              <span className="font-mono text-zinc-200">
                {sessionRecord ? sessionRecord.lastSeenLabel : 'Live Frame'}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-zinc-400">Total Duration:</span>
              <span className="font-mono text-zinc-200">{trackingDuration}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-zinc-400">Valid Observations:</span>
              <span className="font-mono text-emerald-300">
                {sessionRecord
                  ? `${sessionRecord.validObservations} / ${sessionRecord.totalObservations}`
                  : activeOrHistorical.face_detected
                  ? '1 / 1'
                  : '0 / 1'}
              </span>
            </div>
          </div>
        </div>

        {/* Right: Detailed Modality Observations */}
        <div className="lg:col-span-2 panel-card rounded-xl p-4 border border-zinc-800 space-y-3">
          <div className="flex items-center justify-between border-b border-zinc-800 pb-3">
            <div>
              <h4 className="text-[10px] font-bold text-zinc-400 uppercase">Face &amp; Modality Status</h4>
              <span
                className={`text-xs font-semibold ${
                  isLivePresent && activeOrHistorical.face_detected
                    ? 'text-emerald-400'
                    : 'text-amber-400'
                }`}
              >
                {!isLivePresent
                  ? 'Student Not in Current Camera Frame'
                  : activeOrHistorical.face_detected
                  ? 'Validated Face & Landmarks'
                  : activeOrHistorical.face_status || 'Face Unavailable'}
              </span>
            </div>
            <div className="text-right">
              <h4 className="text-[10px] font-bold text-zinc-400 uppercase">Engagement Est.</h4>
              <span className="text-lg font-bold text-white font-mono">
                {isFaceUnavailable ? 'Insufficient Evidence' : `${activeOrHistorical.engagement_pct.toFixed(1)}%`}
              </span>
            </div>
          </div>

          {activeOrHistorical.corrective_guidance?.is_fallback && (
            <div className="p-3 rounded-xl border border-amber-600/70 bg-amber-950/30 text-xs space-y-1.5">
              <div className="flex items-center gap-1.5 font-bold text-amber-300 uppercase text-[10px] tracking-wider">
                <Compass className="h-3.5 w-3.5 text-amber-400 shrink-0" />
                Visibility Guidance
              </div>
              <p className="text-zinc-100 text-[11px] font-semibold">
                {activeOrHistorical.corrective_guidance.action_prompt}
              </p>
              <p className="text-[10px] text-zinc-400">
                {activeOrHistorical.corrective_guidance.target_accuracy_path}
              </p>
            </div>
          )}

          {activeOrHistorical.ai_suggestion && isLivePresent && (
            <div className="inner-card p-3 rounded-xl border border-zinc-700 bg-gradient-to-br from-zinc-900/90 to-zinc-950/90 space-y-1.5">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-1.5 text-xs font-bold text-white uppercase tracking-wider">
                  <Sparkles className="h-3.5 w-3.5 text-emerald-400" />
                  Live Observation Suggestion
                </div>
                <span
                  className={`text-[10px] px-2 py-0.5 rounded font-mono font-bold uppercase border ${
                    activeOrHistorical.ai_suggestion.priority === 'HIGH'
                      ? 'bg-rose-950/80 text-rose-300 border-rose-700/80'
                      : activeOrHistorical.ai_suggestion.priority === 'MEDIUM'
                      ? 'bg-amber-950/80 text-amber-300 border-amber-700/80'
                      : 'bg-emerald-950/80 text-emerald-300 border-emerald-700/80'
                  }`}
                >
                  {activeOrHistorical.ai_suggestion.priority} Priority
                </span>
              </div>
              <div className="text-xs">
                <span className="font-bold text-white block">
                  {activeOrHistorical.ai_suggestion.action}
                </span>
                <p className="text-zinc-300 text-[11px] mt-0.5 leading-relaxed">
                  {activeOrHistorical.ai_suggestion.pedagogical_tip}
                </p>
              </div>
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs">
            <div className="inner-card p-2.5 rounded-lg border border-zinc-800">
              <span className="text-zinc-400 block text-[9px] uppercase">Estimated State</span>
              <span
                className={`inline-block mt-0.5 text-xs font-bold px-1.5 py-0.5 rounded border font-mono ${stateColor}`}
              >
                {!isLivePresent
                  ? 'UNAVAILABLE'
                  : activeOrHistorical.final_state || 'UNABLE TO DETERMINE'}
              </span>
              {activeOrHistorical.cautious_engagement_category && (
                <span className="text-[10px] text-zinc-400 block mt-1">
                  {activeOrHistorical.cautious_engagement_category}
                </span>
              )}
            </div>

            <div className="inner-card p-2.5 rounded-lg border border-zinc-800">
              <span className="text-zinc-400 block text-[9px] uppercase">Expression</span>
              <span className="font-semibold text-white">
                {isFaceUnavailable ? 'Not Available' : activeOrHistorical.emotion}
              </span>
              {!isFaceUnavailable && activeOrHistorical.expression_probabilities && (
                <div className="text-[9px] text-zinc-400 mt-1 flex flex-wrap gap-1 font-mono">
                  {Object.entries(activeOrHistorical.expression_probabilities).map(([k, v]) => (
                    <span key={k} className="bg-zinc-800/80 px-1 py-0.5 rounded">
                      {k.slice(0, 3)}: {Math.round(v * 100)}%
                    </span>
                  ))}
                </div>
              )}
            </div>

            <div className="inner-card p-2.5 rounded-lg border border-zinc-800">
              <span className="text-zinc-400 block text-[9px] uppercase">Gaze Direction</span>
              <span className="font-semibold text-white">
                {isFaceUnavailable
                  ? 'Not Available'
                  : `${activeOrHistorical.gaze_direction} (${
                      activeOrHistorical.gaze_vector || 'Unknown'
                    })`}
              </span>
            </div>

            <div className="inner-card p-2.5 rounded-lg border border-zinc-800">
              <span className="text-zinc-400 block text-[9px] uppercase">Head Pose</span>
              <span className="font-semibold text-white">
                {isFaceUnavailable
                  ? 'Not Available'
                  : `${activeOrHistorical.head_pose || 'Unknown'}${
                      activeOrHistorical.pitch_deg != null && activeOrHistorical.yaw_deg != null
                        ? ` [P:${activeOrHistorical.pitch_deg}° Y:${activeOrHistorical.yaw_deg}°]`
                        : ''
                    }`}
              </span>
            </div>

            <div className="inner-card p-2.5 rounded-lg border border-zinc-800">
              <span className="text-zinc-400 block text-[9px] uppercase">Posture / Hand</span>
              <span className="font-semibold text-white">
                {!isLivePresent
                  ? 'Not Available'
                  : `${
                      activeOrHistorical.posture && activeOrHistorical.posture !== 'Unknown'
                        ? activeOrHistorical.posture
                        : 'Not Available'
                    }${activeOrHistorical.hand_raised ? ' • Hand Raised' : ''}`}
              </span>
            </div>

            <div className="inner-card p-2.5 rounded-lg border border-zinc-800">
              <span className="text-zinc-400 block text-[9px] uppercase">Eye Closure / Drowsiness</span>
              <span
                className={
                  isFaceUnavailable
                    ? 'font-semibold text-zinc-400'
                    : activeOrHistorical.is_drowsy
                    ? 'font-bold text-rose-400'
                    : 'font-semibold text-emerald-400'
                }
              >
                {isFaceUnavailable
                  ? 'Not Available'
                  : activeOrHistorical.is_drowsy
                  ? 'Drowsy (Closed/Droop)'
                  : 'Alert (Eyes Open)'}
              </span>
              {!isFaceUnavailable && (
                <span className="text-[10px] text-zinc-400 block font-mono">
                  EAR:{' '}
                  {activeOrHistorical.ear_value != null && activeOrHistorical.ear_value > 0
                    ? activeOrHistorical.ear_value.toFixed(2)
                    : 'N/A'}{' '}
                  • PERCLOS:{' '}
                  {activeOrHistorical.perclos_pct != null
                    ? `${activeOrHistorical.perclos_pct.toFixed(0)}%`
                    : '0%'}
                </span>
              )}
            </div>
          </div>

          {activeOrHistorical.xai?.attention && (
            <div className="inner-card p-3 rounded-lg border border-zinc-800 space-y-1.5">
              <div className="flex items-center gap-1.5 text-xs font-bold text-white uppercase tracking-wider">
                <Brain className="h-3.5 w-3.5 text-zinc-400" /> Explainable Cue Breakdown
              </div>
              <ul className="text-[11px] text-zinc-300 space-y-1">
                {activeOrHistorical.xai.attention.reasons.map((reason, idx) => (
                  <li key={idx} className="flex items-start gap-1.5">
                    <CheckCircle2 className="h-3 w-3 text-emerald-400 shrink-0 mt-0.5" />
                    <span>{reason}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </div>

      {/* Chronological Student Timeline Table */}
      <div className="panel-card rounded-xl p-4 border border-zinc-800 space-y-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Clock className="w-4 h-4 text-emerald-400" />
            <h4 className="text-xs font-bold text-white uppercase tracking-wider">
              Chronological Observation Timeline — {displayStudentId}
            </h4>
          </div>
          <span className="text-[10px] font-mono text-zinc-400 bg-zinc-900 px-2 py-0.5 rounded border border-zinc-800">
            {timeline.length} interval(s)
          </span>
        </div>

        {timeline.length === 0 ? (
          <div className="p-4 rounded-lg border border-dashed border-zinc-800 text-center text-xs text-zinc-400 font-mono">
            No timeline intervals recorded yet for {displayStudentId}.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-zinc-800 text-[10px] uppercase text-zinc-400 font-mono">
                  <th className="py-2 pr-3">Timestamp</th>
                  <th className="py-2 pr-3">Gaze</th>
                  <th className="py-2 pr-3">Head Pose</th>
                  <th className="py-2 pr-3">Posture</th>
                  <th className="py-2 pr-3">Eye Closure</th>
                  <th className="py-2 pr-3">Status</th>
                  <th className="py-2">Confidence</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800/60 font-mono text-[11px]">
                {timeline.map((ev, idx) => (
                  <tr key={`${ev.startTimestampMs}-${idx}`} className="hover:bg-zinc-900/40">
                    <td className="py-2 pr-3 text-zinc-200 whitespace-nowrap">
                      {formatTimelineTimestamp(ev)}
                    </td>
                    <td className="py-2 pr-3 text-zinc-300">{ev.gaze}</td>
                    <td className="py-2 pr-3 text-zinc-300">{ev.headPose}</td>
                    <td className="py-2 pr-3 text-zinc-300">{ev.posture}</td>
                    <td className="py-2 pr-3 text-zinc-300">{ev.eyeClosure}</td>
                    <td className="py-2 pr-3">
                      <span
                        className={
                          ev.status === 'Observed' ? 'text-emerald-300' : 'text-amber-300'
                        }
                      >
                        {ev.status === 'Observed'
                          ? `${ev.engagementState}${
                              ev.engagementPct != null ? ` (${ev.engagementPct.toFixed(0)}%)` : ''
                            }`
                          : 'Insufficient Evidence'}
                      </span>
                    </td>
                    <td className="py-2 text-zinc-200">
                      {ev.status === 'Observed' && ev.confidencePct != null
                        ? `${ev.confidencePct.toFixed(1)}%`
                        : 'N/A'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
