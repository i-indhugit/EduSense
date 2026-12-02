import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Sparkles,
  Send,
  AlertTriangle,
  ShieldCheck,
  RefreshCw,
  Compass,
  FileDown,
  Clock,
  TrendingUp,
  UserCheck,
} from 'lucide-react';
import { getApiBaseUrl } from '../config';
import { ClassroomMetrics, ClassroomSessionSummary } from '../types/analytics';
import { formatClockTime, formatTimelineTimestamp } from '../ai/sessionRecorder';

export interface FallbackGuidance {
  is_fallback: boolean;
  fallback_reason?: string;
  redirect_action?: string;
  corrective_steps?: string[];
}

export interface GeminiStudentInsight {
  student_id: string;
  summary: string;
  observed_pattern?: string;
  cautious_suggestion?: string;
}

export interface GeminiRecommendationDetail {
  observation?: string;
  supporting_evidence?: string;
  rationale?: string;
  recommendation: string;
  limitation?: string;
}

export interface GeminiReportData {
  available: boolean;
  source: string;
  analyzed_at?: string;
  insufficient_data_warning?: boolean;
  headline: string;
  observations_summary: string;
  pedagogical_recommendations: string[];
  limitations_and_uncertainty: string;
  answer_to_query?: string | null;
  session_summary?: string;
  classroom_observations?: string[];
  observed_trends?: string[];
  supporting_timestamps?: string[];
  student_insights?: GeminiStudentInsight[];
  recommendations?: GeminiRecommendationDetail[];
  limitations?: string;
  confidence_and_data_quality?: string;
  fallback_guidance?: FallbackGuidance | null;
}

interface GeminiInsightsPanelProps {
  metrics: ClassroomMetrics;
  sessionSummary: ClassroomSessionSummary;
  backendOnline: boolean;
  onReportUpdate?: (report: GeminiReportData | null) => void;
  onDownloadPdf?: () => void;
  downloadingPdf?: boolean;
}

export const GeminiInsightsPanel: React.FC<GeminiInsightsPanelProps> = ({
  metrics,
  sessionSummary,
  backendOnline,
  onReportUpdate,
  onDownloadPdf,
  downloadingPdf = false,
}) => {
  const [report, setReport] = useState<GeminiReportData | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [query, setQuery] = useState<string>('');
  const [error, setError] = useState<string | null>(null);
  const [autoRefreshEnabled, setAutoRefreshEnabled] = useState<boolean>(false);
  const [autoIntervalSec, setAutoIntervalSec] = useState<number>(30);
  const [lastAnalyzedAtMs, setLastAnalyzedAtMs] = useState<number | null>(null);
  const [lastAnalyzedObsCount, setLastAnalyzedObsCount] = useState<number>(0);
  const [lastAnalyzedActiveCount, setLastAnalyzedActiveCount] = useState<number>(0);

  const loadingRef = useRef(false);

  const buildPayload = useCallback(
    (userQuery?: string) => {
      const students = metrics.students || [];
      const withFaces = students.filter((s) => s.face_detected);
      const drowsyCount = students.filter((s) => s.is_drowsy).length;
      const phoneCount = students.filter((s) => s.phone_detected).length;
      const handCount = students.filter((s) => s.hand_raised).length;
      const activeTracks = metrics.active_tracks ?? students.length;

      const confValues = withFaces
        .map((s) => s.confidence_pct)
        .filter((v): v is number => v != null && v > 0);
      const avgConfPct =
        confValues.length > 0
          ? Number((confValues.reduce((a, b) => a + b, 0) / confValues.length).toFixed(1))
          : null;

      // Build anonymized chronological timelines (NO face images, NO raw frames, NO names)
      const studentTimelines = sessionSummary.students.slice(0, 15).map((rec) => {
        const confList = rec.timeline
          .map((e) => e.confidencePct)
          .filter((v): v is number => v != null);
        const avgStudentConf =
          confList.length > 0
            ? Number((confList.reduce((a, b) => a + b, 0) / confList.length).toFixed(1))
            : null;
        return {
          student_id: rec.studentId,
          first_seen: rec.firstSeenLabel,
          last_seen: rec.lastSeenLabel,
          duration_sec: Math.max(0, Math.round((rec.lastSeenMs - rec.firstSeenMs) / 1000)),
          valid_observations: rec.validObservations,
          insufficient_observations: rec.insufficientObservations,
          avg_confidence_pct: avgStudentConf,
          timeline_events: rec.timeline.slice(-12).map(
            (ev) =>
              `[${formatTimelineTimestamp(ev)}] state=${ev.engagementState}, gaze=${ev.gaze}, head=${ev.headPose}, posture=${ev.posture}, eyes=${ev.eyeClosure}${
                ev.phoneDetected ? ', PHONE' : ''
              }${ev.handRaised ? ', HAND_RAISED' : ''}, status=${ev.status}${
                ev.confidencePct != null ? `, conf=${ev.confidencePct}%` : ''
              }`
          ),
        };
      });

      const studentSummaries = withFaces.map((s) => {
        const tip = s.ai_suggestion ? `[Action: ${s.ai_suggestion.action}]` : '';
        return `${s.student_id}: state=${s.final_state || 'ATTENTIVE'} (att=${Math.round(
          s.attention_pct
        )}%, gaze=${s.gaze_direction}, pose=${s.posture}) ${tip}`;
      });

      const trendSnapshots = sessionSummary.classroomTimeline.slice(-15).map((pt) => ({
        time: pt.time,
        attention: Number((pt.attention ?? 0).toFixed(1)),
        engagement: Number((pt.engagement ?? 0).toFixed(1)),
        confusion: Number((pt.confusion ?? 0).toFixed(1)),
        active_students: pt.activeStudents ?? activeTracks,
        valid_faces: pt.validFaces ?? withFaces.length,
      }));

      return {
        session_id: sessionSummary.sessionId,
        current_timestamp: new Date().toISOString(),
        observation_start_time: formatClockTime(sessionSummary.sessionStartMs),
        observation_end_time: formatClockTime(sessionSummary.sessionEndMs),
        total_students: activeTracks,
        total_unique_students: sessionSummary.totalUniqueStudents,
        total_observations_recorded: sessionSummary.totalObservationsRecorded,
        valid_observations: withFaces.length,
        looking_toward_front: Math.max(
          0,
          withFaces.filter(
            (s) =>
              s.gaze_direction === 'Looking at Board' ||
              s.attention_status?.includes('Note-Taking')
          ).length
        ),
        looking_away: withFaces.filter((s) => s.gaze_direction !== 'Looking at Board').length,
        hand_raised: handCount,
        insufficient_evidence: Math.max(0, activeTracks - withFaces.length),
        drowsy_count: drowsyCount,
        phone_distracted: phoneCount,
        avg_attention_score: metrics.avg_attention ?? 0,
        avg_confusion_index: metrics.avg_confusion ?? 0,
        avg_confidence_pct: avgConfPct,
        gaze_distribution: sessionSummary.gazeDistribution,
        head_pose_distribution: sessionSummary.headPoseDistribution,
        posture_distribution: sessionSummary.postureDistribution,
        eye_closure_summary: sessionSummary.eyeClosureDistribution,
        trend_snapshots: trendSnapshots,
        student_timelines: studentTimelines,
        student_summaries: studentSummaries,
        api_key_override: null,
        user_query: userQuery?.trim() || null,
      };
    },
    [metrics, sessionSummary]
  );

  const fetchGeminiReport = useCallback(
    async (userQuery?: string) => {
      if (loadingRef.current) return;
      if (!backendOnline) {
        setError('Backend service is offline or sleeping (Render cold-start).');
        return;
      }
      loadingRef.current = true;
      setLoading(true);
      setError(null);

      const snapshotObsCount = sessionSummary.totalObservationsRecorded;
      const snapshotActiveCount = metrics.active_tracks ?? (metrics.students?.length ?? 0);

      try {
        const payload = buildPayload(userQuery);
        const res = await fetch(`${getApiBaseUrl()}/api/gemini/report`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data: GeminiReportData = await res.json();
        setReport(data);
        setLastAnalyzedAtMs(Date.now());
        setLastAnalyzedObsCount(snapshotObsCount);
        setLastAnalyzedActiveCount(snapshotActiveCount);
        onReportUpdate?.(data);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to retrieve Gemini report.');
      } finally {
        loadingRef.current = false;
        setLoading(false);
      }
    },
    [backendOnline, buildPayload, metrics.active_tracks, metrics.students, onReportUpdate, sessionSummary.totalObservationsRecorded]
  );

  // Configurable Auto-Refresh when meaningful new observations arrive
  useEffect(() => {
    if (!autoRefreshEnabled || !backendOnline) return;
    const timer = setInterval(() => {
      const deltaObs = sessionSummary.totalObservationsRecorded - lastAnalyzedObsCount;
      const hasValidData =
        sessionSummary.validObservationsRecorded > 0 || (metrics.valid_face_count ?? 0) > 0;
      if (hasValidData && (lastAnalyzedAtMs === null || deltaObs >= 3)) {
        fetchGeminiReport();
      }
    }, autoIntervalSec * 1000);
    return () => clearInterval(timer);
  }, [
    autoRefreshEnabled,
    autoIntervalSec,
    backendOnline,
    fetchGeminiReport,
    lastAnalyzedAtMs,
    lastAnalyzedObsCount,
    metrics.valid_face_count,
    sessionSummary.totalObservationsRecorded,
    sessionSummary.validObservationsRecorded,
  ]);

  const handleAsk = (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    fetchGeminiReport(query.trim());
    setQuery('');
  };

  const currentActiveCount = metrics.active_tracks ?? (metrics.students?.length ?? 0);
  const newObsSinceAnalysis = Math.max(
    0,
    sessionSummary.totalObservationsRecorded - lastAnalyzedObsCount
  );
  const isStale =
    report !== null &&
    (newObsSinceAnalysis >= 3 || currentActiveCount !== lastAnalyzedActiveCount);

  return (
    <div className="panel-card p-4 rounded-xl border border-zinc-800 flex flex-col space-y-3 bg-zinc-900/40">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-2.5">
        <div className="flex items-center gap-2">
          <div className="p-1.5 rounded-lg bg-emerald-950/80 border border-emerald-700/60 text-emerald-300">
            <Sparkles className="w-4 h-4" />
          </div>
          <div>
            <h3 className="text-xs font-bold text-white uppercase tracking-wider flex flex-wrap items-center gap-1.5">
              <span>Gemini Pedagogical Insights</span>
              {report && (
                <span
                  className={`text-[10px] font-mono px-1.5 py-0.5 rounded border ${
                    report.available
                      ? 'bg-emerald-950/80 text-emerald-300 border-emerald-700'
                      : 'bg-amber-950/80 text-amber-300 border-amber-700'
                  }`}
                >
                  {report.available ? 'LIVE GEMINI AI' : 'AI UNAVAILABLE / FALLBACK'}
                </span>
              )}
            </h3>
            <p className="text-[10px] text-zinc-400">
              Aggregated anonymized timelines ({sessionSummary.totalUniqueStudents} unique student(s),{' '}
              {sessionSummary.totalObservationsRecorded} observations) • Zero video/faces sent
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label className="flex items-center gap-1.5 text-[11px] text-zinc-300 bg-zinc-900 px-2 py-1 rounded-lg border border-zinc-800 cursor-pointer">
            <input
              type="checkbox"
              checked={autoRefreshEnabled}
              onChange={(e) => setAutoRefreshEnabled(e.target.checked)}
              className="accent-emerald-500"
            />
            <span>Auto-Refresh</span>
            <select
              value={autoIntervalSec}
              onChange={(e) => setAutoIntervalSec(Number(e.target.value))}
              className="bg-zinc-950 border border-zinc-700 rounded px-1 py-0.5 text-[10px] text-zinc-200"
              aria-label="Auto-refresh interval"
            >
              <option value={15}>15s</option>
              <option value={30}>30s</option>
              <option value={60}>60s</option>
            </select>
          </label>

          {onDownloadPdf && (
            <button
              type="button"
              onClick={onDownloadPdf}
              disabled={downloadingPdf}
              className="px-2.5 py-1 text-xs font-semibold rounded-lg bg-zinc-800 hover:bg-zinc-700 text-zinc-100 border border-zinc-600 flex items-center gap-1.5 transition-all disabled:opacity-50 cursor-pointer"
              title="Export full session report, student face snapshots, timelines, and AI insights as PDF"
            >
              <FileDown className="w-3.5 h-3.5 text-emerald-400" />
              <span>{downloadingPdf ? 'Generating PDF...' : 'Download PDF Report'}</span>
            </button>
          )}

          <button
            type="button"
            onClick={() => fetchGeminiReport()}
            disabled={loading || !backendOnline}
            className="px-2.5 py-1 text-xs font-semibold rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white border border-emerald-500 flex items-center gap-1.5 transition-all disabled:opacity-50 cursor-pointer"
            title="Refresh AI analysis using latest live classroom observations"
          >
            <RefreshCw className={`w-3 h-3 ${loading ? 'animate-spin' : ''}`} />
            {loading ? 'Analyzing...' : 'Refresh AI Insights'}
          </button>
        </div>
      </div>

      {/* Last Analysis Timestamp & Stale Telemetry Warning */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono px-2.5 py-1.5 rounded-lg bg-zinc-950/60 border border-zinc-800/80 text-zinc-400">
        <div className="flex items-center gap-1.5">
          <Clock className="w-3 h-3 text-zinc-400" />
          <span>
            Last AI Analysis:{' '}
            <strong className="text-zinc-200">
              {lastAnalyzedAtMs ? formatClockTime(lastAnalyzedAtMs) : 'Not analyzed yet'}
            </strong>
          </span>
        </div>
        {isStale ? (
          <span className="text-amber-300 font-semibold">
            Outdated: +{newObsSinceAnalysis} new observation(s) recorded — click Refresh AI Insights
          </span>
        ) : (
          <span>Live Dashboard Metrics != AI Summary (explicitly separated)</span>
        )}
      </div>

      {error && (
        <div className="text-[11px] text-amber-300 bg-amber-950/40 border border-amber-800/60 rounded-lg p-2.5 flex items-center gap-1.5">
          <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {report ? (
        <div className="space-y-3 text-xs">
          <div className="p-3 rounded-lg bg-zinc-900/80 border border-zinc-800 space-y-1.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className={`font-semibold ${report.available ? 'text-emerald-400' : 'text-amber-300'}`}>
                {report.headline}
              </span>
              <span className="text-[10px] font-mono text-zinc-400 bg-zinc-800 px-1.5 py-0.5 rounded">
                {report.source}
              </span>
            </div>
            <p className="text-zinc-300 leading-relaxed text-[11px]">
              {report.session_summary || report.observations_summary}
            </p>
            {report.confidence_and_data_quality && (
              <p className="text-[10px] font-mono text-zinc-400 pt-1 border-t border-zinc-800/80">
                Data Quality: {report.confidence_and_data_quality}
              </p>
            )}
          </div>

          {report.fallback_guidance?.is_fallback && (
            <div className="p-3 rounded-lg bg-amber-950/30 border border-amber-800/60 space-y-2">
              <div className="flex items-center gap-1.5 text-amber-300 font-semibold text-[11px]">
                <Compass className="w-3.5 h-3.5 text-amber-400" />
                <span>AI Insights Unavailable — Showing Local Telemetry Fallback</span>
              </div>
              {report.fallback_guidance.corrective_steps &&
                report.fallback_guidance.corrective_steps.length > 0 && (
                  <div className="space-y-1 pt-0.5">
                    {report.fallback_guidance.corrective_steps.map((step, idx) => (
                      <div key={idx} className="flex items-start gap-1.5 text-[10px] text-zinc-300">
                        <span className="flex items-center justify-center w-3.5 h-3.5 rounded-full bg-amber-900/60 text-amber-300 font-mono text-[9px] shrink-0 mt-0.5">
                          {idx + 1}
                        </span>
                        <span>{step}</span>
                      </div>
                    ))}
                  </div>
                )}
            </div>
          )}

          {report.observed_trends && report.observed_trends.length > 0 && (
            <div className="p-2.5 rounded-lg bg-zinc-900/60 border border-zinc-800 space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="text-[10px] font-bold text-zinc-300 uppercase tracking-wider flex items-center gap-1">
                  <TrendingUp className="w-3 h-3 text-emerald-400" /> Observed Session Trends
                </span>
                {report.supporting_timestamps && report.supporting_timestamps.length > 0 && (
                  <span className="text-[9px] font-mono text-zinc-400">
                    Timestamps: {report.supporting_timestamps.join(', ')}
                  </span>
                )}
              </div>
              <ul className="space-y-1 text-[11px] text-zinc-300">
                {report.observed_trends.map((tr, i) => (
                  <li key={i} className="flex items-start gap-1.5">
                    <span className="text-emerald-400 font-bold shrink-0">•</span>
                    <span>{tr}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {report.student_insights && report.student_insights.length > 0 && (
            <div className="space-y-1.5">
              <span className="text-[10px] font-bold text-zinc-400 uppercase tracking-wider flex items-center gap-1">
                <UserCheck className="w-3 h-3 text-cyan-400" /> Individual Anonymized Insights
              </span>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                {report.student_insights.map((si, idx) => (
                  <div
                    key={idx}
                    className="p-2.5 rounded-lg bg-zinc-900/60 border border-zinc-800 space-y-1 text-[11px]"
                  >
                    <div className="font-mono font-bold text-white">{si.student_id}</div>
                    <p className="text-zinc-300">{si.summary}</p>
                    {si.observed_pattern && (
                      <p className="text-[10px] text-zinc-400">Pattern: {si.observed_pattern}</p>
                    )}
                    {si.cautious_suggestion && (
                      <p className="text-[10px] text-emerald-300">Suggestion: {si.cautious_suggestion}</p>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          {report.answer_to_query && (
            <div className="p-2.5 rounded-lg bg-zinc-800/70 border border-zinc-700 space-y-1">
              <div className="text-[10px] font-bold text-zinc-400 uppercase tracking-wider">
                Answer to Query:
              </div>
              <p className="text-zinc-200 text-[11px]">{report.answer_to_query}</p>
            </div>
          )}

          {((report.recommendations && report.recommendations.length > 0) ||
            report.pedagogical_recommendations?.length > 0) && (
            <div className="space-y-1.5">
              <span className="text-[10px] font-bold text-zinc-400 uppercase tracking-wider">
                Evidence-Based Pedagogical Recommendations:
              </span>
              <ul className="space-y-1.5">
                {report.recommendations && report.recommendations.length > 0
                  ? report.recommendations.map((rec, i) => (
                      <li
                        key={i}
                        className="text-[11px] text-zinc-200 bg-zinc-900/50 p-2.5 rounded border border-zinc-800/80 space-y-1"
                      >
                        <div className="font-semibold flex items-start gap-1.5">
                          <span className="text-emerald-400 font-bold shrink-0">•</span>
                          <span>Action: {rec.recommendation}</span>
                        </div>
                        {rec.observation && (
                          <div className="text-[10px] text-zinc-300 pl-3">
                            Observed: {rec.observation}
                          </div>
                        )}
                        {rec.rationale && (
                          <div className="text-[10px] text-zinc-400 pl-3">Why: {rec.rationale}</div>
                        )}
                        {rec.supporting_evidence && (
                          <div className="text-[10px] font-mono text-zinc-400 pl-3">
                            Evidence / Time: {rec.supporting_evidence}
                          </div>
                        )}
                        {rec.limitation && (
                          <div className="text-[10px] italic text-zinc-500 pl-3">
                            Uncertainty: {rec.limitation}
                          </div>
                        )}
                      </li>
                    ))
                  : report.pedagogical_recommendations.map((rec, i) => (
                      <li
                        key={i}
                        className="text-[11px] text-zinc-300 bg-zinc-900/50 p-2 rounded border border-zinc-800/80 flex items-start gap-1.5"
                      >
                        <span className="text-emerald-400 font-bold shrink-0">•</span>
                        <span>{rec}</span>
                      </li>
                    ))}
              </ul>
            </div>
          )}

          <div className="p-2 rounded bg-zinc-950/60 border border-zinc-800/80 flex items-start gap-1.5 text-[10px] text-zinc-400">
            <ShieldCheck className="w-3.5 h-3.5 text-zinc-400 shrink-0 mt-0.5" />
            <span>{report.limitations || report.limitations_and_uncertainty}</span>
          </div>
        </div>
      ) : (
        <div className="text-center py-6 px-4 border border-dashed border-zinc-800 rounded-lg text-zinc-400 text-xs">
          Click <strong className="text-zinc-200">Refresh AI Insights</strong> or submit a
          question below to analyze live recorded classroom timelines.
        </div>
      )}

      {/* Interactive Natural-Language Q&A */}
      <form onSubmit={handleAsk} className="flex items-center gap-2 pt-1">
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Ask Gemini about live session trends or student timelines..."
          className="flex-1 bg-zinc-900 border border-zinc-800 rounded-lg px-3 py-1.5 text-xs text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:border-emerald-600 transition-colors"
        />
        <button
          type="submit"
          disabled={loading || !query.trim() || !backendOnline}
          className="px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-semibold text-xs flex items-center gap-1 transition-all disabled:opacity-50 cursor-pointer"
        >
          <Send className="w-3 h-3" />
          <span>Ask</span>
        </button>
      </form>
    </div>
  );
};
