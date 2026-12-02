import React, { useEffect, useState } from 'react';
import {
  FileDown,
  FileText,
  UserCheck,
  Users,
  CheckCircle2,
  AlertCircle,
  Loader2,
  Eye,
} from 'lucide-react';
import { ClassroomSessionSummary } from '../types/analytics';
import { GeminiReportData } from './GeminiInsightsPanel';
import { formatClockTime, formatDuration } from '../ai/sessionRecorder';

interface ReportsExportPanelProps {
  sessionSummary: ClassroomSessionSummary;
  geminiReport: GeminiReportData | null;
  downloadingType: 'overall' | 'individual' | 'all_students' | 'combined' | null;
  lastExportStatus: { success: boolean; message: string } | null;
  onDownloadOverall: () => void;
  onDownloadIndividual: (studentId: string) => void;
  onDownloadAllStudents: () => void;
}

export const ReportsExportPanel: React.FC<ReportsExportPanelProps> = ({
  sessionSummary,
  geminiReport,
  downloadingType,
  lastExportStatus,
  onDownloadOverall,
  onDownloadIndividual,
  onDownloadAllStudents,
}) => {
  const students = sessionSummary.students;
  const [selectedStudentId, setSelectedStudentId] = useState<string>(
    students[0]?.studentId || 'Student 01'
  );

  useEffect(() => {
    if (students.length > 0 && !students.some((s) => s.studentId === selectedStudentId)) {
      setSelectedStudentId(students[0].studentId);
    }
  }, [students, selectedStudentId]);

  const capturedFaces = students.filter((s) => Boolean(s.faceSnapshot)).length;
  const hasValidGemini = Boolean(
    geminiReport && geminiReport.available && !geminiReport.fallback_guidance?.is_fallback
  );
  const isBusy = downloadingType !== null;
  const durationStr = formatDuration(sessionSummary.sessionEndMs - sessionSummary.sessionStartMs);

  return (
    <div className="panel-card p-4 rounded-xl border border-zinc-800 bg-zinc-900/40 space-y-3">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <div className="p-1.5 rounded-lg bg-zinc-800 border border-zinc-700 text-zinc-100">
            <FileText className="w-4 h-4 text-emerald-400" />
          </div>
          <div>
            <h3 className="text-xs font-bold text-white uppercase tracking-wider">
              Session PDF Reports &amp; Export
            </h3>
            <p className="text-[10px] text-zinc-400">
              Download Overall Classroom, Individual Student, or Combined Student Reports
            </p>
          </div>
        </div>

        <span className="text-[10px] font-mono text-zinc-400 bg-zinc-950 px-2.5 py-1 rounded-lg border border-zinc-800 self-start sm:self-auto">
          Window: {formatClockTime(sessionSummary.sessionStartMs)} –{' '}
          {formatClockTime(sessionSummary.sessionEndMs)} ({durationStr})
        </span>
      </div>

      {/* Pre-Download Live Report Preview Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 text-[11px]">
        <div className="p-2.5 rounded-lg bg-zinc-950/70 border border-zinc-800/80">
          <span className="text-[9px] uppercase text-zinc-400 block">Unique Students</span>
          <strong className="text-white font-mono text-sm">
            {sessionSummary.totalUniqueStudents}
          </strong>
        </div>
        <div className="p-2.5 rounded-lg bg-zinc-950/70 border border-zinc-800/80">
          <span className="text-[9px] uppercase text-zinc-400 block">Active Now</span>
          <strong className="text-emerald-400 font-mono text-sm">
            {sessionSummary.activeStudentCount}
          </strong>
        </div>
        <div className="p-2.5 rounded-lg bg-zinc-950/70 border border-zinc-800/80">
          <span className="text-[9px] uppercase text-zinc-400 block">Valid Observations</span>
          <strong className="text-white font-mono text-sm">
            {sessionSummary.validObservationsRecorded}{' '}
            <span className="text-[10px] text-zinc-400 font-normal">
              / {sessionSummary.totalObservationsRecorded}
            </span>
          </strong>
        </div>
        <div className="p-2.5 rounded-lg bg-zinc-950/70 border border-zinc-800/80">
          <span className="text-[9px] uppercase text-zinc-400 block">Face Snapshots</span>
          <strong className="text-white font-mono text-sm">
            {sessionSummary.faceSnapshotsPermitted
              ? `${capturedFaces} / ${students.length}`
              : 'Disabled'}
          </strong>
        </div>
        <div className="p-2.5 rounded-lg bg-zinc-950/70 border border-zinc-800/80 col-span-2 sm:col-span-1">
          <span className="text-[9px] uppercase text-zinc-400 block">Gemini Summary</span>
          <strong
            className={`font-mono text-xs ${
              hasValidGemini ? 'text-emerald-400' : 'text-zinc-400'
            }`}
          >
            {hasValidGemini ? 'Included' : 'Not Available'}
          </strong>
        </div>
      </div>

      {/* Report Download Actions */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-2.5">
        <button
          type="button"
          onClick={onDownloadOverall}
          disabled={isBusy}
          className="px-3 py-2 rounded-lg bg-zinc-100 hover:bg-white text-zinc-950 font-semibold text-xs border border-zinc-300 flex items-center justify-center gap-2 transition-all cursor-pointer disabled:opacity-50"
        >
          {downloadingType === 'overall' ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
          ) : (
            <FileDown className="w-3.5 h-3.5 text-emerald-700" />
          )}
          <span>
            {downloadingType === 'overall'
              ? 'Generating Overall PDF...'
              : 'Download Overall Classroom Report'}
          </span>
        </button>

        <div className="flex items-center gap-1.5 bg-zinc-950/80 p-1 rounded-lg border border-zinc-800">
          <select
            value={selectedStudentId}
            onChange={(e) => setSelectedStudentId(e.target.value)}
            disabled={students.length === 0 || isBusy}
            aria-label="Select student for individual report"
            className="bg-zinc-900 border border-zinc-700 rounded px-2 py-1 text-xs text-zinc-100 font-mono min-w-[115px] disabled:opacity-50"
          >
            {students.length === 0 ? (
              <option value="">No students</option>
            ) : (
              students.map((s) => (
                <option key={s.studentId} value={s.studentId}>
                  {s.studentId} ({s.validObservations} valid)
                </option>
              ))
            )}
          </select>
          <button
            type="button"
            onClick={() => onDownloadIndividual(selectedStudentId)}
            disabled={students.length === 0 || !selectedStudentId || isBusy}
            className="flex-1 px-2.5 py-1.5 rounded bg-emerald-600 hover:bg-emerald-500 text-white font-semibold text-xs flex items-center justify-center gap-1.5 transition-all cursor-pointer disabled:opacity-50"
          >
            {downloadingType === 'individual' ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <UserCheck className="w-3.5 h-3.5" />
            )}
            <span>
              {downloadingType === 'individual'
                ? 'Generating...'
                : 'Download Individual Report'}
            </span>
          </button>
        </div>

        <button
          type="button"
          onClick={onDownloadAllStudents}
          disabled={isBusy}
          className="px-3 py-2 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-zinc-100 font-semibold text-xs border border-zinc-700 flex items-center justify-center gap-2 transition-all cursor-pointer disabled:opacity-50"
        >
          {downloadingType === 'all_students' ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
          ) : (
            <Users className="w-3.5 h-3.5 text-cyan-400" />
          )}
          <span>
            {downloadingType === 'all_students'
              ? 'Generating Bundle...'
              : 'Download All Student Reports'}
          </span>
        </button>
      </div>

      {lastExportStatus && (
        <div
          className={`p-2.5 rounded-lg text-[11px] flex items-center gap-2 border ${
            lastExportStatus.success
              ? 'bg-emerald-950/50 border-emerald-800/70 text-emerald-200'
              : 'bg-rose-950/50 border-rose-800/70 text-rose-200'
          }`}
        >
          {lastExportStatus.success ? (
            <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
          ) : (
            <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
          )}
          <span>{lastExportStatus.message}</span>
        </div>
      )}

      {students.length === 0 && (
        <div className="text-[10px] text-zinc-400 flex items-center gap-1.5 px-1">
          <Eye className="w-3 h-3 text-zinc-500" />
          <span>
            Empty session reports can still be downloaded and will explicitly display &quot;Not Available&quot; for missing student records.
          </span>
        </div>
      )}
    </div>
  );
};
