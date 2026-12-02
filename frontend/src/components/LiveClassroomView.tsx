import React, { useState, useRef } from 'react';
import { Layers, ShieldCheck, User, Sparkles, SwitchCamera, Video, Upload, Info } from 'lucide-react';
import { StudentAnalytics, StudentFaceSnapshot } from '../types/analytics';

export type MediaSourceMode = 'camera' | 'upload';

interface LiveClassroomViewProps {
  frame?: string;
  students: StudentAnalytics[];
  studentSnapshots?: Record<string, StudentFaceSnapshot | null>;
  faceSnapshotsPermitted?: boolean;
  onSelectStudent: (studentId: string) => void;
  onInspectStudentDetails?: (studentId: string) => void;
  videoRef?: React.RefObject<HTMLVideoElement>;
  overlayCanvasRef?: React.RefObject<HTMLCanvasElement>;
  imageCanvasRef?: React.RefObject<HTMLCanvasElement>;
  browserCamActive?: boolean;
  modelStatus?: string;
  showOverlays?: boolean;
  onToggleOverlays?: () => void;
  cameraFacingMode?: 'user' | 'environment';
  onToggleFacingMode?: () => void;
  mediaSourceMode?: MediaSourceMode;
  onSelectMediaSourceMode?: (mode: MediaSourceMode) => void;
  onFileUpload?: (file: File) => void;
  uploadedFileName?: string | null;
}

export const LiveClassroomView: React.FC<LiveClassroomViewProps> = ({
  frame,
  students,
  studentSnapshots = {},
  faceSnapshotsPermitted = true,
  onSelectStudent,
  onInspectStudentDetails,
  videoRef,
  overlayCanvasRef,
  imageCanvasRef,
  browserCamActive = false,
  modelStatus = 'idle',
  showOverlays: externalShowOverlays,
  onToggleOverlays,
  mediaSourceMode = 'camera',
  onSelectMediaSourceMode,
  onToggleFacingMode,
  onFileUpload,
  uploadedFileName,
}) => {
  const [internalShowOverlays, setInternalShowOverlays] = useState(true);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const showOverlays = externalShowOverlays ?? internalShowOverlays;
  const toggleOverlays = onToggleOverlays ?? (() => setInternalShowOverlays((s) => !s));

  const isImageMode =
    mediaSourceMode === 'upload' && Boolean(uploadedFileName?.match(/\.(jpg|jpeg|png|webp)$/i));

  // Deduplicate active student cards strictly by tracking ID
  const uniqueStudents: StudentAnalytics[] = [];
  const seenIds = new Set<string>();
  for (const s of students) {
    if (!seenIds.has(s.student_id)) {
      seenIds.add(s.student_id);
      uniqueStudents.push(s);
    }
  }

  return (
    <div className="panel-card rounded-xl p-4 border border-zinc-800 flex flex-col h-full">
      {/* Video Feed Header Controls & Source Selector */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2.5 mb-3 px-1">
        <div className="flex items-center gap-2">
          <span
            className={`h-2 w-2 rounded-full ${
              mediaSourceMode === 'camera' ? 'bg-emerald-400' : 'bg-blue-400'
            } animate-pulse`}
          ></span>
          <h2 className="text-xs font-bold text-white tracking-wide uppercase">
            Classroom Vision Feed
          </h2>
          <span className="text-[10px] font-mono text-zinc-400 px-1.5 py-0.5 rounded bg-zinc-900 border border-zinc-800">
            {mediaSourceMode === 'camera' ? 'Live Camera' : 'Uploaded Media'}
          </span>
        </div>

        {/* Input Source Segmented Switch */}
        <div className="flex items-center gap-1 bg-zinc-900/90 p-1 rounded-lg border border-zinc-800">
          <button
            type="button"
            onClick={() => onSelectMediaSourceMode?.('camera')}
            className={`text-[11px] px-2.5 py-1 rounded font-medium flex items-center gap-1 transition-all cursor-pointer ${
              mediaSourceMode === 'camera'
                ? 'bg-zinc-800 text-white shadow-sm border border-zinc-700'
                : 'text-zinc-400 hover:text-zinc-200'
            }`}
            title="Use Live Camera Stream"
          >
            <Video className="h-3 w-3 text-emerald-400" />
            <span>Camera</span>
          </button>

          <button
            type="button"
            onClick={() => onSelectMediaSourceMode?.('upload')}
            className={`text-[11px] px-2.5 py-1 rounded font-medium flex items-center gap-1 transition-all cursor-pointer ${
              mediaSourceMode === 'upload'
                ? 'bg-zinc-800 text-white shadow-sm border border-zinc-700'
                : 'text-zinc-400 hover:text-zinc-200'
            }`}
            title="Upload any image or video file to analyze"
          >
            <Upload className="h-3 w-3 text-blue-400" />
            <span>Upload</span>
          </button>

          {mediaSourceMode === 'camera' && onToggleFacingMode && (
            <button
              type="button"
              onClick={onToggleFacingMode}
              className="text-[11px] px-2 py-1 rounded font-medium flex items-center gap-1 text-zinc-300 hover:text-white transition-all cursor-pointer"
              title="Flip between Front and Rear Camera"
            >
              <SwitchCamera className="h-3 w-3 text-emerald-400" />
            </button>
          )}

          <button
            type="button"
            onClick={toggleOverlays}
            className={`text-[11px] px-2 py-1 rounded font-medium flex items-center gap-1 transition-all cursor-pointer ${
              showOverlays ? 'text-zinc-200' : 'text-zinc-500'
            }`}
            title="Toggle Visual Overlays"
          >
            <Layers className="h-3 w-3" />
          </button>
        </div>
      </div>

      {/* Custom File Upload Box (when in upload mode) */}
      {mediaSourceMode === 'upload' && (
        <div className="mb-2.5 p-2 rounded-lg bg-zinc-950/80 border border-blue-900/40 flex items-center justify-between gap-3 text-xs">
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*,video/*"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) onFileUpload?.(file);
            }}
          />
          <div className="truncate">
            <span className="text-zinc-400 font-mono block text-[10px]">Active Upload:</span>
            <span className="text-white font-semibold truncate block">
              {uploadedFileName || 'No file selected — choose any image or video'}
            </span>
          </div>
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="shrink-0 px-3 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-white font-medium text-xs flex items-center gap-1.5 cursor-pointer transition-all"
          >
            <Upload className="h-3.5 w-3.5" />
            <span>Choose File</span>
          </button>
        </div>
      )}

      {/* Main Video/Image Frame Canvas */}
      <div className="relative w-full aspect-video bg-zinc-950 rounded-lg overflow-hidden border border-zinc-800 flex items-center justify-center">
        <div className="absolute top-2 left-2 z-20 flex flex-wrap items-center gap-1.5 bg-zinc-950/90 backdrop-blur border border-zinc-800 px-2.5 py-1 rounded-lg text-[10px] font-mono pointer-events-none">
          <span className="text-zinc-400">Source:</span>
          {mediaSourceMode === 'upload' ? (
            <span className="text-blue-300 font-bold bg-blue-950/80 px-1.5 py-0.5 rounded border border-blue-800/80">
              {uploadedFileName || 'CUSTOM MEDIA'}
            </span>
          ) : (
            <span className="text-emerald-300 font-bold bg-emerald-950/80 px-1.5 py-0.5 rounded border border-emerald-800/80">
              LIVE WEBCAM
            </span>
          )}
        </div>

        {videoRef && (
          <video
            ref={videoRef}
            playsInline
            muted
            autoPlay
            className={`w-full h-full object-contain ${
              browserCamActive && !isImageMode ? 'block' : 'hidden'
            }`}
          />
        )}

        {imageCanvasRef && (
          <canvas
            ref={imageCanvasRef}
            className={`w-full h-full object-contain ${
              browserCamActive && isImageMode ? 'block' : 'hidden'
            }`}
          />
        )}

        {overlayCanvasRef && (
          <canvas
            ref={overlayCanvasRef}
            className={`absolute inset-0 w-full h-full object-contain pointer-events-none ${
              browserCamActive && showOverlays ? 'block' : 'hidden'
            }`}
          />
        )}

        {!videoRef && !imageCanvasRef && frame && (
          <img src={frame} alt="Classroom Feed" className="w-full h-full object-contain" />
        )}

        {!browserCamActive && (
          <div className="flex flex-col items-center gap-2 text-zinc-500 p-4 text-center">
            <div className="animate-spin rounded-full h-6 w-6 border-b-2 border-zinc-400"></div>
            <span className="text-xs font-mono">
              {modelStatus === 'loading'
                ? 'Loading Browser MediaPipe Vision Pipeline...'
                : 'Awaiting Camera Stream or Media Upload...'}
            </span>
          </div>
        )}
      </div>

      {/* Active Detected Students Cards */}
      <div className="mt-3">
        <div className="flex items-center justify-between mb-2 px-1">
          <span className="text-[11px] font-medium text-zinc-400 uppercase tracking-wider">
            Active Students ({uniqueStudents.length}) — Click Card to Focus
          </span>
        </div>

        {uniqueStudents.length === 0 ? (
          <div className="p-4 rounded-lg border border-dashed border-zinc-800 bg-zinc-950/50 text-center text-xs text-zinc-400">
            No active students currently detected in camera view.
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
            {uniqueStudents.map((student) => {
              const isDrowsy = student.final_state === 'DROWSY' || student.is_drowsy;
              const isPhone = student.final_state === 'PHONE DISTRACTED' || student.phone_detected;
              const isAttentive = student.final_state === 'ATTENTIVE';
              const isModerate = student.final_state === 'MODERATE';

              const badgeClass = isDrowsy
                ? 'bg-rose-950/80 text-rose-300 border-rose-800'
                : isPhone
                ? 'bg-purple-950/80 text-purple-300 border-purple-800'
                : isAttentive
                ? 'bg-emerald-950/80 text-emerald-300 border-emerald-800'
                : isModerate
                ? 'bg-amber-950/80 text-amber-300 border-amber-800'
                : 'bg-zinc-900 text-zinc-400 border-zinc-800';

              const snap = faceSnapshotsPermitted ? studentSnapshots[student.student_id] : null;
              const validFace = Boolean(student.face_detected) && student.final_state !== 'UNABLE TO DETERMINE';

              return (
                <div
                  key={student.student_id}
                  onClick={() => onSelectStudent(student.student_id)}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      onSelectStudent(student.student_id);
                    }
                  }}
                  className="inner-card p-2.5 rounded-lg border border-zinc-800 hover:border-emerald-700/70 transition-all text-left group cursor-pointer flex flex-col justify-between min-h-[6.25rem]"
                >
                  <div className="flex items-start gap-2.5">
                    {snap?.dataUrl ? (
                      <img
                        src={snap.dataUrl}
                        alt={`${student.student_id} face`}
                        className="w-10 h-10 rounded-md object-cover border border-zinc-700 shrink-0 bg-zinc-900"
                      />
                    ) : (
                      <div className="w-10 h-10 rounded-md border border-zinc-800 bg-zinc-900 flex items-center justify-center shrink-0">
                        <User className="h-4 w-4 text-zinc-500" />
                      </div>
                    )}

                    <div className="flex-1 min-w-0">
                      <div className="flex items-center justify-between gap-1 mb-1">
                        <span className="text-xs font-bold text-white group-hover:text-emerald-300 truncate">
                          {student.student_id}
                        </span>
                        <div className="flex items-center gap-1 shrink-0">
                          {student.confidence_pct != null && validFace && (
                            <span className="text-[10px] font-mono text-zinc-400 flex items-center gap-0.5">
                              <ShieldCheck className="h-3 w-3 text-zinc-400" />
                              {student.confidence_pct.toFixed(0)}%
                            </span>
                          )}
                          {onInspectStudentDetails && (
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                onInspectStudentDetails(student.student_id);
                              }}
                              className="p-0.5 rounded text-zinc-400 hover:text-white hover:bg-zinc-800 cursor-pointer"
                              title={`Inspect ${student.student_id} quick details`}
                            >
                              <Info className="h-3 w-3" />
                            </button>
                          )}
                        </div>
                      </div>

                      <div className="flex flex-wrap items-center justify-between gap-1 text-[10px] text-zinc-400 font-mono">
                        <span>
                          Eng:{' '}
                          <strong className="text-white">
                            {validFace ? `${student.engagement_pct.toFixed(0)}%` : 'N/A'}
                          </strong>
                        </span>
                        <span className={`text-[9px] px-1.5 py-0.5 rounded border font-semibold ${badgeClass}`}>
                          {student.final_state || 'UNABLE TO DETERMINE'}
                        </span>
                      </div>

                      <div className="text-[10px] text-zinc-400 truncate mt-0.5">
                        Gaze: {validFace ? student.gaze_direction : 'Unavailable'} • Pose:{' '}
                        {student.posture !== 'Unknown' ? student.posture : 'N/A'}
                      </div>
                    </div>
                  </div>

                  {student.ai_suggestion && (
                    <div className="mt-1.5 pt-1 border-t border-zinc-800/80 flex items-start gap-1 text-[10px]">
                      <Sparkles className="h-3 w-3 text-emerald-400 shrink-0 mt-0.5" />
                      <span className="text-zinc-300 truncate font-sans">
                        <strong className="text-white">{student.ai_suggestion.action}</strong>
                      </span>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
