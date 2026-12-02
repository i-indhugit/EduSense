import React, { useState, useEffect, useRef, useCallback } from 'react';
import { Header } from './components/Header';
import { MetricsGrid } from './components/MetricsGrid';
import { LiveClassroomView, MediaSourceMode } from './components/LiveClassroomView';
import { TeacherRecommendations } from './components/TeacherRecommendations';
import { SpatialHeatmap } from './components/SpatialHeatmap';
import { AnalyticsCharts } from './components/AnalyticsCharts';
import { DebugPanel } from './components/DebugPanel';
import { StudentDetailModal } from './components/StudentDetailModal';
import { SingleStudentView } from './components/SingleStudentView';
import { GeminiInsightsPanel, GeminiReportData } from './components/GeminiInsightsPanel';
import { ReportsExportPanel } from './components/ReportsExportPanel';
import { ToastContainer, ToastMessage } from './components/common/ToastContainer';
import { BrowserAiDiagnostics, BrowserAiPipeline, drawOverlayBoxes } from './ai/detector';
import { ClassroomSessionRecorder } from './ai/sessionRecorder';
import { API_BASE_URL, getApiBaseUrl } from './config';
import {
  ClassroomMetrics,
  ClassroomSessionSummary,
  StudentAnalytics,
  StudentFaceSnapshot,
  TimelinePoint,
} from './types/analytics';
import {
  downloadAllStudentsReport,
  downloadIndividualStudentReport,
  downloadOverallReport,
  PdfDownloadResult,
} from './utils/pdfReportGenerator';
import {
  LayoutGrid,
  User,
  RefreshCw,
  Video,
  Cpu,
  Upload,
  FileDown,
  ShieldCheck,
  ShieldOff,
  Trash2,
} from 'lucide-react';

const initialMetrics: ClassroomMetrics = {
  eci_score: 0.0,
  eci_status: 'No Face Detected',
  avg_attention: 0.0,
  avg_engagement: 0.0,
  avg_participation: 0.0,
  avg_confusion: 0.0,
  drowsy_count: 0,
  hand_raise_count: 0,
  live_detected_persons: 0,
  valid_face_count: 0,
  active_tracks: 0,
  camera_connected: false,
  camera_source: 'BROWSER_MEDIAPIPE_AI',
  performance: { fps: 0.0, latency_ms: 0.0 },
  students: [],
  recommendations: [],
};

export function App() {
  const [metrics, setMetrics] = useState<ClassroomMetrics>(initialMetrics);
  const [backendOnline, setBackendOnline] = useState<boolean>(false);
  const [cameraConsentGranted, setCameraConsentGranted] = useState<boolean>(true);
  const [cameraFacingMode, setCameraFacingMode] = useState<'user' | 'environment'>('user');
  const [browserCamActive, setBrowserCamActive] = useState<boolean>(false);
  const [mediaSourceMode, setMediaSourceMode] = useState<MediaSourceMode>('camera');
  const [uploadedFileName, setUploadedFileName] = useState<string | null>(null);
  const [isVideoUploaded, setIsVideoUploaded] = useState<boolean>(false);
  const [isMediaActive, setIsMediaActive] = useState<boolean>(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [cameraRetryTick, setCameraRetryTick] = useState<number>(0);
  const [modelRetryTick, setModelRetryTick] = useState<number>(0);
  const [showOverlays, setShowOverlays] = useState<boolean>(true);
  const [selectedStudentId, setSelectedStudentId] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<'classroom' | 'focused'>('classroom');
  const [focusedStudentId, setFocusedStudentId] = useState<string | null>(null);
  const [timelineHistory, setTimelineHistory] = useState<TimelinePoint[]>([]);
  const [geminiReport, setGeminiReport] = useState<GeminiReportData | null>(null);
  const [downloadingType, setDownloadingType] = useState<
    'overall' | 'individual' | 'all_students' | 'combined' | null
  >(null);
  const [lastExportStatus, setLastExportStatus] = useState<{
    success: boolean;
    message: string;
  } | null>(null);
  const [toasts, setToasts] = useState<ToastMessage[]>([]);
  const [modelDiag, setModelDiag] = useState<BrowserAiDiagnostics>({
    status: 'idle',
    delegate: 'GPU',
    error: null,
    loadedModels: [],
    browserSupported: typeof WebAssembly === 'object',
    memoryMb: null,
  });

  const lastTimelinePushRef = useRef<number>(0);
  const lastBackendSyncRef = useRef<number>(0);
  const lastUiUpdateRef = useRef<number>(0);
  const sessionIdRef = useRef<string>(`session-${Date.now()}`);
  const sessionStartRef = useRef<Date>(new Date());
  const sessionRecorderRef = useRef<ClassroomSessionRecorder>(
    new ClassroomSessionRecorder(sessionIdRef.current, sessionStartRef.current.getTime())
  );
  const [faceSnapshotsPermitted, setFaceSnapshotsPermitted] = useState<boolean>(true);
  const [sessionSummary, setSessionSummary] = useState<ClassroomSessionSummary>(() =>
    sessionRecorderRef.current.getSessionSummary(initialMetrics)
  );
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const imageCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const currentImageRef = useRef<HTMLImageElement | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const pipelineRef = useRef<BrowserAiPipeline>(new BrowserAiPipeline());

  const addToast = useCallback((toast: Omit<ToastMessage, 'id'>) => {
    const id = `toast-${Date.now()}-${Math.random().toString().slice(2, 6)}`;
    setToasts((prev) => [...prev, { ...toast, id }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 4500);
  }, []);

  const removeToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const runPdfExport = useCallback(
    (
      type: 'overall' | 'individual' | 'all_students',
      executor: (
        sourceLabel: string,
        currentSummary: ClassroomSessionSummary
      ) => PdfDownloadResult
    ) => {
      if (downloadingType !== null) return;
      setDownloadingType(type);
      try {
        const sourceLabel =
          mediaSourceMode === 'upload'
            ? `Uploaded Media (${uploadedFileName || 'Custom File'})`
            : browserCamActive
            ? `Browser Camera (${cameraFacingMode === 'user' ? 'Front' : 'Back'})`
            : 'Camera Off / Idle';

        const currentSummary = sessionRecorderRef.current.getSessionSummary(metrics);
        const result = executor(sourceLabel, currentSummary);

        if (result.success) {
          const msg = `Saved ${result.filename} (${result.pageCount} page${
            result.pageCount === 1 ? '' : 's'
          }).`;
          setLastExportStatus({ success: true, message: msg });
          addToast({
            type: 'success',
            title: 'PDF Report Downloaded',
            message: msg,
          });
        } else {
          const errMsg = result.error || 'Could not export the PDF report.';
          setLastExportStatus({ success: false, message: errMsg });
          addToast({
            type: 'error',
            title: 'PDF Generation Failed',
            message: errMsg,
          });
        }
      } catch (err) {
        const errMsg =
          err instanceof Error ? err.message : 'Unexpected error while generating PDF report.';
        setLastExportStatus({ success: false, message: errMsg });
        addToast({
          type: 'error',
          title: 'PDF Generation Failed',
          message: errMsg,
        });
      } finally {
        setDownloadingType(null);
      }
    },
    [downloadingType, mediaSourceMode, uploadedFileName, browserCamActive, cameraFacingMode, metrics, addToast]
  );

  const handleDownloadOverallPdf = useCallback(() => {
    runPdfExport('overall', (sourceLabel, currentSummary) =>
      downloadOverallReport({
        metrics,
        timelineHistory,
        geminiReport,
        sessionSummary: currentSummary,
        sessionId: sessionIdRef.current,
        sessionStartedAt: sessionStartRef.current,
        mediaSourceLabel: sourceLabel,
      })
    );
  }, [runPdfExport, metrics, timelineHistory, geminiReport]);

  const handleDownloadIndividualPdf = useCallback(
    (studentId: string) => {
      runPdfExport('individual', (sourceLabel, currentSummary) =>
        downloadIndividualStudentReport(
          {
            metrics,
            timelineHistory,
            geminiReport,
            sessionSummary: currentSummary,
            sessionId: sessionIdRef.current,
            sessionStartedAt: sessionStartRef.current,
            mediaSourceLabel: sourceLabel,
          },
          studentId
        )
      );
    },
    [runPdfExport, metrics, timelineHistory, geminiReport]
  );

  const handleDownloadAllStudentsPdf = useCallback(() => {
    runPdfExport('all_students', (sourceLabel, currentSummary) =>
      downloadAllStudentsReport({
        metrics,
        timelineHistory,
        geminiReport,
        sessionSummary: currentSummary,
        sessionId: sessionIdRef.current,
        sessionStartedAt: sessionStartRef.current,
        mediaSourceLabel: sourceLabel,
      })
    );
  }, [runPdfExport, metrics, timelineHistory, geminiReport]);

  const handleFocusStudent = useCallback((studentId: string) => {
    setFocusedStudentId(studentId);
    setViewMode('focused');
  }, []);

  const handleToggleFaceSnapshots = useCallback(() => {
    setFaceSnapshotsPermitted((prev) => {
      const next = !prev;
      sessionRecorderRef.current.setFaceSnapshotsPermitted(next);
      setSessionSummary(sessionRecorderRef.current.getSessionSummary(metrics));
      addToast({
        type: next ? 'info' : 'warning',
        title: next ? 'Face Snapshots Enabled' : 'Face Snapshots Disabled',
        message: next
          ? 'One representative face-only crop per student may be stored in private session RAM.'
          : 'Temporary face snapshots deleted from session memory and excluded from PDF.',
      });
      return next;
    });
  }, [metrics, addToast]);

  const handleResetSession = useCallback(() => {
    const now = Date.now();
    const newId = `session-${now}`;
    sessionIdRef.current = newId;
    sessionStartRef.current = new Date(now);
    pipelineRef.current.resetSession();
    sessionRecorderRef.current.reset(newId, now);
    sessionRecorderRef.current.setFaceSnapshotsPermitted(faceSnapshotsPermitted);
    setTimelineHistory([]);
    setGeminiReport(null);
    setFocusedStudentId(null);
    setLastExportStatus(null);
    setMetrics(initialMetrics);
    setSessionSummary(sessionRecorderRef.current.getSessionSummary(initialMetrics));
    addToast({
      type: 'info',
      title: 'Session Cleared',
      message: 'All recorded timelines and temporary face snapshots have been deleted.',
    });
  }, [faceSnapshotsPermitted, addToast]);

  const applyAnalyticsUpdate = useCallback(
    (
      analytics: ClassroomMetrics,
      source?: HTMLVideoElement | HTMLCanvasElement | HTMLImageElement,
      srcW = 0,
      srcH = 0,
      alreadyRecorded = false
    ) => {
      const now = Date.now();
      if (!alreadyRecorded) {
        sessionRecorderRef.current.recordMetrics(analytics, now, source, srcW, srcH);
      }
      setMetrics(analytics);
      setSessionSummary(sessionRecorderRef.current.getSessionSummary(analytics));

      if (now - lastTimelinePushRef.current >= 2000 && (analytics.valid_face_count ?? 0) > 0) {
      lastTimelinePushRef.current = now;
      const label = new Date().toLocaleTimeString([], {
        hour12: false,
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
      });
      setTimelineHistory((prev) => [
        ...prev.slice(-29),
        {
          time: label,
          attention: analytics.avg_attention ?? 0,
          engagement: analytics.avg_engagement ?? 0,
          confusion: analytics.avg_confusion ?? 0,
        },
      ]);
    }

    // Periodically send ONLY aggregated anonymized metrics (never raw frames or biometrics)
    if (now - lastBackendSyncRef.current >= 4000) {
      lastBackendSyncRef.current = now;
      fetch(`${getApiBaseUrl()}/api/analytics`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: sessionIdRef.current,
          timestamp: new Date().toISOString(),
          eci_score: analytics.eci_score,
          eci_status: analytics.eci_status,
          avg_attention: analytics.avg_attention,
          avg_engagement: analytics.avg_engagement,
          avg_participation: analytics.avg_participation,
          avg_confusion: analytics.avg_confusion,
          drowsy_count: analytics.drowsy_count,
          hand_raise_count: analytics.hand_raise_count,
          live_detected_persons: analytics.live_detected_persons,
          valid_face_count: analytics.valid_face_count,
          active_tracks: analytics.active_tracks,
          fps: analytics.performance?.fps ?? 0,
          latency_ms: analytics.performance?.latency_ms ?? 0,
        }),
      })
        .then((res) => {
          if (res.ok) setBackendOnline(true);
        })
        .catch(() => {
          setBackendOnline(false);
        });
    }
  }, []);

  // Initialize Browser MediaPipe AI Models
  useEffect(() => {
    let active = true;
    const pipeline = pipelineRef.current;

    pipeline.initialize((diag) => {
      if (active) setModelDiag({ ...diag });
    }).then((ok) => {
      if (!active) return;
      if (ok) {
        addToast({
          type: 'success',
          title: 'Browser AI Ready',
          message: `MediaPipe Tasks loaded (${pipeline.diagnostics.delegate} delegate).`,
        });
      } else {
        addToast({
          type: 'error',
          title: 'Model Load Failed',
          message: pipeline.diagnostics.error || 'Could not initialize browser AI models.',
        });
      }
    });

    return () => {
      active = false;
    };
  }, [modelRetryTick, addToast]);

  // Cleanup models & temporary face snapshots on unmount / unload
  useEffect(() => {
    const pipeline = pipelineRef.current;
    const recorder = sessionRecorderRef.current;
    const handleBeforeUnload = () => {
      recorder.clearAllFaceSnapshots();
    };
    if (typeof window !== 'undefined') {
      window.addEventListener('beforeunload', handleBeforeUnload);
    }
    return () => {
      if (typeof window !== 'undefined') {
        window.removeEventListener('beforeunload', handleBeforeUnload);
      }
      recorder.clearAllFaceSnapshots();
      pipeline.dispose();
    };
  }, []);

  // Browser MediaDevices getUserMedia camera management
  const stopBrowserCamera = useCallback(() => {
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((tr) => tr.stop());
      mediaStreamRef.current = null;
    }
    setBrowserCamActive(false);
  }, []);

  useEffect(() => {
    let cancelled = false;
    setCameraError(null);

    if (!cameraConsentGranted || mediaSourceMode !== 'camera') {
      stopBrowserCamera();
      return;
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const msg = 'Browser camera access requires HTTPS or localhost.';
      setCameraError(msg);
      return;
    }

    const startCamera = async () => {
      const constraintsList: MediaStreamConstraints[] = [
        {
          video: {
            width: { ideal: 640 },
            height: { ideal: 480 },
            facingMode: cameraFacingMode,
          },
          audio: false,
        },
        {
          video: {
            facingMode: cameraFacingMode,
          },
          audio: false,
        },
        {
          video: true,
          audio: false,
        },
      ];

      for (const constraints of constraintsList) {
        if (cancelled) return;
        try {
          const stream = await navigator.mediaDevices.getUserMedia(constraints);
          if (cancelled) {
            stream.getTracks().forEach((t) => t.stop());
            return;
          }
          mediaStreamRef.current = stream;
          stream.getVideoTracks().forEach((track) => {
            track.onended = () => {
              setBrowserCamActive(false);
              setCameraError('Camera disconnected. Tap Retry Camera or choose an image/video to upload.');
              setMetrics((prev) => ({
                ...prev,
                camera_connected: false,
                live_detected_persons: 0,
                valid_face_count: 0,
                active_tracks: 0,
                students: [],
              }));
            };
          });
          if (videoRef.current) {
            videoRef.current.srcObject = stream;
            videoRef.current.play().catch(() => {});
          }
          setCameraError(null);
          setBrowserCamActive(true);
          return;
        } catch (err: any) {
          const errName = err?.name || '';
          if (errName === 'NotAllowedError' || errName === 'PermissionDeniedError') {
            setBrowserCamActive(false);
            setCameraError('Camera permission denied. Allow camera access in your phone/browser settings, or choose an image/video to upload.');
            return;
          }
          // Continue to next constraint tier for mobile camera driver compatibility
        }
      }

      setBrowserCamActive(false);
      setCameraError('Could not start camera with requested constraints. Connect a camera, tap Retry, or choose an image/video to upload.');
    };

    startCamera();

    return () => {
      cancelled = true;
      stopBrowserCamera();
    };
  }, [cameraRetryTick, cameraConsentGranted, cameraFacingMode, mediaSourceMode, stopBrowserCamera]);

  const handleFileUpload = useCallback(
    (file: File) => {
      stopBrowserCamera();
      setMediaSourceMode('upload');
      setUploadedFileName(file.name);

      if (file.type.startsWith('video/')) {
        setIsVideoUploaded(true);
        currentImageRef.current = null;
        const url = URL.createObjectURL(file);
        if (videoRef.current) {
          videoRef.current.srcObject = null;
          videoRef.current.src = url;
          videoRef.current.loop = true;
          videoRef.current.play().catch(() => {});
        }
        setIsMediaActive(true);
      } else {
        setIsVideoUploaded(false);
        const url = URL.createObjectURL(file);
        const img = new Image();
        img.src = url;
        img.onload = () => {
          currentImageRef.current = img;
          const canvas = imageCanvasRef.current;
          if (canvas) {
            canvas.width = img.naturalWidth || 640;
            canvas.height = img.naturalHeight || 480;
            const ctx = canvas.getContext('2d');
            ctx?.drawImage(img, 0, 0);
          }
          setIsMediaActive(true);

          if (pipelineRef.current.diagnostics.status === 'ready' && canvas) {
            const res = pipelineRef.current.processVideoFrame(canvas, performance.now(), true);
            if (res) {
              if (overlayCanvasRef.current) {
                drawOverlayBoxes(overlayCanvasRef.current, canvas.width, canvas.height, res.students || []);
              }
              applyAnalyticsUpdate(res, canvas, canvas.width, canvas.height);
            }
          }
        };
      }
    },
    [stopBrowserCamera, applyAnalyticsUpdate]
  );

  const handleSelectMediaSourceMode = useCallback((mode: MediaSourceMode) => {
    if (mode === 'camera') {
      currentImageRef.current = null;
      setIsVideoUploaded(false);
      setIsMediaActive(false);
      setMediaSourceMode('camera');
      setCameraConsentGranted(true);
      setCameraRetryTick((t) => t + 1);
    } else {
      setIsMediaActive(false);
      setMediaSourceMode('upload');
    }
  }, []);

  // Browser-side real-time AI inference loop (throttled ~10 FPS for CPU/memory efficiency)
  useEffect(() => {
    const isRunning = browserCamActive || isMediaActive;
    if (!isRunning || modelDiag.status !== 'ready') return;

    let rafId = 0;
    let lastRun = 0;

    const tick = (now: number) => {
      rafId = requestAnimationFrame(tick);
      if (now - lastRun < 100) return; // ~10 FPS AI inference
      lastRun = now;

      const isImageSource = mediaSourceMode === 'upload' && !isVideoUploaded;
      const canvas = overlayCanvasRef.current;
      let source: HTMLVideoElement | HTMLCanvasElement | null = null;
      let srcW = 0;
      let srcH = 0;

      if (isImageSource) {
        source = imageCanvasRef.current;
        if (source) {
          srcW = source.width;
          srcH = source.height;
          if (currentImageRef.current) {
            const ctx = source.getContext('2d');
            ctx?.drawImage(currentImageRef.current, 0, 0);
          }
        }
      } else {
        const vid = videoRef.current;
        if (vid && vid.readyState >= 2) {
          source = vid;
          srcW = vid.videoWidth;
          srcH = vid.videoHeight;
        }
      }

      if (!source || srcW === 0 || srcH === 0) return;

      const result = pipelineRef.current.processVideoFrame(source, now, true);
      if (result) {
        sessionRecorderRef.current.recordMetrics(result, Date.now(), source, srcW, srcH);
        if (canvas) {
          drawOverlayBoxes(canvas, srcW, srcH, result.students || []);
        }

        // Throttle React state updates to ~3 times a second (300ms)
        // Completely eliminates DOM thrashing, card resizing, and UI shaking!
        if (now - lastUiUpdateRef.current >= 300) {
          lastUiUpdateRef.current = now;
          applyAnalyticsUpdate(result, source, srcW, srcH, true);
        }
      }
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [browserCamActive, isMediaActive, modelDiag.status, mediaSourceMode, isVideoUploaded, applyAnalyticsUpdate]);

  // Lightweight backend health check (handles Render free-tier sleeping/cold starts)
  const checkBackendHealth = useCallback(() => {
    fetch(`${API_BASE_URL}/health`)
      .then((res) => {
        setBackendOnline(res.ok);
      })
      .catch(() => {
        setBackendOnline(false);
      });
  }, []);

  useEffect(() => {
    checkBackendHealth();
    const timer = setInterval(checkBackendHealth, 15000);
    return () => clearInterval(timer);
  }, [checkBackendHealth]);

  // Deduplicate active student list strictly by student_id
  const studentsList: StudentAnalytics[] = [];
  const seenActiveIds = new Set<string>();
  for (const s of metrics.students || []) {
    if (!seenActiveIds.has(s.student_id)) {
      seenActiveIds.add(s.student_id);
      studentsList.push(s);
    }
  }

  // Strictly match focused student without silent substitution to another student
  const focusedStudent = focusedStudentId
    ? studentsList.find((s) => s.student_id === focusedStudentId) ?? null
    : null;
  const focusedSessionRecord = focusedStudentId
    ? sessionSummary.students.find((r) => r.studentId === focusedStudentId) ?? null
    : null;
  const isFocusedTemporarilyUnavailable = Boolean(focusedStudentId && !focusedStudent);

  // Build strict ID -> FaceSnapshot lookup map
  const studentSnapshotsMap: Record<string, StudentFaceSnapshot | null> = {};
  for (const rec of sessionSummary.students) {
    studentSnapshotsMap[rec.studentId] = rec.faceSnapshot;
  }

  // Combined ordered list of all session student IDs for Focused View switcher
  const focusedTabIds: string[] = Array.from(
    new Set([
      ...sessionSummary.students.map((r) => r.studentId),
      ...studentsList.map((s) => s.student_id),
    ])
  ).sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));

  const perf = metrics.performance || { fps: 0.0, latency_ms: 0.0 };
  const capturedSnapshotsCount = sessionSummary.students.filter((s) => Boolean(s.faceSnapshot)).length;

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100 flex flex-col font-sans antialiased selection:bg-emerald-600 selection:text-white">
      <Header
        metrics={metrics}
        isConnected={backendOnline}
        cameraSourceLabel={browserCamActive ? 'Browser Camera' : 'Camera Off'}
        modelDiagnostics={modelDiag}
      />

      <main className="flex-1 max-w-[1600px] w-full mx-auto p-4 md:p-6 space-y-6">
        <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-3 bg-zinc-900/60 p-3 rounded-xl border border-zinc-800/80">
          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={() => setViewMode('classroom')}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 transition-all cursor-pointer ${
                viewMode === 'classroom'
                  ? 'bg-zinc-800 text-white shadow-sm border border-zinc-700'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              <LayoutGrid className="w-3.5 h-3.5" />
              Classroom View
            </button>
            <button
              type="button"
              onClick={() => {
                if (!focusedStudentId) {
                  const firstId =
                    studentsList[0]?.student_id ?? sessionSummary.students[0]?.studentId ?? null;
                  if (firstId) setFocusedStudentId(firstId);
                }
                setViewMode('focused');
              }}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 transition-all cursor-pointer ${
                viewMode === 'focused'
                  ? 'bg-zinc-800 text-white shadow-sm border border-zinc-700'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              <User className="w-3.5 h-3.5" />
              Focused Student View
            </button>

            <span className="hidden sm:inline text-zinc-700">|</span>

            <button
              onClick={() => {
                if (browserCamActive) {
                  setCameraConsentGranted(false);
                  stopBrowserCamera();
                } else {
                  setCameraConsentGranted(true);
                  setCameraRetryTick((c) => c + 1);
                }
              }}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 transition-all cursor-pointer border ${
                browserCamActive
                  ? 'bg-rose-950/60 text-rose-300 border-rose-800/80 hover:bg-rose-900/60'
                  : 'bg-emerald-950/70 text-emerald-300 border-emerald-800/80 hover:bg-emerald-900/60'
              }`}
            >
              <Video className="w-3.5 h-3.5" />
              {browserCamActive ? 'Stop Camera' : 'Start Camera'}
            </button>

            <button
              onClick={() => {
                setCameraFacingMode((prev) => (prev === 'user' ? 'environment' : 'user'));
                setCameraRetryTick((c) => c + 1);
              }}
              className="px-2.5 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 bg-zinc-900 hover:bg-zinc-800 text-zinc-300 border border-zinc-800 cursor-pointer transition-all"
              title="Flip between Front (Selfie) and Back (Classroom) Camera on mobile phones"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              <span>{cameraFacingMode === 'user' ? 'Front Cam' : 'Back Cam'}</span>
            </button>

            <span className="px-2.5 py-1.5 rounded-lg text-xs font-mono flex items-center gap-1.5 bg-zinc-900 text-zinc-300 border border-zinc-800">
              Browser AI (Zero Cloud Video)
            </span>

            <button
              type="button"
              onClick={handleToggleFaceSnapshots}
              className={`px-2.5 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 border cursor-pointer transition-all ${
                faceSnapshotsPermitted
                  ? 'bg-zinc-900 hover:bg-zinc-800 text-emerald-300 border-zinc-700'
                  : 'bg-amber-950/60 hover:bg-amber-900/60 text-amber-300 border-amber-800/80'
              }`}
              title="Toggle whether 1 local face-only crop per student can be saved in private session RAM for PDF reports"
            >
              {faceSnapshotsPermitted ? (
                <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
              ) : (
                <ShieldOff className="w-3.5 h-3.5 text-amber-400" />
              )}
              <span>
                {faceSnapshotsPermitted
                  ? `Face Snapshots: On (${capturedSnapshotsCount})`
                  : 'Face Snapshots: Off'}
              </span>
            </button>

            <button
              type="button"
              onClick={handleResetSession}
              className="px-2.5 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 bg-zinc-900 hover:bg-zinc-800 text-zinc-300 border border-zinc-800 cursor-pointer transition-all"
              title="Clear recorded timelines and delete temporary face snapshots"
            >
              <Trash2 className="w-3.5 h-3.5 text-zinc-400" />
              <span>Clear Session</span>
            </button>

            <button
              type="button"
              onClick={handleDownloadOverallPdf}
              disabled={downloadingType !== null}
              className="px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 bg-zinc-100 hover:bg-white text-zinc-950 border border-zinc-300 shadow-sm cursor-pointer transition-all disabled:opacity-50"
              title="Download Overall Classroom Report as PDF"
            >
              <FileDown className="w-3.5 h-3.5 text-emerald-700" />
              <span>
                {downloadingType === 'overall' ? 'Generating PDF...' : 'Download PDF Report'}
              </span>
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-3 text-xs text-zinc-400 font-mono">
            <span>
              Tracks: <strong className="text-emerald-400">{metrics.active_tracks ?? studentsList.length}</strong>
            </span>
            <span className="text-zinc-600">•</span>
            <span>
              Latency: <strong className="text-zinc-200">{perf.latency_ms.toFixed(1)} ms</strong>
            </span>
            <span className="text-zinc-600">•</span>
            <span>
              FPS: <strong className="text-zinc-200">{perf.fps.toFixed(1)}</strong>
            </span>
            {modelDiag.memoryMb !== null && (
              <>
                <span className="text-zinc-600">•</span>
                <span>
                  JS Heap: <strong className="text-zinc-200">{modelDiag.memoryMb} MB</strong>
                </span>
              </>
            )}
            <button
              onClick={checkBackendHealth}
              className="p-1 rounded hover:bg-zinc-800 text-zinc-400 hover:text-white transition-all cursor-pointer"
              title="Ping Backend Health"
            >
              <RefreshCw className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {(cameraError || modelDiag.status === 'error' || !backendOnline) && (
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 bg-amber-950/40 border border-amber-800/60 text-amber-200 px-4 py-2.5 rounded-xl text-xs">
            <div className="space-y-1">
              {modelDiag.status === 'error' && (
                <div className="flex items-center gap-1.5 text-rose-300">
                  <Cpu className="w-3.5 h-3.5 shrink-0" />
                  <span>Browser AI model failure: {modelDiag.error}</span>
                </div>
              )}
              {cameraError && <div>{cameraError}</div>}
              {!backendOnline && (
                <div>
                  Metadata backend is sleeping or waking up (Render free-tier cold start). Browser AI continues running locally.
                </div>
              )}
            </div>
            <div className="flex items-center gap-2 shrink-0">
              {modelDiag.status === 'error' && (
                <button
                  onClick={() => setModelRetryTick((c) => c + 1)}
                  className="px-3 py-1.5 rounded-lg bg-rose-600/30 hover:bg-rose-600/50 border border-rose-500/50 text-rose-100 font-semibold cursor-pointer"
                >
                  Retry Models
                </button>
              )}
              {cameraError && mediaSourceMode === 'camera' && (
                <>
                  <button
                    onClick={() => setCameraRetryTick((c) => c + 1)}
                    className="px-3 py-1.5 rounded-lg bg-amber-600/30 hover:bg-amber-600/50 border border-amber-500/50 text-amber-100 font-semibold cursor-pointer"
                  >
                    Retry Camera
                  </button>
                  <button
                    onClick={() => handleSelectMediaSourceMode('upload')}
                    className="px-3 py-1.5 rounded-lg bg-blue-600/40 hover:bg-blue-600/60 border border-blue-500/50 text-blue-100 font-semibold cursor-pointer flex items-center gap-1.5"
                  >
                    <Upload className="w-3.5 h-3.5" />
                    <span>Upload Image/Video</span>
                  </button>
                </>
              )}
            </div>
          </div>
        )}

        <MetricsGrid metrics={metrics} />

        {viewMode === 'classroom' ? (
          <>
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              <div className="lg:col-span-2">
                <LiveClassroomView
                  students={studentsList}
                  studentSnapshots={studentSnapshotsMap}
                  faceSnapshotsPermitted={faceSnapshotsPermitted}
                  onSelectStudent={handleFocusStudent}
                  onInspectStudentDetails={(id) => setSelectedStudentId(id)}
                  videoRef={videoRef}
                  overlayCanvasRef={overlayCanvasRef}
                  imageCanvasRef={imageCanvasRef}
                  browserCamActive={browserCamActive || isMediaActive}
                  modelStatus={modelDiag.status}
                  showOverlays={showOverlays}
                  onToggleOverlays={() => setShowOverlays((s) => !s)}
                  cameraFacingMode={cameraFacingMode}
                  onToggleFacingMode={() => setCameraFacingMode((m) => (m === 'user' ? 'environment' : 'user'))}
                  mediaSourceMode={mediaSourceMode}
                  onSelectMediaSourceMode={handleSelectMediaSourceMode}
                  onFileUpload={handleFileUpload}
                  uploadedFileName={uploadedFileName}
                />
              </div>
              <div className="lg:col-span-1">
                <TeacherRecommendations recommendations={metrics.recommendations || []} />
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <SpatialHeatmap
                students={studentsList}
                studentSnapshots={studentSnapshotsMap}
                faceSnapshotsPermitted={faceSnapshotsPermitted}
                onSelectStudent={handleFocusStudent}
              />
              <AnalyticsCharts metrics={metrics} timelineHistory={timelineHistory} />
            </div>

            <ReportsExportPanel
              sessionSummary={sessionSummary}
              geminiReport={geminiReport}
              downloadingType={downloadingType}
              lastExportStatus={lastExportStatus}
              onDownloadOverall={handleDownloadOverallPdf}
              onDownloadIndividual={handleDownloadIndividualPdf}
              onDownloadAllStudents={handleDownloadAllStudentsPdf}
            />

            <GeminiInsightsPanel
              metrics={metrics}
              sessionSummary={sessionSummary}
              backendOnline={backendOnline}
              onReportUpdate={setGeminiReport}
              onDownloadPdf={handleDownloadOverallPdf}
              downloadingPdf={downloadingType !== null}
            />
          </>
        ) : (
          <div className="space-y-4">
            {focusedTabIds.length > 0 && (
              <div className="flex items-center gap-2 overflow-x-auto pb-2">
                <span className="text-xs text-zinc-400 font-semibold uppercase tracking-wider mr-1 shrink-0">
                  Select Student:
                </span>
                {focusedTabIds.map((id) => {
                  const isActiveNow = seenActiveIds.has(id);
                  const isSelected = focusedStudentId === id;
                  return (
                    <button
                      type="button"
                      key={id}
                      onClick={() => setFocusedStudentId(id)}
                      className={`px-3 py-1.5 rounded-lg text-xs font-mono transition-all cursor-pointer border flex items-center gap-1.5 shrink-0 ${
                        isSelected
                          ? 'bg-emerald-950/70 text-emerald-300 border-emerald-700'
                          : 'bg-zinc-900 text-zinc-400 border-zinc-800 hover:text-zinc-200'
                      }`}
                    >
                      <span
                        className={`h-1.5 w-1.5 rounded-full ${
                          isActiveNow ? 'bg-emerald-400' : 'bg-amber-400'
                        }`}
                      ></span>
                      <span>{id}</span>
                      {!isActiveNow && (
                        <span className="text-[9px] text-amber-300 opacity-80">(Unavailable)</span>
                      )}
                    </button>
                  );
                })}
              </div>
            )}

            <SingleStudentView
              focusedStudentId={focusedStudentId}
              student={focusedStudent}
              sessionRecord={focusedSessionRecord}
              faceSnapshotsPermitted={faceSnapshotsPermitted}
              isTemporarilyUnavailable={isFocusedTemporarilyUnavailable}
              onBackToClassroom={() => setViewMode('classroom')}
              onDownloadIndividualPdf={handleDownloadIndividualPdf}
              downloadingPdf={downloadingType === 'individual'}
            />
          </div>
        )}

        <DebugPanel
          students={studentsList}
          personCount={metrics.live_detected_persons ?? 0}
          validFaceCount={metrics.valid_face_count ?? 0}
          activeTracks={metrics.active_tracks ?? studentsList.length}
        />
      </main>

      {selectedStudentId && (
        <StudentDetailModal
          studentId={selectedStudentId}
          studentData={studentsList.find((s) => s.student_id === selectedStudentId) || null}
          onClose={() => setSelectedStudentId(null)}
        />
      )}

      <ToastContainer toasts={toasts} onRemoveToast={removeToast} />
    </div>
  );
}
export default App;
