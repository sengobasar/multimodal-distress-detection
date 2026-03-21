import sys
from pathlib import Path
import numpy as np
import cv2
import librosa

# ---------------------------------------------------------
# Fix import path to face_module
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]
FACE_MODULE_DIR = BASE_DIR / "face_module"

if str(FACE_MODULE_DIR) not in sys.path:
    sys.path.append(str(FACE_MODULE_DIR))

# =========================================================
# Multimodal Affect Pipeline
# =========================================================

def run_affect_pipeline(face_path: str, voice_path: str, session_logger=None):
    # If no logger is provided, use a dummy logger to prevent crashes
    class DummyLogger:
        def info(self, *args, **kwargs): pass
        def warning(self, *args, **kwargs): pass
        def error(self, *args, **kwargs): pass
    
    if session_logger is None:
        session_logger = DummyLogger()

    # ---------------------------------------------------------
    # Lazy imports for face modules
    # ---------------------------------------------------------
    from detection.face_detector import FaceDetector
    from alignment.face_landmarks import FaceLandmarks
    from emotion_model.emotion_classifier import EmotionClassifier

    from features.valence_arousal import ValenceArousalCalculator
    from features.distress_score import DistressScoreCalculator
    from features.facial_behavior import FacialBehaviorExtractor
    from features.feature_fusion import FeatureFusion
    from features.temporal_tracker import TemporalEmotionTracker

    # ---------------------------------------------------------
    # Lazy imports for voice modules
    # ---------------------------------------------------------
    from voice_module.features.mfcc_extractor import MFCCExtractor
    from voice_module.features.pitch_extractor import PitchExtractor
    from voice_module.features.jitter_shimmer import JitterShimmerExtractor
    from voice_module.voice_emotion_model import VoiceEmotionModel

    detector = FaceDetector()
    landmarks_detector = FaceLandmarks()
    classifier = EmotionClassifier()

    va_calculator = ValenceArousalCalculator()
    distress_calculator = DistressScoreCalculator()

    behavior_extractor = FacialBehaviorExtractor()
    fusion = FeatureFusion()

    mfcc_extractor = MFCCExtractor()
    pitch_extractor = PitchExtractor()
    js_extractor = JitterShimmerExtractor()
    voice_model = VoiceEmotionModel()

    # -----------------------------------------------------
    # Default outputs (in case of failure)
    # -----------------------------------------------------
    v, a, d = 0.5, 0.0, 0.0  # Valence, Arousal, Distress
    behavior_features = {"blink_rate": 0, "mouth_open": 0, "head_movement": 0}
    voice_emotion = {"valence": 0.5, "arousal": 0.0, "distress": 0.0}
    voice_features = {"pitch": 0, "jitter": 0, "shimmer": 0, "energy": 0}

    # =====================================================
    # PATH VALIDATION
    # =====================================================

    p_face = Path(face_path)
    p_voice = Path(voice_path)

    tracker = TemporalEmotionTracker(window_size=100)
    sampled_frames = 0
    stats = None

    # =====================================================
    # FACE PROCESSING
    # =====================================================
    face_processing_status = "SKIPPED" # Initialize status for face processing
    total_frames = 0 # Initialize total_frames here

    if p_face.exists():
        file_size = p_face.stat().st_size
        if file_size < 1000:
            session_logger.error("AFFECT_PIPELINE", "FACE_ERROR", f"Face video file too small ({file_size} bytes). Likely failed capture for {p_face}.")
            face_processing_status = "FAILED_SMALL_FILE"
        else:
            try:
                # Try with CAPV backends for Windows support
                cap = cv2.VideoCapture(str(p_face), cv2.CAP_ANY)
                if not cap.isOpened():
                    cap = cv2.VideoCapture(str(p_face))
                
                if not cap.isOpened():
                    session_logger.error("AFFECT_PIPELINE", "FACE_ERROR", f"OpenCV could not open video: {p_face}. Ext: {p_face.suffix}. Size: {file_size}")
                    face_processing_status = "FAILED_OPENCV_OPEN"
                else:
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) # Get total frames here
                    session_logger.info("AFFECT_PIPELINE", "FACE_INFO", f"Video {p_face} opened. Original FPS: {fps:.1f}, Total frames: {total_frames}")

                    # Normalize FPS: If unrealistic (too low or too high), clamp to 30.0
                    if fps < 5 or fps > 60:
                        session_logger.warning("AFFECT_PIPELINE", "FACE_WARNING", f"Unrealistic FPS ({fps:.1f}) detected. Normalizing to 30.0.")
                        fps = 30.0
                    
                    # Adaptive Sampling:
                    # Default: sample ~4 frames per second for good coverage (interval = fps // 4)
                    # If video is short (e.g., < 5 seconds or < 150 frames), sample more frequently.
                    video_duration_seconds = total_frames / fps if fps > 0 else 0
                    
                    frame_interval = max(1, int(fps // 4)) # Default to sampling every 4 frames (approx)
                    if video_duration_seconds < 5.0 or total_frames < 150:
                        frame_interval = max(1, int(fps // 2)) # Sample every other frame for short videos
                        session_logger.info("AFFECT_PIPELINE", "FACE_INFO", f"Short video detected (Duration: {video_duration_seconds:.2f}s, Frames: {total_frames}). Reducing sampling interval.")
                    if video_duration_seconds < 2.0 or total_frames < 60:
                        frame_interval = 1 # Sample every frame for very short videos
                        session_logger.info("AFFECT_PIPELINE", "FACE_INFO", f"Very short video detected. Sampling every frame.")


                    frame_count = 0
                    num_faces_detected_in_frames = 0 # Track frames where faces were actually detected
                    session_logger.info("AFFECT_PIPELINE", "FACE_INFO", 
                                        f"Sampling video. Effective FPS: {fps:.1f}, "
                                        f"Calculated sampling interval: {frame_interval} (sampling every {frame_interval}th frame). "
                                        f"Total frames: {total_frames}.")

                    while True:
                        ret, frame = cap.read()
                        if not ret:
                            if frame_count == 0:
                                session_logger.error("AFFECT_PIPELINE", "FACE_ERROR", f"No frames read from video. Ext: {p_face.suffix}")
                                face_processing_status = "FAILED_NO_FRAMES"
                            break
                        
                        if frame_count % frame_interval == 0:
                            faces = detector.detect_faces(frame)
                            if len(faces) > 0:
                                x, y, w, h, face = faces[0]
                                emotion_probs = classifier.predict_emotion(face)
                                if emotion_probs:
                                    fv, fa = va_calculator.compute(emotion_probs)
                                    fd = distress_calculator.compute(fv, fa)
                                    tracker.update(fv, fa, fd)
                                    
                                    landmarks = landmarks_detector.extract_landmarks(face)
                                    if landmarks:
                                        frame_behavior = behavior_extractor.compute_features(landmarks)
                                        behavior_features.update(frame_behavior)
                                
                                sampled_frames += 1
                                num_faces_detected_in_frames += 1
                            else:
                                session_logger.info("AFFECT_PIPELINE", "FACE_INFO", f"Frame {frame_count} sampled but no faces detected.")
                        else:
                            session_logger.debug("AFFECT_PIPELINE", "FACE_DEBUG", f"Frame {frame_count} skipped due to sampling interval ({frame_interval}).")
                        
                        frame_count += 1
                        if frame_count > (fps * 16) and frame_interval > 1: # Limit processing to 16 seconds of video
                            session_logger.info("AFFECT_PIPELINE", "FACE_INFO", f"Video processing stopped after {frame_count} frames (16s limit).")
                            break
                    
                    cap.release()
                    
                    stats = tracker.get_temporal_state()
                    if stats:
                        v = stats["valence_avg"]
                        a = stats["arousal_avg"]
                        d = stats["distress_avg"]
                        session_logger.info("AFFECT_PIPELINE", "FACE_SUCCESS", 
                                            f"Processed {sampled_frames} frames (faces detected in {num_faces_detected_in_frames} of them) out of {frame_count} total. "
                                            f"Mean Valence: {v:.3f}, Arousal: {a:.3f}, Distress: {d:.3f}")
                        face_processing_status = "SUCCESS"
                    else:
                        if num_faces_detected_in_frames == 0:
                            session_logger.warning("AFFECT_PIPELINE", "FACE_FAILED_NO_DETECTION", f"No faces detected in any sampled frames from {p_face}.")
                            face_processing_status = "FAILED_NO_DETECTION"
                        else:
                            session_logger.warning("AFFECT_PIPELINE", "FACE_WARNING", f"Faces detected but no temporal state could be computed for {p_face}.")
                            face_processing_status = "FAILED_TEMPORAL_STATE"
                    
                    if sampled_frames < 10:
                        session_logger.warning("AFFECT_PIPELINE", "LOW_FACE_CONFIDENCE", f"Only {sampled_frames} frames with valid face data were processed. Results may be less reliable.")

            except Exception as e:
                session_logger.error("AFFECT_PIPELINE", "FACE_ERROR", f"Face processing failed: {e}", exc=e)
                face_processing_status = "FAILED_EXCEPTION"
    else:
        session_logger.warning("AFFECT_PIPELINE", "FACE_WARNING", f"Face file MISSING at: {p_face.resolve()}")
        face_processing_status = "MISSING_FILE"

    # =====================================================
    # VOICE PROCESSING
    # =====================================================
    voice_processing_status = "SKIPPED" # Initialize status for voice processing
    
    if p_voice.exists():
        file_size_audio = p_voice.stat().st_size
        if file_size_audio < 200:
             session_logger.error("AFFECT_PIPELINE", "VOICE_ERROR", f"Audio file too small ({file_size_audio} bytes) for {p_voice}.")
             voice_processing_status = "FAILED_SMALL_FILE"
        else:
            try:
                session_logger.info("AFFECT_PIPELINE", "VOICE_INFO", f"Loading audio: {p_voice}. Ext: {p_voice.suffix}")
                audio_signal, sr = librosa.load(str(p_voice), sr=16000)
                
                if audio_signal is not None and len(audio_signal) > 0:
                    energy = np.sum(audio_signal ** 2)
                    mfcc = mfcc_extractor.extract(audio_signal)
                    pitch = pitch_extractor.extract(audio_signal)
                    
                    session_logger.info("AFFECT_PIPELINE", "VOICE_INFO", f"Audio signal loaded. Sample rate: {sr}, Duration: {len(audio_signal)/sr:.2f}s, MFCC shape: {mfcc.shape}")

                    # Basic sanity signal for jitter/shimmer
                    pitch_series = [pitch] * 20
                    if len(audio_signal) >= 20:
                        amp_series = np.abs(audio_signal[:20])
                    else:
                        amp_series = np.pad(np.abs(audio_signal), (0, 20-len(audio_signal)))

                    jitter, shimmer = js_extractor.compute(pitch_series, amp_series)

                    voice_features = {
                        "pitch": float(pitch),
                        "jitter": float(jitter),
                        "shimmer": float(shimmer),
                        "energy": float(energy)
                    }
                    session_logger.info("AFFECT_PIPELINE", "VOICE_INFO", f"Extracted voice features: Pitch={pitch:.2f}, Jitter={jitter:.4f}, Shimmer={shimmer:.4f}, Energy={energy:.2f}")

                    voice_emotion = voice_model.compute(
                        mfcc, pitch, jitter, shimmer, energy
                    )
                    session_logger.info("AFFECT_PIPELINE", "VOICE_SUCCESS", f"Voice analysis complete. Voice Emotion: {voice_emotion}")
                    voice_processing_status = "SUCCESS"
                else:
                    session_logger.error("AFFECT_PIPELINE", "VOICE_ERROR", f"Audio signal is empty after loading {p_voice}.")
                    voice_processing_status = "FAILED_EMPTY_SIGNAL"
            except Exception as e:
                session_logger.error("AFFECT_PIPELINE", "VOICE_ERROR", f"Voice processing failed: {e}", exc=e)
                voice_processing_status = "FAILED_EXCEPTION"
    else:
        session_logger.warning("AFFECT_PIPELINE", "VOICE_WARNING", f"Voice file MISSING at: {p_voice.resolve()}")
        voice_processing_status = "MISSING_FILE"
    
    session_logger.info("AFFECT_PIPELINE", "STATUS_SUMMARY", f"Face processing: {face_processing_status}, Voice processing: {voice_processing_status}")

    # =====================================================
    # FEATURE FUSION
    # =====================================================
    try:
        feature_vector = fusion.fuse(
            v,
            a,
            d,
            behavior_features,
            voice_emotion,
            voice_features,
            temporal_stats=stats
        )
        return feature_vector.tolist()
    except Exception as e:
        session_logger.error("AFFECT_PIPELINE", "FUSION_ERROR", f"Feature fusion failed: {e}", exc=e)
        return np.zeros(16).tolist()
