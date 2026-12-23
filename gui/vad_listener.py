"""Lightweight dependency-free VAD for hands-free mic listening.

Energy + zero-crossing-rate speech detection on 20 ms frames, with adaptive
noise floor. TTS playback gates the microphone to prevent speaker feedback
(self-excitation) until real AEC is available.
"""
import numpy as np

SR = 16000
FRAME_S = 0.020
FRAME_N = int(SR * FRAME_S)  # 320 samples


class EnergyVAD:
    def __init__(self, start_frames=3, silence_frames=25,
                 min_rms=0.012, noise_ratio=3.0, max_seconds=4.0):
        self.start_frames = start_frames
        self.silence_frames = silence_frames
        self.min_rms = min_rms
        self.noise_ratio = noise_ratio
        self.max_seconds = max_seconds
        self.noise_floor = 0.004
        self.reset()

    def reset(self):
        self.state = "idle"
        self.frames = []
        self.speech_cnt = 0
        self.silence_cnt = 0

    def set_tts_active(self, active):
        """Gate input while TTS is speaking (no AEC yet)."""
        if active:
            self.reset()

    def _is_speech(self, block):
        rms = float(np.sqrt(np.mean(block ** 2)))
        # update noise floor slowly from quiet frames
        if rms < self.noise_floor:
            self.noise_floor = 0.9 * self.noise_floor + 0.1 * rms
        else:
            self.noise_floor = 0.995 * self.noise_floor + 0.005 * rms
        zcr = float(np.mean(np.abs(np.diff(np.signbit(block)))))
        return rms > max(self.min_rms, self.noise_floor * self.noise_ratio) and zcr > 0.01, rms

    def feed(self, block):
        """Feed a 20 ms float32 mono block. Return completed utterance or None."""
        block = np.asarray(block, dtype=np.float32).reshape(-1)
        if len(block) < FRAME_N:
            return None
        block = block[:FRAME_N]
        is_speech, rms = self._is_speech(block)

        if self.state == "idle":
            self.speech_cnt = self.speech_cnt + 1 if is_speech else 0
            if self.speech_cnt >= self.start_frames:
                self.state = "speech"
                self.frames = [block.copy()]
                self.silence_cnt = 0
            return None

        self.frames.append(block.copy())
        if is_speech:
            self.silence_cnt = 0
        else:
            self.silence_cnt += 1

        too_long = len(self.frames) * FRAME_S >= self.max_seconds
        if self.silence_cnt >= self.silence_frames or too_long:
            out = np.concatenate(self.frames)
            self.reset()
            return out
        return None
