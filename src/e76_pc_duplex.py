"""E7.6: PC-side real-time microphone ring, Whisper-compatible incremental mel, and duplex TCP protocol.

Protocol on TCP 9000 (via `hdc fport tcp:9000 tcp:9000`):
  AUDIO <nbytes>\\n<400x128 float32 mel>   -> STATE <8 floats>\\n
  PLAYBACK_START\\n / PLAYBACK_STOP\\n      -> PLAYBACK <0|1>\\n
  DECIDE\\n                                -> DECISION <action> <p0>,<p1>,<p2>\\n
  BYE\\n

Modes:
  --selftest   verify PC mel extraction against official WhisperFeatureExtractor reference
  --simulate   stream pre-extracted mel / PCM frames through the protocol without a microphone
  (default)    live 16 kHz microphone via sounddevice
"""
import argparse, os, socket, struct, sys, time
import numpy as np

SR = 16000
FRAME_MS = 160
FRAME_SAMPLES = SR * FRAME_MS // 1000       # 2560
STATE_FRAMES = 24
RING_CAPACITY = 96
MEL_FRAMES = 400                            # 4.00 s input to state_audio.rknn
N_FFT, HOP, N_MELS = 400, 160, 128


class MicrophoneRing:
    """Bounded PCM frame buffer with explicit ownership transfer (matches runtime/audio_ring.py)."""
    def __init__(self, capacity=RING_CAPACITY, frame_samples=FRAME_SAMPLES):
        self._frames = np.empty((capacity, frame_samples), dtype=np.float32)
        self.first = self.end = 0
        self.frame_samples = frame_samples

    def append(self, frame):
        f = np.asarray(frame, dtype=np.float32)
        if f.shape != (self.frame_samples,):
            raise ValueError(f"expected {self.frame_samples} samples, got {f.shape}")
        n = self.end
        self._frames[n % len(self._frames)] = f
        self.end += 1
        return n

    def read(self, first, end):
        if not self.first <= first <= end <= self.end:
            raise IndexError(f"[{first},{end}) outside [{self.first},{self.end})")
        return self._frames[np.arange(first, end) % len(self._frames)].reshape(-1)

    def state_window(self, frames=STATE_FRAMES):
        first = max(0, self.end - frames)
        w = self.read(first, self.end)
        pad = frames * self.frame_samples - w.size
        return np.pad(w, (pad, 0)) if pad else w

    def release_before(self, frame):
        if not self.first <= frame <= max(0, self.end - STATE_FRAMES):
            raise IndexError("cannot release frames inside state window")
        self.first = frame


def mel_from_pcm(pcm_int16, mel_filters):
    """WhisperFeatureExtractor-compatible log-mel [128, 400] from 64000 int16 samples."""
    wav = np.asarray(pcm_int16, dtype=np.float32) / 32768.0
    wav = np.pad(wav, (N_FFT // 2, N_FFT // 2), mode="reflect")
    win = np.hanning(N_FFT + 1)[:-1]
    n_frames = 1 + (len(wav) - N_FFT) // HOP
    frames = np.lib.stride_tricks.sliding_window_view(wav, N_FFT)[::HOP][:n_frames]
    spec = np.abs(np.fft.rfft(frames * win, axis=-1)) ** 2       # [401, 201]
    mel = spec @ mel_filters                                      # [401, 128]
    log_spec = np.log10(np.maximum(mel, 1e-10))[:-1, :]           # [400, 128]
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec[:MEL_FRAMES].T.astype(np.float32)             # [128, 400]


class DuplexClient:
    def __init__(self, host="127.0.0.1", port=9000, timeout=30):
        self.s = socket.create_connection((host, port), timeout=timeout)
        self.f = self.s.makefile("rb")

    def _line(self):
        return self.f.readline().decode("utf-8", "replace").strip()

    def audio(self, mel):
        assert mel.shape == (N_MELS, MEL_FRAMES)
        data = np.ascontiguousarray(mel, dtype=np.float32).tobytes()
        self.s.sendall(f"AUDIO {len(data)}\n".encode() + data)
        return self._line()

    def playback(self, playing):
        self.s.sendall((b"PLAYBACK_START\n" if playing else b"PLAYBACK_STOP\n"))
        return self._line()

    def decide(self):
        self.s.sendall(b"DECIDE\n")
        return self._line()

    def close(self):
        try:
            self.s.sendall(b"BYE\n")
        except OSError:
            pass
        self.s.close()


def selftest(base):
    mf = np.fromfile(os.path.join(base, "e76_mel_filters.bin"), np.float32).reshape(201, N_MELS)
    pcm = np.fromfile(os.path.join(base, "e76_test_pcm.bin"), np.int16)
    ref = np.fromfile(os.path.join(base, "e76_mel_ref.bin"), np.float32).reshape(N_MELS, MEL_FRAMES)
    got = mel_from_pcm(pcm, mf)
    cos = float((got.ravel() @ ref.ravel()) / (np.linalg.norm(got) * np.linalg.norm(ref)))
    print(f"MEL-SELFTEST cos={cos:.7f} maxdiff={np.abs(got-ref).max():.6f} shape={got.shape}")
    return cos


def simulate(base, host, port, interval=0.5):
    mf = np.fromfile(os.path.join(base, "e76_mel_filters.bin"), np.float32).reshape(201, N_MELS)
    pcm = np.fromfile(os.path.join(base, "e76_test_pcm.bin"), np.int16).copy()
    mel = mel_from_pcm(pcm, mf)
    c = DuplexClient(host, port)
    try:
        for i in range(4):
            t0 = time.time()
            st = c.audio(mel)
            print(f"[{i}] {st}")
            pb = c.playback(i >= 2)
            print(f"[{i}] {pb}")
            dc = c.decide()
            print(f"[{i}] {dc}")
            dt = time.time() - t0
            if dt < interval:
                time.sleep(interval - dt)
    finally:
        c.close()


def live(base, host, port):
    import sounddevice as sd
    mf = np.fromfile(os.path.join(base, "e76_mel_filters.bin"), np.float32).reshape(201, N_MELS)
    ring = MicrophoneRing()
    samples_per_mel = HOP
    mel_buf = np.zeros((N_MELS, MEL_FRAMES), dtype=np.float32)
    c = DuplexClient(host, port)
    print("LIVE duplex started (16 kHz, 160 ms frames, Ctrl+C to stop)")
    try:
        def cb(indata, frames, time_info, status):
            if status:
                print("AUDIO STATUS", status, flush=True)
            mono = indata[:, 0].astype(np.float32) * 32767.0
            for k in range(0, len(mono), FRAME_SAMPLES):
                chunk = mono[k:k + FRAME_SAMPLES]
                if len(chunk) == FRAME_SAMPLES:
                    ring.append(chunk / 32768.0)
            win = ring.state_window(STATE_FRAMES)  # 61440 samples
            m = mel_from_pcm(np.clip(win * 32767.0, -32768, 32767).astype(np.int16), mf)
            mel_buf[:] = m
        with sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                            blocksize=FRAME_SAMPLES, callback=cb):
            while True:
                print(c.audio(mel_buf), flush=True)
                print(c.decide(), flush=True)
                time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        c.close()


def tts_loop(base, host, port, interval=0.5, reply="收到，我继续听你说。"):
    """PC TTS playback coupled to board semantic decisions (SAPI via win32com)."""
    import win32com.client
    mf = np.fromfile(os.path.join(base, "e76_mel_filters.bin"), np.float32).reshape(201, N_MELS)
    pcm = np.fromfile(os.path.join(base, "e76_test_pcm.bin"), np.int16).copy()
    mel = mel_from_pcm(pcm, mf)
    voice = win32com.client.Dispatch("SAPI.SpVoice")
    voice.Rate = 1
    c = DuplexClient(host, port)
    playing = False
    print("TTS duplex started (SAPI, Ctrl+C to stop)")
    try:
        i = 0
        while True:
            st = c.audio(mel)
            dc = c.decide()
            parts = dc.split()
            action = parts[1] if len(parts) > 1 else "ignore"
            probs = parts[2] if len(parts) > 2 else ""
            if action == "yield" and playing:
                voice.Speak("", 2)          # SVSFPurgeBeforeSpeak: semantic interrupt
                print(c.playback(False))
                playing = False
                print(f"[{i}] INTERRUPT {probs}")
            elif action == "answer" and not playing:
                print(c.playback(True))
                playing = True
                voice.Speak(reply, 1)       # SVSFlagsAsync
                print(f"[{i}] ANSWER {probs} -> TTS: {reply}")
            else:
                print(f"[{i}] {action.upper()} {probs} (playing={playing})")
            # NOTE: speaker echo may trigger self-interrupt; playback-aware threshold
            # must be configured on the board acoustic frontend in live microphone mode.
            i += 1
            time.sleep(interval)
    except KeyboardInterrupt:
        pass
    finally:
        voice.Speak("", 2)
        c.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--tts", action="store_true")
    ap.add_argument("--tts-reply", default="收到，我继续听你说。")
    ap.add_argument("--interval", type=float, default=0.5)
    a = ap.parse_args()
    if a.selftest:
        selftest(a.base)
    elif a.tts:
        tts_loop(a.base, a.host, a.port, a.interval, a.tts_reply)
    elif a.simulate:
        simulate(a.base, a.host, a.port, a.interval)
    else:
        live(a.base, a.host, a.port)
