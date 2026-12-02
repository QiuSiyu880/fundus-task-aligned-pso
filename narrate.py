"""
narrate.py - 为 demo_screencast 生成旁白音轨，并输出分段时长表。

流程
----
1. 9 段文案逐段用 edge-tts 合成 mp3
2. ffmpeg 转 24 kHz 单声道 wav
3. 用 wave 模块读时长（不依赖 ffprobe）
4. 按视频帧率换算每段应占帧数，写 out/narration_timing.json
5. 每段音频后补静音拼成整轨 out/tts/narration.wav

用法
----
    python narrate.py                 # 用默认女声合成全部 9 段
    python narrate.py --voice en-US-EmmaNeural
    python narrate.py --sample        # 只出 3 个 8 秒试听片段，供挑选音色
"""

import argparse
import asyncio
import json
import subprocess
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TTS = ROOT / "out" / "tts"
TTS.mkdir(parents=True, exist_ok=True)

FFMPEG = Path(r"D:\anaconda3\Lib\site-packages\imageio_ffmpeg\binaries"
              r"\ffmpeg-win-x86_64-v9.0.2.exe")

FPS = 20
SR = 24000
TAIL = 0.30          # 每段末尾留白，避免语音糊到下一段画面

DEFAULT_VOICE = "en-US-AvaNeural"
CANDIDATES = ["en-US-AvaNeural", "en-US-EmmaNeural", "en-GB-SoniaNeural"]

# 9 段与 make_demo_video.py 的 9 个画面一一对应，顺序不能动
SEGMENTS = [
    # 0 标题卡
    "A particle swarm tunes five parameters of a retinal enhancement chain. "
    "The result depends on what you optimise.",

    # 1 光学模型
    "A fundus image is illumination times reflectance. Dividing out the "
    "illumination, on the green channel, is step one.",

    # 2 两个目标
    "Two objectives score the same five knobs. Standard quality, which needs "
    "no reference. And lesion detectability, on a phantom with known positions.",

    # 3 冲突
    "One hundred and twenty settings, scored both ways. Correlation, minus "
    "zero point six two.",

    # 4 同一张图两个最优
    "The same image, two optima. Quality sharpens vessel edges, and the "
    "lesions vanish.",

    # 5 搜索
    "At equal budget the swarm reaches eight point nine four. Five seeds: a "
    "direction, not a significant win.",

    # 6 留出验证
    "Held out on fresh implants, the task optimum holds at eleven point four "
    "six. The quality optimum drops to three point five five.",

    # 7 模糊分诊
    "Nine fuzzy rules turn that into a decision. Urgency fifty one, re-check. "
    "Or twenty, routine follow up.",

    # 8 结语
    "The objective is the design decision. Every number here regenerates from "
    "one script.",
]


def ffdur_args(src: Path, dst: Path):
    return [str(FFMPEG), "-y", "-i", str(src),
            "-ar", str(SR), "-ac", "1", "-f", "wav", str(dst)]


def to_wav(src: Path) -> Path:
    dst = src.with_suffix(".wav")
    subprocess.run(ffdur_args(src, dst), check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return dst


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def wav_samples(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getsampwidth() == 2, "expect 16-bit pcm"
        raw = w.readframes(w.getnframes())
        return np.frombuffer(raw, dtype="<i2").astype(np.float32)


async def synth(text: str, voice: str, out: Path, rate: str = "-4%"):
    import edge_tts
    kw = {"rate": rate}
    comm = edge_tts.Communicate(text, voice, **kw)
    await comm.save(str(out))


async def build(voice: str, rate: str):
    durations, frames, starts = [], [], []
    cursor = 0.0
    for i, text in enumerate(SEGMENTS):
        mp3 = TTS / f"seg{i}.mp3"
        wav = TTS / f"seg{i}.wav"
        stamp = TTS / f"seg{i}.txt"
        hit = (stamp.exists() and wav.exists()
               and stamp.read_text(encoding="utf-8") == f"{voice}|{rate}|{text}")
        if hit:
            print(f"[{i}] cached", end="")
        else:
            print(f"[{i}] synthesising {len(text.split()):3d} words ... ", end="",
                  flush=True)
            for attempt in range(3):
                try:
                    await synth(text, voice, mp3, rate)
                    break
                except Exception as e:                   # noqa: BLE001
                    if attempt == 2:
                        raise
                    print(f"retry ({e.__class__.__name__}) ... ", end="",
                          flush=True)
            to_wav(mp3)
            stamp.write_text(f"{voice}|{rate}|{text}", encoding="utf-8")
        d = wav_duration(wav)
        n = int(round((d + TAIL) * FPS))
        durations.append(round(d, 3))
        frames.append(n)
        starts.append(round(cursor, 3))
        cursor += n / FPS
        print(f"{d:5.2f} s -> {n:4d} frames")

    # 拼整轨：每段音频 + 静音补到帧边界
    pieces = []
    for i in range(len(SEGMENTS)):
        wav = TTS / f"seg{i}.wav"
        s = wav_samples(wav)
        want = int(round(frames[i] / FPS * SR))
        if len(s) < want:
            s = np.concatenate([s, np.zeros(want - len(s), dtype=np.float32)])
        else:
            s = s[:want]
        pieces.append(s)
    track = np.concatenate(pieces)
    peak = float(np.max(np.abs(track))) or 1.0
    track = track / peak * 0.89 * 32767.0           # 约 -1 dBFS 满量程
    pcm = np.clip(np.round(track), -32768, 32767).astype("<i2")
    out_wav = TTS / "narration.wav"
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())

    total_frames = sum(frames)
    timing = {
        "fps": FPS,
        "voice": voice,
        "rate": rate,
        "total_frames": total_frames,
        "total_seconds": round(total_frames / FPS, 3),
        "segments": [
            {"i": i, "text": SEGMENTS[i], "audio_sec": durations[i],
             "frames": frames[i], "start_sec": starts[i],
             "end_sec": round(starts[i] + frames[i] / FPS, 3)}
            for i in range(len(SEGMENTS))
        ],
    }
    (ROOT / "out" / "narration_timing.json").write_text(
        json.dumps(timing, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nvoice = {voice}   total = {total_frames / FPS:.2f} s "
          f"({total_frames} frames @ {FPS} fps)")
    print(f"wrote {out_wav}")
    print(f"wrote {ROOT / 'out' / 'narration_timing.json'}")
    return timing


async def samples():
    text = SEGMENTS[1]
    for v in CANDIDATES:
        mp3 = TTS / f"sample_{v}.mp3"
        await synth(text, v, mp3)
        print("wrote", mp3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default=DEFAULT_VOICE)
    ap.add_argument("--rate", default="-4%")
    ap.add_argument("--sample", action="store_true")
    a = ap.parse_args()
    if a.sample:
        asyncio.run(samples())
    else:
        asyncio.run(build(a.voice, a.rate))


if __name__ == "__main__":
    main()