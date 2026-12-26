"""
Seoul Corpus Word-Initial Stop Consonant Acoustic Extraction Pipeline
=====================================================================
Extracts utterance-/pause-initial Korean stop consonants
(평음: ㅂ/ㄷ/ㄱ, 경음: ㅃ/ㄸ/ㄲ, 격음: ㅍ/ㅌ/ㅋ) from Seoul Corpus
female 20s speakers (S16–S20, 30 FLAC + TextGrid pairs).

Acoustic parameters extracted via Praat (parselmouth):
  1. VOT (ms): Stop release-to-vowel-onset interval (TextGrid duration + burst-refined check)
  2. Onset F0 (Hz): Mean F0 over the early stable portion (0–30 ms / first 25%) of the following vowel
  3. Normalized F0: Speaker-relative Semitones (12 * log2(F0 / spk_median_F0)) & z-score
  4. H1 - H2 (dB): Spectral amplitude difference between 1st and 2nd harmonics at vowel onset (0–35 ms)

References:
  - Cho, Jun, & Ladefoged (2002), Journal of Phonetics
  - Silva (2006), Phonology
  - Kang (2014), Journal of Phonetics
  - Holliday (2015), Journal of Phonetics
  - Bang et al. (2018), Journal of Phonetics
"""

from __future__ import annotations

import csv
import glob
import json
import math
import os
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import parselmouth

# --- Configuration ---
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
TG_DIR = WORKSPACE_ROOT / "label-TextGrid"
AUDIO_DIR = WORKSPACE_ROOT / "sound-flac"
OUT_DIR = Path(__file__).resolve().parents[1] / "data"

SPEAKER_META = {
    "S16": {"speakerId": "S16", "gender": "F", "age": 22, "label": "S16 (여성·22세)"},
    "S17": {"speakerId": "S17", "gender": "F", "age": 24, "label": "S17 (여성·24세)"},
    "S18": {"speakerId": "S18", "gender": "F", "age": 27, "label": "S18 (여성·27세)"},
    "S19": {"speakerId": "S19", "gender": "F", "age": 24, "label": "S19 (여성·24세)"},
    "S20": {"speakerId": "S20", "gender": "F", "age": 24, "label": "S20 (여성·24세)"},
}

STOP_INFO = {
    "p0": {"hangul": "ㅂ", "ipa": "p",   "place": "양순",   "placeEn": "bilabial", "laryngeal": "평음", "laryngealEn": "lenis"},
    "pp": {"hangul": "ㅃ", "ipa": "p*",  "place": "양순",   "placeEn": "bilabial", "laryngeal": "경음", "laryngealEn": "fortis"},
    "ph": {"hangul": "ㅍ", "ipa": "pʰ",  "place": "양순",   "placeEn": "bilabial", "laryngeal": "격음", "laryngealEn": "aspirated"},
    "t0": {"hangul": "ㄷ", "ipa": "t",   "place": "치조",   "placeEn": "alveolar", "laryngeal": "평음", "laryngealEn": "lenis"},
    "tt": {"hangul": "ㄸ", "ipa": "t*",  "place": "치조",   "placeEn": "alveolar", "laryngeal": "경음", "laryngealEn": "fortis"},
    "th": {"hangul": "ㅌ", "ipa": "tʰ",  "place": "치조",   "placeEn": "alveolar", "laryngeal": "격음", "laryngealEn": "aspirated"},
    "k0": {"hangul": "ㄱ", "ipa": "k",   "place": "연구개", "placeEn": "velar",    "laryngeal": "평음", "laryngealEn": "lenis"},
    "kk": {"hangul": "ㄲ", "ipa": "k*",  "place": "연구개", "placeEn": "velar",    "laryngeal": "경음", "laryngealEn": "fortis"},
    "kh": {"hangul": "ㅋ", "ipa": "kʰ",  "place": "연구개", "placeEn": "velar",    "laryngeal": "격음", "laryngealEn": "aspirated"},
}

VOWEL_MAP = {
    "aa": "ㅏ", "vv": "ㅓ", "oo": "ㅗ", "uu": "ㅜ", "xx": "ㅡ", "ii": "ㅣ", "ee": "ㅔ/ㅐ",
    "ya": "ㅑ", "yv": "ㅕ", "yo": "ㅛ", "yu": "ㅠ", "wa": "ㅘ", "wv": "ㅝ", "we": "ㅞ/ㅙ",
    "wi": "ㅟ", "ye": "ㅖ/ㅒ", "xi": "ㅢ",
}
MONOPHTHONGS = {"aa", "vv", "oo", "uu", "xx", "ii", "ee"}
PAUSE_LABELS = {"<SIL>", "<IVER>", "<VOCNOISE>", "<NOISE>", ""}

# Female 20s pitch tracking bounds (Hz) — 145 Hz floor avoids creaky-voice pitch halving
PITCH_FLOOR = 145.0
PITCH_CEILING = 480.0

CHOSEONG_LIST = [
    "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
]


def get_initial_jamo(word: str) -> str:
    """Return initial Hangul consonant (초성) of the first Hangul syllable in word."""
    for ch in word:
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            return CHOSEONG_LIST[(code - 0xAC00) // 588]
    return ""


def refine_vot_ms(snd: parselmouth.Sound, t1: float, t2: float) -> tuple[float, float]:
    """
    Compare TextGrid interval duration (t2 - t1) with acoustic burst-refined VOT.
    Uses pre-emphasized signal (high-frequency transient emphasis) to locate the
    stop burst release and strip any leading closure silence absorbed into [t1, t2].
    """
    raw_ms = (t2 - t1) * 1000.0
    if raw_ms <= 5.0 or raw_ms > 220.0:
        return raw_ms, raw_ms

    seg = snd.extract_part(from_time=max(0.0, t1), to_time=min(snd.duration, t2))
    y = seg.values[0]
    sr = int(seg.sampling_frequency)
    win = max(1, int(0.002 * sr))  # 2 ms window
    if len(y) <= win * 3:
        return raw_ms, raw_ms

    # Pre-emphasis suppresses low-frequency closure/room hum and highlights burst transient
    y_pe = y[1:] - 0.95 * y[:-1]
    sq = y_pe * y_pe
    kernel = np.ones(win) / win
    rms = np.sqrt(np.convolve(sq, kernel, mode="same"))
    peak_rms = float(np.max(rms))
    if peak_rms < 1e-4:
        return raw_ms, raw_ms

    # Burst onset = first frame reaching 18% of pre-emphasized peak RMS
    thresh = max(peak_rms * 0.18, 0.0025)
    above = np.where(rms >= thresh)[0]
    if len(above) == 0:
        return raw_ms, raw_ms

    lead_sil_ms = (above[0] / sr) * 1000.0
    if lead_sil_ms > 2.5 and (raw_ms - lead_sil_ms) >= 5.0:
        refined_ms = raw_ms - lead_sil_ms
    else:
        refined_ms = raw_ms
    return raw_ms, refined_ms


def measure_vowel_onset_acoustics(
    snd: parselmouth.Sound, pitch: parselmouth.Pitch, v_start: float, v_end: float
) -> tuple[float | None, float | None, float | None]:
    """
    Measure following vowel onset F0 (Hz), midpoint F0 (Hz), and H1 - H2 (dB).
    - Onset F0: median of voiced pitch frames in [v_start + 0.003, v_start + min(0.032, 0.35 * v_dur)]
    - H1 - H2: FFT spectrum over [v_start + 0.005, v_start + min(0.038, 0.50 * v_dur)]
      searching +/- 15% around F0 and 2*F0 for harmonic peaks.
    """
    v_dur = v_end - v_start
    if v_dur < 0.030:
        return None, None, None

    # 1. Onset F0
    win_end = min(v_end, v_start + min(0.032, max(0.020, v_dur * 0.35)))
    times = np.arange(v_start + 0.003, win_end, 0.003)
    f0_vals = []
    for t in times:
        val = pitch.get_value_at_time(float(t))
        if val is not None and not math.isnan(val) and PITCH_FLOOR <= val <= PITCH_CEILING:
            f0_vals.append(float(val))
    if len(f0_vals) < 2:
        # Fallback: sample slightly further into the first 45 ms
        times2 = np.arange(v_start + 0.005, min(v_end, v_start + 0.045), 0.004)
        for t in times2:
            val = pitch.get_value_at_time(float(t))
            if val is not None and not math.isnan(val) and PITCH_FLOOR <= val <= PITCH_CEILING:
                f0_vals.append(float(val))
    if len(f0_vals) < 2:
        return None, None, None

    onset_f0 = float(np.median(f0_vals))

    # Midpoint F0 (for vowel pitch context reference)
    mid_t = (v_start + v_end) / 2.0
    mid_f0_val = pitch.get_value_at_time(float(mid_t))
    mid_f0 = float(mid_f0_val) if (mid_f0_val is not None and not math.isnan(mid_f0_val)) else onset_f0

    # 2. H1 - H2 (dB) via Hann-windowed FFT over vowel onset window
    h_start = v_start + 0.005
    h_end = min(v_end, v_start + min(0.038, v_dur * 0.65))
    h1_h2 = None
    if (h_end - h_start) >= 0.018:
        seg = snd.extract_part(from_time=h_start, to_time=h_end, window_shape=parselmouth.WindowShape.HANNING)
        y = seg.values[0]
        sr = seg.sampling_frequency
        n_fft = 4096
        spec = np.abs(np.fft.rfft(y, n=n_fft))
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        spec_db = 20.0 * np.log10(np.maximum(spec, 1e-12))

        bw1 = max(25.0, onset_f0 * 0.14)
        bw2 = max(35.0, onset_f0 * 0.18)
        m1 = (freqs >= onset_f0 - bw1) & (freqs <= onset_f0 + bw1)
        m2 = (freqs >= 2.0 * onset_f0 - bw2) & (freqs <= 2.0 * onset_f0 + bw2)
        if np.any(m1) and np.any(m2):
            h1 = float(np.max(spec_db[m1]))
            h2 = float(np.max(spec_db[m2]))
            val = h1 - h2
            if -20.0 <= val <= 30.0:
                h1_h2 = round(val, 2)

    return round(onset_f0, 1), round(mid_f0, 1), h1_h2


def extract_all() -> list[dict]:
    files = sorted(
        glob.glob(str(TG_DIR / "s1[6-9]*.TextGrid")) + glob.glob(str(TG_DIR / "s20*.TextGrid"))
    )
    print(f"Found {len(files)} Seoul Corpus TextGrid files for S16–S20.")

    tokens: list[dict] = []

    for tg_path in files:
        stem = Path(tg_path).stem
        spk = stem[:3].upper()
        audio_path = AUDIO_DIR / f"{stem}.flac"
        if not audio_path.exists():
            print(f"WARNING: Missing audio for {stem}")
            continue

        tg = parselmouth.read(tg_path)
        snd = parselmouth.Sound(str(audio_path))
        pitch = snd.to_pitch(time_step=0.005, pitch_floor=PITCH_FLOOR, pitch_ceiling=PITCH_CEILING)

        # Map pWord start times (Tier 2: pWord.prono., Tier 5: pWord.ortho.)
        nw = parselmouth.praat.call(tg, "Get number of intervals", 2)
        word_starts = {}
        for w in range(1, nw + 1):
            wt1 = parselmouth.praat.call(tg, "Get start time of interval", 2, w)
            wprono = parselmouth.praat.call(tg, "Get label of interval", 2, w).strip()
            word_starts[round(wt1, 4)] = wprono

        n = parselmouth.praat.call(tg, "Get number of intervals", 1)
        for i in range(2, n):
            lbl = parselmouth.praat.call(tg, "Get label of interval", 1, i).strip()
            if lbl not in STOP_INFO:
                continue

            prev_lbl = parselmouth.praat.call(tg, "Get label of interval", 1, i - 1).strip()
            next_lbl = parselmouth.praat.call(tg, "Get label of interval", 1, i + 1).strip()

            # Strict post-pause / utterance-initial filter + following vowel
            if prev_lbl not in PAUSE_LABELS:
                continue
            if next_lbl not in VOWEL_MAP:
                continue

            t1 = float(parselmouth.praat.call(tg, "Get start time of interval", 1, i))
            t2 = float(parselmouth.praat.call(tg, "Get end time of interval", 1, i))
            v_end = float(parselmouth.praat.call(tg, "Get end time of interval", 1, i + 1))

            # Must be word-initial (matches pWord start and not a laughter/noise tag)
            wprono = word_starts.get(round(t1, 4), "")
            if not wprono or wprono.startswith("<"):
                continue

            # Get orthographic word & utterance for inspection notes
            mid_stop = (t1 + t2) / 2.0
            w_idx = parselmouth.praat.call(tg, "Get interval at time", 5, mid_stop)
            wortho = parselmouth.praat.call(tg, "Get label of interval", 5, w_idx).strip()
            u_idx = parselmouth.praat.call(tg, "Get interval at time", 7, mid_stop)
            uortho = parselmouth.praat.call(tg, "Get label of interval", 7, u_idx).strip()
            if "<LAUGH" in wortho or "<UNKNOWN" in wortho:
                continue

            info = STOP_INFO[lbl]
            # Enforce orthographic initial consonant match to exclude denasalized /n/->[d],
            # truncated mid-word syllables (e.g., 그러니까->까), and fortis/lenis transcription mismatches
            ortho_init = get_initial_jamo(wortho)
            if ortho_init != info["hangul"]:
                continue

            raw_vot, refined_vot = refine_vot_ms(snd, t1, t2)
            # Acoustic QC filter on VOT (exclude forced-alignment glitches)
            if not (4.0 <= refined_vot <= 150.0):
                continue

            onset_f0, mid_f0, h1_h2 = measure_vowel_onset_acoustics(snd, pitch, t2, v_end)
            if onset_f0 is None:
                continue
            # Reject obvious octave-halving jumps between onset and vowel midpoint
            if onset_f0 < 165.0 and (mid_f0 - onset_f0) > 65.0:
                continue

            tokens.append({
                "speakerId": spk,
                "gender": SPEAKER_META[spk]["gender"],
                "age": SPEAKER_META[spk]["age"],
                "file": stem,
                "phone": lbl,
                "consonant": info["hangul"],
                "ipa": info["ipa"],
                "place": info["place"],
                "placeEn": info["placeEn"],
                "laryngeal": info["laryngeal"],
                "laryngealEn": info["laryngealEn"],
                "prevLabel": prev_lbl,
                "nextVowelCode": next_lbl,
                "nextVowel": VOWEL_MAP[next_lbl],
                "isMonophthong": next_lbl in MONOPHTHONGS,
                "wordOrtho": wortho,
                "wordProno": wprono,
                "utterance": uortho,
                "startSec": round(t1, 4),
                "endSec": round(t2, 4),
                "vowelDurMs": round((v_end - t2) * 1000.0, 1),
                "rawVotMs": round(raw_vot, 1),
                "votMs": round(refined_vot, 1),
                "onsetF0Hz": onset_f0,
                "midF0Hz": mid_f0,
                "h1h2Db": h1_h2,
            })

    # Compute speaker-level F0 normalization (semitones relative to speaker median, and z-score)
    by_spk = defaultdict(list)
    for tok in tokens:
        by_spk[tok["speakerId"]].append(tok["onsetF0Hz"])

    spk_stats = {}
    for spk, vals in by_spk.items():
        med = statistics.median(vals)
        mean = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 1.0
        spk_stats[spk] = {"medianF0": round(med, 1), "meanF0": round(mean, 1), "sdF0": round(sd, 1), "n": len(vals)}

    # Reject extreme F0 pitch-halving/doubling outliers (> 3.2 SD from speaker mean)
    cleaned: list[dict] = []
    for tok in tokens:
        st = spk_stats[tok["speakerId"]]
        z = (tok["onsetF0Hz"] - st["meanF0"]) / st["sdF0"]
        if abs(z) > 3.2:
            continue
        semitone = 12.0 * math.log2(tok["onsetF0Hz"] / st["medianF0"])
        tok["f0Semitone"] = round(semitone, 2)
        tok["f0Z"] = round(z, 2)
        cleaned.append(tok)

    # Recompute exact speaker stats after outlier removal
    by_spk2 = defaultdict(list)
    for tok in cleaned:
        by_spk2[tok["speakerId"]].append(tok["onsetF0Hz"])
    final_spk_stats = {}
    for spk, vals in sorted(by_spk2.items()):
        med = statistics.median(vals)
        mean = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 1.0
        final_spk_stats[spk] = {
            **SPEAKER_META[spk],
            "medianF0": round(med, 1),
            "meanF0": round(mean, 1),
            "sdF0": round(sd, 1),
            "n": len(vals),
        }
    for tok in cleaned:
        st = final_spk_stats[tok["speakerId"]]
        tok["f0Semitone"] = round(12.0 * math.log2(tok["onsetF0Hz"] / st["medianF0"]), 2)
        tok["f0Z"] = round((tok["onsetF0Hz"] - st["meanF0"]) / st["sdF0"], 2)

    return cleaned, final_spk_stats


def build_balanced_subset(tokens: list[dict], max_per_spk_phone: int = 12) -> list[dict]:
    """
    Build a balanced reference subset (up to N tokens per speaker x consonant,
    prioritizing clean <SIL>-preceded monophthong tokens with valid H1-H2)
    so frequent lenis /k0/ doesn't visually drown fortis/aspirated clusters.
    """
    grouped = defaultdict(list)
    for tok in tokens:
        grouped[(tok["speakerId"], tok["phone"])].append(tok)

    selected = []
    for key in sorted(grouped.keys()):
        cands = grouped[key]
        # Prefer <SIL>, monophthong, valid H1-H2, longer following vowel
        cands.sort(
            key=lambda x: (
                0 if x["prevLabel"] == "<SIL>" else 1,
                0 if x["isMonophthong"] else 1,
                0 if x["h1h2Db"] is not None else 1,
                -x["vowelDurMs"],
            )
        )
        # Take evenly spaced or top clean tokens up to max_per_spk_phone
        picked = cands[:max_per_spk_phone]
        for idx, tok in enumerate(picked, 1):
            t_copy = dict(tok)
            t_copy["tokenNo"] = idx
            selected.append(t_copy)
    return selected


def summarize(tokens: list[dict], label: str) -> None:
    print(f"\n================ {label} (n={len(tokens)}) ================")
    by_lar = defaultdict(list)
    for t in tokens:
        by_lar[t["laryngeal"]].append(t)
    print(f"{'발성유형':<8s} {'n':>5s} {'VOT(ms) M±SD':>16s} {'F0(Hz) M±SD':>16s} {'F0(ST) M±SD':>15s} {'H1-H2(dB) M±SD':>16s}")
    for lar in ["경음", "평음", "격음"]:
        arr = by_lar[lar]
        if not arr:
            continue
        vots = [x["votMs"] for x in arr]
        f0s = [x["onsetF0Hz"] for x in arr]
        sts = [x["f0Semitone"] for x in arr]
        h12 = [x["h1h2Db"] for x in arr if x["h1h2Db"] is not None]
        h12_str = f"{np.mean(h12):5.1f}±{np.std(h12):4.1f}" if h12 else "N/A"
        print(
            f"{lar:<8s} {len(arr):5d} "
            f"{np.mean(vots):6.1f}±{np.std(vots):5.1f}   "
            f"{np.mean(f0s):6.1f}±{np.std(f0s):5.1f}   "
            f"{np.mean(sts):+5.2f}±{np.std(sts):4.2f}   "
            f"{h12_str:>14s}"
        )

    print("\nBy Consonant (음소별):")
    by_c = defaultdict(list)
    for t in tokens:
        by_c[t["consonant"]].append(t)
    for c in ["ㅃ", "ㅂ", "ㅍ", "ㄸ", "ㄷ", "ㅌ", "ㄲ", "ㄱ", "ㅋ"]:
        arr = by_c[c]
        if not arr:
            continue
        vots = [x["votMs"] for x in arr]
        f0s = [x["onsetF0Hz"] for x in arr]
        sts = [x["f0Semitone"] for x in arr]
        print(
            f"  {c} (n={len(arr):4d}): VOT={np.mean(vots):5.1f}±{np.std(vots):4.1f} ms | "
            f"F0={np.mean(f0s):5.1f}±{np.std(f0s):4.1f} Hz | ST={np.mean(sts):+5.2f}±{np.std(sts):4.2f}"
        )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokens, spk_stats = extract_all()
    balanced = build_balanced_subset(tokens, max_per_spk_phone=12)

    summarize(tokens, "ALL QC-PASSED POST-PAUSE STOPS (S16–S20)")
    summarize(balanced, "BALANCED REFERENCE SUBSET (<=12/spk/phone)")

    # Write full CSV
    csv_path = OUT_DIR / "seoul_20f_stops_all.csv"
    fieldnames = list(tokens[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(tokens)

    # Write balanced CSV
    bal_csv_path = OUT_DIR / "seoul_20f_stops_balanced.csv"
    with open(bal_csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(balanced[0].keys()))
        writer.writeheader()
        writer.writerows(balanced)

    # Write compact JSON for web app (both full & balanced reference + speaker stats)
    web_payload = {
        "meta": {
            "corpus": "Seoul Corpus (S16–S20, Korean Female 20s Spontaneous Speech)",
            "extractionMethod": "Post-pause word-initial stops (<SIL>/<IVER>/<VOCNOISE> + V), burst-refined VOT, vowel-onset F0 (0–32ms median, 100–480Hz), FFT H1–H2 (5–38ms)",
            "totalTokens": len(tokens),
            "balancedTokens": len(balanced),
            "speakers": spk_stats,
        },
        "balanced": balanced,
        "all": [
            {
                "speakerId": t["speakerId"],
                "file": t["file"],
                "consonant": t["consonant"],
                "place": t["place"],
                "laryngeal": t["laryngeal"],
                "nextVowel": t["nextVowel"],
                "wordOrtho": t["wordOrtho"],
                "startSec": t["startSec"],
                "votMs": t["votMs"],
                "onsetF0Hz": t["onsetF0Hz"],
                "f0Semitone": t["f0Semitone"],
                "f0Z": t["f0Z"],
                "h1h2Db": t["h1h2Db"],
                "prevLabel": t["prevLabel"],
            }
            for t in tokens
        ],
    }
    json_path = OUT_DIR / "seoul_20f_stops.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(web_payload, f, ensure_ascii=False, separators=(",", ":"))

    # Also write a JS module wrapper so the HTML works directly via file:// without CORS errors!
    js_path = OUT_DIR / "seoul_20f_stops_data.js"
    with open(js_path, "w", encoding="utf-8") as f:
        f.write("// Auto-generated by scripts/extract_seoul_stops.py\n")
        f.write("window.SEOUL_STOPS_DATA = ")
        json.dump(web_payload, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";\n")

    print(f"\nSaved:\n  - {csv_path}\n  - {bal_csv_path}\n  - {json_path}\n  - {js_path}")


if __name__ == "__main__":
    main()
