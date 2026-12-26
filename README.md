# KoreanConsonant — 한국어 어두 폐쇄음 음향 분포도 프로토타입

서울코퍼스(Seoul Corpus) 한국인 20대 여성 자연발화 화자 5명(`S16~S20`, 30개 대화 녹음)에서 실제 추출한 **어두 폐쇄음 3원 대립(경음·평음·격음)** 음향 분포도 및 **학습자 종단 발달 분석** 웹 프로토타입입니다.  
기존 단모음 시각화 프로젝트([KoreanVowel](https://ness-96.github.io/KoreanVowel/learner-vowel-development.html))의 설계 철학을 자음(어두 폐쇄음 `VOT × F0 × H1–H2`)으로 확장했습니다.

---

## 1. 구성 파일

| 파일 | 설명 |
| :--- | :--- |
| `index.html` | **기준 분포도** — 서울코퍼스 S16~S20 실측 `VOT × F0 (ST / Hz / z) / H1–H2` 인터랙티브 분포도 |
| `learner-consonant-development.html` | **학습자 종단 분석** — 서울코퍼스 기준 타원(1.5σ) 위에 학습자 2명 초기·후기 토큰 중첩, 수동 입력·CSV/JSON 입출력, 이동 화살표 |
| `app.js` / `styles.css` | 공분산 1.5σ 타원·볼록껍질·SVG 렌더러·호버 툴팁·기술통계 엔진 (외부 CDN 의존성 없음) |
| `scripts/extract_seoul_stops.py` | Praat(`parselmouth`) 기반 서울코퍼스 어두 폐쇄음 자동 추출 및 음향 QC 파이프라인 |
| `data/seoul_20f_stops_all.csv` | 전체 QC 통과 어두 폐쇄음 토큰 (`n = 1,256`) |
| `data/seoul_20f_stops_balanced.csv` | 화자·음소당 최대 12개 균형 참고 표본 (`n = 316`) |
| `data/seoul_20f_stops.json` / `seoul_20f_stops_data.js` | 웹 프로토타입 데이터 번들 |

---

## 2. 서울코퍼스 20대 여성(S16~S20) 실측 요약

균형 참고 표본(`n = 316`, 화자·음소당 최대 12개) 기준:

| 발성유형 | 음소 | n | VOT (ms) M ± SD | Onset F0 (Hz) M ± SD | Onset F0 (ST) M ± SD | H1–H2 (dB) M ± SD |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: |
| **경음** | ㅃ, ㄸ, ㄲ | 83 | 23.8 ± 15.7 | 244.6 ± 39.6 | +1.37 ± 2.78 | 4.0 ± 5.1 |
| **평음** | ㅂ, ㄷ, ㄱ | 180 | 63.0 ± 25.5 | 216.3 ± 25.6 | -0.65 ± 1.45 | 8.4 ± 4.5 |
| **격음** | ㅍ, ㅌ, ㅋ | 53 | 68.5 ± 25.7 | 285.5 ± 22.8 | +4.15 ± 1.66 | 10.8 ± 6.0 |

- **VOT 중화 & F0 성조 분화 재현:** 젊은 서울 여성 화자층에서 평음(63.0 ms)과 격음(68.5 ms)의 VOT는 거의 중화되는 반면, 후행 모음 onset F0는 **+4.80 Semitone(69.2 Hz)** 차이로 명확히 분리됩니다.
- **경음의 성문 긴장성:** 짧은 VOT(23.8 ms)와 가장 낮은 H1–H2(4.0 dB)를 보입니다.

---

## 3. 추출 및 음향 품질 관리(QC) 파이프라인

1. **어두 위치 통제:** 휴지 태그(`<SIL>`, `<IVER>`, `<VOCNOISE>`, `<NOISE>`) 직후의 어두 폐쇄음 + 모음(CV) 연쇄만 추출 (`pWord.prono.` 시작 시각 일치).
2. **정서법 초성 일치 검증:** `pWord.ortho.` 첫 음절 초성이 추출된 폐쇄음과 일치하는 토큰만 유지해 탈비음화(`네→[데]`), 어중 절단(`그러니까→까`) 등을 제거.
3. **파열음 VOT 보정:** TextGrid 구간에 프리엠퍼시스(0.95) 고주파 에너지 임계치(피크 RMS 18%)를 적용해 선행 무음을 제거하고 `4–150 ms` 범위만 유지.
4. **F0 정규화 및 H1–H2:** 여성 화자 피치 범위(`145–480 Hz`)로 후행 모음 3~32 ms 구간의 중앙값 F0를 추출, 화자별 중앙값 기준 Semitone(`12 * log2(F0 / medianF0)`)과 z-score를 산출. H1–H2는 모음 개시 5~38 ms 구간의 4096pt Hann FFT로 계산.

---

## 4. 재현 및 실행 방법

```bash
# 1. 서울코퍼스 FLAC / TextGrid가 상위 폴더에 있을 때 재추출
python scripts/extract_seoul_stops.py

# 2. 브라우저에서 바로 열기 (로컬 서버 없이 file:// 에서도 동작)
# index.html 또는 learner-consonant-development.html 열기
```

---

## 5. 주요 참고문헌

- Cho, T., Jun, S.-A., & Ladefoged, P. (2002). Acoustic and aerodynamic correlates of Korean stops and fricatives. *Journal of Phonetics*, 30(2), 193–228.
- Silva, D. J. (2006). Acoustic evidence for the emergence of tonal contrast in contemporary Korean. *Phonology*, 23(2), 287–308.
- Kang, K.-H., & Guion, S. G. (2008). Clear speech production of Korean stops: Changing phonetic targets and enhancement strategies. *JASA*, 124(6), 3909–3917.
- Kang, Y. (2014). Voice Onset Time merger and development of tonal contrast in Seoul Korean stops: A corpus study. *Journal of Phonetics*, 45, 76–90.
- Holliday, J. J. (2015). A longitudinal study of the second language acquisition of a three-way stop contrast. *Journal of Phonetics*, 50, 1–14.
- Bang, H.-Y., Sonderegger, M., Kang, Y., Clayards, M., & Yoon, T.-J. (2018). The emergence, progress, and impact of sound change in progress in Seoul Korean. *Journal of Phonetics*, 66, 120–144.
