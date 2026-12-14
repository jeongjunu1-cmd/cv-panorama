# 스마트폰 영상으로 만드는 파노라마 — 컴퓨터비전 기말 프로젝트 (2026-2)

키포인트 검출, 기술자, 매칭, 호모그래피(DLT + RANSAC), 체이닝, 워핑, 블렌딩을 NumPy로 구현했다.
라이브러리는 이미지·영상 입출력, 색 변환, 그림 그리기, `numpy.linalg`에만 사용했다. `pano/` 안에서
`cv2`는 이미지 디코딩/인코딩(`imdecode`/`imencode`), BGR→회색 변환, 그림 그리기에만 쓰며,
`test_pairs.py`와 `tests/`는 테스트 데이터를 만들 때 사용한다. 파이프라인 단계를 대신하는 라이브러리 함수는 없다.

## 준비

```bash
pip install -r requirements.txt
```

영상을 `data/`에 넣고 제공된 스크립트로 프레임을 추출한다.

```bash
python extract_frames.py data/set1.mov --hfov 60 -o data/set1_frames
python extract_frames.py data/set2.mov --set 2 --hfov 60 -o data/set2_frames
```

인접한 프레임 쌍마다 체크포인트 5점을 찍는다(왼쪽 프레임을 먼저, 그다음 오른쪽 프레임의 같은 지점).

```bash
python mark_points.py --frames data/set1_frames --out data/checkpoints_set1.json
python mark_points.py --frames data/set2_frames --out data/checkpoints_set2.json
```

## 실행

실험마다 플래그가 하나씩 있고, 보고서의 모든 숫자는 `results/<플래그>/`에 저장된다
(`table.md`, `table.csv`, `stats.json`, 그림).

| 플래그 | 실험 |
|---|---|
| `--pano` | Set 1 최종 파노라마 |
| `--e1a` | Harris(고정 스케일) vs SIFT 검출기, 기술자는 동일. 인접 프레임과 1.5배/2배/3배 축소본 |
| `--e1b` | 강의 버전 SIFT에서 개선을 하나씩 추가한 뒤, 최종 버전에서 하나씩 제거 |
| `--e2` | ratio test off / 0.6 / 0.75 / 0.9 |
| `--e3` | 4점 모델 vs inlier 전체로 refit, 좌표 정규화 유무 (체크포인트 필요) |
| `--e4` | RANSAC 반복 20/100/500 × τ 1/3/10 px, 각 10회 |
| `--e5` | 순방향 vs 역방향 워핑, nearest vs 쌍선형: 구멍 |
| `--e6` | 블렌딩 띠 폭 0 / 10 / 50 / 200 px / 겹침 전체 |
| `--e7` | 프레임 간격 5 / 15 / 30 / 60 (`data/set1_everyN/`이 없으면 `data/set1.mov`에서 추출해 `data/`에 저장) |
| `--e8` | 기준 프레임: 첫 프레임 vs 가운데 |
| `--e9` | Set 2 (시차) |
| `--all` | 전부 |

```bash
python run.py --pano
python run.py --e2
python run.py --e1a --e2 --e3      # 여러 플래그는 순서대로 실행
python run.py --all
python tests/synthetic.py && python run.py --synthetic --all   # 합성 회전 영상으로 미리 실행
```

기본값(보고서의 모든 숫자에 사용): `--ratio 0.75 --iters 1000 --tau 3 --ref best
--warp inverse --interp bilinear --band full --preset final --hfov 60 --seed 0`.
수평 화각 60°는 데이터에서 추정했다(iPhone SE 3, 4K 영상; 보고서 참고). 자세한 옵션은 `python run.py --help`.
특징점은 `cache/`에 저장된다(코드를 바꾼 뒤에는 이 폴더를 지우거나 `--no-cache`를 쓴다).
E2 한 번 실행에 약 6–8분 걸린다.

## 코드: 단계마다 함수 하나

| 단계 | 함수 |
|---|---|
| 가우시안 스케일 공간 / DoG | `pano/features.py: ScaleSpace` |
| 검출 | `features.detect_sift`, `features.detect_harris` |
| 방향 + 기술자 | `features.assign_orientations`, `features.describe` |
| 매칭 | `pano/match.py: match` (최근접 이웃 + ratio test) |
| 호모그래피 | `pano/homography.py: dlt` (A h = 0), `ransac`, `normalizing_transform` |
| 체이닝 | `pano/chain.py: chain` (+ `canvas`, `area_stretch`) |
| 워핑 | `pano/warp.py: inverse_warp`, `forward_warp` |
| 블렌딩 | `pano/blend.py: composite` (겹침 영역의 α 맵) |
| 필터 | `pano/filters.py` (분리형 가우시안, Sobel, 쌍선형 샘플링) |
| 실험 | `pano/experiments.py`, 실행 파일 `run.py` |

모든 스위치를 끈 `features.SiftConfig()`가 강의 6의 SIFT다. `features.IMPROVEMENTS`에는 E1b의
개선 항목과 출처가 있고, `features.FINAL`(`FINAL_IMPROVEMENTS`)은 E1b 결과로 고른, 파이프라인이 쓰는 버전이다.

## 보고서와 기록

- `report/ComputerVisionReport_12223609_정준우.pdf` — 보고서 (원본 `report/report.html`, 편집용 사본 `report/report.docx`)
- `PREDICTIONS.md` — 실험 전에 쓴 예측
- `LOG.md` — 날짜별 실패·변경 기록
- `AI_USAGE.md` — AI 사용 기록

## 데이터

- `data/set1.mov`, `data/set2.mov` — 원본 영상 (iPhone SE 3, 3840x2160, 29.64 fps, HEVC; 각 100 MB 미만)
  - HEVC(H.265) 형식이라 Windows 기본 플레이어에서는 코덱이 없으면 재생되지 않는다. VLC media player로 열면 바로 재생된다.
- `data/set1_frames/`, `data/set2_frames/` — 추출한 프레임 + `summary.json`, `manifest.csv`
- `data/checkpoints_set1.json`, `data/checkpoints_set2.json` — 손으로 찍은 체크포인트
- `results/` — 모든 실험의 통계와 그림, 최종 파노라마

## 참고문헌

- D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", IJCV 2004.
- M. Brown, D. G. Lowe, "Invariant Features from Interest Point Groups", BMVC 2002.
- M. Brown, D. G. Lowe, "Automatic Panoramic Image Stitching using Invariant Features", IJCV 2007.
- R. Hartley, "In Defense of the Eight-Point Algorithm", PAMI 1997 (좌표 정규화).
- R. Hartley, A. Zisserman, *Multiple View Geometry*, 2nd ed., 4.4절(정규화 DLT), 4.7절(RANSAC).
- R. Arandjelovic, A. Zisserman, "Three things everyone should know to improve object retrieval", CVPR 2012 (RootSIFT).
- C. Harris, M. Stephens, "A Combined Corner and Edge Detector", Alvey 1988.
- R. Szeliski, *Computer Vision: Algorithms and Applications*, 2nd ed., 8장 (이미지 스티칭).
