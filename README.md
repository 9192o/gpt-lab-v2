# 과제 - mini GPT LLM 구현

## 11팀 결과 요약 (302호 · 양웅진, 윤진훈)

**한 문장:** 영화 리뷰 글로 "다음 token"을 맞히는 작은 GPT를 처음부터 만들었고, 그 출구만 바꿔서 리뷰가 긍정인지 부정인지 맞히게 했습니다.

### 만든 것: 각 단계는 앞 단계가 남긴 문제를 풉니다

| # | 남은 문제 | 해결 | 직접 확인한 것 |
|---|---|---|---|
| 1 | 컴퓨터는 글자를 못 다룬다 | **BPE**: 자주 붙어 나오는 쌍을 합쳐 token 번호로 바꿈 | 손 계산 "aaabdaaabac" → [262,104,262,101,103]이 코드 결과와 같음 |
| 2 | 학습하려면 문제와 정답이 필요하다 | **Dataset**: 한 칸 밀어서 (입력, 정답) 쌍을 만듦. 정답이 글 안에 있어 라벨 불필요 | [10,11,12] → [11,12,13] |
| 3 | 번호 하나에는 뜻도 자리도 없다 | **임베딩**: 단어 표 + 자리 표 = 내용 + 형식 | [1,0,2,0] + [0,0,0,5] = [1,0,2,5] |
| 4 | 단어 혼자서는 앞 문맥을 모른다 | **어텐션**: 앞 token들을 비율(합 1)대로 섞음. 미래는 가림(정답 훔쳐보기 방지). head 여러 개 = 관점 여러 개 | 손 계산 비율 [1/4,1/4,1/2] = 함수 출력 |
| 5 | 한 번 섞어서는 부족하다 | **TransformerBlock**: 정리 → 섞기 → +원본, 정리 → 다듬기 → +원본. 모양이 그대로라 여러 개를 쌓을 수 있음 | FeedForward는 token 1을 바꿔도 token 0 출력이 그대로 |
| 6 | 답을 내고 틀린 만큼 고쳐야 한다 | **출구 + 학습**: 자리마다 단어별 점수 → cross entropy로 채점 → 숫자 수정. 생성 = 마지막 자리 최고 점수 단어를 붙이며 반복 | 학습 전 loss 5.846 ≈ ln(300) 5.704 |
| 7 | 다음 단어 말고 긍정/부정을 알고 싶다 | **분류**: 출구를 2개짜리로 교체, 앞부분은 얼림, 마지막 진짜 단어 자리의 점수 사용 | 학습되는 숫자 140,160 → 50,050 |

### 모양으로 본 흐름 (Smoke 모델, 문장 2개 × 8자리)

```text
token ID              (2, 8)        문장 2개, 문장마다 8자리
-> 단어 표 + 자리 표   (2, 8, 64)    자리마다 숫자 64개 (내용 + 형식)
-> Block 1, Block 2   (2, 8, 64)    섞고 다듬어도 모양 그대로 → 쌓을 수 있음
-> final_norm         (2, 8, 64)
-> out_head           (2, 8, 300)   자리마다 단어 300개의 점수
-> 분류용 out_head     (2, 2)        리뷰마다 [부정 점수, 긍정 점수]
```

앞의 두 숫자(문장 수, 자리 수)는 끝까지 그대로이고, **마지막 숫자만** 입구와 출구에서 바뀝니다.

### 분류 예시: pad를 어디서 읽느냐

```text
리뷰 token:  [4, 6, 8, 1, 0, 0]     (0 = pad, 길이를 맞추려고 채운 빈칸)
              0  1  2  3  4  5      ← 자리 번호
실제 token 4개 → 마지막 진짜 단어 = 3번 자리 → 이 자리의 점수를 사용
맨 끝(5번 자리)은 pad라서, 리뷰 내용이 아니라 빈칸을 읽게 됨
```

### 결과

- 테스트: `selfcheck.py --all` **84 passed**
- 사전 학습 loss (train / val):
  - Smoke(vocab 300): 5.75 / 5.80 → 4.56 / 4.43
  - Light(vocab 1000): 7.06 / 7.06 → 5.44 / 5.63
  - 둘 다 내려갔습니다. Basic은 시간 관계상 실행하지 못했습니다.

| Smoke loss | Light loss |
|---|---|
| ![Smoke loss](assets/loss_smoke.png) | ![Light loss](assets/loss_light.png) |

- Light 생성 예시 (`이 영화는` 다음을 greedy로 생성): `이 영화는건가 있는 이영화가 있는 이야기이 없는건는건…`
  - 한국어 조각은 나오지만, 같은 구절이 반복됩니다.
- 감성 분류 검증 정확도: Smoke 49.7%, Light 56.3%. 정확도 자체는 완료 기준이 아닙니다.

| 리뷰 | 정답 | Light 예측 |
|---|---|---|
| 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요.. | 긍정 | 긍정 ✅ |
| 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!! | 긍정 | 긍정 ✅ |
| 블랙 코미디가 싫어요. | 부정 | 부정 ✅ |
| 개재미없다. 감독의 연출력의 한계 | 부정 | 긍정 ❌ |
- pad 확인: 같은 리뷰에 pad만 다르게 붙여 비교했습니다.
  - 마지막 진짜 단어 위치에서 꺼내면 결과가 같았습니다 (`True`).
  - 맨 끝 위치 `[:, -1, :]`에서 꺼내면 결과가 달라졌습니다 (`False`).

### 배운 점

**테스트 통과가 정답은 아닙니다.** Block에서 norm2 자리에 norm1을 썼는데도 테스트가 통과했습니다. 학습 전에는 두 정규화가 같은 계산을 하기 때문입니다. 코드를 구조와 한 줄씩 대조해서 찾아 고쳤습니다.

자세한 내용은 [REPORT.md](REPORT.md)에 있습니다.

---

PyTorch 기본 모듈로 작은 GPT 계열 언어 모델을 구현하며 대규모 언어 모델(LLM)의 기본 개념과 동작 원리를 이해하는 교육용 과제입니다.

목표는 자연스러운 문장 생성이나 분류 정확도 경쟁이 아닙니다. 다음 흐름을 코드와 실험으로 연결하고, 각 구성 요소가 왜 필요한지 설명하는 것이 목표입니다.

```text
text -> BPE token -> next-token Dataset -> embedding
     -> causal self-attention -> TransformerBlock x N -> logits -> loss / generation
     -> out_head 교체 -> 마지막 non-pad 위치 -> 감성 분류
```

세부 과제 안내는 함께 배포된 과제 문서 「과제 - GPT LLM 구현」을 먼저 읽으세요.

## 빠른 시작

```bash
conda create -n gpt-lab python=3.12 -y
conda activate gpt-lab
pip install -r requirements.txt
python download_data.py

python tools/selfcheck.py --day 1
```

Day 1은 코드 없이 LLM과 GPT의 기본 개념을 공부하는 날입니다. TODO 구현은 Day 2의 BPE부터 시작합니다. 처음에는 전체 테스트가 실패하는 것이 정상입니다. 현재 Day의 TODO를 직접 구현하고 해당 테스트부터 통과시키세요.

모든 명령은 프로젝트 루트(`README.md`가 있는 폴더)에서 실행합니다.

### Mac

1. [Miniconda](https://docs.conda.io/en/latest/miniconda.html)를 설치합니다. Apple Silicon은 `arm64`, Intel Mac은 `x86_64` 설치 파일을 선택합니다.
2. 터미널을 새로 열고 위 "빠른 시작" 명령을 순서대로 실행합니다.

### Windows

1. [Miniconda](https://docs.conda.io/en/latest/miniconda.html) Windows 설치 파일을 설치합니다.
2. 시작 메뉴에서 **Anaconda Prompt (miniconda3)** 를 열고 프로젝트 폴더로 이동합니다.
   ```bat
   cd C:\path\to\gpt-lab-v2
   ```
3. 위 "빠른 시작" 명령을 순서대로 실행합니다. PowerShell에서 `conda activate`가 동작하지 않으면 `conda init powershell` 실행 후 터미널을 다시 엽니다.

### Colab

모델 학습에는 GPU 런타임을 권장합니다. `gpt-lab.ipynb`를 Colab에서 열고 **런타임 -> 런타임 유형 변경**에서 GPU를 선택한 뒤 맨 위 환경설정 셀을 실행하면 저장소 URL과 GitHub token을 묻습니다. 저장소 URL은 `https://github.com/USERNAME/gpt-lab-v2`처럼 입력하고, 공개 저장소라면 token 입력란에서 Enter를 누릅니다.

### 데이터

`python download_data.py`가 NSMC 원본을 내려받아 다음 파일을 `data/`에 만듭니다. 노트북은 파일이 없으면 자동으로 실행합니다. 생성된 데이터와 checkpoint는 `.gitignore`에 포함되어 있으므로 commit하지 않습니다.

| 파일 | 용도 |
| --- | --- |
| `data/nsmc_lm_train.txt`, `data/nsmc_lm_val.txt` | next-token 사전 학습 텍스트 |
| `data/nsmc_sentiment_{train,val,test}.jsonl` | 감성 분류 데이터 |
| `data/nsmc_bpe_vocab_smoke.json`, `data/nsmc_bpe_vocab_light.json` | 제공 BPE vocabulary |

## 직접 구현하는 범위

| Day | 파일 | 구현 대상 |
| ---: | --- | --- |
| 2 | `src/bpe.py` | `get_pair_counts`, `merge_pair`, `BPETokenizer.train`의 병합 루프 |
| 3 | `src/dataset.py` | `GPTDatasetV1.__init__`의 슬라이딩 윈도 루프 |
| 4 | `src/attention_practice.py` | `scaled_dot_product_attention` (Day 5에서 재사용) |
| 5 | `src/attention.py` | `MultiHeadAttention.forward` |
| 6 | `src/model.py` | `LayerNorm.forward`, `FeedForward.__init__`의 `self.layers`, `TransformerBlock.forward` |
| 7 | `src/model.py` | `GPTModel.forward`, `generate_text_simple` |
| 7 | `src/train.py` | `calc_loss_batch` |
| 8 | `src/finetune.py` | `prepare_for_classification`, `last_token_logits` |

이름과 구조는 교재 코드(`GPTDatasetV1`, `MultiHeadAttention`, `GPTModel`, `train_model_simple`, `train_classifier_simple` 등)를 따릅니다. BPE의 특수 token·encode·decode·save·load, `create_dataloader_v1`, 각 모듈의 생성자, GELU, `train_model_simple`·평가·checkpoint·sampling(`src/train.py`), 감성 데이터셋과 `train_classifier_simple`(`src/finetune.py`), 실행 규모별 설정(`src/configs.py`)은 제공됩니다. 제공 코드를 다시 작성할 필요는 없지만 핵심 함수가 어디서 호출되는지는 읽어야 합니다.

TODO의 docstring에는 입력·출력 shape, 지켜야 할 조건, 자주 하는 실수가 있습니다. 그것만으로 막히면 `HINTS.md`의 힌트를 1단계부터 하나씩 여세요. 몇 단계 힌트를 사용했는지 `REPORT.md`의 "참고와 AI 사용"에 기록합니다.

## Day별 진행

Day는 학습 순서를 구분하는 이름입니다. 현재 Day의 테스트와 개념 질문을 확인했다면 날짜를 기다리지 말고 다음 Day로 진행하세요.

각 Day의 TODO를 작성하기 전에 교재 『밑바닥부터 만들면서 배우는 LLM』의 해당 범위를 먼저 읽습니다. 읽을 범위와 교재와 다른 점은 과제 문서의 각 Day 절에 있습니다.

| Day | 주제 | 먼저 읽을 교재 | 확인 명령 |
| ---: | --- | --- | --- |
| 1 | LLM과 GPT 기본 개념 (코드 없음) | 1장 전체(1.1~1.8) | `python tools/selfcheck.py --day 1` |
| 2 | byte-level BPE | 2.1~2.5 | `python tools/selfcheck.py --day 2` |
| 3 | Next-token Dataset과 Embedding | 2.6~2.8 | `python tools/selfcheck.py --day 3` |
| 4 | Single-head Attention | 3.1~3.4, 3.5.1 | `python tools/selfcheck.py --day 4` |
| 5 | Causal Multi-Head Attention | 3.5.2~3.5.3, 3.6 | `python tools/selfcheck.py --day 5` |
| 6 | LayerNorm, FeedForward, TransformerBlock | 4.1~4.5 | `python tools/selfcheck.py --day 6` |
| 7 | GPTModel, loss, greedy generation, Smoke 실행 | 4.6~4.7, 5.1.1~5.1.3, 5.2, 5.4 | `python tools/selfcheck.py --day 7 --trace` |
| 8 | 감성 분류 head, Light 실행, 여건에 따른 Basic 확장 | 6.1~6.3, 6.5~6.7 | `python tools/selfcheck.py --day 8` |

Day 1의 교재 1장 읽기 안내와 참고 자료(영상, 인터랙티브 시각화, 한국어 자료)는 과제 문서 7.1절에 있습니다. 모든 Day를 마치면 `python tools/selfcheck.py --all`로 전체 테스트를 확인하고 `REPORT.md`를 완성합니다.

실행 규모는 Unit -> Smoke -> Light -> Basic 순서로 넓힙니다. 설정은 `src/configs.py`에 있으며, tokenizer와 모델의 vocabulary 크기가 같은지 `assert_vocab_match`로 확인합니다.

| 규모 | 데이터·설정 | 진행 기준 |
| --- | --- | --- |
| Smoke | 5천 자, vocab 300, context 32 | 반드시 실행 |
| Light | 10만 자, vocab 1000, context 64 | Smoke 통과 후 이어서 실행 |
| Basic | 사전 학습 텍스트 전체(약 140만 자), vocab 3000, context 128 | 여건이 허락하는 범위까지 실행 |

## AI 활용

AI는 개념 이해, PyTorch API 확인, 자신이 작성한 코드의 오류 메시지 해석에 사용할 수 있습니다. TODO 함수 전체 구현이나 테스트 정답 코드를 생성해 붙여 넣는 용도로 사용하지 않습니다. 받은 설명은 작은 tensor, 테스트, PyTorch 공식 동작 중 하나로 직접 검증하고 `REPORT.md`에 기록합니다.

## 완료 기준

```bash
python tools/selfcheck.py --all
```

- 직접 구현 대상 TODO 완성과 전체 테스트 통과
- Smoke 실행 후 Light, 가능한 범위의 Basic 실행과 결과 기록
- BPE, embedding, causal self-attention, TransformerBlock, next-token loss, autoregressive generation, classification의 역할을 코드 없이 설명
- `REPORT.md`와 AI·참고 기록 작성

자연스러운 생성 결과, 높은 분류 정확도, 하이퍼파라미터 탐색 결과는 완료 기준이 아닙니다.
