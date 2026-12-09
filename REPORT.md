# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| 302호 | 11팀 | 양웅진, 윤진훈 | 이 저장소(`gpt/jinhoon` 브랜치)는 윤진훈이 Day 1~8 TODO를 모두 구현하고 테스트와 실행까지 마쳤습니다 |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명: 각 단계는 앞 단계가 남긴 문제를 풉니다.

| # | 남은 문제 | 해결 | 모양 |
|---|---|---|---|
| 1 | 컴퓨터는 글자를 못 다룬다 | BPE: 자주 붙어 나오는 byte 쌍을 합쳐 token 번호로 바꾼다 | text → token ID 목록 |
| 2 | 학습하려면 문제와 정답이 필요하다 | Dataset: 한 칸 밀어서 (input, target) 쌍을 만든다. 라벨이 필요 없다 | (B, T) / (B, T) |
| 3 | 번호 하나에는 뜻도 자리 정보도 없다 | 단어 표(token ID 값으로 줄 찾기) + 자리 표(위치 번호로 줄 찾기)를 더한다. 즉 내용 + 형식 | (B, T) → (B, T, C) |
| 4 | 단어 혼자서는 앞 문맥을 모른다 | attention: 앞 token들을 비율(합 1)대로 섞는다. 미래는 mask로 가린다. head마다 관점이 다르다 | (B, T, C) 유지 |
| 5 | 한 번 섞어서는 부족하다 | TransformerBlock: 정리 → 섞기 → 정리 → 다듬기, 각 경로에 원본을 더한다. 모양이 그대로라 N개를 쌓을 수 있다 | (B, T, C) 유지 |
| 6 | 답을 내고, 틀린 만큼 고쳐야 한다 | out_head: 자리마다 단어 V개의 점수를 낸다. cross entropy로 채점하고 parameter를 고친다. 생성은 마지막 자리의 최고 점수 단어를 붙이며 반복한다 | (B, T, C) → (B, T, V) |
| 7 | 다음 단어 말고 긍정/부정을 알고 싶다 | out_head만 2개짜리로 바꾸고 앞부분은 얼린다. 리뷰 전체를 본 마지막 실제 token의 점수를 쓴다 | (B, T, V) 대신 (B, 2) |

입구(3)와 출구(6, 7)에서만 마지막 축이 바뀝니다. B(문장 수)와 T(자리 수)는 끝까지 그대로입니다.

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

- **입력 → 출력:** 글자(UTF-8 byte) → token ID 목록
- **판단:**
  - `train`은 5단계를 반복합니다: 쌍 세기 → 가장 많은 쌍 고르기 → (2번 미만이면) 멈추기 → 새 번호 등록 → 합치기.
  - 새 번호는 `len(self.id_to_token)`, 즉 지금 표의 크기입니다.
- **틀리기 쉬운 곳:**
  - `merge_pair`에서 쌍이 같으면 새 리스트에 **new_id**를 넣고 2칸 이동합니다. 다르면 원래 값을 넣고 1칸 이동합니다.
  - 경계 조건 `i + 1 < len(ids)`가 필요합니다.
  - 손 추적 "aaabdaaabac" → `[262,104,262,101,103]`이 정답과 일치했습니다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

- **입력 → 출력:** token ID 목록 → (input, target) 쌍. target은 input을 한 칸 민 것입니다. 예: [10,11,12] → [11,12,13]
- **판단:**
  - 각 자리의 정답은 바로 다음 token입니다. 그래서 라벨 없는 텍스트만으로 학습할 수 있습니다.
  - stride가 작으면 쌍이 늘어나지만, 조각끼리 겹치는 부분도 늘어납니다.
- **임베딩:**
  - 단어 표는 token ID **값**으로 줄을 꺼냅니다.
  - 자리 표는 위치 **번호**(`arange(T)`)로 줄을 꺼냅니다.
  - 두 줄을 더하면 "위치 정보가 있는 token 정보"가 됩니다. 예: [1,0,2,0] + [0,0,0,5] = [1,0,2,5]

### 2.3 Attention (single-head, causal multi-head)

- **입력 → 출력:** (B, T, C) → (B, T, C)
- **계산 순서:** 내적(관련도) → mask → √D로 나누기 → softmax(한 줄 합 1) → values 가중합
- **판단:**
  - mask 자리에는 점수 0이 아니라 **-∞**를 넣습니다. e^0 = 1이라 0을 넣으면 비율이 남기 때문입니다.
  - mask가 필요한 이유: 학습할 때는 정답(다음 token)이 입력 안에 있습니다. 가리지 않으면 모델이 베끼기만 배우고, 미래가 없는 추론 때는 맞히지 못합니다.
- **multi-head:**
  - C를 head 수로 자르고 → head마다 attention → 다시 이어 붙입니다.
  - shape: (1,3,4) → (1,2,3,2) → (1,3,4)
  - transpose 뒤에 view를 쓰려면 `contiguous`가 필요합니다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

- **LayerNorm:**
  - token 하나의 숫자들(마지막 축)끼리 평균 0, 분산 1로 맞춥니다.
  - 세로(token끼리)로 묶으면 미래 token이 섞입니다.
- **FeedForward:**
  - token마다 따로 다듬습니다. token 1을 바꿔도 token 0의 출력은 그대로입니다.
  - token끼리 섞는 일은 attention만 합니다.
- **TransformerBlock:**
  - `x = x + drop(att(norm1(x)))`, `x = x + drop(ff(norm2(x)))`
  - shortcut 덧셈 때문에 입력과 출력의 모양이 같아야 합니다. 그래서 block을 쌓을 수 있고, 기울기가 앞쪽 층까지 전달됩니다.
- **GPTModel:**
  - (B, T) → tok_emb + pos_emb → block N개 → final_norm → out_head → (B, T, V)
  - `nn.Linear(C, V)`는 숫자 C개짜리 채점 기준 V개를 가지고, 입력과 하나씩 내적합니다. weight 모양은 (V, C)입니다.
- **`calc_loss_batch`:**
  - logits (B, T, V) → `flatten(0,1)` → (B·T, V)
  - target (B, T) → `flatten()` → (B·T)
  - 이렇게 모든 자리를 한 줄로 세운 뒤 `cross_entropy`를 계산합니다.
- **generation:**
  - context 길이만큼 자릅니다 → 마지막 자리 logits `[:, -1, :]`을 꺼냅니다 → argmax(**번호**)를 고릅니다 → `cat(dim=1)`로 붙입니다. 이것을 반복합니다.
  - `no_grad`로 감싸서 학습 기록을 만들지 않습니다.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

- **`prepare_for_classification`:**
  - 모든 parameter를 얼립니다 (`requires_grad=False`).
  - out_head를 `Linear(in_features, 2)`로 교체합니다. 새로 만든 층은 기본적으로 학습됩니다.
  - 마지막 block과 final_norm만 다시 풉니다.
  - Smoke 기준으로 학습되는 parameter가 140,160개에서 50,050개로 줄었습니다. 사전 학습한 앞부분을 유지하고, 적은 라벨 데이터로 출구만 맞추기 위해서입니다.
- **`last_token_logits`:**
  - 실제 token 수 = `(input != pad).sum(dim=1)`, 마지막 위치 = 그 수 − 1 (최소 0)
  - `logits[arange(B), last]`로 리뷰마다 한 자리씩 꺼내서 (B, 2)를 만듭니다.
  - causal mask 때문에 리뷰 전체를 본 위치는 마지막 실제 token뿐입니다. 오른쪽 padding에서 `[:, -1, :]`을 쓰면 pad 자리를 읽게 됩니다.
  - 예: [4,6,8,1,0]에서 고르는 위치는 3번 자리입니다.

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): **84 passed**
- 초기 loss와 `ln(vocab_size)` 비교: **5.846 vs 5.704** (Smoke, vocab 300)
  - 학습 전 모델은 300개 단어에 거의 같은 점수를 줍니다. 그래서 loss가 "모든 단어 확률이 같을 때"의 값인 ln(300)에 가깝습니다.
  - 분류도 같은 규칙을 따릅니다. 정답 종류가 2개이므로 시작 loss는 0.70–0.80으로, ln(2) = 0.693 근처입니다.
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
  - `test_future_weights_are_zero`: mask를 적용하면 대각선 위(미래)의 가중치가 0입니다.
  - `test_mask_off_sees_future`: mask를 끄면 미래 위치에도 가중치가 생깁니다.
  - `test_changing_future_does_not_change_past`, `test_block_is_causal`: 뒤쪽 token을 바꿔도 앞쪽 위치의 출력이 그대로입니다.
  - 모두 통과했습니다.
- tiny-batch overfit: 초기 loss **5.718** -> 최종 loss **0.0030** (**200** step)
  - 같은 batch를 반복하면 loss가 거의 0까지 내려갑니다. 즉 loss → gradient → parameter 수정으로 이어지는 학습 연결이 끊기지 않았다는 뜻입니다.
  - 다만 이 실험으로 일반화(처음 보는 데이터)는 확인할 수 없습니다.

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 (1 epoch) | 완료 | 5.750 -> 4.556 | 5.802 -> 4.434 |
| Light | 1000 | 64 | 660,224 | 800 (5 epoch × 160) | 완료 | 7.058 -> 5.440 | 7.064 -> 5.633 |
| Basic | 3000 | 128 | | | 미실행 | | |

- 실행 환경: 로컬 CPU, Python 3.12.16, torch 2.15.0+cpu
  - 노트북 커널 연결이 되지 않았습니다. 그래서 노트북의 해당 셀을 그대로 `.py` 스크립트로 옮겨 터미널에서 실행했습니다.
  - 걸린 시간: Smoke 전체 약 47초, Light 학습 55초 (전체 약 104초), 분류 Smoke+Light 약 167초.
- Basic을 실행하지 않은 이유: 시간 제약 때문입니다. Smoke와 Light에서 train/val loss가 모두 내려가는 것을 확인한 뒤 멈췄습니다.
- loss curve: ![Smoke](assets/loss_smoke.png) ![Light](assets/loss_light.png)
- 완료한 가장 큰 규모의 생성 예시 (Light, prompt `이 영화는`, greedy(temperature 0), 40 token):
  - `이 영화는건가 있는 이영화가 있는 이야기이 없는건는건는건가 있는건가 …`
  - 한국어 조각("영화가", "이야기")은 나옵니다. 하지만 greedy 방식이라 같은 구절이 반복되고, 문장으로는 자연스럽지 않습니다.
  - Smoke 생성은 깨진 글자(`�`)가 대부분이었습니다.
- 감성 분류 실행 조건:

  | | backbone | 학습/검증 리뷰 수 | max_length | epoch | 학습되는 parameter / 전체 |
  |---|---|---|---:|---:|---|
  | Smoke | Smoke 사전 학습 모델 | 2000 / 500 | 32 | 2 | 50,050 / 121,090 |
  | Light | Light 사전 학습 모델 | 4000 / 800 | 64 | 3 | 198,402 / 532,482 |

  - out_head를 2개짜리로 바꾸고, 마지막 block과 final_norm만 학습합니다. 나머지는 얼립니다.
- 감성 분류 loss, 관찰 정확도, 예측 예시:

  | | train loss | val loss | train 정확도 | val 정확도 | 예시 5개 중 맞힘 |
  |---|---|---|---:|---:|---:|
  | Smoke | 0.700 -> 0.691 | 0.732 -> 0.699 | 55.00% | 49.69% | 2 |
  | Light | 0.797 -> 0.480 | 0.848 -> 0.712 | 67.50% | 56.25% | 4 |

  - Light 예시: `귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요..` → 긍정 (정답), `블랙 코미디가 싫어요.` → 부정 (정답).
  - Smoke는 우연 수준(50%)입니다. Light는 조금 더 나았습니다.
  - Light는 train loss가 내려가는 동안 val loss가 0.69–0.73에 머물렀습니다. 작은 모델이 학습 데이터에 먼저 맞춰지는 것으로 보입니다.
  - padding 확인: 같은 리뷰에 pad를 다르게 붙였을 때 결과를 비교했습니다.
    - 마지막 non-pad 위치에서 꺼내면 결과가 같았습니다 (`True`).
    - 교재 방식인 `[:, -1, :]`(맨 끝 위치)로 꺼내면 결과가 달라졌습니다 (`False`).
    - 이 차이가 `last_token_logits`를 구현한 이유입니다.

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| Dataset 마지막 조각이 한 칸 짧음 | token `[10..13]`, stride 2, 시작 `i = 2` | target이 `[12]` 한 칸뿐 → input·target 길이가 같아야 한다는 조건이 깨짐 | 시작 위치 range의 끝 값이 1 큼 | 경계 `i = 2`를 직접 실행해서 발견. `ds[0]` = ([10,11,12], [11,12,13]), test_dataset 6 passed |
| `UnboundLocalError: atten_scores` | T=3, D=2 손 계산 입력 | 점수 변수가 만들어지지 않은 채로 사용됨 | 변수 이름 오타 (`attn_scores` / `atten_scores`) | 이름 통일. 손 계산 비율 [1/4,1/4,1/2]와 함수 출력 0.248/0.504가 일치 |
| `'NoneType' object has no attribute ...` | head 2개 multi-head 입력 | forward가 tensor 대신 None을 돌려줌 | `return` 줄 누락 | return 추가. test_attention 12 passed, shape (1,3,4)→(1,2,3,2)→(1,3,4) 출력 확인 |
| 오류 없이 테스트 통과 (숨은 버그) | TransformerBlock | FFN 경로에 norm2가 아니라 norm1이 쓰임 → norm2는 학습되지 않음 | 처음에는 두 LayerNorm 모두 scale 1·shift 0이라 출력이 같아서 테스트가 구분하지 못함 | 구조도와 줄마다 대조해서 norm2로 수정. Block 5 passed |
| 분류 결과가 pad 길이에 따라 바뀜 | 같은 리뷰 + pad 개수만 다르게 | `[:, -1, :]`(맨 끝 위치)는 pad 자리를 읽음 → `False` | 오른쪽 padding이라 맨 끝이 진짜 마지막 단어가 아님 | 마지막 non-pad 위치(실제 token 수 − 1)를 고르도록 구현 → `True`. test_finetune 11 passed |
| `UnicodeEncodeError: 'cp949'` (실행 환경) | 노트북 셀을 옮긴 스크립트를 Windows 터미널에서 실행 | 한국어 출력에서 중단됨 | 터미널 기본 인코딩이 cp949 | `PYTHONIOENCODING=utf-8`을 설정하고 재실행해서 Smoke·Light·분류를 완주 |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

AI에게는 **TODO 코드를 대신 써 달라고 하지 않았습니다.** 개념 설명, 질문, 빈칸 틀과 문법 조각을 받았고, 코드 줄은 직접 입력했습니다. 예외가 하나 있습니다. `generate_text_simple`은 교재 4.7 코드를 그대로 옮겼습니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 | 1~6장 (밑바닥부터 만들면서 배우는 LLM). 4.7 `generate_text_simple`은 그대로 옮김 | 각 Day 전에 해당 절을 읽음 | 새 숫자 [2,0,9]로 generate를 손으로 추적 (argmax는 값이 아니라 번호), generate 4 passed |
| AI | Day 1~2: 인코더·디코더, 학습과 추론 개념. 파이썬 기초(tuple, dict, for/range). BPE 손 추적, `merge_pair`·`train` 단계별 질문과 문법 조각 | 책을 먼저 읽고 답함. "aaabdaaabac"와 `[5,5,5]`→`[7,5]`를 손으로 계산 | 손 추적 `[262,104,262,101,103]`이 과제 정답과 일치. AI가 줄마다 채점한 뒤 고침. test_bpe 17 passed |
| AI | Day 3: 슬라이딩 윈도 표, range 끝 값, 슬라이싱. 임베딩을 "ID로 찾는 표 + 자리로 찾는 표" 그림으로 설명받음 | stride 2 시작 위치를 손으로 찾고 식을 직접 작성 | 경계 오류를 직접 발견. test_dataset 6 passed |
| AI | Day 4~5: attention 계산 순서(내적 → mask → √D·softmax → 가중합), multi-head 자르기/붙이기를 작은 숫자와 `>>>` 관찰로 설명받음. view/transpose 줄은 빈칸 틀을 받아 채움 | T=3, D=2 점수·mask·softmax·가중합을 손으로 계산 | 손 계산과 함수 출력이 일치. test_attention_practice 10 passed, test_attention 12 passed |
| AI | Day 6: LayerNorm, FeedForward, shortcut을 그림과 실험으로 설명받음. TransformerBlock 어텐션 경로는 틀을 받고, FFN 경로는 직접 씀 | [2,4,6,8] 정규화를 손으로 계산 | FF 실험에서 토큰 1을 바꿔도 토큰 0 출력이 그대로임을 확인. norm1 숨은 버그를 AI가 지적한 뒤 원인을 확인하고 수정 |
| AI | Day 7: shape 읽기, 단어 표·자리 표, out_head(내적 채점), `[:, -1, :]`·`cat`·`flatten`·argmax를 `>>>`로 설명받음. forward·calc_loss는 주석→코드 표와 조각을 받아 씀 | 모양 (2,3)→(2,3,4)→(2,3,7)을 예측. 임베딩 덧셈과 out_head 내적을 손으로 계산 | test_model·test_train 통과. 모든 점수가 0이면 loss = ln(5)임을 관찰. 실제 초기 loss 5.846 vs ln(300) 5.704 |
| AI | Day 8: requires_grad(얼리기), out_head 교체, 실제 token 수 세기(`!=`, `sum`, `clamp`)의 문법 조각을 받음 | 첫 줄은 근거 없이 추측해서 작성 → 채점받고 고침. pad 위치를 손으로 셈 | test_finetune 11 passed. 학습 parameter 50,050 / 121,090 확인. `tensor([2,1,3])`을 직접 출력. pad 확인 True/False |
| AI | 실행 환경: 노트북 커널 연결이 안 돼서, AI가 노트북 셀을 `.py`로 옮기는 스크립트를 만들어 실행함 | VS Code에서 커널 선택을 시도 | 출력 로그(Smoke, Light, 분류)를 직접 읽고 시작 loss ≈ ln(V), train·val 감소 여부를 확인 |
| AI | REPORT 문장 정리: 실행 로그 숫자와, 학습 중 내가 말한 설명·경험을 AI가 문장으로 정리 | 설명과 경험은 학습 중 내가 직접 말한 것 | 숫자는 로그 파일과 대조. 문장은 내가 읽고 확인 |

---

## 7. 회고

- 이해한 개념:
  - 임베딩은 **내용(단어 표) + 형식(자리 표)**입니다. 같은 단어라도 몇 번째 자리에 있는지가 숫자에 섞입니다.
  - 모델 안에서 바뀌는 건 마지막 축뿐입니다. (B, T)로 들어와 (B, T, C)를 거쳐 (B, T, V)로 나가고, B와 T는 끝까지 그대로입니다.
  - 학습 전 loss는 ln(정답 종류 수) 근처에서 시작합니다. 단어 300개면 ln(300), 긍정/부정 2개면 ln(2)입니다.
- 남은 질문:
  - 어텐션에서 Q, K, V를 서로 다른 Linear로 따로 만드는 이유
  - 더 큰 규모(Basic)에서는 생성 문장이 얼마나 자연스러워지는지
- 다시 구현할 때 확인할 것:
  - **테스트 통과가 정답을 보장하지 않습니다.** FFN 경로에 norm2 대신 norm1을 썼는데도 테스트가 통과했습니다. 처음에는 두 LayerNorm의 값이 같기 때문입니다. 테스트만 보지 말고 코드를 구조도와 한 줄씩 대조해야 합니다.
  - 새 개념은 작은 숫자로 먼저 손계산합니다. 예를 들어 [1,0,2,0] + [0,0,0,5]처럼 계산해 본 뒤, REPL에서 shape을 찍어 확인하고 나서 코드에 넣습니다.
  - pad가 붙는 입력은 "맨 끝 위치"가 진짜 마지막 단어가 아닐 수 있습니다.
