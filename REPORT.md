# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반  | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | ---- | ---- | -------------- |
|     |      |      |                |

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

BPE는 텍스트를 토큰 ID로 바꾸고, Dataset은 입력마다 한 칸 뒤의 토큰을 정답으로 붙입니다. GPT는 token·position embedding을 더한 뒤 causal attention으로 현재까지의 문맥을 반영합니다. 사전 학습에서는 각 위치의 다음 토큰을 예측하고, 감성 분류에서는 교체한 head를 통해 마지막 유효 토큰의 긍정·부정 점수를 읽습니다.

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

인접 토큰 쌍의 빈도를 세고, 가장 자주 등장한 쌍을 겹치지 않게 병합합니다. 빈도가 같으면 ID가 작은 쌍을 먼저 선택합니다. Smoke 어휘 300개로 인코딩한 텍스트를 디코딩했을 때 원문이 복원됐습니다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

입력과 정답을 한 토큰씩 밀어 자릅니다. 첫 배치에서 `input[1:] == target[:-1]`이 성립했고, 같은 토큰이라도 위치 임베딩을 더하면 위치에 따라 벡터가 달라졌습니다.

### 2.3 Attention (single-head, causal multi-head)

score를 head 차원의 제곱근으로 나누고 미래 위치를 softmax 전에 가립니다. head별로 계산한 출력을 다시 합칩니다. 마스크를 켰을 때 미래 위치의 weight가 0이었고, 미래 토큰을 바꿔도 과거 위치의 출력은 같았습니다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

LayerNorm은 토큰별 feature 축을 정규화합니다. attention과 FFN은 각각 정규화된 입력을 받아 변환하고, 변환 전 입력을 더하는 residual 연결을 사용합니다. 사전 학습은 각 위치의 logits를 다음 토큰 정답과 비교하고, greedy 생성은 마지막 위치의 최고점 토큰을 한 개씩 이어 붙입니다.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

분류 head를 새로 만들고 마지막 TransformerBlock과 final norm을 함께 학습합니다. GPU 실행에서는 head 교체 후 모델을 장치로 옮긴 다음 optimizer를 생성합니다. 우측 패딩 길이를 바꿔도 마지막 non-pad 위치에서 읽은 분류 점수는 같았습니다.

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`)는 **84개 통과**였습니다.
- 초기 loss는 **6.012**였고, 300개 토큰에 확률을 균등 배정할 때의 기준은 `ln(300) ≈ 5.704`입니다. 무작위 초기 모델의 분포는 균등 분포와 정확히 일치하지 않습니다.
- causal mask를 적용하면 대각선 위쪽의 attention weight가 0이 됐고, 미래 토큰을 변경해도 과거 출력이 같았습니다.
- 같은 작은 배치로 200회 업데이트하자 loss가 **5.674 → 0.0030**으로 줄었습니다. 모델과 loss, 역전파, optimizer가 연결되어 같은 배치를 학습할 수 있음을 확인했습니다.

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모  | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
| ----- | ----: | ------: | -----------: | ---: | --------- | --------------- | -------------------- |
| Smoke | 300 | 32 | 140,160 | 67 | 1 epoch, train 270개·val 55개 윈도 | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1,000 | 64 | 660,224 | 800 | 5 epochs, train 1,282개·val 128개 윈도 | 7.094 → 5.459 | 7.063 → 5.632 |
| Basic | 3,000 | 128 | — | 0 | `RUN_BASIC = False` | — | — |

로컬 Windows GPU에서 Python 3.12.16과 PyTorch 2.14.1+cu130을 사용했습니다. 표의 loss는 처음과 마지막으로 출력된 평가값입니다. Smoke는 60 step, Light는 700 step의 로그가 마지막 평가값입니다. Loss 곡선과 생성 출력은 [실습 노트북](gpt-lab.ipynb)에 있습니다.

Light greedy 생성에서 프롬프트 `이 영화는` 뒤에 `건는건가 있어이는 OO면 ㅋㅋ` 같은 표현이 이어졌습니다. 반복 표현이 많았고, 생성한 UTF-8 바이트열이 유효하지 않은 부분에서는 `�`가 출력됐습니다. Smoke 생성에서는 4개 입력 토큰 뒤에 40개를 추가하는 동작을 확인했습니다.

| 분류 backbone | 사용한 리뷰 수 (train / val) | 최대 길이 | Epoch | 마지막 기록 val loss | 마지막 epoch 관찰 정확도 (train / val) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Smoke | 2,000 / 500 | 32 | 2 | 0.699 | 55.00% / 49.69% |
| Light | 4,000 / 800 | 64 | 3 | 0.689 | 78.75% / 57.19% |

정확도는 평가 시점의 앞 5배치에서 측정했습니다. Validation은 64개씩 5배치로, 320개입니다. Light는 `귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요..`를 긍정으로 맞혔고, `개재미없다. 감독의 연출력의 한계`도 긍정으로 예측했습니다. Light의 마지막 학습·검증 정확도 차이가 커서, 이 결과에서 확인한 분류 성능은 제한적입니다.

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
| ------------------ | --------- | -------------------------------- | ---- | ------------ |
| Windows `PermissionError: [WinError 5]` | Day 8 데이터 준비 테스트 | `tmp_path` 초기화가 실패해 테스트 본문에 진입하지 못함 | pytest 기본 임시 경로에서 접근 거부 | 노트북 테스트마다 새 `--basetemp` 지정. Day 8 11개 통과 |
| `torch.arange`의 `TypeError` | 입력 shape `(2, 10)` | 종료값에 10 대신 `torch.Size([2, 10])` 전달 | 배치 크기와 토큰 길이를 분리하지 않음 | 입력의 두 번째 축을 사용. GPT 출력 shape 테스트 통과 |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
| --------------------------------------- | -------------- | -------------- | ---------------- |
| AI | Day 7 위치 임베딩의 `TypeError` 해석 | 입력에서 위치 범위를 만들던 코드를 테스트로 실행 | 시퀀스 길이만 전달한 뒤 GPT 테스트 통과 |
| AI | 분류 head 교체 후 device와 optimizer 순서 검토, 마지막 non-pad 위치 선택 힌트 | 분류 head를 교체하고 Day 8 셀을 실행 | GPU에서 head 교체 전후 장치와 optimizer 참조를 확인. Day 8 테스트와 우측 패딩 비교 통과 |
| AI | 노트북의 반복된 Windows 임시 경로 권한 오류 진단 및 테스트 헬퍼 수정 | Day 8 테스트 재실행 | 새 임시 경로로 Day 8 테스트 11개 통과. 최종 노트북에서 전체 84개 통과 |

---

## 7. 회고

- 이해한 개념:
- 남은 질문:
- 다시 구현할 때 확인할 것:
