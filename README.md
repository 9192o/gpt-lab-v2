# 🖥️ mini-GPT

>  PyTorch를 이용하여 GPT의 핵심 구조인 **Decoder-only Transformer**를 구현하는 과제입니다. 

## 📜 아키텍처

```mermaid
flowchart TD
    Input["Raw Text<br/>이 영화는 정말 재미있다."] --> Tokenizer["Byte-level BPE Tokenizer<br/>문자열 → Token IDs (B, T)"]
    Tokenizer --> Embed["Token Embedding + Positional Embedding<br/>(B, T, 128)"]
    Embed --> BlockIn

    subgraph Block["Transformer Block × 2"]
        direction TB
        BlockIn((" ")) --> LN1["LayerNorm"]
        LN1 --> MHA["Causal Multi-Head Attention<br/>4 Heads × 32 Dimensions"]
        MHA --> Drop1["Dropout"]
        Drop1 --> Res1["Residual Connection"]
        BlockIn -.-> Res1
        Res1 --> LN2["LayerNorm"]
        LN2 --> FFN["Feed Forward Network + GELU<br/>128 → 512 → 128"]
        FFN --> Drop2["Dropout"]
        Drop2 --> Res2["Residual Connection"]
        Res1 -.-> Res2
    end

    Res2 --> FinalLN["Final LayerNorm"]
    FinalLN --> LMHead["Language Model Head<br/>Linear(128, 1000)<br/>(B, T, 1000)"]
    FinalLN --> ClsHead["Classification Head<br/>Linear(128, 2)<br/>(B, T, 2)"]
    ClsHead --> Last["마지막 유효 토큰 선택<br/>(B, 2)"]
```

- 해당 문서에서는 다음과 같은 기호를 사용합니다.

|기호|의미|
|---|---|
|B|한 번에 처리하는 문장 또는 시퀀스의 개수|
|T|시퀀스의 토큰 개수|
|C|토큰을 표현하는 벡터의 차원|
|H|어텐션 헤드 개수|
|D|하나의 어텐션 헤드가 사용하는 차원 (C / H)|
|V|어휘 사전의 크기|

- 실험에 사용한 Light 모델 하이퍼파라미터는 다음과 같습니다.

| Hyperparameter       | Light 설정 |
| -------------------- | -------- |
| 어휘 크기 (`V`)          | 1,000    |
| 컨텍스트 길이              | 64       |
| 임베딩 차원 (`C`)         | 128      |
| 헤드 개수 (`H`)          | 4        |
| 헤드 차원 (`D`)          | 32       |
| 트랜스포머 블록 개수          | 2        |
| FFN Hidden Dimension | 512      |

## 🧠 GPT는 어떻게 문장을 이해하고 다음에 등장할 단어를 예측할까?

> **문자열을 수치로 변환하고, 토큰 사이의 문맥 정보를 교환한 뒤, 목적에 맞는 예측값을 출력한다**.

```text
한국어로 된 영화 리뷰 문장 입력 → 
① 토큰화 → 
② 임베딩 → 
③ Q·K·V 어텐션 → 
④ 멀티헤드 어텐션 → 
⑤ Transformer 블록 → 
⑥ 다음 토큰 사전 학습·생성 → 
⑦ 감성 분류 파인 튜닝
```
### 1. 글자를 토큰 ID로 - 토큰화(Tokenization)

> **컴퓨터가 자언어를 이해할 수 있도록 어떻게 정수 데이터로 변환할 것인가?**

![bpe](docs/bpe.png)

- **인코딩 | 왜 문자가 아니라 바이트를 쓰는가?**
    - 신경망에 문자열을 넣으려면 먼저 토큰 ID의 시퀀스로 바꿔야 합니다. UTF-8 바이트 256종을 기본 어휘로 두면 말뭉치에 없던 문자도 바이트 조합으로 표현할 수 있습니다.
    - 예를 들어 `한글`은 `ED 95 9C EA B8 80`이라는 바이트 6개입니다. ID `0~3`은 특수 토큰에 쓰므로 각 바이트 값에 4를 더하면 `[241, 153, 160, 238, 188, 132]`가 됩니다.
- **BPE 학습 | 자주 붙는 쌍을 하나로 병합**
    - `[A, B, A, B, C]`에서 `(A, B)`는 2번, `(B, A)`와 `(B, C)`는 각각 1번 나옵니다. `(A, B)`를 새 토큰으로 등록하고 왼쪽부터 겹치지 않게 바꾸면 `[AB, AB, C]`가 됩니다. `[A, A, A]`에서는 `(A, A)`를 두 번 세지만 실제 병합은 첫 두 자리에서 한 번만 일어납니다.
    - 새 ID는 260부터 붙입니다. 매번 병합한 결과에서 빈도를 다시 세고, 목표 어휘 크기에 도달하거나 최고 빈도가 2 미만이면 멈춥니다. 새 문장을 인코딩할 때는 말뭉치에서 **학습한 병합 순서**를 재사용합니다.
    - 노트북의 어휘에서 `한글`은 `[296, 238, 188, 132]`입니다. ‘한’의 바이트 세 개가 하나로 합쳐진 결과입니다. 토큰 수 `T`가 줄면 어텐션이 계산할 `T × T` 점수 행렬도 작아집니다.
- **디코딩 | 바이트부터 이어 붙이기**
    - 위 예시에서 ‘글’을 구성하는 토큰 세 개는 각각 한 바이트만 담습니다. 각 토큰을 따로 UTF-8로 해석하면 문자가 깨질 수 있으므로, `decode`는 바이트를 모두 이어 붙인 뒤 한 번에 문자열로 변환합니다.

### 2. 토큰과 위치를 벡터로 - Dataset & 임베딩(Embedding)

> **토큰 ID를 어떻게 학습 가능한 입력 데이터와 벡터로 변환할 것인가?**

```mermaid
flowchart LR
    A["토큰 ID<br/>296 · 238 · 188 · 132"] --> E["<b>토큰 임베딩</b><br/>(B, T, 128)"]
    P["위치 인덱스<br/>0 · 1 · 2 · 3"] --> F["<b>위치 임베딩</b><br/>(T, 128)"]
    E --> S["벡터 덧셈"]
    F --> S
    S --> X["<b>Transformer 입력</b><br/>(B, T, C)"]
```

- **슬라이딩 윈도우 데이터셋 | 원본이 정답을 제공**
    - 시작점이 `i`이고 창 길이가 `T`이면 입력은 `ids[i:i+T]`, 정답은 `ids[i+1:i+T+1]`입니다. 정답 창을 끝까지 채우려면 입력 창 뒤에 **다음 토큰 하나**가 더 있어야 합니다.
    - 예를 들어 `[A, B, C, D, E, F]`에서 `T=3`, `stride=2`라면 첫 쌍은 `[A, B, C] → [B, C, D]`, 다음 쌍은 `[C, D, E] → [D, E, F]`입니다. 원본 시퀀스에서 정답을 만드는 방식이 **자기지도학습**입니다.
- **토큰 임베딩 | ID로 테이블 조회**
    - 토큰 ID 296은 Light의 `1,000 × 128` 테이블에서 인덱스 296인 행을 조회하는 데 쓰입니다. ID의 차이는 토큰 사이의 의미 거리를 나타내지 않습니다. 실제 특징은 예측 손실을 줄이는 방향으로 갱신되는 128개의 가중치에 담깁니다.
- **위치 임베딩 | 같은 토큰에도 위치 정보 더하기**
    - 같은 토큰이 위치 0과 3에 나오면 같은 토큰 벡터를 가져오고, Light의 `64 × 128` 위치 테이블에서 각각 0과 3의 벡터를 더합니다.
    - 토큰 임베딩의 shape는 `(B, T, C)`, 위치 임베딩의 shape는 `(T, C)`입니다. 덧셈에서 위치 벡터가 배치 축으로 브로드캐스팅되어 각 시퀀스의 같은 위치에 같은 위치 벡터를 더합니다.

### 3. 현재 토큰에 필요한 문맥 고르기 - Self-Attention

> **각각의 토큰 벡터들이 어떻게 다른 토큰의 정보를 가져올 수 있을까?**

```mermaid
flowchart LR
    X["입력 X"] --> Q["<b>Query</b>"]
    X --> K["<b>Key</b>"]
    X --> V["<b>Value</b>"]
    Q --> S["<b>QKᵀ / √D</b>"]
    K --> S
    S --> M["<b>Causal Masking</b>"]
    M --> W["key 축 <b>Softmax</b><br/>어텐션 가중치"]
    W --> O["V의 가중합<br/>위치별 문맥 벡터"]
    V --> O
```

- **Query, Key, Value | 비교와 전달을 따로 학습**
    - 같은 입력 `X`를 세 선형층에 통과시켜 `Q = X @ W_Q`, `K = X @ W_K`, `Value = X @ W_V`를 만듭니다. 각 Query는 **찾을 정보의 기준**, Key는 **그 기준과 비교할 특징**, Value는 **선택된 위치에서 가져올 정보**입니다.
    - `X @ X.T`라면 A와 B를 어느 방향으로 비교해도 마스크 전 점수가 같습니다. 별도의 Q·K 투영을 쓰면 `q_A · k_B`와 `q_B · k_A`가 달라질 수 있습니다. Value를 따로 투영하면 참조할 위치를 고르는 특징과 전달할 특징도 따로 학습할 수 있습니다.
- **Scaled dot-product | 토큰 쌍마다 점수 계산**
    - 헤드 하나에서 `Q @ K.T`는 `(T, D) @ (D, T) → (T, T)`입니다. 행은 읽는 Query 위치, 열은 참조할 Key 위치입니다. `X @ W`가 한 토큰 안의 feature를 섞는다면, `Q @ K.T`는 서로 다른 토큰 위치를 비교합니다.
    - 평균이 0이고 분산이 1인 독립 성분을 가정하면 내적의 분산은 `D`에 비례합니다. `sqrt(D)`로 나누면 표준편차의 크기를 제어해 softmax가 한 위치에 과도하게 집중되는 것을 완화합니다.
- **Causal mask와 문맥 벡터 | 미래 토큰의 가중치를 0으로**
    - 행 `i`에서 열 `j > i`의 점수를 `-∞`로 채운 뒤 **Key 축**에 softmax를 적용합니다. `exp(-∞) = 0`이므로, 입력이 `[A, B, C]`일 때 `B` 위치에서 예측해야 하는 `C`의 가중치는 0입니다.
    - 어텐션 가중치를 `A`라고 하면 `A @ Value`는 참조 대상의 벡터를 가중합해 `(T, D)` 문맥 벡터를 만듭니다. Dropout을 끈 노트북의 두 번째 행 `[0.432, 0.568, 0, 0, 0]`을 적용하면, 출력은 약 `0.432 × 첫 번째 Value + 0.568 × 두 번째 Value`입니다.

### 4. 헤드마다 문맥을 따로 계산하기 - 멀티헤드 어텐션

> **여러 종류의 문맥 관계를 같은 입력에서 어떻게 함께 계산할까?**

```mermaid
flowchart LR
    X["Q · K · V 각각<br/>(B, T, 128)"] --> S["head 축 분리<br/>(B, 4, T, 32)"]
    S --> A["4개 head가 각각<br/>causal attention 계산"]
    A --> J["head 결과 연결<br/>(B, T, 128)"]
    J --> O["out_proj<br/>(B, T, 128)"]
```

- **헤드 분리 | 같은 토큰 쌍을 여러 기준으로 비교**
    - Light는 Q·K·V를 각각 `(B, T, 128) → (B, T, 4, 32) → (B, 4, T, 32)`로 바꿉니다. 각 헤드가 다른 투영 성분을 사용하므로 같은 토큰 쌍에서도 다른 가중치를 학습할 수 있습니다.
    - 각 헤드의 Query와 Key는 `(T, 32)`이고 점수는 `(T, T)`입니다. PyTorch의 행렬 곱이 마지막 두 축에서 수행되므로 전체 점수 `(B, 4, T, T)`를 계산할 때 배치나 헤드를 파이썬 반복문으로 순회할 필요가 없습니다.
- **헤드 결합 | 왜 `contiguous()`가 필요한가?**
    - **Stride**는 한 축의 인덱스를 1 늘릴 때 저장소에서 건너뛰는 원소 수입니다. `[[0, 1, 2], [3, 4, 5]]`는 shape `(2, 3)`, stride `(3, 1)`입니다. 두 축을 바꾸면 논리적으로 `[[0, 3], [1, 4], [2, 5]]`가 되고 stride가 `(1, 3)`으로 바뀝니다. `transpose()`는 이때 저장소를 공유합니다.
    - 문맥 텐서 `(B, H, T, D)`를 `(B, T, H, D)`로 전치하면, 같은 토큰의 서로 다른 헤드가 메모리에서 연속해 있지 않을 수 있습니다. 코드의 `contiguous().view(B, T, H * D)`는 필요한 경우 저장 순서를 다시 배치하고 마지막 두 축을 합칩니다. `out_proj`가 결합한 feature를 섞어 다음 층으로 보냅니다.

### 5. 문맥을 섞고 각 토큰을 변환하기 - Transformer 구조

> **토큰 사이의 관계를 읽은 뒤, 각 토큰의 표현을 어떻게 바꿀까?**

```mermaid
flowchart LR
    X["블록 입력 x"] --> N1["LayerNorm"] --> A["Causal MHA"] --> D1["Dropout"] --> R1["Residual 덧셈"]
    X --> R1
    R1 --> N2["LayerNorm"] --> F["FFN + GELU"] --> D2["Dropout"] --> R2["Residual 덧셈"]
    R1 --> R2
    R2 --> Y["블록 출력"]
```

- **Pre-LayerNorm | 각 토큰의 feature만 정규화**
    - 입력이 `(B, T, C)`라면 각 위치에서 `C`개 feature의 평균 `μ`와 분산 `σ²`를 구합니다. `(x - μ) / sqrt(σ² + eps)`를 계산한 뒤 학습 가능한 scale과 shift를 적용합니다. `keepdim=True`로 남겨 둔 마지막 차원이 원래 feature 축으로 브로드캐스팅됩니다.
    - 만약 토큰 축 `T`에서 평균을 계산한다면 현재 위치의 정규화에 미래 위치의 값이 들어갑니다. 이미 정규화에서 공유한 정보는 이후 causal mask로 가릴 수 없으므로, LayerNorm의 **`dim=-1`** 이 중요합니다.
- **FFN과 GELU | 토큰 내부의 특징 변환**
    - 어텐션은 토큰 사이에서 정보를 모으고, FFN은 모든 위치에 같은 가중치를 적용해 각 토큰의 feature를 독립적으로 변환합니다. Light의 FFN은 `Linear(128, 512) → GELU → Linear(512, 128)`입니다.
    - GELU를 빼면 두 층은 편향을 포함해도 하나의 아핀 변환으로 합칠 수 있습니다. GELU는 중간의 512차원 표현을 비선형으로 바꾼 뒤 다시 128차원으로 줄일 수 있게 합니다.
- **Residual 연결 | 각 경로의 입력을 더하기**
    - 각 경로에서 `LayerNorm → 변환 → Dropout`을 계산한 뒤 진입 직전의 입력을 더합니다. 첫 번째 경로는 블록 입력 `x`를, 두 번째 경로는 **어텐션 residual 덧셈까지 마친 값**을 더합니다.
    - 스칼라 예시 `y = x + F(x)`에서 미분은 `1 + F′(x)`입니다. 벡터에서도 직접 경로는 항등 변환으로 남으므로, 역전파가 변환 경로와 입력을 그대로 연결하는 경로를 모두 이용할 수 있습니다.

### 6. 다음 토큰 예측을 반복하기 - 사전 학습과 생성

> **조립한 GPT는 어떻게 다음 토큰을 학습하고 새 문장을 생성할까?**

```mermaid
flowchart LR
    A["토큰열<br/>A · B · C · D"] --> I["입력<br/>A · B · C"]
    A --> T["정답<br/><b>B · C · D</b>"]
    I --> G["Causal GPT"] --> L["위치별 어휘 logits"]
    L --> C["교차 엔트로피"]
    T --> C
    C --> U["역전파 + AdamW<br/>가중치 갱신"]
```

- **출력층과 학습 목표 | 한 번에 여러 위치 예측**
    - Light는 블록 2개와 최종 LayerNorm을 거친 `(B, T, 128)`에 어휘 출력층을 적용해 `(B, T, 1,000)`을 만듭니다. 마지막 축은 **각 위치에서 다음에 올 토큰의 점수**입니다. 그림의 `A, B, C`를 한 번에 넣더라도 causal mask 때문에 각 위치가 정보를 읽을 수 있는 범위는 다릅니다.
- **교차 엔트로피 | 정답 토큰에 준 확률로 평가**
    - 정답 확률이 `p`이면 위치 하나의 손실은 `-ln(p)`입니다. 정답에 35%를 주면 약 `1.05`, 어휘 1,000개에 균등하게 확률을 주면 약 `6.908`입니다. 균등 분포의 손실은 초기 손실을 해석하는 기준으로 쓸 수 있습니다.
    - `calc_loss_batch`는 `(B, T, V)`와 `(B, T)`를 각각 `(B*T, V)`와 `(B*T,)`로 펴서 위치마다 점수와 정답을 대응시킵니다. `F.cross_entropy` 내부에서 log-softmax와 정답 위치의 손실 계산이 이루어집니다.
- **역전파와 가중치 갱신 | 미니배치 한 번의 순서**
    - PyTorch는 기울기를 누적하므로 이 실습의 학습 루프는 `zero_grad() → loss 계산 → backward() → gradient clipping(설정 시) → AdamW.step()` 순서로 실행합니다. `backward()`가 기울기를 계산하고 optimizer가 실제 가중치를 갱신합니다.
- **자기회귀 생성 | 예측값을 다음 입력에 붙이기**
    - 학습은 각 위치의 logits를 사용하고, 생성은 `logits[:, -1, :]`에서 다음 토큰 하나를 고릅니다. Greedy는 `argmax`를 쓰고, 실습의 별도 샘플링 함수에서는 temperature와 top-k를 설정할 수 있습니다.
    - 새 토큰을 붙인 뒤 최근 context만 다시 모델에 넣습니다. 이 구현은 생성 단계마다 그 context의 어텐션을 다시 계산합니다. 저장된 Smoke 실행에서는 `이 영화는`을 구성하는 4개 토큰에 40개를 추가했습니다.

| 입력 위치 | 어텐션으로 볼 수 있는 입력 | 다음 토큰 정답 |
| --- | --- | --- |
| A | A | B |
| B | A, B | C |
| C | A, B, C | D |

### 7. GPT로 리뷰 감성 분류하기 - 파인 튜닝

> **다음 토큰 예측으로 학습한 가중치를 감성 분류에 어떻게 재사용할까?**

```mermaid
flowchart LR
    A["리뷰 토큰 + 오른쪽 PAD<br/>(B, T)"] --> B["사전 학습한 GPT"]
    B --> C["새 분류 head<br/>(B, T, 2)"]
    C --> D["마지막 유효 토큰 위치 선택<br/>(B, 2)"]
    D --> E["긍정 · 부정 점수"]
```

- **Head 교체와 동결 | 문맥 표현을 재사용**
    - 사전 학습은 `Linear(128, 1,000)`으로 어휘 점수를 만들고, 분류는 이를 `Linear(128, 2)`로 교체해 긍정·부정 점수를 만듭니다. GPT의 나머지 순전파 구조와 사전 학습 가중치를 그대로 활용합니다.
    - `requires_grad=False`로 동결한 임베딩과 앞쪽 블록도 순전파에 참여합니다. 이 실습에서는 마지막 Transformer 블록, 최종 LayerNorm, 새 head만 갱신합니다. 새 head를 붙이고 모델을 실행 장치로 옮긴 뒤 optimizer를 만들어야 새 head의 파라미터도 학습에 들어갑니다.
- **마지막 유효 토큰 | 리뷰마다 다른 위치에서 점수 읽기**
    - Causal attention에서 마지막 유효 토큰은 리뷰의 앞부분과 자기 자신을 모두 참고할 수 있습니다. 오른쪽 PAD를 제외한 토큰 개수에서 1을 빼면 마지막 위치가 됩니다. 전부 PAD인 경우에는 `clamp(min=0)`으로 위치 0을 사용합니다.
    - `[[A, B, C], [A, PAD, PAD]]`의 마지막 유효 인덱스는 `[2, 0]`입니다. `logits[batch_indices, last, :]`의 배치 인덱스 `[0, 1]`과 마지막 인덱스가 **쌍으로** 대응하므로 `(0, 2)`, `(1, 0)`에서 각각 두 점수를 읽습니다. 결과는 `(B, T, 2) → (B, 2)`입니다.
- **분류 손실 | 리뷰 한 건당 정답 하나**
    - 사전 학습은 `(B*T, V)` logits와 위치별 다음 토큰 ID를 비교합니다. 감성 분류는 `(B, 2)` logits와 `(B,)` 감성 레이블을 비교합니다. 두 경우 모두 cross-entropy를 쓰며, 손실에 들어가는 예측 단위가 각각 토큰과 리뷰입니다.

## 📊 학습 결과

![Light 사전 학습 손실 곡선. 반복 학습 동안 학습 및 검증 손실이 함께 내려갑니다.](docs/light-pretraining-loss.png)

노트북의 Light 사전 학습 로그를 평가 step 기준으로 그렸습니다. 실선은 train loss, 점선은 validation loss입니다. 학습은 800회 갱신했고, 마지막 손실 기록은 step 700입니다.

| 확인 항목       | 저장된 노트북 결과                                |
| ----------- | ----------------------------------------- |
| 전체 테스트      | **84개 통과**, 미래 토큰이 바뀌어도 과거 출력 유지          |
| 작은 배치 반복 학습 | 200회 갱신으로 손실 **5.674 → 0.0030**           |
| Smoke 사전 학습 | 검증 손실 **5.802 → 4.434**                   |
| Light 사전 학습 | 검증 손실 **7.063 → 5.632**                   |
| NSMC 감성 분류  | 검증 정확도 Smoke **49.69%**, Light **57.19%** |

- **작은 배치 반복 학습** — 같은 배치의 손실을 낮출 수 있는지 확인해 순전파, 손실 계산, 역전파, 가중치 갱신이 연결됐는지 검증했습니다.
- **사전 학습** — Smoke와 Light에서 각각 검증 손실이 줄었습니다. 어휘와 토큰화 조건이 달라 손실은 각 실행의 시작점과 마지막 기록을 비교했습니다. Light 이어 쓰기에는 반복과 깨진 문자가 남았습니다.
- **감성 분류** — 두 정확도는 **검증 로더 앞 5배치(320개)** 에서 측정했습니다. 모델 크기와 학습량이 함께 달라 두 실험의 정확도 차이를 사전 학습 효과 하나로 해석하기는 어렵습니다. Basic은 실행 범위에서 제외했습니다.

## 🛠️ 구현 범위

| Day | 구현 대상 | 파일 | 핵심 개념 |
| ---: | --- | --- | --- |
| 2 | `get_pair_counts`, `merge_pair`, `BPETokenizer.train` 병합 루프 | `src/bpe.py` | 인접 토큰 쌍 빈도, 비중첩 병합 |
| 3 | `GPTDatasetV1.__init__` 슬라이딩 윈도 | `src/dataset.py` | 한 칸 이동한 정답 |
| 4 | `scaled_dot_product_attention` | `src/attention_practice.py` | QK 내적, 스케일링, 마스크 |
| 5 | `MultiHeadAttention.forward` | `src/attention.py` | head 분리·결합, causal mask |
| 6 | `LayerNorm.forward`, `FeedForward`의 층 구성, `TransformerBlock.forward` | `src/model.py` | Pre-LayerNorm, GELU, residual |
| 7 | `GPTModel.forward`, `generate_text_simple`, `calc_loss_batch` | `src/model.py`, `src/train.py` | 어휘 logits, next-token loss, greedy 생성 |
| 8 | `prepare_for_classification`, `last_token_logits` | `src/finetune.py` | head 교체, 마지막 유효 위치 선택 |

## ▶️ 실행 방법

### 로컬 (Windows/macOS)

프로젝트 루트에서 Python 3.12 환경을 만듭니다.

```bash
conda create -n gpt-lab python=3.12 -y
conda activate gpt-lab
python -m pip install -r requirements.txt
python download_data.py
```

1. Jupyter 또는 VS Code에서 [gpt-lab.ipynb](gpt-lab.ipynb)를 열고 `gpt-lab`을 커널로 선택합니다. Jupyter가 없다면 `python -m pip install jupyterlab`으로 설치할 수 있습니다.
2. 환경설정부터 위에서 아래로 실행합니다. 노트북은 CUDA, MPS, CPU 순으로 실행 장치를 선택합니다. PyTorch를 교체했다면 커널을 재시작합니다.
3. 전체 테스트는 노트북의 마지막 `selfcheck()` 또는 터미널의 `python tools/selfcheck.py --all`로 확인합니다. Windows에서 pytest 임시 폴더 권한 오류가 나면 노트북의 테스트 helper 셀부터 실행합니다.

### Colab

노트북을 열고 GPU 런타임을 선택한 뒤 환경설정 셀을 실행합니다. 저장소 URL을 입력하고, 공개 저장소에서는 토큰 입력란에서 Enter를 누릅니다. 원격 코드는 저장소 기본 브랜치에서 clone하므로 이 브랜치의 코드를 실행하려면 환경설정 직후 `!git switch gpt/woong`을 실행합니다.
