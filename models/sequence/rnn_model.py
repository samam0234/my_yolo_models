"""
행동 시퀀스 RNN 모델 (Phase 5)

tracklet에서 추출한 bbox 시퀀스를 입력으로 받아 침입 관련 행동 패턴을 분류합니다.
프론트엔드 단순 파이프라인에서는 선택적 보조 모듈이며, LLM 분석 전 feature 요약에 활용할 수 있습니다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None  # type: ignore
    nn = None  # type: ignore


@dataclass
class RNNConfig:
    """RNN 분류기 하이퍼파라미터"""

    input_size: int = 5          # cx, cy, w, h, conf
    hidden_size: int = 64
    num_layers: int = 2
    num_classes: int = 2         # 0=정상, 1=침입 의심 (기본 이진)
    dropout: float = 0.2
    bidirectional: bool = True


class BehaviorSequenceClassifier(nn.Module if nn else object):  # type: ignore[misc]
    """
    LSTM 기반 시퀀스 분류기.

    입력: (batch, seq_len, input_size)
    출력: (batch, num_classes) 로짓
    """

    def __init__(self, config: Optional[RNNConfig] = None):
        if nn is None:
            raise RuntimeError("torch 가 필요합니다.")
        super().__init__()
        cfg = config or RNNConfig()
        self.config = cfg

        self.lstm = nn.LSTM(
            input_size=cfg.input_size,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
            bidirectional=cfg.bidirectional,
        )
        direction = 2 if cfg.bidirectional else 1
        self.classifier = nn.Sequential(
            nn.Linear(cfg.hidden_size * direction, cfg.hidden_size),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_size, cfg.num_classes),
        )

    def forward(self, x: "torch.Tensor", lengths: Optional["torch.Tensor"] = None) -> "torch.Tensor":
        """패딩된 시퀀스 배치를 분류합니다."""
        out, _ = self.lstm(x)
        if lengths is not None:
            # 각 시퀀스의 마지막 유효 타임스텝 hidden 사용
            idx = (lengths - 1).clamp(min=0).long()
            batch_idx = torch.arange(x.size(0), device=x.device)
            last = out[batch_idx, idx]
        else:
            last = out[:, -1, :]
        return self.classifier(last)


def predict_sequence(
    model: BehaviorSequenceClassifier,
    sequence: list[list[float]],
    device: str = "cpu",
) -> dict[str, float]:
    """
    단일 tracklet 피처 시퀀스에 대한 예측 확률을 반환합니다.

    Returns:
        {"normal": p0, "trespass_suspect": p1} 형태
    """
    if torch is None:
        raise RuntimeError("torch 가 필요합니다.")

    model.eval()
    tensor = torch.tensor([sequence], dtype=torch.float32, device=device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=-1)[0].tolist()

    labels = ["normal", "trespass_suspect"]
    if len(probs) != len(labels):
        labels = [f"class_{i}" for i in range(len(probs))]
    return dict(zip(labels, [round(p, 4) for p in probs]))