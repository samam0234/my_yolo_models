"""
RNN 시퀀스 모델 학습 스크립트

tracklet JSON 파일들을 읽어 BehaviorSequenceClassifier를 학습합니다.
라벨이 없는 경우 weak label(키포인트 매칭 tracklet = 침입) 규칙으로 자동 라벨링합니다.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

import torch
from torch.utils.data import DataLoader, Dataset

from models.sequence.rnn_model import BehaviorSequenceClassifier, RNNConfig
from models.tracking.tracklet_extractor import tracklet_to_feature_sequence


class TrackletDataset(Dataset):
    """tracklet JSON 목록으로부터 시퀀스 데이터셋을 구성합니다."""

    def __init__(self, tracklet_files: list[str], max_len: int = 64):
        self.samples: list[tuple[list[list[float]], int]] = []
        self.max_len = max_len

        for fp in tracklet_files:
            with open(fp, encoding="utf-8") as f:
                data = json.load(f)
            tracklets = data.get("tracklets", {})
            # tracklet이 1개뿐이면 침입자로 weak label (단순 휴리스틱)
            ids = list(tracklets.keys())
            for tid, points in tracklets.items():
                seq = tracklet_to_feature_sequence(points)
                if len(seq) < 3:
                    continue
                label = 1 if len(ids) == 1 else (0 if tid != ids[0] else 1)
                self.samples.append((seq, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        seq, label = self.samples[idx]
        length = min(len(seq), self.max_len)
        padded = seq[: self.max_len]
        while len(padded) < self.max_len:
            padded.append([0.0] * 5)
        return {
            "x": torch.tensor(padded, dtype=torch.float32),
            "length": torch.tensor(length, dtype=torch.long),
            "y": torch.tensor(label, dtype=torch.long),
        }


def train_rnn(
    tracklet_dir: str = "models/data/tracklets",
    output_path: str = "models/data/runs/rnn/behavior_classifier.pt",
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 1e-3,
    device: str = "cpu",
) -> str:
    """tracklet JSON들로 RNN을 학습하고 가중치를 저장합니다."""
    files = sorted(str(p) for p in Path(tracklet_dir).glob("*_tracklets.json"))
    if not files:
        raise FileNotFoundError(f"tracklet JSON이 없습니다: {tracklet_dir}")

    dataset = TrackletDataset(files)
    if len(dataset) == 0:
        raise ValueError("유효한 tracklet 샘플이 없습니다.")

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = BehaviorSequenceClassifier(RNNConfig())
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.CrossEntropyLoss()

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in loader:
            x = batch["x"].to(device)
            lengths = batch["length"].to(device)
            y = batch["y"].to(device)
            optimizer.zero_grad()
            logits = model(x, lengths)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg = total_loss / max(len(loader), 1)
        print(f"  epoch {epoch + 1}/{epochs}  loss={avg:.4f}")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "config": RNNConfig().__dict__}, out)
    print(f"모델 저장: {out}")
    return str(out)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="tracklet RNN 학습")
    parser.add_argument("--tracklet-dir", default="models/data/tracklets")
    parser.add_argument("--output", default="models/data/runs/rnn/behavior_classifier.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    train_rnn(args.tracklet_dir, args.output, args.epochs, device=args.device)