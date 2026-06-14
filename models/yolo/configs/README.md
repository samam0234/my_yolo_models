# YOLO Configs

이 폴더에는 `python -m models.yolo.train --cfg ...` 로 불러올 수 있는 학습 설정 파일들을 넣습니다.

## 추천 파일

- `weak_person.yaml` : 현재 trespass weak supervision 데이터셋에 맞춰진 기본 설정
  - 4K 영상 특성 반영 (imgsz 1280~1600)
  - 감시 영상에 과도하게 aggressive하지 않은 augmentation
  - person detection에 적합한 파라미터

## 사용 예

```powershell
python -m models.yolo.train --cfg models/yolo/configs/weak_person.yaml
```

CLI 옵션이 config보다 우선합니다.
```powershell
python -m models.yolo.train --cfg models/yolo/configs/weak_person.yaml --epochs 30 --batch 4
```