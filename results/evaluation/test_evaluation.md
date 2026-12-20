# Test Evaluation Report

Captured from `evaluate.py` using the current local checkpoint, saved class thresholds, and test split.

```text

========== TUNED THRESHOLDS ==========
Cracks: 0.14
Damaged_Asphalt: 0.33
Potholes: 0.32
Water_Filled_Potholes: 0.26
Open_Manhole: 0.11

========== LENROAD TEST EVALUATION ==========
Model: MobileNetV2
Test images: 471
Thresholds: Class-wise tuned

========== PER-CLASS RESULTS ==========

Cracks
  Threshold: 0.14
  Precision: 0.3103
  Recall:    0.7778
  F1-score:  0.4437
  Support:   81

Damaged_Asphalt
  Threshold: 0.33
  Precision: 0.5323
  Recall:    0.8594
  F1-score:  0.6574
  Support:   192

Potholes
  Threshold: 0.32
  Precision: 0.4416
  Recall:    0.6755
  F1-score:  0.5340
  Support:   151

Water_Filled_Potholes
  Threshold: 0.26
  Precision: 0.6569
  Recall:    0.7759
  F1-score:  0.7115
  Support:   116

Open_Manhole
  Threshold: 0.11
  Precision: 0.8235
  Recall:    0.7368
  F1-score:  0.7778
  Support:   19

========== OVERALL TEST RESULTS ==========
Test Loss:       0.3861

Micro Average:
Precision:       0.4833
Recall:          0.7764
F1-score:        0.5957

Macro Average:
Precision:       0.5529
Recall:          0.7651
F1-score:        0.6249

Exact Match Accuracy: 0.2399

Evaluation completed successfully!
```
