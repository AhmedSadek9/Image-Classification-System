# VGG16 Ensemble Handoff - Basmala

Selected model: EXP01 Baseline
Best epoch: 32
Number of classes: 104

## Files

- Validation probabilities: 2548 x 104
- Test probabilities: 3712 x 104
- Official class mapping
- Model metadata and checkpoint reference

## Integration Rules

1. Align all model predictions using image_id.
2. Verify identical true labels across models.
3. Verify identical class order from 0 to 103.
4. Use validation predictions to select ensemble weights.
5. Use test predictions only for final evaluation.
6. Do not tune model or ensemble settings on test results.

The probabilities are softmax outputs.
The NPZ files preserve the complete probability matrices.
The CSV files contain the same probabilities for easy integration.

## Model Selection

The VGG16 checkpoint was selected exclusively using
validation Macro F1 before test evaluation.