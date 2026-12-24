import 'dart:math' as math;

import 'moderation_models.dart';

class YoloParseResult {
  const YoloParseResult({
    required this.detections,
    required this.riskScore,
  });

  final List<ModerationDetection> detections;
  final double riskScore;
}

/// Parses YOLOv8 `output0` tensor flattened values into NMS-filtered detections.
///
/// Expected shape from `320n.onnx` / `640m.onnx`:
/// - `[1, 22, 2100]` for 320x320 (4 box coords + 18 class scores)
/// - `[1, 22, 8400]` for 640x640
///
/// Also supports transposed `[1, N, C]` if a different export is ever dropped in.
YoloParseResult parseYoloV8Output({
  required List<dynamic> flatOutput,
  required List<int> shape,
  required int inputSize,
  double minConfidence = 0.25,
  double iouThreshold = 0.45,
  int maxDetections = 20,
}) {
  if (shape.length != 3) {
    throw FormatException(
      'Unexpected ONNX output shape: $shape (expected rank-3 [1, C, N]).',
    );
  }

  final dim1 = shape[1];
  final dim2 = shape[2];
  final numClasses = ModerationClassLabels.names.length;
  final expectedChannels = 4 + numClasses;

  final bool channelsFirst;
  final int channels;
  final int numAnchors;

  if (dim1 == expectedChannels || dim1 < dim2) {
    channelsFirst = true;
    channels = dim1;
    numAnchors = dim2;
  } else {
    channelsFirst = false;
    channels = dim2;
    numAnchors = dim1;
  }

  if (channels < 5) {
    throw FormatException(
      'Unexpected channel count $channels in output shape $shape.',
    );
  }

  final classCount = channels - 4;
  final candidates = <ModerationDetection>[];
  final invSize = 1.0 / inputSize;

  double readVal(int channel, int anchor) {
    final idx = channelsFirst
        ? channel * numAnchors + anchor
        : anchor * channels + channel;
    final v = flatOutput[idx];
    return v is double ? v : (v as num).toDouble();
  }

  for (var a = 0; a < numAnchors; a++) {
    var bestClass = -1;
    var bestScore = minConfidence;
    for (var c = 0; c < classCount; c++) {
      final score = readVal(4 + c, a);
      if (score > bestScore) {
        bestScore = score;
        bestClass = c;
      }
    }

    if (bestClass == -1) continue;

    final cx = readVal(0, a);
    final cy = readVal(1, a);
    final w = readVal(2, a);
    final h = readVal(3, a);

    final x1 = ((cx - w * 0.5) * invSize).clamp(0.0, 1.0);
    final y1 = ((cy - h * 0.5) * invSize).clamp(0.0, 1.0);
    final x2 = ((cx + w * 0.5) * invSize).clamp(0.0, 1.0);
    final y2 = ((cy + h * 0.5) * invSize).clamp(0.0, 1.0);

    candidates.add(
      ModerationDetection(
        classId: bestClass,
        label: ModerationClassLabels.labelFor(bestClass),
        confidence: bestScore.clamp(0.0, 1.0),
        x1: x1,
        y1: y1,
        x2: x2,
        y2: y2,
        riskWeight: ModerationClassLabels.riskWeightFor(bestClass),
      ),
    );
  }

  final kept = _classAwareNms(
    candidates,
    iouThreshold: iouThreshold,
    maxDetections: maxDetections,
  );

  var riskScore = 0.0;
  for (final d in kept) {
    if (d.weightedRisk > riskScore) {
      riskScore = d.weightedRisk;
    }
  }

  return YoloParseResult(
    detections: kept,
    riskScore: riskScore.clamp(0.0, 1.0),
  );
}

List<ModerationDetection> _classAwareNms(
  List<ModerationDetection> boxes, {
  required double iouThreshold,
  required int maxDetections,
}) {
  if (boxes.isEmpty) return const [];

  final sorted = List<ModerationDetection>.from(boxes)
    ..sort((a, b) => b.confidence.compareTo(a.confidence));

  final selected = <ModerationDetection>[];
  for (final candidate in sorted) {
    var suppressed = false;
    for (final existing in selected) {
      if (existing.classId == candidate.classId &&
          _iou(existing, candidate) > iouThreshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      selected.add(candidate);
      if (selected.length >= maxDetections) break;
    }
  }
  return selected;
}

double _iou(ModerationDetection a, ModerationDetection b) {
  final ix1 = math.max(a.x1, b.x1);
  final iy1 = math.max(a.y1, b.y1);
  final ix2 = math.min(a.x2, b.x2);
  final iy2 = math.min(a.y2, b.y2);

  final interW = math.max(0.0, ix2 - ix1);
  final interH = math.max(0.0, iy2 - iy1);
  final interArea = interW * interH;
  if (interArea <= 0) return 0.0;

  final areaA = math.max(0.0, a.x2 - a.x1) * math.max(0.0, a.y2 - a.y1);
  final areaB = math.max(0.0, b.x2 - b.x1) * math.max(0.0, b.y2 - b.y1);
  final union = areaA + areaB - interArea;
  return union <= 0 ? 0.0 : interArea / union;
}
