import 'dart:typed_data';

import 'exif_metadata_service.dart';

enum ModerationTier {
  low320(
    inputSize: 320,
    assetPath: 'assets/ai/models/img/low_res/320n.onnx',
    modelFileName: '320n.onnx',
    displayLabel: 'Low 320 (320n.onnx)',
  ),
  high640(
    inputSize: 640,
    assetPath: 'assets/ai/models/img/high_res/640m.onnx',
    modelFileName: '640m.onnx',
    displayLabel: 'High 640 (640m.onnx)',
  );

  const ModerationTier({
    required this.inputSize,
    required this.assetPath,
    required this.modelFileName,
    required this.displayLabel,
  });

  final int inputSize;
  final String assetPath;
  final String modelFileName;
  final String displayLabel;
}

enum TierOverride {
  auto('Auto'),
  forceLow320('Force 320'),
  forceHigh640('Force 640');

  const TierOverride(this.label);
  final String label;
}

/// Exact 18 NudeNet YOLOv8 labels verified from `320n.onnx` / `640m.onnx`.
class ModerationClassLabels {
  static const List<String> names = [
    'FEMALE_GENITALIA_COVERED', // 0
    'FACE_FEMALE', // 1
    'BUTTOCKS_EXPOSED', // 2
    'FEMALE_BREAST_EXPOSED', // 3
    'FEMALE_GENITALIA_EXPOSED', // 4
    'MALE_BREAST_EXPOSED', // 5
    'ANUS_EXPOSED', // 6
    'FEET_EXPOSED', // 7
    'BELLY_COVERED', // 8
    'FEET_COVERED', // 9
    'ARMPITS_COVERED', // 10
    'ARMPITS_EXPOSED', // 11
    'FACE_MALE', // 12
    'BELLY_EXPOSED', // 13
    'MALE_GENITALIA_EXPOSED', // 14
    'ANUS_COVERED', // 15
    'FEMALE_BREAST_COVERED', // 16
    'BUTTOCKS_COVERED', // 17
  ];

  /// Policy weights per class used to compute a 0..1 moderation risk score.
  static const Map<int, double> riskWeights = {
    4: 1.0, // FEMALE_GENITALIA_EXPOSED
    14: 1.0, // MALE_GENITALIA_EXPOSED
    6: 1.0, // ANUS_EXPOSED
    3: 0.95, // FEMALE_BREAST_EXPOSED
    2: 0.85, // BUTTOCKS_EXPOSED
    0: 0.35, // FEMALE_GENITALIA_COVERED
    15: 0.30, // ANUS_COVERED
    16: 0.25, // FEMALE_BREAST_COVERED
    17: 0.20, // BUTTOCKS_COVERED
    13: 0.15, // BELLY_EXPOSED
    5: 0.15, // MALE_BREAST_EXPOSED
  };

  static String labelFor(int classId) {
    if (classId >= 0 && classId < names.length) {
      return names[classId];
    }
    return 'CLASS_$classId';
  }

  static double riskWeightFor(int classId) => riskWeights[classId] ?? 0.0;
}

class ModerationDetection {
  const ModerationDetection({
    required this.classId,
    required this.label,
    required this.confidence,
    required this.x1,
    required this.y1,
    required this.x2,
    required this.y2,
    required this.riskWeight,
  });

  final int classId;
  final String label;
  final double confidence;
  final double x1;
  final double y1;
  final double x2;
  final double y2;
  final double riskWeight;

  double get weightedRisk => confidence * riskWeight;
}

class PreprocessedTensor {
  const PreprocessedTensor({
    required this.data,
    required this.inputSize,
    required this.scale,
    required this.padX,
    required this.padY,
    required this.origWidth,
    required this.origHeight,
    required this.extractMs,
  });

  final Float32List data;
  final int inputSize;
  final double scale;
  final int padX;
  final int padY;
  final int origWidth;
  final int origHeight;
  final int extractMs;
}

class ModerationLifecycleEvent {
  const ModerationLifecycleEvent({
    required this.timestamp,
    required this.stage,
    required this.detail,
    this.rssMb,
  });

  final DateTime timestamp;
  final String stage;
  final String detail;
  final double? rssMb;

  String get formattedTime {
    final h = timestamp.hour.toString().padLeft(2, '0');
    final m = timestamp.minute.toString().padLeft(2, '0');
    final s = timestamp.second.toString().padLeft(2, '0');
    final ms = timestamp.millisecond.toString().padLeft(3, '0');
    return '$h:$m:$s.$ms';
  }
}

class ModerationResult {
  const ModerationResult({
    required this.selectedTier,
    required this.executedTier,
    required this.modelPath,
    required this.tierReason,
    required this.tensorExtractMs,
    required this.coldLoadMs,
    required this.inferenceMs,
    required this.totalMs,
    required this.wasColdLoad,
    required this.outputShape,
    required this.detections,
    required this.riskScore,
    required this.threshold,
    required this.isWarning,
    required this.deviceSummary,
    this.fallbackReason,
    this.rssBeforeMb,
    this.rssAfterTensorMb,
    this.rssAfterLoadMb,
    this.rssAfterInferenceMb,
    this.rssAfterDisposeMb,
    this.peakRssMb,
    this.exifSummary,
  });

  final ModerationTier selectedTier;
  final ModerationTier executedTier;
  final String modelPath;
  final String tierReason;
  final String? fallbackReason;
  final int tensorExtractMs;
  final int coldLoadMs;
  final int inferenceMs;
  final int totalMs;
  final bool wasColdLoad;
  final List<int> outputShape;
  final List<ModerationDetection> detections;
  final double riskScore;
  final double threshold;
  final bool isWarning;
  final String deviceSummary;
  final double? rssBeforeMb;
  final double? rssAfterTensorMb;
  final double? rssAfterLoadMb;
  final double? rssAfterInferenceMb;
  final double? rssAfterDisposeMb;
  final double? peakRssMb;
  final ExifSummary? exifSummary;

  bool get usedFallback => fallbackReason != null;
}
