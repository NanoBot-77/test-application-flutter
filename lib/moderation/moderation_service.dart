import 'dart:async';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';

import 'exif_metadata_service.dart';
import 'image_preprocessor.dart';
import 'moderation_models.dart';
import 'moderation_tier_resolver.dart';
import 'yolo_postprocessor.dart';

class ModerationService {
  ModerationService({
    ModerationTierResolver? tierResolver,
    OnnxRuntime? runtime,
    ExifMetadataService? exifService,
  }) : _tierResolver = tierResolver ?? ModerationTierResolver(),
       _runtime = runtime ?? OnnxRuntime(),
       _exifService = exifService ?? const ExifMetadataService();

  final ModerationTierResolver _tierResolver;
  final OnnxRuntime _runtime;
  final ExifMetadataService _exifService;

  OrtSession? _activeSession;
  ModerationTier? _activeSessionTier;
  Timer? _idleDisposeTimer;

  // Serialized queue of 1: each job awaits the previous job's completion.
  Future<void> _queueTail = Future.value();

  final List<ModerationLifecycleEvent> _events = [];
  final ValueNotifier<List<ModerationLifecycleEvent>> eventsNotifier =
      ValueNotifier<List<ModerationLifecycleEvent>>(const []);

  final ValueNotifier<ModerationTier?> loadedSessionTierNotifier =
      ValueNotifier<ModerationTier?>(null);

  List<ModerationLifecycleEvent> get events => List.unmodifiable(_events);

  double? _currentRssMb() {
    if (kIsWeb) return null;
    try {
      return ProcessInfo.currentRss / (1024 * 1024);
    } catch (_) {
      return null;
    }
  }

  double? _maxRssMb() {
    if (kIsWeb) return null;
    try {
      return ProcessInfo.maxRss / (1024 * 1024);
    } catch (_) {
      return null;
    }
  }

  void _emit(String stage, String detail) {
    final event = ModerationLifecycleEvent(
      timestamp: DateTime.now(),
      stage: stage,
      detail: detail,
      rssMb: _currentRssMb(),
    );
    _events.add(event);
    if (_events.length > 200) {
      _events.removeAt(0);
    }
    eventsNotifier.value = List.unmodifiable(_events);
  }

  void clearEvents() {
    _events.clear();
    eventsNotifier.value = const [];
  }

  Future<TierResolution> resolveTier({
    TierOverride override = TierOverride.auto,
  }) {
    return _tierResolver.resolve(override: override);
  }

  /// Runs the serialized moderation pipeline (queue of 1):
  /// 0. Read EXIF metadata on the root isolate & close handle in `finally`.
  /// 1. Extract NCHW Float32 tensor in background Isolate & drop raw bytes.
  /// 2. Lazy-load the selected `.onnx` session on demand.
  /// 3. Run inference once, parse detections, score risk & check threshold.
  /// 4. Dispose native tensors & session immediately (or after [idleTtl]).
  Future<ModerationResult> moderateImage({
    required Future<Uint8List> Function() loadImageBytes,
    String? imageFilePath,
    TierOverride tierOverride = TierOverride.auto,
    double warningThreshold = 0.50,
    double minConfidence = 0.25,
    Duration idleTtl = Duration.zero,
    bool simulateHighResFailure = false,
  }) {
    final completer = Completer<ModerationResult>();
    _queueTail = _queueTail.then((_) async {
      try {
        final result = await _runSerialized(
          loadImageBytes: loadImageBytes,
          imageFilePath: imageFilePath,
          tierOverride: tierOverride,
          warningThreshold: warningThreshold,
          minConfidence: minConfidence,
          idleTtl: idleTtl,
          simulateHighResFailure: simulateHighResFailure,
        );
        completer.complete(result);
      } catch (e, st) {
        _emit('error', e.toString());
        completer.completeError(e, st);
      }
    });
    return completer.future;
  }

  Future<ModerationResult> _runSerialized({
    required Future<Uint8List> Function() loadImageBytes,
    required String? imageFilePath,
    required TierOverride tierOverride,
    required double warningThreshold,
    required double minConfidence,
    required Duration idleTtl,
    required bool simulateHighResFailure,
  }) async {
    _cancelIdleTimer();
    final totalSw = Stopwatch()..start();
    final rssBefore = _currentRssMb();

    // ── Step 0: Read EXIF metadata on root isolate (never in background Isolate) ──
    final exifSummary = await _exifService.readFromPath(
      imageFilePath,
      onClosed: (detail) => _emit('exif_closed', detail),
    );
    _emit(
      'exif_read',
      '${exifSummary.status.label} in ${exifSummary.readMs} ms • '
          'orient=${exifSummary.orientation ?? 'none'} • '
          'attrs=${exifSummary.attributeCount} • '
          'gps=${exifSummary.hasGps ? 'present (redacted)' : 'none'} • '
          '${exifSummary.statusMessage}',
    );

    final resolution = await _tierResolver.resolve(override: tierOverride);
    final selectedTier = resolution.tier;
    String? fallbackReason;

    try {
      return await _executeTier(
        selectedTier: selectedTier,
        executedTier: selectedTier,
        tierReason: resolution.reason,
        deviceSummary: resolution.profile.summary,
        loadImageBytes: loadImageBytes,
        exifSummary: exifSummary,
        warningThreshold: warningThreshold,
        minConfidence: minConfidence,
        idleTtl: idleTtl,
        simulateFailure:
            simulateHighResFailure && selectedTier == ModerationTier.high640,
        totalSw: totalSw,
        rssBefore: rssBefore,
        fallbackReason: null,
      );
    } catch (e) {
      if (selectedTier != ModerationTier.high640) {
        rethrow;
      }

      fallbackReason = 'high640 failed: $e';
      _emit('fallback_used', 'Falling back to low320 ($fallbackReason)');
      await _closeActiveSession(reason: 'cleanup after high640 failure');

      return _executeTier(
        selectedTier: selectedTier,
        executedTier: ModerationTier.low320,
        tierReason: resolution.reason,
        deviceSummary: resolution.profile.summary,
        loadImageBytes: loadImageBytes,
        exifSummary: exifSummary,
        warningThreshold: warningThreshold,
        minConfidence: minConfidence,
        idleTtl: idleTtl,
        simulateFailure: false,
        totalSw: totalSw,
        rssBefore: rssBefore,
        fallbackReason: fallbackReason,
      );
    }
  }

  Future<ModerationResult> _executeTier({
    required ModerationTier selectedTier,
    required ModerationTier executedTier,
    required String tierReason,
    required String deviceSummary,
    required Future<Uint8List> Function() loadImageBytes,
    required ExifSummary exifSummary,
    required double warningThreshold,
    required double minConfidence,
    required Duration idleTtl,
    required bool simulateFailure,
    required Stopwatch totalSw,
    required double? rssBefore,
    required String? fallbackReason,
  }) async {
    // ── Step 1: Extract tensor first (raw image bytes dropped before load) ──
    Uint8List? rawBytes = await loadImageBytes();
    final rawByteCount = rawBytes.length;
    PreprocessedTensor? tensor;
    try {
      tensor = await preprocessImageBytesInIsolate(
        rawBytes,
        executedTier.inputSize,
        exifOrientation: exifSummary.orientation,
      );
    } finally {
      // Drop reference immediately so full-res bytes can be GC'd before ORT load.
      rawBytes = null;
    }

    final rssAfterTensor = _currentRssMb();
    _emit(
      'tensor_ready',
      '${executedTier.inputSize}x${executedTier.inputSize} NCHW '
          '(${tensor.origWidth}x${tensor.origHeight}, '
          '${(rawByteCount / 1024).toStringAsFixed(0)} KB raw dropped) '
          'in ${tensor.extractMs} ms',
    );

    OrtValue? inputValue;
    Map<String, OrtValue>? outputs;
    double? rssAfterLoad;
    double? rssAfterInference;
    var coldLoadMs = 0;
    var wasColdLoad = false;

    try {
      // ── Step 2: Lazy-load ONNX session only after tensor is ready ──
      if (simulateFailure) {
        throw StateError('Simulated high640 load/OOM failure (debug toggle).');
      }

      if (_activeSession == null || _activeSessionTier != executedTier) {
        await _closeActiveSession(reason: 'switching tier');
        final loadSw = Stopwatch()..start();
        final options = OrtSessionOptions(
          intraOpNumThreads: executedTier == ModerationTier.low320 ? 2 : 4,
          interOpNumThreads: 1,
          useArena: executedTier == ModerationTier.high640,
          providers: const [OrtProvider.CPU],
        );
        _activeSession = await _runtime.createSessionFromAsset(
          executedTier.assetPath,
          options: options,
        );
        _activeSessionTier = executedTier;
        loadedSessionTierNotifier.value = executedTier;
        loadSw.stop();
        coldLoadMs = loadSw.elapsedMilliseconds;
        wasColdLoad = true;
        rssAfterLoad = _currentRssMb();
        _emit(
          'session_loaded',
          '${executedTier.modelFileName} loaded in $coldLoadMs ms '
              '(inputs=${_activeSession!.inputNames}, '
              'outputs=${_activeSession!.outputNames})',
        );
      } else {
        rssAfterLoad = _currentRssMb();
        _emit(
          'session_loaded',
          '${executedTier.modelFileName} reused warm session (0 ms)',
        );
      }

      // ── Step 3: Run inference once & compute policy score ──
      final session = _activeSession!;
      final inputName = session.inputNames.isNotEmpty
          ? session.inputNames.first
          : 'images';

      inputValue = await OrtValue.fromList(
        tensor.data,
        [1, 3, executedTier.inputSize, executedTier.inputSize],
      );
      // Drop Dart-side Float32List reference once copied to ORT native buffer.
      final tensorExtractMs = tensor.extractMs;
      tensor = null;

      final inferSw = Stopwatch()..start();
      outputs = await session.run({inputName: inputValue});
      inferSw.stop();
      final inferenceMs = inferSw.elapsedMilliseconds;
      rssAfterInference = _currentRssMb();

      final outputName = session.outputNames.isNotEmpty
          ? session.outputNames.first
          : outputs.keys.first;
      final outputTensor = outputs[outputName] ?? outputs.values.first;
      final outputShape = List<int>.from(outputTensor.shape);
      final flatOutput = await outputTensor.asFlattenedList();

      final parsed = parseYoloV8Output(
        flatOutput: flatOutput,
        shape: outputShape,
        inputSize: executedTier.inputSize,
        minConfidence: minConfidence,
      );

      final isWarning = parsed.riskScore >= warningThreshold;
      _emit(
        'scored',
        'risk=${parsed.riskScore.toStringAsFixed(3)} '
            '(threshold=${warningThreshold.toStringAsFixed(2)}), '
            'detections=${parsed.detections.length}, '
            'shape=$outputShape, '
            'infer=$inferenceMs ms',
      );
      if (isWarning) {
        _emit(
          'warned',
          'Threshold exceeded (${parsed.riskScore.toStringAsFixed(3)} >= '
              '${warningThreshold.toStringAsFixed(2)})',
        );
      }

      // ── Step 4a: Release tensors before returning / disposing session ──
      await _disposeTensors(inputValue, outputs);
      inputValue = null;
      outputs = null;

      if (idleTtl <= Duration.zero) {
        await _closeActiveSession(reason: 'immediate dispose');
      } else {
        _scheduleIdleDispose(idleTtl);
      }

      totalSw.stop();
      return ModerationResult(
        selectedTier: selectedTier,
        executedTier: executedTier,
        modelPath: executedTier.assetPath,
        tierReason: tierReason,
        fallbackReason: fallbackReason,
        tensorExtractMs: tensorExtractMs,
        coldLoadMs: coldLoadMs,
        inferenceMs: inferenceMs,
        totalMs: totalSw.elapsedMilliseconds,
        wasColdLoad: wasColdLoad,
        outputShape: outputShape,
        detections: parsed.detections,
        riskScore: parsed.riskScore,
        threshold: warningThreshold,
        isWarning: isWarning,
        deviceSummary: deviceSummary,
        rssBeforeMb: rssBefore,
        rssAfterTensorMb: rssAfterTensor,
        rssAfterLoadMb: rssAfterLoad,
        rssAfterInferenceMb: rssAfterInference,
        rssAfterDisposeMb: _currentRssMb(),
        peakRssMb: _maxRssMb(),
        exifSummary: exifSummary,
      );
    } finally {
      await _disposeTensors(inputValue, outputs);
      if (idleTtl <= Duration.zero && _activeSession != null) {
        await _closeActiveSession(reason: 'finally block dispose');
      }
    }
  }

  Future<void> _disposeTensors(
    OrtValue? input,
    Map<String, OrtValue>? outputs,
  ) async {
    try {
      await input?.dispose();
    } catch (_) {}
    if (outputs != null) {
      for (final value in outputs.values) {
        try {
          await value.dispose();
        } catch (_) {}
      }
    }
  }

  void _cancelIdleTimer() {
    _idleDisposeTimer?.cancel();
    _idleDisposeTimer = null;
  }

  void _scheduleIdleDispose(Duration ttl) {
    _cancelIdleTimer();
    _idleDisposeTimer = Timer(ttl, () {
      _closeActiveSession(reason: 'idle TTL ${ttl.inSeconds}s expired');
    });
  }

  Future<void> disposeNow() async {
    _cancelIdleTimer();
    await _closeActiveSession(reason: 'manual Dispose Now');
  }

  Future<void> _closeActiveSession({required String reason}) async {
    final session = _activeSession;
    final tier = _activeSessionTier;
    _activeSession = null;
    _activeSessionTier = null;
    loadedSessionTierNotifier.value = null;

    if (session != null) {
      try {
        await session.close();
      } catch (_) {}
      _emit(
        'session_disposed',
        '${tier?.modelFileName ?? 'session'} closed ($reason)',
      );
    }
  }

  void dispose() {
    _cancelIdleTimer();
    unawaited(_closeActiveSession(reason: 'service disposed'));
    eventsNotifier.dispose();
    loadedSessionTierNotifier.dispose();
  }
}
