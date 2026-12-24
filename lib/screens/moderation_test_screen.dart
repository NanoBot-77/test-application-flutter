import 'dart:async';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:image_picker/image_picker.dart';
import 'package:material_ui/material_ui.dart';
import 'package:path_provider/path_provider.dart';

import '../moderation/exif_metadata_service.dart';
import '../moderation/image_preprocessor.dart';
import '../moderation/moderation_models.dart';
import '../moderation/moderation_service.dart';
import '../moderation/moderation_tier_resolver.dart';

class ModerationTestScreen extends StatefulWidget {
  const ModerationTestScreen({super.key});

  @override
  State<ModerationTestScreen> createState() => _ModerationTestScreenState();
}

class _ModerationTestScreenState extends State<ModerationTestScreen> {
  final ModerationService _service = ModerationService();
  final ImagePicker _picker = ImagePicker();

  TierResolution? _resolution;
  TierOverride _tierOverride = TierOverride.auto;
  double _threshold = 0.50;
  bool _useIdleTtl = false;
  bool _simulateHighResFailure = false;
  bool _revealGps = false;
  bool _isRunning = false;

  Uint8List? _previewBytes;
  String? _imageLabel;
  ModerationResult? _lastResult;
  String? _lastError;

  @override
  void initState() {
    super.initState();
    unawaited(_refreshTierResolution());
  }

  @override
  void dispose() {
    _service.dispose();
    super.dispose();
  }

  Future<void> _refreshTierResolution() async {
    final resolution = await _service.resolveTier(override: _tierOverride);
    if (!mounted) return;
    setState(() {
      _resolution = resolution;
    });
  }

  Future<void> _pickAndRun(ImageSource source) async {
    if (_isRunning) return;
    try {
      final picked = await _picker.pickImage(source: source);
      if (picked == null) return;

      final preview = await picked.readAsBytes();
      if (!mounted) return;
      setState(() {
        _previewBytes = preview;
        _imageLabel = picked.name;
        _lastError = null;
      });

      await _runModeration(
        loadImageBytes: () => picked.readAsBytes(),
        imageFilePath: picked.path,
      );
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _lastError = 'Image picker error: $e';
      });
    }
  }

  Future<void> _runSyntheticTest() async {
    if (_isRunning) return;
    final bytes = await generateSyntheticTestImagePng();
    String? tempPath;
    if (!kIsWeb) {
      try {
        final dir = await getTemporaryDirectory();
        final file = File(
          '${dir.path}${Platform.pathSeparator}moderation_synthetic_test.png',
        );
        await file.writeAsBytes(bytes, flush: true);
        tempPath = file.path;
      } catch (_) {}
    }

    if (!mounted) return;
    setState(() {
      _previewBytes = bytes;
      _imageLabel = 'synthetic_512x512.png';
      _lastError = null;
    });

    await _runModeration(
      loadImageBytes: () => generateSyntheticTestImagePng(),
      imageFilePath: tempPath,
    );
  }

  Future<void> _runModeration({
    required Future<Uint8List> Function() loadImageBytes,
    String? imageFilePath,
  }) async {
    setState(() {
      _isRunning = true;
      _revealGps = false;
      _lastError = null;
    });

    try {
      final result = await _service.moderateImage(
        loadImageBytes: loadImageBytes,
        imageFilePath: imageFilePath,
        tierOverride: _tierOverride,
        warningThreshold: _threshold,
        idleTtl: _useIdleTtl ? const Duration(seconds: 10) : Duration.zero,
        simulateHighResFailure: _simulateHighResFailure,
      );

      if (!mounted) return;
      setState(() {
        _lastResult = result;
      });

      if (result.isWarning) {
        await _showWarningDialog(result);
      }
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _lastError = e.toString();
      });
    } finally {
      if (mounted) {
        setState(() {
          _isRunning = false;
        });
      }
    }
  }

  Future<void> _showWarningDialog(ModerationResult result) {
    final topLabels = result.detections
        .where((d) => d.weightedRisk > 0)
        .take(3)
        .map((d) => '${d.label} (${(d.confidence * 100).toStringAsFixed(0)}%)')
        .join('\n');

    return showDialog<void>(
      context: context,
      builder: (context) => AlertDialog(
        title: const Text('Moderation Warning'),
        content: Text(
          'Risk score ${(result.riskScore * 100).toStringAsFixed(1)}% exceeded '
          'threshold ${(result.threshold * 100).toStringAsFixed(0)}%.\n\n'
          '${topLabels.isNotEmpty ? 'Top flagged detections:\n$topLabels' : ''}',
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(context).pop(),
            child: const Text('OK'),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;

    return Scaffold(
      appBar: AppBar(
        title: const Text('ONNX Moderation Test'),
        actions: [
          ValueListenableBuilder<ModerationTier?>(
            valueListenable: _service.loadedSessionTierNotifier,
            builder: (context, activeTier, _) {
              return Padding(
                padding: const EdgeInsets.only(right: 12),
                child: Chip(
                  avatar: Icon(
                    activeTier == null
                        ? Icons.memory_outlined
                        : Icons.memory,
                    size: 16,
                  ),
                  label: Text(
                    activeTier == null ? 'Idle' : activeTier.modelFileName,
                  ),
                ),
              );
            },
          ),
        ],
      ),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          _buildDeviceTierCard(theme, colors),
          const SizedBox(height: 12),
          _buildControlsCard(theme),
          const SizedBox(height: 12),
          _buildActionsRow(),
          if (_isRunning) ...[
            const SizedBox(height: 12),
            const LinearProgressIndicator(),
          ],
          if (_lastError != null) ...[
            const SizedBox(height: 12),
            _buildErrorBanner(colors, _lastError!),
          ],
          if (_previewBytes != null) ...[
            const SizedBox(height: 12),
            _buildPreviewCard(theme),
          ],
          if (_lastResult != null) ...[
            const SizedBox(height: 12),
            _buildResultCard(theme, colors, _lastResult!),
          ],
          const SizedBox(height: 12),
          _buildLifecycleLogCard(theme, colors),
        ],
      ),
    );
  }

  Widget _buildDeviceTierCard(ThemeData theme, ColorScheme colors) {
    final res = _resolution;
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text('Device & Tier Resolver', style: theme.textTheme.titleSmall),
            const SizedBox(height: 6),
            Text(
              res?.profile.summary ?? 'Reading device capabilities...',
              style: theme.textTheme.bodySmall,
            ),
            const SizedBox(height: 8),
            Wrap(
              spacing: 8,
              runSpacing: 6,
              crossAxisAlignment: WrapCrossAlignment.center,
              children: [
                Chip(
                  backgroundColor: colors.primaryContainer,
                  label: Text(
                    'Selected: ${res?.tier.displayLabel ?? '...'}',
                    style: TextStyle(color: colors.onPrimaryContainer),
                  ),
                ),
                if (res != null)
                  Text(res.reason, style: theme.textTheme.bodySmall),
              ],
            ),
            const SizedBox(height: 10),
            SegmentedButton<TierOverride>(
              segments: [
                for (final option in TierOverride.values)
                  ButtonSegment(value: option, label: Text(option.label)),
              ],
              selected: {_tierOverride},
              onSelectionChanged: _isRunning
                  ? null
                  : (selection) {
                      setState(() {
                        _tierOverride = selection.first;
                      });
                      unawaited(_refreshTierResolution());
                    },
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildControlsCard(ThemeData theme) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Text(
                  'Warning threshold: ${(_threshold * 100).toStringAsFixed(0)}%',
                  style: theme.textTheme.bodyMedium,
                ),
                const Spacer(),
                TextButton.icon(
                  onPressed: () => _service.disposeNow(),
                  icon: const Icon(Icons.cleaning_services_outlined, size: 18),
                  label: const Text('Dispose Now'),
                ),
              ],
            ),
            Slider(
              value: _threshold,
              min: 0.10,
              max: 0.95,
              divisions: 17,
              label: '${(_threshold * 100).toStringAsFixed(0)}%',
              onChanged: (v) => setState(() => _threshold = v),
            ),
            SwitchListTile(
              dense: true,
              contentPadding: EdgeInsets.zero,
              title: const Text('Idle TTL (10s) instead of immediate dispose'),
              subtitle: const Text(
                'Off = dispose session in finally immediately after inference.',
              ),
              value: _useIdleTtl,
              onChanged: (v) => setState(() => _useIdleTtl = v),
            ),
            SwitchListTile(
              dense: true,
              contentPadding: EdgeInsets.zero,
              title: const Text('Simulate high640 failure (test fallback)'),
              subtitle: const Text(
                'Throws during 640m.onnx load to verify automatic low320 fallback.',
              ),
              value: _simulateHighResFailure,
              onChanged: (v) => setState(() => _simulateHighResFailure = v),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildActionsRow() {
    return Wrap(
      spacing: 8,
      runSpacing: 8,
      children: [
        FilledButton.icon(
          onPressed: _isRunning
              ? null
              : () => _pickAndRun(ImageSource.gallery),
          icon: const Icon(Icons.photo_library_outlined),
          label: const Text('Gallery'),
        ),
        FilledButton.tonalIcon(
          onPressed: _isRunning
              ? null
              : () => _pickAndRun(ImageSource.camera),
          icon: const Icon(Icons.camera_alt_outlined),
          label: const Text('Camera'),
        ),
        OutlinedButton.icon(
          onPressed: _isRunning ? null : _runSyntheticTest,
          icon: const Icon(Icons.auto_awesome_outlined),
          label: const Text('Synthetic Test'),
        ),
      ],
    );
  }

  Widget _buildErrorBanner(ColorScheme colors, String message) {
    return Container(
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: colors.errorContainer,
        borderRadius: BorderRadius.circular(12),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Icon(Icons.error_outline, color: colors.onErrorContainer),
          const SizedBox(width: 8),
          Expanded(
            child: Text(
              message,
              style: TextStyle(color: colors.onErrorContainer),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildPreviewCard(ThemeData theme) {
    return Card(
      clipBehavior: Clip.antiAlias,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          ConstrainedBox(
            constraints: const BoxConstraints(maxHeight: 220),
            child: Image.memory(
              _previewBytes!,
              fit: BoxFit.contain,
            ),
          ),
          if (_imageLabel != null)
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
              child: Text(
                _imageLabel!,
                style: theme.textTheme.bodySmall,
                overflow: TextOverflow.ellipsis,
              ),
            ),
        ],
      ),
    );
  }

  Widget _buildResultCard(
    ThemeData theme,
    ColorScheme colors,
    ModerationResult result,
  ) {
    final bannerColor = result.isWarning
        ? colors.errorContainer
        : colors.secondaryContainer;
    final bannerFg = result.isWarning
        ? colors.onErrorContainer
        : colors.onSecondaryContainer;

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Container(
              width: double.infinity,
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: bannerColor,
                borderRadius: BorderRadius.circular(10),
              ),
              child: Row(
                children: [
                  Icon(
                    result.isWarning
                        ? Icons.warning_amber_rounded
                        : Icons.verified_user_outlined,
                    color: bannerFg,
                  ),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Text(
                      result.isWarning
                          ? 'WARNING: Risk ${(result.riskScore * 100).toStringAsFixed(1)}% '
                              '(>= ${(result.threshold * 100).toStringAsFixed(0)}%)'
                          : 'PASS: Risk ${(result.riskScore * 100).toStringAsFixed(1)}% '
                              '(< ${(result.threshold * 100).toStringAsFixed(0)}%)',
                      style: theme.textTheme.titleSmall?.copyWith(
                        color: bannerFg,
                      ),
                    ),
                  ),
                ],
              ),
            ),
            if (result.usedFallback) ...[
              const SizedBox(height: 8),
              Container(
                width: double.infinity,
                padding: const EdgeInsets.all(10),
                decoration: BoxDecoration(
                  color: colors.tertiaryContainer,
                  borderRadius: BorderRadius.circular(8),
                ),
                child: Text(
                  'Fallback used (${result.selectedTier.modelFileName} → '
                  '${result.executedTier.modelFileName}): ${result.fallbackReason}',
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: colors.onTertiaryContainer,
                  ),
                ),
              ),
            ],
            const SizedBox(height: 12),
            Text('Model & Timings', style: theme.textTheme.titleSmall),
            const SizedBox(height: 6),
            _kvRow('Selected tier', result.selectedTier.displayLabel),
            _kvRow('Executed tier', result.executedTier.displayLabel),
            _kvRow('Model path', result.modelPath),
            _kvRow('Output shape', result.outputShape.toString()),
            _kvRow('Tensor extract (Isolate)', '${result.tensorExtractMs} ms'),
            _kvRow(
              result.wasColdLoad ? 'Cold session load' : 'Session load (warm)',
              '${result.coldLoadMs} ms',
            ),
            _kvRow('Inference', '${result.inferenceMs} ms'),
            _kvRow('Total pipeline', '${result.totalMs} ms'),
            if (result.exifSummary != null) ...[
              const Divider(height: 18),
              _buildExifSummarySection(theme, colors, result.exifSummary!),
            ],
            if (result.rssBeforeMb != null) ...[
              const Divider(height: 18),
              Text('Process RSS Diagnostics', style: theme.textTheme.titleSmall),
              const SizedBox(height: 6),
              _kvRow(
                'Before → After Tensor',
                '${_fmtMb(result.rssBeforeMb)} → ${_fmtMb(result.rssAfterTensorMb)}',
              ),
              _kvRow(
                'After Load → After Infer',
                '${_fmtMb(result.rssAfterLoadMb)} → ${_fmtMb(result.rssAfterInferenceMb)}',
              ),
              _kvRow(
                'After Dispose / Peak RSS',
                '${_fmtMb(result.rssAfterDisposeMb)} / ${_fmtMb(result.peakRssMb)}',
              ),
            ],
            const Divider(height: 18),
            Text(
              'Top Detections (${result.detections.length})',
              style: theme.textTheme.titleSmall,
            ),
            const SizedBox(height: 6),
            if (result.detections.isEmpty)
              Text(
                'No detections above minConfidence (0.25).',
                style: theme.textTheme.bodySmall,
              )
            else
              ...result.detections.take(8).map((d) {
                return Padding(
                  padding: const EdgeInsets.only(bottom: 8),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Row(
                        children: [
                          Expanded(
                            child: Text(
                              d.label,
                              style: theme.textTheme.bodySmall?.copyWith(
                                fontWeight: FontWeight.w600,
                              ),
                            ),
                          ),
                          Text(
                            '${(d.confidence * 100).toStringAsFixed(1)}% '
                            '(w=${d.riskWeight.toStringAsFixed(2)})',
                            style: theme.textTheme.bodySmall,
                          ),
                        ],
                      ),
                      const SizedBox(height: 3),
                      LinearProgressIndicator(
                        value: d.confidence,
                        color: d.riskWeight >= 0.8
                            ? colors.error
                            : d.riskWeight > 0
                                ? colors.tertiary
                                : colors.primary,
                      ),
                    ],
                  ),
                );
              }),
          ],
        ),
      ),
    );
  }

  Widget _buildExifSummarySection(
    ThemeData theme,
    ColorScheme colors,
    ExifSummary exif,
  ) {
    final isWarning = exif.status == ExifInspectionStatus.failed;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Row(
          children: [
            Text('EXIF Metadata', style: theme.textTheme.titleSmall),
            const SizedBox(width: 8),
            Chip(
              visualDensity: VisualDensity.compact,
              label: Text(
                '${exif.status.label} (${exif.readMs} ms)',
                style: const TextStyle(fontSize: 11),
              ),
              backgroundColor: isWarning
                  ? colors.errorContainer
                  : colors.surfaceContainerHighest,
            ),
          ],
        ),
        if (exif.status != ExifInspectionStatus.supported) ...[
          const SizedBox(height: 4),
          Text(
            exif.statusMessage,
            style: theme.textTheme.bodySmall?.copyWith(
              color: isWarning ? colors.error : colors.onSurfaceVariant,
            ),
          ),
        ] else ...[
          const SizedBox(height: 6),
          _kvRow('Orientation', exif.orientationLabel),
          _kvRow('DateTimeOriginal', exif.dateLabel),
          _kvRow('Make / Model', exif.makeModelLabel),
          _kvRow('Software', exif.software ?? 'Not present'),
          _kvRow('Attribute count', '${exif.attributeCount}'),
          Row(
            children: [
              const SizedBox(
                width: 156,
                child: Text(
                  'GPS coordinates',
                  style: TextStyle(fontSize: 12, fontWeight: FontWeight.w500),
                ),
              ),
              Expanded(
                child: Text(
                  exif.hasGps
                      ? (_revealGps
                          ? exif.exactCoordinates
                          : exif.maskedCoordinates)
                      : 'None',
                  style: const TextStyle(fontSize: 12, fontFamily: 'monospace'),
                ),
              ),
              if (exif.hasGps)
                TextButton.icon(
                  onPressed: () => setState(() => _revealGps = !_revealGps),
                  icon: Icon(
                    _revealGps ? Icons.visibility_off : Icons.visibility,
                    size: 16,
                  ),
                  label: Text(_revealGps ? 'Hide' : 'Reveal'),
                ),
            ],
          ),
        ],
      ],
    );
  }

  Widget _kvRow(String label, String value) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 2),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          SizedBox(
            width: 156,
            child: Text(
              label,
              style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w500),
            ),
          ),
          Expanded(
            child: Text(
              value,
              style: const TextStyle(fontSize: 12, fontFamily: 'monospace'),
            ),
          ),
        ],
      ),
    );
  }

  String _fmtMb(double? mb) =>
      mb == null ? 'n/a' : '${mb.toStringAsFixed(1)} MB';

  Widget _buildLifecycleLogCard(ThemeData theme, ColorScheme colors) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Text('Lifecycle Events', style: theme.textTheme.titleSmall),
                const Spacer(),
                TextButton(
                  onPressed: _service.clearEvents,
                  child: const Text('Clear'),
                ),
              ],
            ),
            ValueListenableBuilder<List<ModerationLifecycleEvent>>(
              valueListenable: _service.eventsNotifier,
              builder: (context, events, _) {
                if (events.isEmpty) {
                  return Text(
                    'No events yet. Pick an image or tap Synthetic Test.',
                    style: theme.textTheme.bodySmall,
                  );
                }
                final reversed = events.reversed.toList();
                return Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    for (final e in reversed.take(30))
                      Padding(
                        padding: const EdgeInsets.symmetric(vertical: 3),
                        child: Text(
                          '${e.formattedTime} [${e.stage}]'
                          '${e.rssMb != null ? ' (${e.rssMb!.toStringAsFixed(1)} MB)' : ''}'
                          ' ${e.detail}',
                          style: TextStyle(
                            fontSize: 11,
                            fontFamily: 'monospace',
                            color: e.stage == 'warned' || e.stage == 'error'
                                ? colors.error
                                : e.stage == 'fallback_used'
                                    ? colors.tertiary
                                    : e.stage == 'exif_read' ||
                                            e.stage == 'exif_closed'
                                        ? colors.primary
                                        : colors.onSurfaceVariant,
                          ),
                        ),
                      ),
                  ],
                );
              },
            ),
          ],
        ),
      ),
    );
  }
}
