import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:native_exif/native_exif.dart';

enum ExifInspectionStatus {
  supported('OK'),
  unsupportedPlatform('Unsupported platform'),
  noFilePath('No file path'),
  failed('Non-fatal warning');

  const ExifInspectionStatus(this.label);
  final String label;
}

class ExifSummary {
  const ExifSummary({
    required this.status,
    required this.statusMessage,
    required this.readMs,
    this.orientation,
    this.dateTimeOriginal,
    this.dateTimeOriginalRaw,
    this.make,
    this.model,
    this.software,
    this.latitude,
    this.longitude,
    this.attributeCount = 0,
  });

  final ExifInspectionStatus status;
  final String statusMessage;
  final int readMs;
  final int? orientation;
  final DateTime? dateTimeOriginal;
  final String? dateTimeOriginalRaw;
  final String? make;
  final String? model;
  final String? software;
  final double? latitude;
  final double? longitude;
  final int attributeCount;

  bool get hasGps => latitude != null && longitude != null;

  String get orientationLabel {
    switch (orientation) {
      case 1:
        return '1 (Normal)';
      case 2:
        return '2 (Flip H)';
      case 3:
        return '3 (Rotate 180°)';
      case 4:
        return '4 (Flip V)';
      case 5:
        return '5 (Transpose)';
      case 6:
        return '6 (Rotate 90° CW)';
      case 7:
        return '7 (Transverse)';
      case 8:
        return '8 (Rotate 270° CW)';
      case null:
        return 'Not present';
      default:
        return '$orientation (Unknown)';
    }
  }

  String get makeModelLabel {
    final parts = [
      if (make != null && make!.trim().isNotEmpty) make!.trim(),
      if (model != null && model!.trim().isNotEmpty) model!.trim(),
    ];
    return parts.isEmpty ? 'Not present' : parts.join(' ');
  }

  String get dateLabel {
    if (dateTimeOriginal != null) {
      return dateTimeOriginal!.toIso8601String();
    }
    if (dateTimeOriginalRaw != null && dateTimeOriginalRaw!.trim().isNotEmpty) {
      return dateTimeOriginalRaw!.trim();
    }
    return 'Not present';
  }

  String get maskedCoordinates => hasGps ? '••.••••°, ••.••••°' : 'None';

  String get exactCoordinates => hasGps
      ? '${latitude!.toStringAsFixed(5)}°, ${longitude!.toStringAsFixed(5)}°'
      : 'None';
}

/// Reads EXIF metadata via `native_exif` on the root isolate (platform channels).
///
/// Never call [readFromPath] from inside a background `Isolate.run`.
class ExifMetadataService {
  const ExifMetadataService();

  bool get isSupportedPlatform =>
      !kIsWeb && (Platform.isAndroid || Platform.isIOS);

  Future<ExifSummary> readFromPath(
    String? filePath, {
    void Function(String detail)? onClosed,
  }) async {
    final sw = Stopwatch()..start();

    if (!isSupportedPlatform) {
      sw.stop();
      final platformName = kIsWeb ? 'web' : Platform.operatingSystem;
      return ExifSummary(
        status: ExifInspectionStatus.unsupportedPlatform,
        statusMessage: 'EXIF unavailable on $platformName (Android/iOS only)',
        readMs: sw.elapsedMilliseconds,
      );
    }

    if (filePath == null || filePath.isEmpty) {
      sw.stop();
      return ExifSummary(
        status: ExifInspectionStatus.noFilePath,
        statusMessage: 'No local file path provided for EXIF inspection',
        readMs: sw.elapsedMilliseconds,
      );
    }

    Exif? exif;
    try {
      exif = await Exif.fromPath(filePath);
      final attributes = await exif.getAttributes() ?? const <String, Object>{};
      final originalDate = await exif.getOriginalDate();
      final latLong = await exif.getLatLong();

      final orientation = _parseOrientation(attributes['Orientation']);
      final make = _asNonEmptyString(attributes['Make']);
      final model = _asNonEmptyString(attributes['Model']);
      final software = _asNonEmptyString(attributes['Software']);
      final rawDate = _asNonEmptyString(attributes['DateTimeOriginal']);

      sw.stop();
      return ExifSummary(
        status: ExifInspectionStatus.supported,
        statusMessage: 'EXIF read OK (${attributes.length} attributes)',
        readMs: sw.elapsedMilliseconds,
        orientation: orientation,
        dateTimeOriginal: originalDate,
        dateTimeOriginalRaw: rawDate,
        make: make,
        model: model,
        software: software,
        latitude: latLong?.latitude,
        longitude: latLong?.longitude,
        attributeCount: attributes.length,
      );
    } catch (e) {
      sw.stop();
      return ExifSummary(
        status: ExifInspectionStatus.failed,
        statusMessage: 'EXIF read failed (non-fatal): $e',
        readMs: sw.elapsedMilliseconds,
      );
    } finally {
      if (exif != null) {
        try {
          await exif.close();
          onClosed?.call('Exif handle closed in finally');
        } catch (closeError) {
          onClosed?.call('Exif close warning: $closeError');
        }
      }
    }
  }

  static int? _parseOrientation(Object? value) {
    if (value == null) return null;
    if (value is int) return (value >= 1 && value <= 8) ? value : null;
    if (value is num) {
      final v = value.toInt();
      return (v >= 1 && v <= 8) ? v : null;
    }
    if (value is String) {
      final parsed = int.tryParse(value.trim());
      if (parsed != null && parsed >= 1 && parsed <= 8) return parsed;
    }
    return null;
  }

  static String? _asNonEmptyString(Object? value) {
    if (value == null) return null;
    final text = value.toString().trim();
    return text.isEmpty ? null : text;
  }
}
