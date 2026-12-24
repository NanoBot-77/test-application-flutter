import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:image/image.dart' as img;

import 'moderation_models.dart';

/// Decodes raw image bytes in a background [Isolate], applies [exifOrientation]
/// (falling back to embedded EXIF metadata when omitted), letterboxes to
/// [inputSize]x[inputSize] with gray (114) padding, normalizes RGB to `[0, 1]`,
/// and returns an NCHW `Float32List` tensor (`[1, 3, inputSize, inputSize]`).
///
/// The decoded `img.Image` and raw input bytes are not retained after the
/// isolate returns.
Future<PreprocessedTensor> preprocessImageBytesInIsolate(
  Uint8List rawBytes,
  int inputSize, {
  int? exifOrientation,
}) {
  return Isolate.run(
    () => _preprocessSync(rawBytes, inputSize, exifOrientation: exifOrientation),
  );
}

PreprocessedTensor _preprocessSync(
  Uint8List rawBytes,
  int inputSize, {
  int? exifOrientation,
}) {
  final sw = Stopwatch()..start();

  final decoded = img.decodeImage(rawBytes);
  if (decoded == null) {
    throw const FormatException('Failed to decode image bytes.');
  }

  // Apply explicit native EXIF orientation when provided; otherwise bake embedded EXIF.
  final oriented = _applyOrientation(decoded, exifOrientation);
  final origW = oriented.width;
  final origH = oriented.height;

  final scale = math.min(inputSize / origW, inputSize / origH);
  final newW = (origW * scale).round().clamp(1, inputSize);
  final newH = (origH * scale).round().clamp(1, inputSize);
  final padX = (inputSize - newW) ~/ 2;
  final padY = (inputSize - newH) ~/ 2;

  final resized = img.copyResize(
    oriented,
    width: newW,
    height: newH,
    interpolation: img.Interpolation.linear,
  );

  // Fill canvas with Ultralytics YOLOv8 letterbox gray (114/255).
  final planeSize = inputSize * inputSize;
  final tensor = Float32List(3 * planeSize);
  const padVal = 114.0 / 255.0;
  tensor.fillRange(0, tensor.length, padVal);

  final gOffset = planeSize;
  final bOffset = 2 * planeSize;
  const inv255 = 1.0 / 255.0;

  for (var y = 0; y < newH; y++) {
    final dstRow = (y + padY) * inputSize + padX;
    for (var x = 0; x < newW; x++) {
      final pixel = resized.getPixel(x, y);
      final idx = dstRow + x;
      tensor[idx] = pixel.r * inv255;
      tensor[gOffset + idx] = pixel.g * inv255;
      tensor[bOffset + idx] = pixel.b * inv255;
    }
  }

  sw.stop();
  return PreprocessedTensor(
    data: tensor,
    inputSize: inputSize,
    scale: scale,
    padX: padX,
    padY: padY,
    origWidth: origW,
    origHeight: origH,
    extractMs: sw.elapsedMilliseconds,
  );
}

img.Image _applyOrientation(img.Image image, int? exifOrientation) {
  switch (exifOrientation) {
    case 1:
      return image;
    case 2:
      return img.flipHorizontal(image);
    case 3:
      return img.copyRotate(image, angle: 180);
    case 4:
      return img.flipVertical(image);
    case 5:
      return img.flipHorizontal(img.copyRotate(image, angle: 90));
    case 6:
      return img.copyRotate(image, angle: 90);
    case 7:
      return img.flipHorizontal(img.copyRotate(image, angle: 270));
    case 8:
      return img.copyRotate(image, angle: 270);
    default:
      return img.bakeOrientation(image);
  }
}

/// Generates a small valid PNG image for quick emulator/desktop smoke testing
/// when no gallery photo is available.
Future<Uint8List> generateSyntheticTestImagePng({
  int width = 512,
  int height = 512,
}) {
  return Isolate.run(() {
    final canvas = img.Image(width: width, height: height);
    for (var y = 0; y < height; y++) {
      final t = y / height;
      final r = (40 + 140 * t).round();
      final g = (90 + 90 * (1 - t)).round();
      final b = (160 + 60 * t).round();
      for (var x = 0; x < width; x++) {
        canvas.setPixelRgb(x, y, r, g, b);
      }
    }
    img.fillCircle(
      canvas,
      x: width ~/ 2,
      y: height ~/ 2,
      radius: math.min(width, height) ~/ 5,
      color: img.ColorRgb8(240, 210, 175),
    );
    return Uint8List.fromList(img.encodePng(canvas));
  });
}
