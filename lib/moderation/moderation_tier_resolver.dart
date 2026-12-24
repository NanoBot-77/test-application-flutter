import 'dart:io';

import 'package:device_info_plus/device_info_plus.dart';
import 'package:flutter/foundation.dart';

import 'moderation_models.dart';

class DeviceHardwareProfile {
  const DeviceHardwareProfile({
    required this.platform,
    required this.model,
    this.physicalRamMb,
    this.availableRamMb,
    this.isLowRamDevice = false,
    this.is64Bit = true,
    this.supportedAbis = const [],
  });

  final String platform;
  final String model;
  final int? physicalRamMb;
  final int? availableRamMb;
  final bool isLowRamDevice;
  final bool is64Bit;
  final List<String> supportedAbis;

  String get summary {
    final ramText = physicalRamMb != null
        ? '${(physicalRamMb! / 1024).toStringAsFixed(1)} GB RAM'
        : 'RAM unknown';
    final availText = availableRamMb != null
        ? ' ($availableRamMb MB free)'
        : '';
    final abiText = supportedAbis.isNotEmpty
        ? ', ABI: ${supportedAbis.first}'
        : '';
    final lowFlag = isLowRamDevice ? ', lowRamFlag' : '';
    return '$platform • $model • $ramText$availText$abiText$lowFlag';
  }
}

class TierResolution {
  const TierResolution({
    required this.tier,
    required this.reason,
    required this.profile,
  });

  final ModerationTier tier;
  final String reason;
  final DeviceHardwareProfile profile;
}

class ModerationTierResolver {
  ModerationTierResolver({DeviceInfoPlugin? deviceInfo})
    : _deviceInfo = deviceInfo ?? DeviceInfoPlugin();

  /// Devices at or below 4096 MB (4 GB) default to `low320`.
  static const int lowRamThresholdMb = 4096;

  final DeviceInfoPlugin _deviceInfo;
  DeviceHardwareProfile? _cachedProfile;

  Future<DeviceHardwareProfile> readHardwareProfile() async {
    if (_cachedProfile != null) return _cachedProfile!;

    if (kIsWeb) {
      _cachedProfile = const DeviceHardwareProfile(
        platform: 'web',
        model: 'Browser',
        isLowRamDevice: true,
      );
      return _cachedProfile!;
    }

    try {
      if (Platform.isAndroid) {
        final info = await _deviceInfo.androidInfo;
        final is64 = info.supported64BitAbis.isNotEmpty;
        _cachedProfile = DeviceHardwareProfile(
          platform: 'Android ${info.version.release}',
          model: '${info.manufacturer} ${info.model}',
          physicalRamMb: info.physicalRamSize > 0 ? info.physicalRamSize : null,
          availableRamMb: info.availableRamSize > 0
              ? info.availableRamSize
              : null,
          isLowRamDevice: info.isLowRamDevice,
          is64Bit: is64,
          supportedAbis: info.supportedAbis,
        );
      } else if (Platform.isIOS) {
        final info = await _deviceInfo.iosInfo;
        _cachedProfile = DeviceHardwareProfile(
          platform: 'iOS ${info.systemVersion}',
          model: info.modelName,
          physicalRamMb: info.physicalRamSize > 0 ? info.physicalRamSize : null,
          availableRamMb: info.availableRamSize > 0
              ? info.availableRamSize
              : null,
          is64Bit: true,
        );
      } else if (Platform.isLinux) {
        final info = await _deviceInfo.linuxInfo;
        _cachedProfile = DeviceHardwareProfile(
          platform: 'Linux',
          model: info.prettyName,
          is64Bit: true,
        );
      } else if (Platform.isMacOS) {
        final info = await _deviceInfo.macOsInfo;
        final ramMb = info.memorySize > 0
            ? (info.memorySize / (1024 * 1024)).round()
            : null;
        _cachedProfile = DeviceHardwareProfile(
          platform: 'macOS',
          model: info.modelName,
          physicalRamMb: ramMb,
          is64Bit: true,
        );
      } else if (Platform.isWindows) {
        final info = await _deviceInfo.windowsInfo;
        _cachedProfile = DeviceHardwareProfile(
          platform: 'Windows',
          model: info.productName,
          physicalRamMb: info.systemMemoryInMegabytes > 0
              ? info.systemMemoryInMegabytes
              : null,
          is64Bit: true,
        );
      } else {
        _cachedProfile = DeviceHardwareProfile(
          platform: Platform.operatingSystem,
          model: 'Unknown',
        );
      }
    } catch (_) {
      _cachedProfile = DeviceHardwareProfile(
        platform: Platform.operatingSystem,
        model: 'Unavailable',
        isLowRamDevice: true,
      );
    }
    return _cachedProfile!;
  }

  Future<TierResolution> resolve({
    TierOverride override = TierOverride.auto,
  }) async {
    final profile = await readHardwareProfile();

    if (override == TierOverride.forceLow320) {
      return TierResolution(
        tier: ModerationTier.low320,
        reason: 'Manual override (force 320)',
        profile: profile,
      );
    }
    if (override == TierOverride.forceHigh640) {
      return TierResolution(
        tier: ModerationTier.high640,
        reason: 'Manual override (force 640)',
        profile: profile,
      );
    }

    if (kIsWeb) {
      return TierResolution(
        tier: ModerationTier.low320,
        reason: 'Web target defaults to low320',
        profile: profile,
      );
    }

    if (profile.isLowRamDevice) {
      return TierResolution(
        tier: ModerationTier.low320,
        reason: 'OS reports low-RAM device',
        profile: profile,
      );
    }

    if (!profile.is64Bit) {
      return TierResolution(
        tier: ModerationTier.low320,
        reason: '32-bit ABI detected',
        profile: profile,
      );
    }

    final ramMb = profile.physicalRamMb;
    if (ramMb == null) {
      return TierResolution(
        tier: ModerationTier.low320,
        reason: 'RAM unknown — conservatively defaulting to low320',
        profile: profile,
      );
    }

    if (ramMb <= lowRamThresholdMb) {
      return TierResolution(
        tier: ModerationTier.low320,
        reason: 'Physical RAM $ramMb MB <= $lowRamThresholdMb MB',
        profile: profile,
      );
    }

    return TierResolution(
      tier: ModerationTier.high640,
      reason: 'Physical RAM $ramMb MB > $lowRamThresholdMb MB (64-bit)',
      profile: profile,
    );
  }
}
