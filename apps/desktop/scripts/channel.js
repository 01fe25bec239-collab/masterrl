// GitHub always follows the latest stable release, even from a candidate.
// Keep electron-updater's semver, OS and rollout checks.
export function stableChannel(updater) {
  updater.allowPrerelease = false;
  updater.allowDowngrade = false;
  const supported = updater.isUpdateSupported;
  updater.isUpdateSupported = (info) =>
    /^\d+\.\d+\.\d+$/.test(info.version) && supported.call(updater, info);
}
