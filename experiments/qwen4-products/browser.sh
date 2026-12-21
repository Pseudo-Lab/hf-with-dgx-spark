#!/bin/bash
# Playwright starts this executable with a private pipe. Keep the pipe, the
# Chrome distribution, system libraries and fonts. Nothing in HOME or the repo
# is mounted. No network (including the host loopback), no GPU, no downloads.
set -euo pipefail
sandbox=(/usr/bin/bwrap --die-with-parent --new-session --unshare-all --cap-drop ALL
  --clearenv --setenv HOME /home/viewer --setenv PATH /usr/bin:/bin
  --setenv LANG C.UTF-8 --setenv XDG_RUNTIME_DIR /tmp
  --ro-bind /opt/google/chrome /opt/google/chrome
  --ro-bind /usr/lib /usr/lib --ro-bind /usr/bin /usr/bin
  --symlink usr/lib /lib --symlink usr/bin /bin
  --ro-bind /usr/share/fonts /usr/share/fonts
  --ro-bind /usr/share/fontconfig /usr/share/fontconfig
  --ro-bind /etc/fonts /etc/fonts --ro-bind-try /etc/ld.so.cache /etc/ld.so.cache
  --ro-bind-try /usr/share/icu /usr/share/icu
  --ro-bind-try /usr/share/glib-2.0 /usr/share/glib-2.0
  --ro-bind-try /usr/share/mime /usr/share/mime
  --ro-bind-try /usr/share/zoneinfo /usr/share/zoneinfo
  --ro-bind-try /var/cache/fontconfig /var/cache/fontconfig
  --dir /home/viewer --proc /proc --dev /dev --tmpfs /dev/shm
  --size 536870912 --tmpfs /tmp --chdir /tmp)
if [ -e /usr/lib64 ];then sandbox+=(--ro-bind /usr/lib64 /lib64);fi
exec "${sandbox[@]}" /opt/google/chrome/chrome "$@"
