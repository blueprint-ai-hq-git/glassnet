#!/bin/bash
# Build the GlassNet Runner APK without gradle: aapt2 + javac + d8 + zipalign + apksigner.
# Needs an Android SDK with build-tools and a platform android.jar. No network at build time.
set -euo pipefail
SDK=${ANDROID_SDK_ROOT:-$HOME/android-sdk}
BT=$(ls -d "$SDK"/build-tools/* 2>/dev/null | sort -V | tail -1)
AJ=$(ls -d "$SDK"/platforms/android-*/android.jar 2>/dev/null | sort -V | tail -1)
[ -n "$BT" ] && [ -n "$AJ" ] || { echo "need Android SDK build-tools + platform"; exit 1; }
cd "$(dirname "$0")/android"
cp ../index.html assets/index.html
rm -rf obj dex base.apk work.apk aligned.apk GlassNet-Runner.apk
mkdir -p obj dex
"$BT/aapt2" link -o base.apk --manifest AndroidManifest.xml -I "$AJ" --min-sdk-version 21 --target-sdk-version 34
javac -source 8 -target 8 -bootclasspath "$AJ" -classpath "$AJ" -d obj src/com/glassnet/math1/MainActivity.java
"$BT/d8" --lib "$AJ" --min-api 21 --output dex obj/com/glassnet/math1/*.class
cp base.apk work.apk
(cd dex && zip -q ../work.apk classes.dex)
(cd assets && zip -q ../work.apk index.html)
"$BT/zipalign" -f -p 4 work.apk aligned.apk
if [ ! -f glassnet.keystore ]; then
  keytool -genkeypair -keystore glassnet.keystore -alias glassnet -keyalg RSA -keysize 2048 -validity 10000 \
    -storepass glassnet1 -keypass glassnet1 -dname "CN=GlassNet, O=GlassNet, C=US"
fi
"$BT/apksigner" sign --ks glassnet.keystore --ks-pass pass:glassnet1 --key-pass pass:glassnet1 \
  --out GlassNet-Runner.apk aligned.apk
"$BT/apksigner" verify GlassNet-Runner.apk && echo "BUILT: app/android/GlassNet-Runner.apk"
