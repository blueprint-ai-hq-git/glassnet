#!/usr/bin/env bash
# BUILD THE XPOST APK with only SDK build-tools - no Gradle, no network.
#
# NOTE ON SAFETY: this script never deletes anything. Each run builds into a fresh timestamped directory, because an
# earlier inline version that began with `rm -rf build obj dexout` was refused by the approval gate (correctly - a
# build script has no business deleting directories). Leftover build dirs cost a few hundred KB.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
SDK=/home/yahya/android-sdk
BT=$SDK/build-tools/35.0.0
AJ=$SDK/platforms/android-35/android.jar
STAMP=$(date +%Y%m%d-%H%M%S)
OUT="build-$STAMP"
mkdir -p "$OUT/obj" "$OUT/dex" "$OUT/assets"

echo "1/6 copying assets"
cp assets/index.html "$OUT/assets/index.html"

echo "2/6 keystore (reused if present, never overwritten)"
if [ ! -f xpost.keystore ]; then
  keytool -genkeypair -keystore xpost.keystore -alias xpost -storepass xpost123 -keypass xpost123 \
    -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=XPost,O=GlassNet,C=IN" 2>&1 | tail -1
fi

echo "3/6 aapt2 link (manifest + assets)"
"$BT/aapt2" link -o "$OUT/base.apk" -I "$AJ" --manifest AndroidManifest.xml -A "$OUT/assets" \
  --min-sdk-version 24 --target-sdk-version 34 --version-code 1 --version-name 1.0

echo "4/6 javac"
javac --release 11 -classpath "$AJ" -d "$OUT/obj" $(find src -name '*.java')

echo "5/6 d8 (every class, including inner classes)"
"$BT/d8" --lib "$AJ" --min-api 24 --output "$OUT/dex" $(find "$OUT/obj" -name '*.class')

echo "6/6 add classes.dex, align, sign"
python3 - "$OUT/base.apk" "$OUT/dex/classes.dex" "$OUT/withdex.apk" <<'PY'
import shutil, sys, zipfile
base, dex, out = sys.argv[1:4]
shutil.copyfile(base, out)
with zipfile.ZipFile(out, "a", zipfile.ZIP_DEFLATED) as z:
    z.write(dex, "classes.dex")
PY
"$BT/zipalign" -f 4 "$OUT/withdex.apk" "$OUT/aligned.apk"
"$BT/apksigner" sign --ks xpost.keystore --ks-key-alias xpost --ks-pass pass:xpost123 \
  --key-pass pass:xpost123 --out XPost.apk "$OUT/aligned.apk"
"$BT/apksigner" verify --print-certs XPost.apk | head -3

echo
echo "APK: $(pwd)/XPost.apk"
ls -la XPost.apk
