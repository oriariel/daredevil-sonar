#!/usr/bin/env bash
# Type-check the Android app's Kotlin sources WITHOUT the Android SDK, against hand-written
# API stubs (android/devcheck/stubs, real signatures of exactly the APIs the app uses).
# This catches Kotlin syntax/type errors in CI; the authoritative build is still
#   cd android && ./gradlew assembleDebug        (needs the Android SDK)
# Usage: KOTLIN_LIB=/path/to/gradle/lib scripts/check_android_kotlin.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LIB="${KOTLIN_LIB:-$(ls -d /opt/gradle-*/lib 2>/dev/null | head -1)}"
CP=$(ls "$LIB"/*.jar | tr '\n' ':')
STD=$(ls "$LIB"/kotlin-stdlib-[0-9]*.jar | head -1)
TMP=$(mktemp -d)
find "$ROOT/android/devcheck/stubs" -name '*.java' > "$TMP/srcs.txt"
javac -nowarn -d "$TMP/stubs" @"$TMP/srcs.txt"
java -cp "$CP" org.jetbrains.kotlin.cli.jvm.K2JVMCompiler $(find "$ROOT/android/app/src/main/java" -name '*.kt') \
  -d "$TMP/out" -no-reflect -no-stdlib -cp "$STD:$TMP/stubs" -jvm-target 17
echo "OK: $(find "$TMP/out" -name '*.class' | wc -l) classes compiled"
rm -rf "$TMP"
