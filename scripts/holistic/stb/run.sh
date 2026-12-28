#!/bin/bash
# Rebuild the public OpenLPT C++ CLI and run its own 100-frame synthetic case.
# Usage: bash run.sh /path/to/pyOpenLPT /path/to/new-outputs
set -euo pipefail
revision=d45cbccf7430300937df911700beafdc0eddc829
src=$(cd "${1:?pyOpenLPT checkout}" && pwd)
mkdir "${2:?new directory}"
cd "$2"
work=$PWD
mkdir source run
# The CMake target links into the source tree, so use an isolated source copy.
test "$(git -C "$src" rev-parse HEAD)" = "$revision"
git -C "$src" diff --quiet HEAD -- CMakeLists.txt cmake src inc test/inputs/test_STB
git -C "$src" archive "$revision" CMakeLists.txt cmake src inc | tar -xf - -C source
case_dir=$src/test/inputs/test_STB
if [[ $(wc -c < "$case_dir/manifest.csv") -lt 100000000 ]]; then
    echo "Fetch Git LFS data for test/inputs/test_STB first." >&2
    exit 1
fi
flags=()
if [[ "$(uname)" == Darwin ]]; then
    prefix="${HOMEBREW_PREFIX:-/opt/homebrew}"
    flags+=("-DCMAKE_CXX_FLAGS=-Xpreprocessor -fopenmp -I$prefix/opt/libomp/include -I$prefix/include"
            "-DCMAKE_EXE_LINKER_FLAGS=-L$prefix/opt/libomp/lib -lomp -L$prefix/lib -ltiff")
fi
cmake -S source -B build -DCMAKE_BUILD_TYPE=Release "${flags[@]}"
cmake --build build --target OpenLPT --config Release -j 6
cd run
ln -s "$case_dir/imgFile" imgFile
ln -s "$case_dir/camFile" camFile
cp "$case_dir/tracerConfig.txt" .
awk -v output="$work/out/" 'NR==6 {$0="6"} NR==24 {$0=output} {print}' "$case_dir/config.txt" > config.txt
OMP_THREAD_LIMIT=6 "$work/source/build/Release/OpenLPT" config.txt | tee "$work/run.log"
for file in ExitTrack LongTrackActive LongTrackInactive ShortTrackActive; do
    test -s "$work/out/ConvergeTrack/${file}_99.csv"
done
