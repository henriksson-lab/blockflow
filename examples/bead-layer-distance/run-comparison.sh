#!/usr/bin/env bash
# Reprocess all images with the ROZT adapter, then compare exact retained distances.
set -euo pipefail
if [[ $# != 2 ]]; then
  echo "Usage: $0 IMAGE_ROOT NEW_PLOT_DIRECTORY" >&2
  exit 2
fi
example_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
blockflow_root=$(cd -- "$example_dir/../.." && pwd)
adapter=${BEAD_ADAPTER:-"$blockflow_root/../imaging_bjorn/crates/rozt-bead-job/target/release/rozt-bead-job"}
workflow=${BEAD_WORKFLOW:-"$blockflow_root/target/release/bead-layer-distance"}
plotter="$blockflow_root/target/release/bead-distance-violins"
root=$(realpath -- "$1")
output=$(realpath -m -- "$2")
for executable in "$adapter" "$workflow" "$plotter"; do
  [[ -x "$executable" ]] || { echo "Build the release executable first: $executable" >&2; exit 2; }
done
command -v jq >/dev/null
if [[ ! -d "$root" || -e "$output" || "$output/" == "$root/"* || "$root/" == "$output/"* ]]; then
  echo "Use an existing image root and a new output directory outside it." >&2
  exit 2
fi
mkdir -p "$output/.run/jobs"
# Freeze the actual executable so concurrent builds cannot change it mid-comparison.
cp -- "$workflow" "$output/.run/bead-layer-distance"
workflow="$output/.run/bead-layer-distance"
"$adapter" --executable-artifact "$workflow" > "$output/.run/executable.json"
find "$root" -type d -name '.*' -prune -o -type d -name '*.zarr' -print0 -prune |
  sort -z > "$output/.run/inputs.list"
[[ -s "$output/.run/inputs.list" ]] || { echo "No .zarr datasets below $root" >&2; exit 1; }
workers=${BEAD_WORKERS:-8}
memory=${BEAD_MEMORY_BYTES:-34359738368}
while IFS= read -r -d '' source; do
  relative=${source#"$root"/}
  if [[ "$source" == "$root" ]]; then relative=$(basename -- "$root"); fi
  sample=${relative%.ome.zarr}
  sample=${sample%.zarr}
  job="$output/.run/jobs/$sample"
  mkdir -p "$job"
  id="comparison-$sample"
  jq -n --arg id "$id" --arg sample "$sample" --argjson workers "$workers" --argjson memory "$memory" \
    --slurpfile artifact "$output/.run/executable.json" \
    '{schemaVersion:1,id:$id,definitionId:"analysis.bead-layer-distance",definitionVersion:2,payloadVersion:1,
      inputDataset:$sample,payload:{distanceCapUm:600,beadMinDistanceUm:6,beadKMad:12,beadMinResponse:null,
      tissueMarginUm:5,stainedEpithelium:false,maxSurfaceNodes:20000000,maxSamples:16000000},
      output:{kind:"inInputDataset"},resources:{cpusPerNode:$workers,maximumMemoryPerNode:$memory},
      implementationArtifact:$artifact[0]}' > "$job/manifest.json"
  echo "Processing $relative (replacing derived labels, tables and reports in this image)"
  ROZT_JOB_MANIFEST="$job/manifest.json" ROZT_SOURCE_DATASET_ROOT="$source" ROZT_INPUT_DATASET_ROOT="$source" \
    ROZT_BEAD_EXECUTABLE="$workflow" JOBMAN_PROGRESS_FILE="$job/progress.jsonl" \
    "$adapter" > "$job/stdout.log" 2> "$job/stderr.log" || {
      tail -n 20 "$job/stderr.log" >&2
      exit 1
    }
  cat "$source/bjorn-report/distance_summary.csv"
done < "$output/.run/inputs.list"
"$plotter" --root "$root" --out "$output/distance_violins.svg" --require-matching-provenance
