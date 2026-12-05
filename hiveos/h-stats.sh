#!/usr/bin/env bash
# Sourced by HiveOS agent: must set $khs (total kH/s) and $stats (JSON).
. /hive/miners/custom/opalrig/h-manifest.conf

stats_raw=$(curl --connect-timeout 2 --max-time 5 --silent --noproxy '*' "http://127.0.0.1:${WEB_PORT}/")
if [[ -z $stats_raw ]] || ! jq -e . >/dev/null 2>&1 <<< "$stats_raw"; then
  echo "opalrig: API on port ${WEB_PORT} is not responding"
  khs=0
  stats="null"
else
  gpu_stats_file=${GPU_STATS_JSON:-/run/hive/gpu-stats.json}
  gpu_stats=$(cat "$gpu_stats_file" 2>/dev/null)
  [[ -z $gpu_stats ]] && gpu_stats='{}'

  khs=$(jq -r '(.hashrate // 0) / 1000' <<< "$stats_raw")
  # Per-device hashrate, PCI bus numbers, and temp/fan looked up by bus id in Hive's gpu-stats.
  stats=$(jq -c --argjson g "$gpu_stats" --arg ver "$CUSTOM_VERSION" '
    # PCI bus number -> two hex digits as used in Hive busids ("0a:00.0")
    def bushex: if . == null or . < 0 then "none"
                else "0123456789abcdef" as $h | $h[(./16|floor):(./16|floor)+1] + $h[(.%16):(.%16)+1] end;
    (($g.busids // []) | map(split(":")[0] | ascii_downcase)) as $ids
    | def gpu_val($bus; $field): ($ids | index($bus | bushex)) as $i
                                 | if $i == null then 0 else ($g[$field][$i] // 0) end;
    . as $s
    | [ .devices[] | select(.alive) ] as $d
    | {
        hs: [ $d[].hashrate ],
        hs_units: "hs",
        bus_numbers: [ $d[] | if .bus == null or .bus < 0 then null else .bus end ],
        temp: [ $d[] | gpu_val(.bus; "temp") ],
        fan:  [ $d[] | gpu_val(.bus; "fan") ],
        uptime: $s.uptime,
        ver: $ver,
        ar: [ $s.shares.accepted, $s.shares.rejected ],
        algo: $s.algorithm
      }' <<< "$stats_raw")
fi
[[ -z $khs ]] && khs=0
[[ -z $stats ]] && stats="null"
