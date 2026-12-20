# Lazy 3.0.0

Lazy reads Linux logs one record at a time. It groups similar messages, counts
pattern matches and flags repeated signatures, unusual line lengths and changes
in the mix of events. It uses Python 3.10+ and the standard library only.

## Quick start

```bash
python3 main.py --simulate --duration 10 --rate 20
python3 main.py --file /var/log/messages --show-anomalies
python3 main.py --file messages.gz --syslog-year 2026 --json
journalctl -b -o json --no-pager | python3 main.py --stdin --output boot.json
python3 main.py --help
```

With no input flags, Lazy runs the simulator. Use an account with permission to
read the chosen source. To follow an active log, run

```bash
python3 main.py --file /var/log/messages --follow --mode lazy \
  --buffer-size 2000 --history-size 500 --events-jsonl events.jsonl \
  --output summary.json --csv anomalies.csv
```

Follow starts at the beginning of the file. Press Ctrl+C for a final report.
Lazy waits for the rest of a partial line, checks device and inode changes,
and rewinds when the file shrinks. It polls every 0.5 seconds by default.
Very fast truncate-and-refill cycles can escape detection between polls.
Use plain files for following. Gzip input is for completed logs.

## What changed in 3.0

- Log, pattern and export paths are checked before writing. This catches
  identical paths, symlink aliases and hard links. Input from a redirected
  regular file is also checked against the output files.
- Sliding entropy updates only the counts of entering and leaving signatures.
- Temporal analysis respects both the time window and the event count limit.
- Traditional syslog and journal JSON join ISO timestamps as supported inputs.
- Hybrid mode keeps full detail for alerts and compact records for other lines.
- Reports include elapsed seconds, events per second, timestamp sources and
  truncated record counts. Throughput includes input waits and live event output.

Use distinct names for every export. Existing export files are overwritten.
Shell redirection occurs before Lazy starts. Never redirect stdout to the
input log. Reports and event streams can contain sensitive log text.

## Timestamp handling

| Format | Interpretation |
| --- | --- |
| ISO 8601 | Leading timestamp, optionally bracketed. Explicit offsets are honored. Missing offsets use UTC. |
| Traditional syslog | English month, day and time such as Dec 20 04:15:03. Assumed UTC. The closest valid date in the previous, current or next year is selected. |
| Journal JSON | One object per line. The string MESSAGE is analyzed and __REALTIME_TIMESTAMP supplies epoch microseconds. |
| Fallback | Processing time when no supported timestamp can be decoded. |

Use `--syslog-year 2025` for a single-year archive. For a log spanning New
Year, forcing one year on every line can misorder events. For precise time
zones prefer journal JSON or ISO with explicit offsets. Review
`timestamp_sources` in the JSON report before drawing conclusions from timing.
Oversized JSON lines may lose their timestamp if truncation makes them invalid.

## Memory and detection settings

| Option | Default | Purpose |
| --- | ---: | --- |
| --buffer-size | 10000 | Maximum retained events and temporal samples |
| --history-size | 10000 | Maximum retained anomaly records for CSV |
| --max-line-length | 65536 | Characters retained per input record |
| --temporal-window | 3600 | Seconds used for arrival regularity and trends |
| --window-seconds | 300 | Final report window ending at the latest retained timestamp |
| --entropy-window | 500 | Signatures in the rolling entropy calculation |
| --baseline-window | 200 | Warmup samples for adaptive thresholds |
| --sensitivity | 2.5 | Line length deviation threshold |
| --repetition-window | 30 | Recent signatures checked for repetition |
| --repetition-threshold | 20 | Occurrences needed to flag a burst |

The event buffer controls the history available for window reports. If it fills,
the retained events may cover less than the requested time range. The report
includes up to 100 anomaly details in the final window. Full-run counters keep
counting after old events are evicted. A line may trigger several alerts.

`--mode lazy` keeps compact event records with 200-character previews.
`--mode hybrid` is the default and keeps full events for anomalous lines.
`--mode eager` retains full events for every line within the buffer.
All modes export full processed events up to the configured line limit.
These limits count records and characters. Actual RAM depends on message size
and the number of patterns and alerts.

Entropy is measured in bits per normalized event signature. A low value can
mean one recurring message dominates. A change in entropy is a prompt to
inspect the underlying events. Use `--no-entropy-alerts`, `--no-length-alerts`,
`--no-pattern-alerts` or `--no-repetition-alerts` to suppress individual detectors.

## Pattern rules

Adjust an existing rule with `--severity warning=low`. For custom rules,
save a JSON object such as the following in rules.json.

```json
{
  "disk_full": "no space left on device",
  "unit_failure": "failed to start"
}
```

```bash
python3 main.py --file messages.log --patterns rules.json \
  --severity disk_full=critical --severity unit_failure=high --show-anomalies
```

Custom rules replace the built-in pattern set. Matches are case-insensitive.
New names count matches until assigned a severity. Recognized levels are
low, medium, high and critical. Use trusted regular expressions.

## Reports and maintenance

- `--json` prints the final report. `--output PATH` takes precedence and saves
  JSON via a temporary file and atomic replacement.
- `--events-jsonl PATH` streams processed records. `--csv PATH` writes retained
  anomalies at shutdown. `--show-anomalies` prints alerts to stderr.
- Exit codes are 0 for success, 1 for runtime errors and 2 for invalid options
  or setup errors.

The application lives in main.py. Edit DEFAULT_PATTERNS and
DEFAULT_PATTERN_SEVERITY for built-in rules. The CLI defaults are in
build_parser. FileLogReader handles input, TimestampParser decodes records,
AdvancedLogProcessor coordinates detectors and ReportWriter formats output.

Run both test suites from the project directory.

```bash
python3 main.py --self-test
python3 -m unittest -v
```

The regression suite uses temporary files, synthetic messages and a local
follow process. It leaves system logs untouched.

GNU GPL v3. See LICENSE.
