#!/usr/bin/env python3

"""Lazy — streaming Linux log analysis. GPL-3.0-only."""

from __future__ import annotations

import argparse
from bisect import bisect_right
import csv
import gzip
import io
import json
import math
import os
import random
import re
import signal
import statistics
import sys
import threading
import time
import uuid
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import (
    Any,
    Deque,
    Dict,
    Generator,
    Iterable,
    Iterator,
    List,
    Optional,
    Pattern,
    Sequence,
    TextIO,
    Tuple,
)

APP_NAME = "advanced-log-processor"
APP_VERSION = "3.0.0"


class ProcessingMode(str, Enum):
    LAZY = "lazy"
    EAGER = "eager"
    HYBRID = "hybrid"


class AnomalySeverity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


SEVERITY_RANK = {
    AnomalySeverity.LOW: 1,
    AnomalySeverity.MEDIUM: 2,
    AnomalySeverity.HIGH: 3,
    AnomalySeverity.CRITICAL: 4,
}


DEFAULT_PATTERNS = {
    "critical": r"\b(?:CRITICAL|FATAL|PANIC|EMERGENCY)\b",
    "error": r"\b(?:ERROR|ERR|FAILED|FAILURE)\b",
    "warning": r"\b(?:WARNING|WARN)\b",
    "exception": r"\b(?:EXCEPTION|TRACEBACK|STACK\s+TRACE)\b",
    "timeout": r"\b(?:TIMEOUT|TIMED\s+OUT|DEADLINE\s+EXCEEDED)\b",
    "connection": r"\b(?:CONNECTION|DISCONNECT|RECONNECT|REFUSED)\b",
    "authentication": r"\b(?:AUTH|LOGIN|PASSWORD|TOKEN|DENIED)\b",
    "database": r"\b(?:DATABASE|SQL|QUERY|DEADLOCK)\b",
    "memory": r"\b(?:MEMORY|HEAP|ALLOCATION|OOM)\b",
}


DEFAULT_PATTERN_SEVERITY = {
    "critical": AnomalySeverity.CRITICAL,
    "error": AnomalySeverity.HIGH,
    "exception": AnomalySeverity.HIGH,
    "timeout": AnomalySeverity.MEDIUM,
    "warning": AnomalySeverity.MEDIUM,
    "authentication": AnomalySeverity.LOW,
}


@dataclass(slots=True)
class AnomalyReport:
    timestamp: datetime
    severity: AnomalySeverity
    anomaly_type: str
    description: str
    context: Dict[str, Any]
    correlation_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.astimezone(timezone.utc).isoformat(),
            "severity": self.severity.value,
            "anomaly_type": self.anomaly_type,
            "description": self.description,
            "context": self.context,
            "correlation_id": self.correlation_id,
        }


@dataclass(slots=True)
class WindowStatistics:
    start_index: int
    end_index: int
    duration_seconds: float
    event_counts: Dict[str, int]
    entropy: float
    sample_events: List[str]
    anomaly_flags: List[AnomalyReport]
    total_events: int = 0
    unique_signatures: int = 0
    average_line_length: float = 0.0
    first_timestamp: Optional[float] = None
    last_timestamp: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result["anomaly_flags"] = [item.to_dict() for item in self.anomaly_flags]
        return result


@dataclass(slots=True)
class LogProcessorConfig:
    correlation_window_seconds: int = 60
    event_buffer_size: int = 10000
    processing_mode: ProcessingMode = ProcessingMode.HYBRID
    entropy_window_size: int = 500
    baseline_window: int = 200
    anomaly_sensitivity: float = 2.5
    entropy_decay_factor: float = 0.95
    temporal_window_seconds: int = 3600
    max_anomaly_history: int = 10000
    baseline_alpha: float = 0.02
    baseline_minimum_std: float = 3.0
    baseline_freeze_anomalies: bool = True
    baseline_recovery_samples: int = 20
    entropy_deviation_threshold: float = 1.5
    max_line_length: int = 65536
    max_match_variants: int = 256
    correlation_group_limit: int = 2048
    max_events_per_report: int = 100
    detect_pattern_severity: bool = True
    detect_length_anomalies: bool = True
    detect_entropy_anomalies: bool = True
    detect_repetition: bool = True
    repetition_window: int = 30
    repetition_threshold: int = 20
    timezone_utc: bool = True

    def validate(self) -> None:
        positive = {
            "correlation_window_seconds": self.correlation_window_seconds,
            "event_buffer_size": self.event_buffer_size,
            "entropy_window_size": self.entropy_window_size,
            "baseline_window": self.baseline_window,
            "temporal_window_seconds": self.temporal_window_seconds,
            "max_anomaly_history": self.max_anomaly_history,
            "baseline_recovery_samples": self.baseline_recovery_samples,
            "max_line_length": self.max_line_length,
            "max_match_variants": self.max_match_variants,
            "correlation_group_limit": self.correlation_group_limit,
            "max_events_per_report": self.max_events_per_report,
            "repetition_window": self.repetition_window,
            "repetition_threshold": self.repetition_threshold,
        }
        for name, value in positive.items():
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(self.anomaly_sensitivity) or self.anomaly_sensitivity <= 0:
            raise ValueError("anomaly_sensitivity must be positive and finite")
        if not 0 < self.entropy_decay_factor < 1:
            raise ValueError("entropy_decay_factor must be between 0 and 1")
        if not 0 < self.baseline_alpha <= 1:
            raise ValueError("baseline_alpha must be between 0 and 1")
        if self.baseline_minimum_std <= 0 or not math.isfinite(self.baseline_minimum_std):
            raise ValueError("baseline_minimum_std must be positive and finite")
        if self.entropy_deviation_threshold <= 0 or not math.isfinite(
            self.entropy_deviation_threshold
        ):
            raise ValueError("entropy_deviation_threshold must be positive and finite")
        if not isinstance(self.processing_mode, ProcessingMode):
            self.processing_mode = ProcessingMode(self.processing_mode)


class SlidingWindowEntropy:
    def __init__(self, window_size: int = 1000):
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        self.window_size = window_size
        self._lock = threading.RLock()
        self._buffer: Deque[str] = deque()
        self._counter: Counter[str] = Counter()
        self._current_entropy = 0.0
        self._weighted_sum = 0.0

    @staticmethod
    def entropy_of(values: Iterable[str]) -> float:
        counts = Counter(values)
        total = sum(counts.values())
        if total <= 1:
            return 0.0
        return -sum((count / total) * math.log2(count / total) for count in counts.values())

    @staticmethod
    def _weight(count: int) -> float:
        return count * math.log2(count) if count > 1 else 0.0

    def _change_count(self, value: str, delta: int) -> None:
        old = self._counter[value]
        new = old + delta
        self._weighted_sum += self._weight(new) - self._weight(old)
        if new:
            self._counter[value] = new
        else:
            del self._counter[value]

    def update(self, value: str) -> None:
        """H = log2(N) - sum(count * log2(count)) / N."""
        with self._lock:
            if len(self._buffer) == self.window_size:
                self._change_count(self._buffer.popleft(), -1)
            self._buffer.append(value)
            self._change_count(value, 1)
            size = len(self._buffer)
            if len(self._counter) == 1:
                self._weighted_sum = self._weight(size)
                self._current_entropy = 0.0
            else:
                self._current_entropy = max(0.0, math.log2(size) - self._weighted_sum / size)

    @property
    def entropy(self) -> float:
        with self._lock:
            return self._current_entropy

    @property
    def unique_values(self) -> int:
        with self._lock:
            return len(self._counter)

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._buffer)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "entropy": self._current_entropy,
                "unique_values": len(self._counter),
                "count": len(self._buffer),
                "window_size": self.window_size,
                "most_common": self._counter.most_common(10),
            }

    def reset(self) -> None:
        with self._lock:
            self._buffer.clear()
            self._counter.clear()
            self._weighted_sum = 0.0
            self._current_entropy = 0.0


class ExponentialSmoothingEntropy:
    def __init__(self, decay_factor: float = 0.95):
        if not 0 < decay_factor < 1:
            raise ValueError("decay_factor must be between 0 and 1")
        self.decay_factor = decay_factor
        self._lock = threading.RLock()
        self._current_entropy = 0.0
        self._initialized = False

    def update(self, raw_entropy: float) -> None:
        if not math.isfinite(raw_entropy):
            return
        with self._lock:
            if not self._initialized:
                self._current_entropy = raw_entropy
                self._initialized = True
            else:
                alpha = 1.0 - self.decay_factor
                self._current_entropy += alpha * (raw_entropy - self._current_entropy)

    @property
    def entropy(self) -> float:
        with self._lock:
            return self._current_entropy

    def reset(self) -> None:
        with self._lock:
            self._current_entropy = 0.0
            self._initialized = False


class PatternDetector:
    def __init__(self, max_match_variants: int = 256):
        if max_match_variants <= 0:
            raise ValueError("max_match_variants must be positive")
        self._lock = threading.RLock()
        self._patterns: Dict[str, Pattern[str]] = {}
        self._pattern_stats: Dict[str, Counter[str]] = {}
        self._pattern_totals: Counter[str] = Counter()
        self.max_match_variants = max_match_variants

    def register_pattern(self, name: str, pattern: str, flags: int = re.IGNORECASE) -> None:
        if not name or not isinstance(name, str):
            raise ValueError("pattern name must be nonempty")
        compiled = re.compile(pattern, flags)
        with self._lock:
            self._patterns[name] = compiled
            self._pattern_stats[name] = Counter()
            self._pattern_totals[name] = 0

    def scan_line(self, line: str) -> Dict[str, bool]:
        with self._lock:
            results: Dict[str, bool] = {}
            for name, pattern in self._patterns.items():
                match = pattern.search(line)
                matched = match is not None
                results[name] = matched
                if matched and match is not None:
                    self._pattern_totals[name] += 1
                    key = match.group(0)[:128]
                    counter = self._pattern_stats[name]
                    if key in counter or len(counter) < self.max_match_variants:
                        counter[key] += 1
                    else:
                        counter["<other>"] += 1
            return results

    def get_frequent_matches(self, pattern_name: str, limit: int = 10) -> List[Tuple[str, int]]:
        with self._lock:
            return self._pattern_stats.get(pattern_name, Counter()).most_common(max(0, limit))

    def get_pattern_statistics(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return {
                name: {
                    "total_matches": self._pattern_totals[name],
                    "unique_matches": len(counter),
                    "most_common": counter.most_common(5),
                    "diversity_ratio": (
                        len(counter) / self._pattern_totals[name]
                        if self._pattern_totals[name]
                        else 0.0
                    ),
                }
                for name, counter in self._pattern_stats.items()
            }

    def reset(self) -> None:
        with self._lock:
            for counter in self._pattern_stats.values():
                counter.clear()
            self._pattern_totals.clear()

    def clear_patterns(self) -> None:
        with self._lock:
            self._patterns.clear()
            self._pattern_stats.clear()
            self._pattern_totals.clear()


class AdaptiveThresholdMonitor:
    def __init__(
        self,
        baseline_window: int = 100,
        sensitivity: float = 2.0,
        alpha: float = 0.02,
        minimum_std: float = 3.0,
        recovery_samples: int = 20,
    ):
        if baseline_window <= 0 or sensitivity <= 0 or not 0 < alpha <= 1:
            raise ValueError("invalid baseline parameters")
        if minimum_std <= 0 or recovery_samples <= 0:
            raise ValueError("invalid recovery parameters")
        self.baseline_window = baseline_window
        self.sensitivity = sensitivity
        self.alpha = alpha
        self.minimum_std = minimum_std
        self.recovery_samples = recovery_samples
        self._lock = threading.RLock()
        self._values: Deque[float] = deque(maxlen=baseline_window)
        self._baseline_mean = 0.0
        self._baseline_variance = 0.0
        self._baseline_std = 0.0
        self._is_calibrated = False
        self._consecutive_anomalies = 0
        self._total_updates = 0

    def test_anomaly(self, value: float) -> Tuple[bool, float]:
        with self._lock:
            if not self._is_calibrated or not math.isfinite(value):
                return False, 0.0
            denominator = max(self._baseline_std, self.minimum_std)
            score = abs(value - self._baseline_mean) / denominator
            return score > self.sensitivity, score

    def update_baseline(self, value: float, anomaly: bool = False, freeze: bool = True) -> None:
        if not math.isfinite(value):
            return
        with self._lock:
            self._total_updates += 1
            if not self._is_calibrated:
                self._values.append(value)
                if len(self._values) >= self.baseline_window:
                    self._calibrate()
                return
            if anomaly:
                self._consecutive_anomalies += 1
            else:
                self._consecutive_anomalies = 0
            if anomaly and freeze and self._consecutive_anomalies < self.recovery_samples:
                return
            self._values.append(value)
            self._update_baseline_ewma(value)

    def _calibrate(self) -> None:
        values = list(self._values)
        self._baseline_mean = statistics.fmean(values)
        self._baseline_variance = statistics.pvariance(values)
        self._baseline_std = math.sqrt(self._baseline_variance)
        self._is_calibrated = True

    def _update_baseline_ewma(self, value: float) -> None:
        delta = value - self._baseline_mean
        self._baseline_mean += self.alpha * delta
        self._baseline_variance = max(
            0.0,
            (1.0 - self.alpha) * (self._baseline_variance + self.alpha * delta * delta),
        )
        self._baseline_std = math.sqrt(self._baseline_variance)

    @property
    def baseline(self) -> Tuple[float, float]:
        with self._lock:
            return self._baseline_mean, self._baseline_std

    @property
    def calibrated(self) -> bool:
        with self._lock:
            return self._is_calibrated

    @property
    def warmup_progress(self) -> float:
        with self._lock:
            return min(1.0, len(self._values) / self.baseline_window)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "mean": self._baseline_mean,
                "std": self._baseline_std,
                "calibrated": self._is_calibrated,
                "warmup_progress": self.warmup_progress,
                "consecutive_anomalies": self._consecutive_anomalies,
                "total_updates": self._total_updates,
            }

    def reset(self) -> None:
        with self._lock:
            self._values.clear()
            self._baseline_mean = 0.0
            self._baseline_variance = 0.0
            self._baseline_std = 0.0
            self._is_calibrated = False
            self._consecutive_anomalies = 0
            self._total_updates = 0


class TemporalPatternAnalyzer:
    def __init__(self, time_window_seconds: int = 3600, capacity: int = 10000):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        if time_window_seconds <= 0:
            raise ValueError("time_window_seconds must be positive")
        self.time_window = time_window_seconds
        self._lock = threading.RLock()
        self._timestamps: Deque[float] = deque()
        self._values: Deque[float] = deque()

    def record(self, timestamp: float, value: float) -> None:
        if not math.isfinite(timestamp) or not math.isfinite(value):
            raise ValueError("timestamp and value must be finite")
        with self._lock:
            if self._timestamps and timestamp < self._timestamps[-1]:
                # Late arrivals are uncommon. Insert only the new pair.
                position = bisect_right(self._timestamps, timestamp)
                self._timestamps.insert(position, timestamp)
                self._values.insert(position, value)
            else:
                self._timestamps.append(timestamp)
                self._values.append(value)
            newest = self._timestamps[-1]
            cutoff = newest - self.time_window
            while len(self._timestamps) > self.capacity or self._timestamps[0] < cutoff:
                self._timestamps.popleft()
                self._values.popleft()

    @property
    def sample_count(self) -> int:
        with self._lock:
            return len(self._timestamps)

    def detect_arrival_regularity(self, min_occurrences: int = 3) -> Dict[str, Any]:
        with self._lock:
            timestamps = list(self._timestamps)
        if len(timestamps) < max(3, min_occurrences):
            return {"regular": False, "reason": "insufficient data"}
        intervals = [right - left for left, right in zip(timestamps, timestamps[1:])]
        positive = [value for value in intervals if value > 0]
        if len(positive) < 2:
            return {"regular": False, "reason": "insufficient positive intervals"}
        mean = statistics.fmean(positive)
        deviation = statistics.pstdev(positive)
        cv = deviation / mean if mean > 0 else float("inf")
        regularity = max(0.0, 1.0 - min(1.0, cv))
        return {
            "regular": regularity > 0.7 and len(positive) >= min_occurrences - 1,
            "average_interval": mean,
            "regularity_score": regularity,
            "observed_intervals": len(positive),
            "interval_std_dev": deviation,
            "coefficient_of_variation": cv,
            "simultaneous_arrivals": len(intervals) - len(positive),
        }

    def get_trend(self) -> Dict[str, Any]:
        with self._lock:
            timestamps = list(self._timestamps)
            values = list(self._values)
        if len(values) < 2:
            return {"trend_detected": False}
        origin = timestamps[0]
        x = [stamp - origin for stamp in timestamps]
        x_mean = statistics.fmean(x)
        y_mean = statistics.fmean(values)
        denominator = sum((value - x_mean) ** 2 for value in x)
        if denominator <= 0:
            return {"trend_detected": False, "reason": "no elapsed time"}
        slope = sum((a - x_mean) * (b - y_mean) for a, b in zip(x, values)) / denominator
        intercept = y_mean - slope * x_mean
        residuals = [value - (slope * elapsed + intercept) for elapsed, value in zip(x, values)]
        rmse = math.sqrt(statistics.fmean(value * value for value in residuals))
        return {
            "trend_detected": True,
            "slope_per_second": slope,
            "intercept": intercept,
            "rmse": rmse,
            "direction": "increasing" if slope > 0 else "decreasing" if slope < 0 else "stable",
            "strength": abs(slope) / (abs(slope) + rmse) if slope or rmse else 0.0,
            "samples": len(values),
        }

    def reset(self) -> None:
        with self._lock:
            self._timestamps.clear()
            self._values.clear()


class EventCorrelator:
    def __init__(self, window_seconds: int, group_limit: int):
        self.window_seconds = window_seconds
        self.group_limit = group_limit
        self._lock = threading.RLock()
        self._groups: Dict[str, Dict[str, Any]] = {}

    def correlate(self, key: str, timestamp: float) -> str:
        with self._lock:
            self._expire(timestamp)
            existing = self._groups.get(key)
            if (
                existing is not None
                and abs(timestamp - existing["last_seen"]) <= self.window_seconds
            ):
                existing["last_seen"] = max(existing["last_seen"], timestamp)
                existing["count"] += 1
                return str(existing["correlation_id"])
            if len(self._groups) >= self.group_limit:
                oldest = min(self._groups, key=lambda name: self._groups[name]["last_seen"])
                del self._groups[oldest]
            correlation_id = str(uuid.uuid4())
            self._groups[key] = {
                "correlation_id": correlation_id,
                "first_seen": timestamp,
                "last_seen": timestamp,
                "count": 1,
            }
            return correlation_id

    def _expire(self, timestamp: float) -> None:
        expired = [
            key
            for key, group in self._groups.items()
            if timestamp - group["last_seen"] > self.window_seconds
        ]
        for key in expired:
            del self._groups[key]

    def snapshot(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return {key: dict(value) for key, value in self._groups.items()}

    def reset(self) -> None:
        with self._lock:
            self._groups.clear()


class RepetitionDetector:
    def __init__(self, window_size: int, threshold: int):
        self.window_size = window_size
        self.threshold = threshold
        self._lock = threading.RLock()
        self._recent: Deque[str] = deque()
        self._counts: Counter[str] = Counter()

    def update(self, signature: str) -> Tuple[bool, int]:
        with self._lock:
            if len(self._recent) >= self.window_size:
                old = self._recent.popleft()
                self._counts[old] -= 1
                if self._counts[old] <= 0:
                    del self._counts[old]
            self._recent.append(signature)
            self._counts[signature] += 1
            count = self._counts[signature]
            return count >= self.threshold and count == self.threshold, count

    def reset(self) -> None:
        with self._lock:
            self._recent.clear()
            self._counts.clear()


class SignatureNormalizer:
    _uuid = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
    _ipv4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
    _hex = re.compile(r"\b0x[0-9a-f]+\b", re.I)
    _numbers = re.compile(r"\b\d+(?:\.\d+)?\b")
    _spaces = re.compile(r"\s+")
    _prefix = re.compile(r"^\s*(?:\[[^\]]{1,64}\]\s*)+")

    @classmethod
    def normalize(cls, line: str, patterns: Dict[str, bool]) -> str:
        matched = sorted(name for name, value in patterns.items() if value)
        cleaned = cls._prefix.sub("", line.strip())
        cleaned = cls._uuid.sub("<uuid>", cleaned)
        cleaned = cls._ipv4.sub("<ip>", cleaned)
        cleaned = cls._hex.sub("<hex>", cleaned)
        cleaned = cls._numbers.sub("<num>", cleaned)
        cleaned = cls._spaces.sub(" ", cleaned).lower()[:160]
        return "|".join(matched) + ":" + cleaned


class AdvancedLogProcessor:
    DEFAULT_PATTERNS = DEFAULT_PATTERNS

    def __init__(
        self,
        config: Optional[LogProcessorConfig] = None,
        patterns: Optional[Dict[str, str]] = None,
        severities: Optional[Dict[str, AnomalySeverity]] = None,
    ):
        self.config = config or LogProcessorConfig()
        self.config.validate()
        self._lock = threading.RLock()
        self._pattern_detector = PatternDetector(self.config.max_match_variants)
        self._event_distribution_entropy = SlidingWindowEntropy(self.config.entropy_window_size)
        self._smoothed_entropy = ExponentialSmoothingEntropy(self.config.entropy_decay_factor)
        self._threshold_monitor = AdaptiveThresholdMonitor(
            baseline_window=self.config.baseline_window,
            sensitivity=self.config.anomaly_sensitivity,
            alpha=self.config.baseline_alpha,
            minimum_std=self.config.baseline_minimum_std,
            recovery_samples=self.config.baseline_recovery_samples,
        )
        self._entropy_monitor = AdaptiveThresholdMonitor(
            baseline_window=self.config.baseline_window,
            sensitivity=self.config.entropy_deviation_threshold,
            alpha=self.config.baseline_alpha,
            minimum_std=0.1,
            recovery_samples=self.config.baseline_recovery_samples,
        )
        self._temporal_analyzer = TemporalPatternAnalyzer(
            self.config.temporal_window_seconds, self.config.event_buffer_size
        )
        self._event_buffer: Deque[Dict[str, Any]] = deque(maxlen=self.config.event_buffer_size)
        self._anomaly_history: Deque[AnomalyReport] = deque(maxlen=self.config.max_anomaly_history)
        self._correlator = EventCorrelator(
            self.config.correlation_window_seconds,
            self.config.correlation_group_limit,
        )
        self._repetition_detector = RepetitionDetector(
            self.config.repetition_window,
            self.config.repetition_threshold,
        )
        self._total_processed = 0
        self._total_anomalies = 0
        self._anomaly_types: Counter[str] = Counter()
        self._first_timestamp: Optional[float] = None
        self._last_timestamp: Optional[float] = None
        self._last_event: Optional[Dict[str, Any]] = None
        selected_patterns = DEFAULT_PATTERNS if patterns is None else patterns
        self.severities = DEFAULT_PATTERN_SEVERITY.copy()
        if severities:
            for name, level in severities.items():
                if name not in selected_patterns:
                    raise ValueError(f"Unknown pattern: {name}")
                self.severities[name] = AnomalySeverity(level)
        for name, pattern in selected_patterns.items():
            self._pattern_detector.register_pattern(name, pattern)

    def _extract_event_signature(self, line: str, pattern_matches: Dict[str, bool]) -> str:
        if not line.strip():
            return "type:empty_line"
        return SignatureNormalizer.normalize(line, pattern_matches)

    @staticmethod
    def _severity_from_score(score: float) -> AnomalySeverity:
        if score >= 6:
            return AnomalySeverity.CRITICAL
        if score >= 4.5:
            return AnomalySeverity.HIGH
        if score >= 3:
            return AnomalySeverity.MEDIUM
        return AnomalySeverity.LOW

    def _create_anomaly(
        self,
        timestamp: float,
        anomaly_type: str,
        severity: AnomalySeverity,
        description: str,
        line: str,
        signature: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> AnomalyReport:
        correlation_id = self._correlator.correlate(f"{anomaly_type}:{signature}", timestamp)
        context: Dict[str, Any] = {
            "line_preview": line[:200],
            "signature": signature,
        }
        if extra:
            context.update(extra)
        return AnomalyReport(
            timestamp=datetime.fromtimestamp(timestamp, tz=timezone.utc),
            severity=severity,
            anomaly_type=anomaly_type,
            description=description,
            context=context,
            correlation_id=correlation_id,
        )

    def process_line(self, line: str, timestamp: Optional[float] = None) -> Dict[str, Any]:
        if not isinstance(line, str):
            raise TypeError("line must be a string")
        if timestamp is None:
            timestamp = time.time()
        timestamp = float(timestamp)
        if not math.isfinite(timestamp):
            raise ValueError("timestamp must be finite")
        line = line.rstrip("\r\n")
        truncated = len(line) > self.config.max_line_length
        if truncated:
            line = line[: self.config.max_line_length]
        with self._lock:
            length = len(line)
            matches = self._pattern_detector.scan_line(line)
            signature = self._extract_event_signature(line, matches)
            previous_entropy = self._event_distribution_entropy.entropy
            self._event_distribution_entropy.update(signature)
            raw_entropy = self._event_distribution_entropy.entropy
            self._smoothed_entropy.update(raw_entropy)
            self._temporal_analyzer.record(timestamp, length)
            length_anomaly, length_score = self._threshold_monitor.test_anomaly(length)
            entropy_anomaly, entropy_score = self._entropy_monitor.test_anomaly(raw_entropy)
            repeated, repeat_count = self._repetition_detector.update(signature)
            anomalies: List[AnomalyReport] = []
            if self.config.detect_length_anomalies and length_anomaly:
                anomalies.append(
                    self._create_anomaly(
                        timestamp,
                        "length_anomaly",
                        self._severity_from_score(length_score),
                        f"Log line length deviated from baseline (score {length_score:.2f})",
                        line,
                        signature,
                        {"line_length": length, "z_score": length_score},
                    )
                )
            if self.config.detect_entropy_anomalies and entropy_anomaly:
                anomalies.append(
                    self._create_anomaly(
                        timestamp,
                        "entropy_anomaly",
                        self._severity_from_score(entropy_score),
                        f"Event signature entropy changed (score {entropy_score:.2f})",
                        line,
                        signature,
                        {
                            "entropy": raw_entropy,
                            "previous_entropy": previous_entropy,
                            "z_score": entropy_score,
                        },
                    )
                )
            if self.config.detect_repetition and repeated:
                anomalies.append(
                    self._create_anomaly(
                        timestamp,
                        "repetition_burst",
                        AnomalySeverity.MEDIUM,
                        f"Repeated signature occurred {repeat_count} times in the recent window",
                        line,
                        signature,
                        {"repeat_count": repeat_count},
                    )
                )
            if self.config.detect_pattern_severity:
                for name, matched in matches.items():
                    severity = self.severities.get(name)
                    if matched and severity is not None:
                        anomalies.append(
                            self._create_anomaly(
                                timestamp,
                                "pattern_" + name,
                                severity,
                                f"Matched {name} pattern",
                                line,
                                signature,
                                {"pattern": name},
                            )
                        )
            self._threshold_monitor.update_baseline(
                length,
                anomaly=length_anomaly,
                freeze=self.config.baseline_freeze_anomalies,
            )
            self._entropy_monitor.update_baseline(
                raw_entropy,
                anomaly=entropy_anomaly,
                freeze=self.config.baseline_freeze_anomalies,
            )
            self._total_processed += 1
            self._first_timestamp = (
                timestamp
                if self._first_timestamp is None
                else min(self._first_timestamp, timestamp)
            )
            self._last_timestamp = (
                timestamp if self._last_timestamp is None else max(self._last_timestamp, timestamp)
            )
            for report in anomalies:
                self._anomaly_history.append(report)
                self._anomaly_types[report.anomaly_type] += 1
                self._total_anomalies += 1
            event = {
                "index": self._total_processed,
                "timestamp": timestamp,
                "line": line,
                "length": length,
                "word_count": len(line.split()),
                "patterns": matches,
                "signature": signature,
                "raw_entropy": raw_entropy,
                "smoothed_entropy": self._smoothed_entropy.entropy,
                "is_anomaly": bool(anomalies),
                "anomaly_score": max(length_score, entropy_score) if anomalies else 0.0,
                "correlation_id": anomalies[0].correlation_id if anomalies else None,
                "anomalies": [report.to_dict() for report in anomalies],
                "truncated": truncated,
            }
            mode = self.config.processing_mode
            if mode == ProcessingMode.EAGER or (mode == ProcessingMode.HYBRID and anomalies):
                self._event_buffer.append(event)
            else:
                self._event_buffer.append(
                    {
                        "index": event["index"],
                        "timestamp": timestamp,
                        "line": line[:200],
                        "length": length,
                        "patterns": matches,
                        "signature": signature,
                        "is_anomaly": bool(anomalies),
                        "anomalies": event["anomalies"],
                    }
                )
            self._last_event = event
            return event

    def process_lines(
        self,
        lines: Iterable[str],
        start_timestamp: Optional[float] = None,
        timestamp_step: float = 0.001,
    ) -> Iterator[Dict[str, Any]]:
        if timestamp_step < 0:
            raise ValueError("timestamp_step must not be negative")
        base = time.time() if start_timestamp is None else start_timestamp
        for index, line in enumerate(lines):
            yield self.process_line(line, base + index * timestamp_step)

    def get_window_statistics(self, window_seconds: int = 300) -> WindowStatistics:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        with self._lock:
            if not self._event_buffer:
                return WindowStatistics(0, 0, 0.0, {}, 0.0, [], [])
            reference_time = max(event["timestamp"] for event in self._event_buffer)
            cutoff = reference_time - window_seconds
            selected = [
                event
                for event in self._event_buffer
                if cutoff <= event["timestamp"] <= reference_time
            ]
            if not selected:
                return WindowStatistics(0, 0, 0.0, {}, 0.0, [], [])
            selected.sort(key=lambda event: event["timestamp"])
            counts: Counter[str] = Counter()
            reports: List[AnomalyReport] = []
            for event in selected:
                counts.update(name for name, matched in event["patterns"].items() if matched)
                for raw in event.get("anomalies", []):
                    if len(reports) >= self.config.max_events_per_report:
                        break
                    reports.append(
                        AnomalyReport(
                            timestamp=datetime.fromisoformat(raw["timestamp"]),
                            severity=AnomalySeverity(raw["severity"]),
                            anomaly_type=raw["anomaly_type"],
                            description=raw["description"],
                            context=raw["context"],
                            correlation_id=raw["correlation_id"],
                        )
                    )
            signatures = [event["signature"] for event in selected]
            lengths = [event["length"] for event in selected]
            return WindowStatistics(
                start_index=min(event["index"] for event in selected),
                end_index=max(event["index"] for event in selected),
                duration_seconds=selected[-1]["timestamp"] - selected[0]["timestamp"],
                event_counts=dict(counts),
                entropy=SlidingWindowEntropy.entropy_of(signatures),
                sample_events=[event["line"][:150] for event in selected[-5:]],
                anomaly_flags=reports,
                total_events=len(selected),
                unique_signatures=len(set(signatures)),
                average_line_length=statistics.fmean(lengths),
                first_timestamp=selected[0]["timestamp"],
                last_timestamp=selected[-1]["timestamp"],
            )

    def get_anomaly_history(self, limit: int = 100) -> List[AnomalyReport]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        with self._lock:
            return list(self._anomaly_history)[-limit:]

    def get_comprehensive_report(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "app": APP_NAME,
                "version": APP_VERSION,
                "pattern_statistics": self._pattern_detector.get_pattern_statistics(),
                "entropy_state": {
                    **self._event_distribution_entropy.snapshot(),
                    "current_raw_entropy": self._event_distribution_entropy.entropy,
                    "current_smoothed_entropy": self._smoothed_entropy.entropy,
                    "unique_event_signatures": self._event_distribution_entropy.unique_values,
                },
                "threshold_baseline": self._threshold_monitor.snapshot(),
                "entropy_baseline": self._entropy_monitor.snapshot(),
                "temporal_analysis": {
                    "samples_retained": self._temporal_analyzer.sample_count,
                    "arrival_regularity": self._temporal_analyzer.detect_arrival_regularity(),
                    "trend": self._temporal_analyzer.get_trend(),
                },
                "correlation_groups": self._correlator.snapshot(),
                "total_events_processed": self._total_processed,
                "total_anomalies_detected": self._total_anomalies,
                "anomalies_by_type": dict(self._anomaly_types),
                "events_retained": len(self._event_buffer),
                "anomalies_retained": len(self._anomaly_history),
                "first_timestamp": self._first_timestamp,
                "last_timestamp": self._last_timestamp,
                "processing_mode": self.config.processing_mode.value,
            }

    def reset(self) -> None:
        with self._lock:
            self._event_distribution_entropy.reset()
            self._smoothed_entropy.reset()
            self._threshold_monitor.reset()
            self._entropy_monitor.reset()
            self._temporal_analyzer.reset()
            self._pattern_detector.reset()
            self._correlator.reset()
            self._repetition_detector.reset()
            self._event_buffer.clear()
            self._anomaly_history.clear()
            self._total_processed = 0
            self._total_anomalies = 0
            self._anomaly_types.clear()
            self._first_timestamp = None
            self._last_timestamp = None
            self._last_event = None


class TimestampSimulator:
    def __init__(self, start_time: float, speed_factor: float = 1.0):
        if speed_factor <= 0:
            raise ValueError("speed_factor must be positive")
        self._base_time = start_time
        self._current_time = start_time
        self._speed_factor = speed_factor
        self._event_counter = 0

    def generate_timestamp(self, offset_seconds: float) -> float:
        self._current_time = self._base_time + offset_seconds / self._speed_factor
        self._event_counter += 1
        return self._current_time

    def reset(self, new_start_time: Optional[float] = None) -> None:
        self._base_time = time.time() if new_start_time is None else new_start_time
        self._current_time = self._base_time
        self._event_counter = 0

    @property
    def events_generated(self) -> int:
        return self._event_counter


class DataStreamSimulator:
    def __init__(self, seed: int = 42):
        self._rng = random.Random(seed)
        self._event_types = [
            "INFO: User action completed",
            "WARNING: Slow query detected",
            "ERROR: Connection pool exhausted",
            "INFO: Cache hit",
            "WARNING: Memory usage above threshold",
            "ERROR: Authentication failure",
            "INFO: Background task started",
            "CRITICAL: Service unreachable",
            "DEBUG: Processing request",
            "ERROR: Database timeout",
        ]
        self._base_rate = 1.0
        self._burst_mode = False
        self._burst_end_offset = 0

    def _poisson(self, lam: float) -> int:
        if lam <= 0:
            return 0
        if lam < 100:
            product = 1.0
            threshold = math.exp(-lam)
            count = 0
            while product > threshold:
                product *= self._rng.random()
                count += 1
            return max(0, count - 1)
        return max(0, round(self._rng.gauss(lam, math.sqrt(lam))))

    def generate_events(
        self,
        duration_seconds: int = 30,
        events_per_second: int = 10,
        timestamp_simulator: Optional[TimestampSimulator] = None,
    ) -> Generator[Tuple[float, str], None, None]:
        if duration_seconds <= 0 or events_per_second <= 0:
            raise ValueError("duration and rate must be positive")
        base_time = time.time()
        for second in range(duration_seconds):
            if self._burst_mode and second > self._burst_end_offset:
                self._burst_mode = False
            multiplier = 5 if self._burst_mode else 1
            count = self._poisson(self._base_rate * events_per_second * multiplier)
            for _ in range(count):
                timestamp = (
                    timestamp_simulator.generate_timestamp(second + self._rng.random())
                    if timestamp_simulator
                    else base_time + second + self._rng.random()
                )
                event_type = self._rng.choice(self._event_types)
                line = f"[{datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()}] {event_type} (request_id={uuid.uuid4()})"
                if self._rng.random() < 0.02:
                    line += " with additional context " + "x" * self._rng.randint(100, 500)
                yield timestamp, line
            if second and second % 10 == 0 and self._rng.random() < 0.3:
                self._burst_mode = True
                self._burst_end_offset = second + 3

    def generate_events_fast(
        self,
        duration_seconds: int = 30,
        events_per_second: int = 10,
    ) -> Generator[Tuple[float, str], None, None]:
        simulator = TimestampSimulator(1700000000.0)
        yield from self.generate_events(duration_seconds, events_per_second, simulator)


class FileLogReader:
    """Read bounded chunks and keep incomplete records across follow polls."""

    def __init__(
        self,
        path: Path,
        follow: bool = False,
        poll_interval: float = 0.5,
        max_line_length: int = 65536,
    ):
        if not math.isfinite(poll_interval) or poll_interval <= 0:
            raise ValueError("poll_interval must be finite and positive")
        self.path = path
        self.follow = follow
        self.poll_interval = poll_interval
        self.limit = max_line_length
        self.stop_event = threading.Event()

    def stop(self) -> None:
        self.stop_event.set()

    def lines(self) -> Iterator[str]:
        if self.path.suffix == ".gz" and self.follow:
            raise ValueError("following compressed files is unsupported")
        opener = gzip.open if self.path.suffix == ".gz" else open
        while not self.stop_event.is_set():
            try:
                stream = opener(self.path, "rt", encoding="utf-8", errors="replace")
            except FileNotFoundError:
                if not self.follow:
                    raise
                self.stop_event.wait(self.poll_interval)
                continue
            with stream:
                yield from self.records(stream)
            if not self.follow:
                return

    def records(self, stream: TextIO) -> Iterator[str]:
        # Keep one extra character to signal truncation to process_line().
        pending = ""
        while not self.stop_event.is_set():
            piece = stream.readline(65536)
            if piece:
                pending += piece[: self.limit + 1 - len(pending)]
                if piece.endswith("\n"):
                    yield pending
                    pending = ""
                continue
            if not self.follow:
                break
            try:
                current = self.path.stat()
            except FileNotFoundError:
                self.stop_event.wait(self.poll_interval)
                continue
            if not os.path.samestat(current, os.fstat(stream.fileno())):
                break
            if current.st_size < stream.tell():
                if pending:
                    yield pending
                    pending = ""
                stream.seek(0)
            self.stop_event.wait(self.poll_interval)
        if pending:
            yield pending


class TimestampParser:
    _iso_prefix = re.compile(
        r"^\[?(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\]?"
    )

    _syslog = re.compile(r"^([A-Z][a-z]{2})\s+(\d{1,2}) (\d\d):(\d\d):(\d\d)\b")
    _months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()

    @classmethod
    def parse(cls, line: str, fallback: Optional[float] = None) -> float:
        return cls.decode(line, fallback)[0]

    @classmethod
    def decode(
        cls, line: str, fallback: Optional[float] = None, year: Optional[int] = None
    ) -> Tuple[float, str, str]:
        """Return epoch seconds, message and the timestamp source."""
        now = time.time() if fallback is None else fallback
        text = line.lstrip()
        if text.startswith("{"):
            try:
                record = json.loads(text)
                if isinstance(record, dict) and isinstance(record.get("MESSAGE"), str):
                    message = record["MESSAGE"]
                    stamp = int(record["__REALTIME_TIMESTAMP"]) / 1_000_000
                    datetime.fromtimestamp(stamp, timezone.utc)
                    return stamp, message, "journal"
            except (ValueError, KeyError, TypeError, OverflowError, OSError, RecursionError):
                pass
        match = cls._iso_prefix.match(text)
        if match:
            try:
                parsed = datetime.fromisoformat(match[1].replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                return parsed.timestamp(), line, "iso"
            except (ValueError, OverflowError, OSError):
                pass
        match = cls._syslog.match(text)
        if match and match[1] in cls._months:
            month = cls._months.index(match[1]) + 1
            base = datetime.fromtimestamp(now, timezone.utc).year
            years = [year] if year else [base - 1, base, base + 1]
            candidates = []
            for candidate in years:
                try:
                    parts = [int(value) for value in match.groups()[1:]]
                    date = datetime(candidate, month, *parts, tzinfo=timezone.utc)
                    candidates.append(date.timestamp())
                except (ValueError, OverflowError, OSError):
                    continue
            if candidates:
                return min(candidates, key=lambda stamp: abs(stamp - now)), line, "syslog"
        return now, line, "fallback"


class ReportWriter:
    @staticmethod
    def dump_json(path: Optional[Path], payload: Any) -> None:
        serialized = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
        if path is None:
            print(serialized)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp." + uuid.uuid4().hex)
        try:
            temporary.write_text(serialized + "\n", encoding="utf-8")
            os.replace(temporary, path)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    @staticmethod
    def dump_csv(path: Path, anomalies: Sequence[AnomalyReport]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "timestamp",
                    "severity",
                    "anomaly_type",
                    "description",
                    "correlation_id",
                    "context_json",
                ]
            )
            for report in anomalies:
                writer.writerow(
                    [
                        report.timestamp.isoformat(),
                        report.severity.value,
                        report.anomaly_type,
                        report.description,
                        report.correlation_id,
                        json.dumps(report.context, ensure_ascii=False),
                    ]
                )

    @staticmethod
    def text_summary(report: Dict[str, Any]) -> str:
        lines = [
            f"{APP_NAME} {APP_VERSION}",
            "=" * 60,
            f"Events processed: {report['total_events_processed']}",
            f"Anomalies detected: {report['total_anomalies_detected']}",
            f"Events per second: {report.get('events_per_second', 0):.2f}",
            f"Fallback timestamps: {report.get('timestamp_sources', {}).get('fallback', 0)}",
            f"Truncated records: {report.get('truncated_records', 0)}",
            f"Processing mode: {report['processing_mode']}",
            f"Events retained: {report['events_retained']}",
            f"Anomalies retained: {report['anomalies_retained']}",
        ]
        baseline = report["threshold_baseline"]
        lines.append(f"Length baseline calibrated: {baseline['calibrated']}")
        lines.append(f"Length baseline warmup: {baseline['warmup_progress'] * 100:.1f}%")
        lines.append(f"Length baseline mean: {baseline['mean']:.2f}")
        lines.append(f"Length baseline std: {baseline['std']:.2f}")
        lines.append(f"Current entropy: {report['entropy_state']['current_raw_entropy']:.4f}")
        lines.append("Anomaly types:")
        for name, count in sorted(report["anomalies_by_type"].items()):
            lines.append(f"  {name}: {count}")
        if not report["anomalies_by_type"]:
            lines.append("  none")
        return "\n".join(lines)


def format_anomaly_report(report: AnomalyReport, max_context_length: int = 300) -> str:
    if max_context_length <= 0:
        raise ValueError("max_context_length must be positive")
    context = json.dumps(report.context, ensure_ascii=False)
    if len(context) > max_context_length:
        context = context[:max_context_length] + "..."
    return (
        f"[{report.timestamp.isoformat()}] {report.severity.value.upper()}: {report.anomaly_type}\n"
        f"  {report.description}\n"
        f"  Context: {context}\n"
        f"  Correlation ID: {report.correlation_id}"
    )


def load_patterns(path: Optional[Path]) -> Optional[Dict[str, str]]:
    if path is None:
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("pattern file must contain an object")
    result: Dict[str, str] = {}
    for name, expression in data.items():
        if not isinstance(name, str) or not isinstance(expression, str):
            raise ValueError("pattern names and expressions must be strings")
        re.compile(expression)
        result[name] = expression
    return result


def validate_paths(args: argparse.Namespace) -> None:
    """Reject aliases before any output is opened, including hard links."""
    sources = [args.file, args.patterns]
    outputs = [args.output, args.csv, args.events_jsonl]
    seen = [path for path in sources if path is not None]
    for path in outputs:
        if path is None:
            continue
        if path.is_dir():
            raise ValueError(f"output is a directory: {path}")
        if path.is_symlink() and not path.exists():
            raise ValueError(f"refusing dangling output symlink: {path}")
        for other in seen:
            if path.resolve() == other.resolve() or (
                path.exists() and other.exists() and path.samefile(other)
            ):
                raise ValueError(f"output path collision: {path} and {other}")
        if args.stdin and path.exists() and os.path.samestat(path.stat(), os.fstat(0)):
            raise ValueError(f"output path matches standard input: {path}")
        seen.append(path)


def parse_severities(items: List[str]) -> Dict[str, AnomalySeverity]:
    levels = {}
    for item in items:
        name, separator, level = item.partition("=")
        if not name or not separator:
            raise ValueError("use --severity NAME=LEVEL")
        levels[name] = AnomalySeverity(level.lower())
    return levels


def make_config(args: argparse.Namespace) -> LogProcessorConfig:
    config = LogProcessorConfig(
        correlation_window_seconds=args.correlation_window,
        event_buffer_size=args.buffer_size,
        max_line_length=args.max_line_length,
        processing_mode=ProcessingMode(args.mode),
        entropy_window_size=args.entropy_window,
        baseline_window=args.baseline_window,
        anomaly_sensitivity=args.sensitivity,
        entropy_decay_factor=args.entropy_decay,
        temporal_window_seconds=args.temporal_window,
        max_anomaly_history=args.history_size,
        baseline_alpha=args.baseline_alpha,
        baseline_minimum_std=args.minimum_std,
        baseline_recovery_samples=args.recovery_samples,
        repetition_window=args.repetition_window,
        repetition_threshold=args.repetition_threshold,
        detect_pattern_severity=not args.no_pattern_alerts,
        detect_entropy_anomalies=not args.no_entropy_alerts,
        detect_length_anomalies=not args.no_length_alerts,
        detect_repetition=not args.no_repetition_alerts,
    )
    config.validate()
    return config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=APP_NAME,
        description="Linux-oriented streaming log analysis with adaptive anomaly detection",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {APP_VERSION}")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--file", type=Path, help="Read a text log or gzip-compressed log")
    source.add_argument("--stdin", action="store_true", help="Read log lines from standard input")
    source.add_argument("--simulate", action="store_true", help="Generate synthetic log lines")
    parser.add_argument("--follow", action="store_true", help="Follow appended lines from --file")
    parser.add_argument("--poll-interval", type=float, default=0.5)
    parser.add_argument("--duration", type=int, default=30)
    parser.add_argument("--rate", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=[item.value for item in ProcessingMode], default="hybrid")
    parser.add_argument("--baseline-window", type=int, default=200)
    parser.add_argument("--entropy-window", type=int, default=500)
    parser.add_argument("--buffer-size", type=int, default=10000)
    parser.add_argument("--history-size", type=int, default=10000)
    parser.add_argument("--correlation-window", type=int, default=60)
    parser.add_argument("--temporal-window", type=int, default=3600)
    parser.add_argument("--sensitivity", type=float, default=2.5)
    parser.add_argument("--entropy-decay", type=float, default=0.95)
    parser.add_argument("--baseline-alpha", type=float, default=0.02)
    parser.add_argument("--minimum-std", type=float, default=3.0)
    parser.add_argument("--recovery-samples", type=int, default=20)
    parser.add_argument("--repetition-window", type=int, default=30)
    parser.add_argument("--repetition-threshold", type=int, default=20)
    parser.add_argument(
        "--patterns", type=Path, help="JSON object mapping pattern names to regular expressions"
    )
    parser.add_argument(
        "--severity",
        action="append",
        default=[],
        metavar="NAME=LEVEL",
        help="Override a pattern level: low, medium, high or critical",
    )
    parser.add_argument("--syslog-year", type=int, help="Year for traditional syslog dates (UTC)")
    parser.add_argument(
        "--max-line-length",
        type=int,
        default=65536,
        help="Maximum input characters per record (default 65536)",
    )
    parser.add_argument("--json", action="store_true", help="Print final report as JSON")
    parser.add_argument("--output", type=Path, help="Write JSON report to a file")
    parser.add_argument("--csv", type=Path, help="Write retained anomalies to CSV")
    parser.add_argument("--events-jsonl", type=Path, help="Write processed events as JSON lines")
    parser.add_argument(
        "--show-anomalies", action="store_true", help="Print anomalies while processing"
    )
    parser.add_argument("--window-seconds", type=int, default=300)
    parser.add_argument("--no-pattern-alerts", action="store_true")
    parser.add_argument("--no-entropy-alerts", action="store_true")
    parser.add_argument("--no-length-alerts", action="store_true")
    parser.add_argument("--no-repetition-alerts", action="store_true")
    parser.add_argument("--self-test", action="store_true", help="Run internal correctness tests")
    return parser


def run_self_tests() -> int:
    import unittest

    class LogProcessorTests(unittest.TestCase):
        def test_entropy(self) -> None:
            monitor = SlidingWindowEntropy(3)
            monitor.update("a")
            monitor.update("a")
            self.assertEqual(monitor.entropy, 0.0)
            monitor.update("b")
            self.assertGreater(monitor.entropy, 0.0)
            monitor.update("b")
            self.assertEqual(monitor.count, 3)
            self.assertEqual(monitor.unique_values, 2)

        def test_zero_variance(self) -> None:
            monitor = AdaptiveThresholdMonitor(3, 2.0, minimum_std=1.0)
            for _ in range(3):
                monitor.update_baseline(10)
            anomalous, score = monitor.test_anomaly(50)
            self.assertTrue(anomalous)
            self.assertGreater(score, 2)

        def test_baseline_recovery(self) -> None:
            monitor = AdaptiveThresholdMonitor(3, 2.0, minimum_std=1.0, recovery_samples=3)
            for _ in range(3):
                monitor.update_baseline(10)
            original = monitor.baseline[0]
            for _ in range(3):
                monitor.update_baseline(100, anomaly=True, freeze=True)
            self.assertGreater(monitor.baseline[0], original)

        def test_correlation(self) -> None:
            correlator = EventCorrelator(10, 5)
            first = correlator.correlate("error", 100)
            second = correlator.correlate("error", 105)
            third = correlator.correlate("error", 120)
            self.assertEqual(first, second)
            self.assertNotEqual(second, third)

        def test_window_entropy(self) -> None:
            config = LogProcessorConfig(baseline_window=3)
            processor = AdvancedLogProcessor(config)
            processor.process_line("INFO first", 100)
            processor.process_line("INFO second", 101)
            processor.process_line("INFO second", 200)
            stats = processor.get_window_statistics(5)
            self.assertEqual(stats.total_events, 1)
            self.assertEqual(stats.entropy, 0.0)

        def test_pattern_severity(self) -> None:
            processor = AdvancedLogProcessor()
            event = processor.process_line("CRITICAL: service unavailable", 100)
            self.assertTrue(event["is_anomaly"])
            self.assertTrue(
                any(item["anomaly_type"] == "pattern_critical" for item in event["anomalies"])
            )

        def test_repetition(self) -> None:
            processor = AdvancedLogProcessor(
                LogProcessorConfig(repetition_window=5, repetition_threshold=3)
            )
            events = [processor.process_line("INFO stable", 100 + i) for i in range(4)]
            self.assertTrue(
                any(item["anomaly_type"] == "repetition_burst" for item in events[2]["anomalies"])
            )

        def test_reset(self) -> None:
            processor = AdvancedLogProcessor()
            processor.process_line("ERROR test", 100)
            processor.reset()
            self.assertEqual(processor.get_comprehensive_report()["total_events_processed"], 0)

        def test_timestamp(self) -> None:
            self.assertEqual(TimestampParser.parse("[2024-01-01T00:00:00Z] hi"), 1704067200.0)

        def test_invalid_config(self) -> None:
            with self.assertRaises(ValueError):
                LogProcessorConfig(baseline_window=0).validate()

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(LogProcessorTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_tests()
    if args.follow and args.file is None:
        parser.error("--follow requires --file")
    if args.follow and args.file.suffix == ".gz":
        parser.error("--follow does not support compressed files")
    if args.syslog_year is not None and not 1 <= args.syslog_year <= 9999:
        parser.error("syslog year must be between 1 and 9999")
    if not math.isfinite(args.poll_interval) or args.poll_interval <= 0 or args.window_seconds <= 0:
        parser.error("poll interval and window seconds must be positive")
    if args.duration <= 0 or args.rate <= 0:
        parser.error("duration and rate must be positive")
    if args.file is None and not args.stdin and not args.simulate:
        args.simulate = True
    try:
        validate_paths(args)
        if args.file and not args.follow and not args.file.is_file():
            raise ValueError(f"not a regular input file: {args.file}")
        config = make_config(args)
        patterns = load_patterns(args.patterns)
        processor = AdvancedLogProcessor(config, patterns, parse_severities(args.severity))
    except (ValueError, OSError, RuntimeError, re.error) as error:
        parser.error(str(error))
    reader: Optional[FileLogReader] = None
    stop_event = threading.Event()

    def request_stop(signum: int, frame: Any) -> None:
        stop_event.set()
        if reader is not None:
            reader.stop()

    previous_handlers: Dict[int, Any] = {}
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, request_stop)
    events_stream: Optional[TextIO] = None
    try:
        if args.events_jsonl:
            args.events_jsonl.parent.mkdir(parents=True, exist_ok=True)
            events_stream = args.events_jsonl.open("w", encoding="utf-8")
        started = time.perf_counter()
        sources = Counter()
        truncated = 0
        if args.simulate:
            events = DataStreamSimulator(args.seed).generate_events_fast(args.duration, args.rate)
            generator = ((stamp, line, "simulation") for stamp, line in events)
        else:
            reader = FileLogReader(
                args.file or Path("-"), args.follow, args.poll_interval, config.max_line_length
            )
            lines = reader.records(sys.stdin) if args.stdin else reader.lines()
            generator = (TimestampParser.decode(line, year=args.syslog_year) for line in lines)
        for timestamp, line, source in generator:
            if stop_event.is_set():
                break
            event = processor.process_line(line, timestamp)
            event["timestamp_source"] = source
            sources[source] += 1
            truncated += int(event["truncated"])
            if events_stream is not None:
                events_stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
                if args.follow:
                    events_stream.flush()
            if args.show_anomalies:
                for item in event["anomalies"]:
                    print(
                        f"{item['timestamp']} {item['severity'].upper()} {item['anomaly_type']}: {item['description']}",
                        file=sys.stderr,
                    )
        elapsed = time.perf_counter() - started
        report = processor.get_comprehensive_report()
        report["elapsed_seconds"] = elapsed
        report["events_per_second"] = report["total_events_processed"] / elapsed if elapsed else 0.0
        report["timestamp_sources"] = dict(sources)
        report["truncated_records"] = truncated
        report["window_statistics"] = processor.get_window_statistics(args.window_seconds).to_dict()
        if args.csv or args.output:
            validate_paths(args)
        if args.csv:
            ReportWriter.dump_csv(
                args.csv, processor.get_anomaly_history(config.max_anomaly_history)
            )
        if args.output:
            ReportWriter.dump_json(args.output, report)
            print(f"Report saved: {args.output}")
        elif args.json:
            ReportWriter.dump_json(None, report)
        else:
            print(ReportWriter.text_summary(report))
        return 0
    except (OSError, ValueError, EOFError) as error:
        print(f"{APP_NAME}: {error}", file=sys.stderr)
        return 1
    finally:
        if events_stream is not None:
            events_stream.close()
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    sys.exit(main())
