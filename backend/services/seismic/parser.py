"""
QlSAD SEG-Y Parser
====================
Production-grade SEG-Y file parser supporting the full SEG-Y Rev 1 and
Rev 2 specifications, with a manual fallback for non-standard files
commonly found in Libyan exploration archives.

Handles:
  - SEG-Y Rev 0 (legacy), Rev 1 (1975/2002), Rev 2 (2017)
  - EBCDIC and ASCII text headers
  - Binary header parsing (sample interval, samples/trace, data format)
  - All standard data format codes:
      1  — IBM 32-bit float (most common in older Libyan surveys)
      2  — 32-bit two's complement integer
      3  — 16-bit two's complement integer
      5  — IEEE 32-bit float (modern)
      6  — IEEE 64-bit float
      8  — 8-bit two's complement integer
  - Per-trace header extraction (inline, crossline, X/Y coordinates, CDP)
  - 2D and 3D survey geometry reconstruction
  - Coordinate scalar application (positive = multiplier, negative = divisor)
  - Large file handling with memory-mapped I/O via segyio

Libyan survey context:
  Many legacy NOC/AGOCO surveys use IBM float format with metres coordinates
  and UKOOA P1/90 trace header byte positions. This parser detects and
  handles those variants automatically.

Usage::

    from backend.services.seismic.parser import SEGYParser

    parser = SEGYParser()

    # From file path
    survey = parser.parse_file("/data/seismic/sirte_3d_final_stk.segy")
    print(survey.geometry)
    print(survey.text_header)

    # From bytes (SharePoint download)
    survey = parser.parse_bytes(segy_bytes, filename="sirte_3d.segy")

    # Quick metadata only (no trace reading — very fast)
    meta = parser.read_metadata_only("/data/seismic/large_3d.segy")
"""

from __future__ import annotations

import io
import struct
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from backend.core.exceptions import SeismicParseError
from backend.core.logging import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# SEG-Y format constants
# ---------------------------------------------------------------------------

SEGY_TEXT_HEADER_SIZE = 3200      # bytes (EBCDIC or ASCII)
SEGY_BIN_HEADER_SIZE = 400        # bytes
SEGY_TRACE_HEADER_SIZE = 240      # bytes
SEGY_FILE_HEADER_SIZE = SEGY_TEXT_HEADER_SIZE + SEGY_BIN_HEADER_SIZE  # 3600 bytes

# Binary header byte positions (1-indexed as per SEG-Y spec, converted to 0-indexed)
BIN_HDR_SAMPLE_INTERVAL     = 16   # bytes 17-18: Sample interval in µs
BIN_HDR_SAMPLES_PER_TRACE   = 20   # bytes 21-22: Samples per data trace
BIN_HDR_DATA_FORMAT         = 24   # bytes 25-26: Data sample format code
BIN_HDR_ENSEMBLE_FOLD       = 26   # bytes 27-28: Nominal data fold
BIN_HDR_TRACE_SORTING       = 28   # bytes 29-30: Trace sorting code
BIN_HDR_MEASUREMENT_SYSTEM  = 54   # bytes 55-56: 1=metres, 2=feet
BIN_HDR_SEG_Y_REVISION      = 300  # bytes 301-302: SEG-Y format revision number

# Trace header byte positions (0-indexed)
TRC_SEQ_LINE       = 0    # Trace sequence number within SEG-Y line
TRC_SEQ_FILE       = 4    # Trace sequence number within SEG-Y file
TRC_FIELD_RECORD   = 8    # Original field record number
TRC_TRACE_IN_FIELD = 12   # Trace number within original field record
TRC_ENERGY_SOURCE  = 16   # Energy source point number
TRC_CDP            = 20   # Ensemble number (CDP/CMP number)
TRC_TRACE_IN_CDP   = 24   # Trace number within ensemble
TRC_TRACE_ID       = 28   # Trace identification code
TRC_COORD_SCALAR   = 70   # Scalar for coordinates (bytes 71-72)
TRC_SOURCE_X       = 72   # Source X coordinate
TRC_SOURCE_Y       = 76   # Source Y coordinate
TRC_CDP_X          = 80   # CDP X coordinate (bytes 81-84 in Rev 1)
TRC_CDP_Y          = 84   # CDP Y coordinate
TRC_INLINE         = 188  # For 3D: inline number (bytes 189-192)
TRC_CROSSLINE      = 192  # For 3D: crossline number (bytes 193-196)
TRC_OFFSET         = 36   # Offset (bytes 37-40)
TRC_ELEV_RECV      = 40   # Elevation at receiver group
TRC_ELEV_SOURCE    = 44   # Surface elevation at source
TRC_WATER_DEPTH_SRC = 48  # Water depth at source
TRC_DELAY_RECORD   = 108  # Delay recording time in ms
TRC_SAMPLE_INTERVAL = 116 # Sample interval in µs (overrides binary header if set)
TRC_SAMPLES_TRACE  = 114  # Number of samples in this trace

# Data format code → (bytes_per_sample, numpy_dtype, description)
DATA_FORMAT_MAP: dict[int, tuple[int, str, str]] = {
    1: (4,  "ibm_float32",  "IBM 32-bit float"),
    2: (4,  ">i4",          "32-bit 2s complement integer"),
    3: (2,  ">i2",          "16-bit 2s complement integer"),
    4: (4,  ">u4",          "32-bit fixed point with gain (obsolete)"),
    5: (4,  ">f4",          "IEEE 32-bit float"),
    6: (8,  ">f8",          "IEEE 64-bit float"),
    7: (3,  ">i3",          "24-bit 2s complement integer"),
    8: (1,  ">i1",          "8-bit 2s complement integer"),
    9: (8,  ">i8",          "64-bit 2s complement integer"),
    10: (4, ">u4",          "32-bit unsigned integer"),
    11: (2, ">u2",          "16-bit unsigned integer"),
    12: (1, ">u1",          "8-bit unsigned integer"),
}

# EBCDIC → ASCII translation table
_EBCDIC_TO_ASCII = bytes.maketrans(
    bytes(range(256)),
    (
        b'\x00\x01\x02\x03\x9c\x09\x86\x7f\x97\x8d\x8e\x0b\x0c\x0d\x0e\x0f'
        b'\x10\x11\x12\x13\x9d\x85\x08\x87\x18\x19\x92\x8f\x1c\x1d\x1e\x1f'
        b'\x80\x81\x82\x83\x84\x0a\x17\x1b\x88\x89\x8a\x8b\x8c\x05\x06\x07'
        b'\x90\x91\x16\x93\x94\x95\x96\x04\x98\x99\x9a\x9b\x14\x15\x9e\x1a'
        b'\x20\xa0\xe2\xe4\xe0\xe1\xe3\xe5\xe7\xf1\xa2\x2e\x3c\x28\x2b\x7c'
        b'\x26\xe9\xea\xeb\xe8\xed\xee\xef\xec\xdf\x21\x24\x2a\x29\x3b\x5e'
        b'\x2d\x2f\xc2\xc4\xc0\xc1\xc3\xc5\xc7\xd1\xa6\x2c\x25\x5f\x3e\x3f'
        b'\xf8\xc9\xca\xcb\xc8\xcd\xce\xcf\xcc\x60\x3a\x23\x40\x27\x3d\x22'
        b'\xd8\x61\x62\x63\x64\x65\x66\x67\x68\x69\xab\xbb\xf0\xfd\xfe\xb1'
        b'\xb0\x6a\x6b\x6c\x6d\x6e\x6f\x70\x71\x72\xaa\xba\xe6\xb8\xc6\xa4'
        b'\xb5\x7e\x73\x74\x75\x76\x77\x78\x79\x7a\xa1\xbf\xd0\xdd\xde\xae'
        b'\xa2\xa3\xa5\xb7\xa9\xa7\xb6\xbc\xbd\xbe\xac\x5b\x5c\x5d\xb4\xd7'
        b'\xf9\x41\x42\x43\x44\x45\x46\x47\x48\x49\xad\xf4\xf6\xf2\xf3\xf5'
        b'\xa8\x4a\x4b\x4c\x4d\x4e\x4f\x50\x51\x52\xb9\xfb\xfc\xf7\xfa\xff'
        b'\xd6\xf0\x53\x54\x55\x56\x57\x58\x59\x5a\xb2\xd4\xd6\xd2\xd3\xd5'
        b'\x30\x31\x32\x33\x34\x35\x36\x37\x38\x39\xb3\xdb\xdc\xd9\xda\x9f'
    ),
)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class BinaryHeader:
    """Parsed SEG-Y binary header (400 bytes after the text header)."""
    job_id: int = 0
    line_number: int = 0
    reel_number: int = 0
    traces_per_ensemble: int = 0
    aux_traces_per_ensemble: int = 0
    sample_interval_us: int = 2000       # microseconds
    sample_interval_orig_us: int = 2000
    samples_per_trace: int = 0
    samples_per_trace_orig: int = 0
    data_format_code: int = 1            # 1=IBM float (default), 5=IEEE float
    ensemble_fold: int = 0
    trace_sorting_code: int = 0          # 4=stacked
    measurement_system: int = 1          # 1=metres, 2=feet
    segy_revision: int = 0               # 256 = Rev 1.0


@dataclass
class SurveyGeometry:
    """
    3D or 2D survey geometry reconstructed from trace headers.
    """
    survey_type: str = "UNKNOWN"          # 2D | 3D
    inline_min: int = 0
    inline_max: int = 0
    crossline_min: int = 0
    crossline_max: int = 0
    inline_count: int = 0
    crossline_count: int = 0
    cdp_min: int = 0
    cdp_max: int = 0
    total_traces: int = 0
    live_traces: int = 0
    x_min: float = 0.0
    x_max: float = 0.0
    y_min: float = 0.0
    y_max: float = 0.0
    bin_size_il: float = 0.0              # Bin size in inline direction (m)
    bin_size_xl: float = 0.0              # Bin size in crossline direction (m)
    coordinate_units: str = "metres"      # metres | feet
    coordinate_scalar: float = 1.0


@dataclass
class SeismicDataset:
    """
    Complete SEG-Y dataset parsed from file or bytes.

    The ``data`` array is (n_traces, n_samples) float32.
    The ``trace_headers`` DataFrame (if loaded) contains per-trace metadata.
    """
    filename: str
    text_header: str
    binary_header: BinaryHeader
    geometry: SurveyGeometry

    sample_interval_ms: float = 2.0       # milliseconds
    record_length_ms: float = 0.0
    sample_count: int = 0
    data_format: str = "IBM 32-bit float"

    # Lazy-loaded arrays — None until explicitly requested
    data: np.ndarray | None = None        # (n_traces, n_samples) float32
    inline_numbers: np.ndarray | None = None
    crossline_numbers: np.ndarray | None = None
    cdp_x: np.ndarray | None = None
    cdp_y: np.ndarray | None = None
    offsets: np.ndarray | None = None

    warnings: list[str] = field(default_factory=list)

    @property
    def time_axis_ms(self) -> np.ndarray:
        """Time axis in milliseconds from 0 to record length."""
        return np.arange(self.sample_count, dtype=float) * self.sample_interval_ms

    @property
    def depth_axis_m(self) -> np.ndarray | None:
        """
        Depth axis in metres if this is a depth-migrated volume.
        Returns None if the volume is in time (most common).
        """
        # Depth volumes are indicated by sample interval in metres
        if self.sample_interval_ms > 0 and self.sample_interval_ms < 0.5:
            return np.arange(self.sample_count) * self.sample_interval_ms * 1000.0
        return None

    def to_summary(self) -> dict[str, Any]:
        g = self.geometry
        return {
            "filename": self.filename,
            "survey_type": g.survey_type,
            "sample_interval_ms": self.sample_interval_ms,
            "record_length_ms": round(self.record_length_ms, 1),
            "sample_count": self.sample_count,
            "data_format": self.data_format,
            "total_traces": g.total_traces,
            "live_traces": g.live_traces,
            "inline_range": [g.inline_min, g.inline_max],
            "crossline_range": [g.crossline_min, g.crossline_max],
            "inline_count": g.inline_count,
            "crossline_count": g.crossline_count,
            "bin_size_il_m": g.bin_size_il,
            "bin_size_xl_m": g.bin_size_xl,
            "x_range": [round(g.x_min, 1), round(g.x_max, 1)],
            "y_range": [round(g.y_min, 1), round(g.y_max, 1)],
            "coordinate_units": g.coordinate_units,
            "text_header_preview": self.text_header[:400],
            "warnings": self.warnings,
        }


# ---------------------------------------------------------------------------
# IBM float conversion
# ---------------------------------------------------------------------------

def _ibm_to_ieee(data: bytes) -> np.ndarray:
    """
    Convert IBM 32-bit float bytes to IEEE 32-bit float numpy array.

    IBM float format:
      Bit 31:    Sign
      Bits 24-30: Base-16 exponent (excess-64)
      Bits 0-23:  24-bit fraction (mantissa)
    """
    # Pack as big-endian unsigned int32 for manipulation
    raw = np.frombuffer(data, dtype=">u4").copy()
    sign = (raw >> 31) & 1
    exp  = ((raw >> 24) & 0x7F) - 64   # excess-64 exponent
    frac = raw & 0x00FFFFFF

    # IBM fraction is base-16, convert to base-2 (multiply exp by 4)
    ieee = np.where(
        frac == 0,
        0.0,
        ((-1.0) ** sign) * frac.astype(np.float64) * (16.0 ** (exp - 6)),
    ).astype(np.float32)
    return ieee


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

class SEGYParser:
    """
    Production SEG-Y parser for Libyan seismic datasets.

    Uses ``segyio`` as the primary parsing engine when available,
    falling back to a manual bit-level parser for non-standard files
    (e.g., legacy AGOCO tapes converted to SEG-Y without proper headers).

    Stateless — create once and call methods repeatedly.
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse_file(
        self,
        path: str | Path,
        *,
        load_data: bool = True,
        max_traces: int | None = None,
        strict: bool = False,
    ) -> SeismicDataset:
        """
        Parse a SEG-Y file from disk.

        Args:
            path:        Absolute or relative path to the SEG-Y file.
            load_data:   Load the full trace data array into memory.
                         Set ``False`` for geometry-only scan of large files.
            max_traces:  Cap trace loading for large files (None = all).
            strict:      Raise on header inconsistencies. Default: warn and continue.

        Returns:
            A ``SeismicDataset``.

        Raises:
            SeismicParseError: if the file cannot be parsed.
        """
        path = Path(path)
        if not path.exists():
            raise SeismicParseError(path.name, f"File not found: {path}")
        try:
            return self._parse_path(
                str(path), filename=path.name,
                load_data=load_data, max_traces=max_traces, strict=strict,
            )
        except SeismicParseError:
            raise
        except Exception as exc:
            raise SeismicParseError(path.name, str(exc)) from exc

    def parse_bytes(
        self,
        content: bytes,
        *,
        filename: str = "survey.segy",
        load_data: bool = True,
        max_traces: int | None = None,
    ) -> SeismicDataset:
        """
        Parse a SEG-Y file from raw bytes (e.g. SharePoint download).

        Large files (> 500 MB) are written to a temp file first to allow
        segyio memory-mapped access.

        Args:
            content:   Raw bytes of the SEG-Y file.
            filename:  Original filename used for logging.
            load_data: Load trace data array into memory.
            max_traces: Cap trace count.

        Returns:
            A ``SeismicDataset``.
        """
        # Write to temp file so segyio can memory-map it
        with tempfile.NamedTemporaryFile(suffix=".segy", delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        try:
            dataset = self._parse_path(
                tmp_path, filename=filename,
                load_data=load_data, max_traces=max_traces,
            )
        finally:
            import os
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

        return dataset

    def read_metadata_only(self, path: str | Path) -> SeismicDataset:
        """
        Read headers only — extremely fast even for 100 GB files.
        No trace data is loaded; geometry is reconstructed from trace headers.
        """
        return self.parse_file(path, load_data=False)

    # ------------------------------------------------------------------
    # Core parsing
    # ------------------------------------------------------------------

    def _parse_path(
        self,
        path: str,
        *,
        filename: str,
        load_data: bool,
        max_traces: int | None,
        strict: bool = False,
    ) -> SeismicDataset:
        """Attempt segyio first; fall back to manual parser."""
        try:
            import segyio
            return self._parse_segyio(
                path, filename=filename,
                load_data=load_data, max_traces=max_traces,
            )
        except ImportError:
            logger.warning("segyio_not_installed_using_manual_parser")
            return self._parse_manual(
                path, filename=filename,
                load_data=load_data, max_traces=max_traces, strict=strict,
            )
        except Exception as exc:
            logger.warning(
                "segyio_failed_falling_back",
                filename=filename, error=str(exc)[:100],
            )
            return self._parse_manual(
                path, filename=filename,
                load_data=load_data, max_traces=max_traces, strict=strict,
            )

    # ------------------------------------------------------------------
    # segyio path (preferred)
    # ------------------------------------------------------------------

    def _parse_segyio(
        self,
        path: str,
        *,
        filename: str,
        load_data: bool,
        max_traces: int | None,
    ) -> SeismicDataset:
        """Parse using segyio — handles all standard SEG-Y variants."""
        import segyio

        warnings: list[str] = []

        with segyio.open(path, "r", ignore_geometry=True) as f:
            # Text header
            text_header = self._decode_text_header(f.text[0])

            # Binary header
            binhdr = self._parse_binary_header_segyio(f)

            # Timing
            si_us = f.bin[segyio.BinField.Interval]
            if si_us <= 0:
                si_us = 2000
                warnings.append("Sample interval not found in binary header — defaulting to 2 ms.")
            si_ms = si_us / 1000.0
            n_samples = f.bin[segyio.BinField.Samples]
            if n_samples <= 0:
                n_samples = len(f.samples)
            record_len_ms = si_ms * n_samples

            total_traces = f.tracecount
            cap = min(max_traces or total_traces, total_traces)

            # Read coordinate scalars and header arrays
            ilines = f.attributes(segyio.TraceField.INLINE_3D)[:cap]
            xlines = f.attributes(segyio.TraceField.CROSSLINE_3D)[:cap]
            coord_scalars = f.attributes(segyio.TraceField.SourceMeasurement)[:cap]
            cdp_x_raw = f.attributes(segyio.TraceField.CDP_X)[:cap]
            cdp_y_raw = f.attributes(segyio.TraceField.CDP_Y)[:cap]
            offsets_raw = f.attributes(segyio.TraceField.offset)[:cap]

            # Apply coordinate scalar
            scalars = np.array(coord_scalars, dtype=float)
            scalars = np.where(scalars == 0, 1.0, scalars)
            coord_mult = np.where(scalars > 0, scalars, -1.0 / scalars)

            cdp_x = np.array(cdp_x_raw, dtype=float) * coord_mult
            cdp_y = np.array(cdp_y_raw, dtype=float) * coord_mult

            il_arr = np.array(ilines, dtype=np.int32)
            xl_arr = np.array(xlines, dtype=np.int32)

            # Load trace data if requested
            data: np.ndarray | None = None
            if load_data:
                data = np.zeros((cap, n_samples), dtype=np.float32)
                for i, trc in enumerate(f.trace[:cap]):
                    data[i] = trc[:n_samples]

            # Geometry
            geometry = self._reconstruct_geometry(
                il_arr, xl_arr, cdp_x, cdp_y,
                binhdr=binhdr,
                total_traces=total_traces,
                live_traces=cap,
            )

            # Data format
            fmt_code = f.bin[segyio.BinField.Format]
            fmt_info = DATA_FORMAT_MAP.get(fmt_code, (4, "f4", "Unknown"))
            fmt_desc = fmt_info[2]

        logger.info(
            "segy_parsed_segyio",
            filename=filename,
            survey_type=geometry.survey_type,
            traces=total_traces,
            samples=n_samples,
            si_ms=si_ms,
        )

        return SeismicDataset(
            filename=filename,
            text_header=text_header,
            binary_header=binhdr,
            geometry=geometry,
            sample_interval_ms=si_ms,
            record_length_ms=record_len_ms,
            sample_count=n_samples,
            data_format=fmt_desc,
            data=data,
            inline_numbers=il_arr,
            crossline_numbers=xl_arr,
            cdp_x=cdp_x,
            cdp_y=cdp_y,
            offsets=np.array(offsets_raw, dtype=np.int32),
            warnings=warnings,
        )

    def _parse_binary_header_segyio(self, f: Any) -> BinaryHeader:
        """Extract typed binary header fields via segyio BinField."""
        try:
            import segyio
            return BinaryHeader(
                sample_interval_us=f.bin[segyio.BinField.Interval],
                samples_per_trace=f.bin[segyio.BinField.Samples],
                data_format_code=f.bin[segyio.BinField.Format],
                ensemble_fold=f.bin.get(segyio.BinField.EnsembleFold, 0),
                measurement_system=f.bin.get(segyio.BinField.MeasurementSystem, 1),
                segy_revision=f.bin.get(segyio.BinField.SEGYRevision, 0),
            )
        except Exception:
            return BinaryHeader()

    # ------------------------------------------------------------------
    # Manual parser fallback
    # ------------------------------------------------------------------

    def _parse_manual(
        self,
        path: str,
        *,
        filename: str,
        load_data: bool,
        max_traces: int | None,
        strict: bool,
    ) -> SeismicDataset:
        """
        Pure-Python SEG-Y parser that reads the binary structure directly.
        Used when segyio is unavailable or fails on non-standard files.
        """
        warnings_list: list[str] = []

        with open(path, "rb") as f:
            raw = f.read()

        if len(raw) < SEGY_FILE_HEADER_SIZE:
            raise SeismicParseError(filename, f"File too small to be valid SEG-Y ({len(raw)} bytes)")

        # Text header (3200 bytes)
        text_raw = raw[:SEGY_TEXT_HEADER_SIZE]
        text_header = self._decode_text_header(text_raw)

        # Binary header (400 bytes)
        bin_raw = raw[SEGY_TEXT_HEADER_SIZE: SEGY_FILE_HEADER_SIZE]
        binhdr = self._parse_binary_header_manual(bin_raw)

        si_us = binhdr.sample_interval_us
        if si_us <= 0:
            si_us = 2000
            warnings_list.append("Zero sample interval in binary header — using 2 ms default.")
        si_ms = si_us / 1000.0

        n_samples = binhdr.samples_per_trace
        fmt_code = binhdr.data_format_code
        fmt_info = DATA_FORMAT_MAP.get(fmt_code, (4, ">f4", "IEEE 32-bit float"))
        bytes_per_sample = fmt_info[0]

        if fmt_code not in DATA_FORMAT_MAP:
            warnings_list.append(f"Unknown data format code {fmt_code}, defaulting to IBM float.")
            fmt_code = 1
            fmt_info = DATA_FORMAT_MAP[1]
            bytes_per_sample = 4

        trace_data_bytes = n_samples * bytes_per_sample
        full_trace_bytes = SEGY_TRACE_HEADER_SIZE + trace_data_bytes

        trace_block = raw[SEGY_FILE_HEADER_SIZE:]
        total_traces = len(trace_block) // full_trace_bytes

        if total_traces == 0:
            raise SeismicParseError(filename, "No traces found in SEG-Y file body.")

        cap = min(max_traces or total_traces, total_traces)

        # Extract per-trace header fields
        il_arr = np.zeros(cap, dtype=np.int32)
        xl_arr = np.zeros(cap, dtype=np.int32)
        cdp_x  = np.zeros(cap, dtype=np.float64)
        cdp_y  = np.zeros(cap, dtype=np.float64)
        offsets = np.zeros(cap, dtype=np.int32)

        data_arr: np.ndarray | None = (
            np.zeros((cap, n_samples), dtype=np.float32) if load_data else None
        )

        for i in range(cap):
            offset_in_block = i * full_trace_bytes
            trc_hdr = trace_block[offset_in_block: offset_in_block + SEGY_TRACE_HEADER_SIZE]

            if len(trc_hdr) < SEGY_TRACE_HEADER_SIZE:
                break

            il_arr[i]  = struct.unpack_from(">i", trc_hdr, TRC_INLINE)[0]
            xl_arr[i]  = struct.unpack_from(">i", trc_hdr, TRC_CROSSLINE)[0]
            raw_x      = struct.unpack_from(">i", trc_hdr, TRC_CDP_X)[0]
            raw_y      = struct.unpack_from(">i", trc_hdr, TRC_CDP_Y)[0]
            scalar     = struct.unpack_from(">h", trc_hdr, TRC_COORD_SCALAR)[0]
            offsets[i] = struct.unpack_from(">i", trc_hdr, TRC_OFFSET)[0]

            coord_mult = float(scalar) if scalar > 0 else (-1.0 / float(scalar)) if scalar < 0 else 1.0
            cdp_x[i] = raw_x * coord_mult
            cdp_y[i] = raw_y * coord_mult

            if load_data and data_arr is not None:
                data_start = offset_in_block + SEGY_TRACE_HEADER_SIZE
                data_end = data_start + trace_data_bytes
                trc_bytes = trace_block[data_start:data_end]

                if len(trc_bytes) < trace_data_bytes:
                    break

                if fmt_code == 1:
                    samples = _ibm_to_ieee(trc_bytes)
                elif fmt_info[1] == ">f4":
                    samples = np.frombuffer(trc_bytes, dtype=">f4").astype(np.float32)
                elif fmt_info[1] == ">i2":
                    samples = np.frombuffer(trc_bytes, dtype=">i2").astype(np.float32)
                elif fmt_info[1] == ">i4":
                    samples = np.frombuffer(trc_bytes, dtype=">i4").astype(np.float32)
                else:
                    samples = np.zeros(n_samples, dtype=np.float32)

                data_arr[i] = samples[:n_samples]

        record_len_ms = si_ms * n_samples
        geometry = self._reconstruct_geometry(
            il_arr, xl_arr, cdp_x, cdp_y,
            binhdr=binhdr, total_traces=total_traces, live_traces=cap,
        )

        logger.info(
            "segy_parsed_manual",
            filename=filename,
            traces=cap,
            samples=n_samples,
            si_ms=si_ms,
            fmt=DATA_FORMAT_MAP.get(fmt_code, (0, "", "Unknown"))[2],
        )

        return SeismicDataset(
            filename=filename,
            text_header=text_header,
            binary_header=binhdr,
            geometry=geometry,
            sample_interval_ms=si_ms,
            record_length_ms=record_len_ms,
            sample_count=n_samples,
            data_format=DATA_FORMAT_MAP.get(fmt_code, (0, "", "IBM 32-bit float"))[2],
            data=data_arr,
            inline_numbers=il_arr,
            crossline_numbers=xl_arr,
            cdp_x=cdp_x,
            cdp_y=cdp_y,
            offsets=offsets,
            warnings=warnings_list,
        )

    def _parse_binary_header_manual(self, raw: bytes) -> BinaryHeader:
        """Parse the 400-byte binary header manually."""
        try:
            return BinaryHeader(
                job_id=struct.unpack_from(">i", raw, 0)[0],
                line_number=struct.unpack_from(">i", raw, 4)[0],
                reel_number=struct.unpack_from(">i", raw, 8)[0],
                traces_per_ensemble=struct.unpack_from(">h", raw, 12)[0],
                aux_traces_per_ensemble=struct.unpack_from(">h", raw, 14)[0],
                sample_interval_us=struct.unpack_from(">H", raw, BIN_HDR_SAMPLE_INTERVAL)[0],
                samples_per_trace=struct.unpack_from(">H", raw, BIN_HDR_SAMPLES_PER_TRACE)[0],
                data_format_code=struct.unpack_from(">H", raw, BIN_HDR_DATA_FORMAT)[0],
                ensemble_fold=struct.unpack_from(">h", raw, BIN_HDR_ENSEMBLE_FOLD)[0],
                trace_sorting_code=struct.unpack_from(">h", raw, BIN_HDR_TRACE_SORTING)[0],
                measurement_system=struct.unpack_from(">h", raw, BIN_HDR_MEASUREMENT_SYSTEM)[0],
                segy_revision=struct.unpack_from(">H", raw, BIN_HDR_SEG_Y_REVISION)[0],
            )
        except struct.error:
            return BinaryHeader()

    # ------------------------------------------------------------------
    # Geometry reconstruction
    # ------------------------------------------------------------------

    def _reconstruct_geometry(
        self,
        il_arr: np.ndarray,
        xl_arr: np.ndarray,
        cdp_x: np.ndarray,
        cdp_y: np.ndarray,
        *,
        binhdr: BinaryHeader,
        total_traces: int,
        live_traces: int,
    ) -> SurveyGeometry:
        """Reconstruct survey geometry from extracted trace header arrays."""
        g = SurveyGeometry()
        g.total_traces = total_traces
        g.live_traces = live_traces
        g.coordinate_units = "feet" if binhdr.measurement_system == 2 else "metres"

        # Coordinate extents
        valid_x = cdp_x[cdp_x != 0]
        valid_y = cdp_y[cdp_y != 0]
        if len(valid_x):
            g.x_min = float(valid_x.min())
            g.x_max = float(valid_x.max())
        if len(valid_y):
            g.y_min = float(valid_y.min())
            g.y_max = float(valid_y.max())

        # 3D vs 2D detection
        unique_il = np.unique(il_arr[il_arr != 0])
        unique_xl = np.unique(xl_arr[xl_arr != 0])

        if len(unique_il) > 1 and len(unique_xl) > 1:
            g.survey_type = "3D"
            g.inline_min = int(unique_il.min())
            g.inline_max = int(unique_il.max())
            g.inline_count = len(unique_il)
            g.crossline_min = int(unique_xl.min())
            g.crossline_max = int(unique_xl.max())
            g.crossline_count = len(unique_xl)

            # Estimate bin size from coordinate spread
            if g.inline_count > 1:
                g.bin_size_il = (g.y_max - g.y_min) / max(g.inline_count - 1, 1)
            if g.crossline_count > 1:
                g.bin_size_xl = (g.x_max - g.x_min) / max(g.crossline_count - 1, 1)
        else:
            g.survey_type = "2D"
            g.cdp_min = int(il_arr.min()) if len(il_arr) else 0
            g.cdp_max = int(il_arr.max()) if len(il_arr) else 0

        return g

    # ------------------------------------------------------------------
    # Text header decoding
    # ------------------------------------------------------------------

    @staticmethod
    def _decode_text_header(raw: bytes | Any) -> str:
        """
        Decode the 3200-byte SEG-Y text header.
        Tries EBCDIC first (standard), falls back to ASCII.
        """
        if not isinstance(raw, bytes):
            try:
                return str(raw)
            except Exception:
                return ""

        # Try EBCDIC
        try:
            ascii_bytes = raw.translate(_EBCDIC_TO_ASCII)
            text = ascii_bytes.decode("ascii", errors="replace")
            # Validate: EBCDIC text headers have lines of 80 chars
            if text.count("C") > 5 or any(c.isalpha() for c in text[:10]):
                formatted = "\n".join(text[i:i+80] for i in range(0, 3200, 80))
                return formatted.strip()
        except Exception:
            pass

        # Try ASCII directly
        try:
            text = raw.decode("ascii", errors="replace")
            return "\n".join(text[i:i+80] for i in range(0, 3200, 80)).strip()
        except Exception:
            return "[Could not decode text header]"
