from __future__ import annotations

import numpy as np


def _hadamard(size: int) -> np.ndarray:
    """Build a Sylvester-Hadamard matrix.

    Args:
        size: Number of rows and columns. Must be a power of two.

    Returns:
        A square float64 Hadamard matrix.
    """
    matrix = np.array([[1]], dtype=np.float64)
    while matrix.shape[0] < size:
        matrix = np.block(
            [[matrix, matrix], [matrix, -matrix]]
        )
    return matrix


def _parity(values: np.ndarray) -> np.ndarray:
    """Calculate the parity of the set bits in each value.

    Args:
        values: Integer values to evaluate.

    Returns:
        A uint8 array containing zero for even parity and one for odd parity.
    """
    folded = np.asarray(values, dtype=np.uint32).copy()
    folded ^= folded >> 16
    folded ^= folded >> 8
    folded ^= folded >> 4
    return np.array(
        [0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0],
        dtype=np.uint8,
    )[folded & 0xF]


def _pair_xor_counts(
    size: int,
    row_offset: int,
    column_offset: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Count flattened-pixel XOR values for neighboring pixel pairs.

    Args:
        size: Side length of the square image.
        row_offset: Neighbor displacement along the row axis.
        column_offset: Neighbor displacement along the column axis.

    Returns:
        A tuple of unique flattened-index XOR values and their frequencies.
    """
    rows, columns = np.mgrid[0:size, 0:size]
    target_rows = rows + row_offset
    target_columns = columns + column_offset
    valid = (
        (target_rows >= 0)
        & (target_rows < size)
        & (target_columns >= 0)
        & (target_columns < size)
    )
    source = rows[valid] + columns[valid] * size
    target = target_rows[valid] + target_columns[valid] * size
    return np.unique(source ^ target, return_counts=True)


def _mismatch_scores(
    row_indices: np.ndarray,
    xor_values: np.ndarray,
    counts: np.ndarray,
) -> np.ndarray:
    """Count Hadamard sign changes over weighted pixel pairs.

    Args:
        row_indices: Sylvester-Hadamard row indices to score.
        xor_values: XOR values describing the pixel pairs.
        counts: Frequency of each XOR value.

    Returns:
        The weighted sign-change count for each row index.
    """
    parity = _parity(row_indices[:, None] & xor_values[None, :])
    return parity @ counts.astype(np.int64)


def _ascending_inertia_indices(size: int, rows: np.ndarray) -> np.ndarray:
    """Rank Hadamard rows by exact mean GLCM contrast.

    Args:
        size: Side length of each square pattern.
        rows: Sylvester-Hadamard row indices to rank.

    Returns:
        Row indices sorted by ascending mean GLCM contrast. Integer scores
        preserve exact ties for deterministic stable sorting.
    """
    weighted_score = np.zeros(rows.size, dtype=np.int64)
    pair_histograms = [
        _pair_xor_counts(size, row_offset, column_offset)
        for row_offset, column_offset in (
            (0, 1),
            (-1, 1),
            (-1, 0),
            (-1, -1),
        )
    ]
    common_denominator = int(
        np.lcm.reduce([counts.sum() for _, counts in pair_histograms])
    )
    for xor_values, counts in pair_histograms:
        mismatches = _mismatch_scores(rows, xor_values, counts)
        weighted_score += mismatches * (
            common_denominator // int(counts.sum())
        )
    return np.argsort(weighted_score, kind="stable")


def orderings_for_size(size: int) -> dict[str, np.ndarray]:
    """Calculate all four orderings without building the full matrix.

    Args:
        size: Side length of the square image; must be a power of two greater
            than one.

    Returns:
        A mapping from the method codes ``cc``, ``as``, ``tg``, and ``ai`` to
        row-index permutations.

    Raises:
        ValueError: If ``size`` is not a power of two greater than one.
    """
    if size < 2 or size & (size - 1):
        raise ValueError("Image size must be a power of two greater than one")

    pixel_count = size * size
    # All scores below are derived from row indices; no full dense Hadamard matrix is needed.
    rows = np.arange(pixel_count, dtype=np.uint32)

    # CC is a horizontal-roughness proxy: horizontal score is primary and vertical score resolves ties.
    horizontal_xors, horizontal_counts = _pair_xor_counts(size, 1, 0)
    vertical_xors, vertical_counts = _pair_xor_counts(size, 0, 1)
    horizontal = 2 * _mismatch_scores(
        rows, horizontal_xors, horizontal_counts
    )
    vertical = 2 * _mismatch_scores(rows, vertical_xors, vertical_counts)

    cc = np.lexsort((rows, vertical, horizontal))
    # TG combines the horizontal and vertical roughness totals into one ascending score.
    tg = np.argsort(horizontal + vertical, kind="stable")

    # AI ranks patterns by mean GLCM contrast across the four implemented neighbor directions.
    ai = _ascending_inertia_indices(size, rows)

    # AS evaluates separable one-dimensional spectra and uses the strongest non-DC peak distance.
    padded_size = max(256, size)
    start = (padded_size - size) // 2
    one_dimensional_patterns = np.zeros(
        (size, padded_size), dtype=np.float64
    )
    one_dimensional_patterns[:, start:start + size] = _hadamard(size)
    spectra = np.fft.fftshift(
        np.abs(np.fft.fft(one_dimensional_patterns, axis=1)),
        axes=1,
    )
    center = padded_size // 2
    row_y = rows % size
    row_x = rows // size
    spectrum_y = spectra[row_y]
    spectrum_x = spectra[row_x]
    peak_y = np.argmax(spectrum_y, axis=1)
    peak_x = np.argmax(spectrum_x, axis=1)
    dc_peak = (peak_y == center) & (peak_x == center)

    non_dc_spectra = spectra.copy()
    non_dc_spectra[:, center] = 0.0
    non_dc_y = np.argmax(non_dc_spectra[row_y], axis=1)
    non_dc_x = np.argmax(non_dc_spectra[row_x], axis=1)
    non_dc_y_value = non_dc_spectra[row_y, non_dc_y]
    non_dc_x_value = non_dc_spectra[row_x, non_dc_x]
    dc_y_value = spectrum_y[:, center]
    dc_x_value = spectrum_x[:, center]
    candidate_y_value = non_dc_y_value * dc_x_value
    candidate_x_value = dc_y_value * non_dc_x_value
    candidate_y_position = non_dc_y * padded_size + center
    candidate_x_position = center * padded_size + non_dc_x
    use_y_candidate = (candidate_y_value > candidate_x_value) | (
        (candidate_y_value == candidate_x_value)
        & (candidate_y_position < candidate_x_position)
    )
    peak_y = np.where(
        dc_peak,
        np.where(use_y_candidate, non_dc_y, center),
        peak_y,
    )
    peak_x = np.where(
        dc_peak,
        np.where(use_y_candidate, center, non_dc_x),
        peak_x,
    )
    scale_distance = np.hypot(peak_y - center, peak_x - center)
    ascending_scale_order = np.argsort(scale_distance, kind="stable")

    return {
        "cc": cc.astype(np.int64),
        "as": ascending_scale_order.astype(np.int64),
        "tg": tg.astype(np.int64),
        "ai": ai.astype(np.int64),
    }


def _patterns(h: np.ndarray) -> np.ndarray:
    """Reshape flattened Hadamard rows into square two-dimensional patterns.

    Args:
        h: A matrix whose rows are flattened patterns.

    Returns:
        Patterns reshaped in Fortran order, preserving the simulator's pixel
        indexing convention.

    Raises:
        ValueError: If the number of columns is not a perfect square.
    """
    size = int(round(np.sqrt(h.shape[1])))
    if size * size != h.shape[1]:
        raise ValueError("Hadamard rows must represent square patterns")
    return h.reshape(h.shape[0], size, size, order="F")


def cake_cutting(h: np.ndarray) -> np.ndarray:
    """Order rows using the repository's cake-cutting-inspired proxy.

    This proxy ranks patterns primarily by horizontal roughness and uses
    vertical roughness as a tie-breaker. It does not reproduce the
    reference-specific Cake Cutting permutation.

    Args:
        h: Hadamard matrix with rows representing flattened square patterns.

    Returns:
        Row indices sorted by the proxy's roughness ordering.

    Raises:
        ValueError: If the patterns cannot be reshaped into squares.
    """
    patterns = _patterns(h)
    values = np.arange(h.shape[0], dtype=np.int64)
    horizontal = np.abs(np.diff(patterns, axis=1)).sum(axis=(1, 2))
    vertical = np.abs(np.diff(patterns, axis=2)).sum(axis=(1, 2))
    return values[np.lexsort((values, vertical, horizontal))]


def total_gradient(h: np.ndarray) -> np.ndarray:
    """Order patterns by ascending combined spatial gradient.

    Args:
        h: Hadamard matrix with rows representing flattened square patterns.

    Returns:
        Row indices sorted by total horizontal and vertical gradient.

    Raises:
        ValueError: If the patterns cannot be reshaped into squares.
    """
    patterns = _patterns(h)
    horizontal = np.abs(np.diff(patterns, axis=1)).sum(axis=(1, 2))
    vertical = np.abs(np.diff(patterns, axis=2)).sum(axis=(1, 2))
    energy = horizontal + vertical
    return np.argsort(energy, kind="stable")


def ascending_inertia(h: np.ndarray) -> np.ndarray:
    """Order Sylvester-Hadamard rows by ascending mean GLCM contrast.

    Args:
        h: Sylvester-Hadamard matrix with square-pattern rows.

    Returns:
        Row indices sorted by exact mean contrast across four GLCM directions.

    Raises:
        ValueError: If the patterns cannot be reshaped into squares.
    """
    _patterns(h)
    return _ascending_inertia_indices(
        int(round(np.sqrt(h.shape[1]))),
        np.arange(h.shape[0], dtype=np.uint32),
    )


def ascending_scale(h: np.ndarray) -> np.ndarray:
    """Order patterns by the distance of their strongest non-DC Fourier peak.

    Each square pattern is zero-padded to at least 256 pixels per dimension
    before its Fourier spectrum is evaluated.

    Args:
        h: Hadamard matrix with rows representing flattened square patterns.

    Returns:
        Row indices sorted by ascending peak distance from the DC component.

    Raises:
        ValueError: If the patterns cannot be reshaped into squares.
    """
    patterns = _patterns(h)
    size = patterns.shape[1]
    padded_size = max(256, size)
    distances = np.empty(h.shape[0], dtype=np.float64)
    for index, pattern in enumerate(patterns):
        padded = np.zeros((padded_size, padded_size), dtype=np.float64)
        start = (padded_size - size) // 2
        padded[start:start + size, start:start + size] = pattern
        spectrum = np.fft.fftshift(np.abs(np.fft.fft2(padded)))
        spectrum[padded_size // 2, padded_size // 2] = 0.0
        peak_y, peak_x = np.unravel_index(np.argmax(spectrum), spectrum.shape)
        distances[index] = np.hypot(
            peak_y - padded_size // 2,
            peak_x - padded_size // 2,
        )
    return np.argsort(distances, kind="stable")
