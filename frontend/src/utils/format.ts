/** Format a number that may be missing. */
export const formatNumber = (value: number | null | undefined, digits = 4, missing = '—'): string =>
  value?.toFixed(digits) ?? missing;

export const errorMessage = (error: unknown, fallback: string): string =>
  error instanceof Error && error.message ? error.message : fallback;

export const formatPercent = (share: number, digits = 1): string => `${(share * 100).toFixed(digits)}%`;

/** A probability change in percentage points, with its sign. */
export const formatPoints = (effect: number): string => `${effect > 0 ? '+' : ''}${(effect * 100).toFixed(1)}`;

/** Feature values range from 0.00001 to thousands. */
export const formatValue = (value: number): string =>
  value !== 0 && Math.abs(value) < 1e-6 ? '≈0' : value.toLocaleString('en-US', Math.abs(value) >= 100 ? { maximumFractionDigits: 0 } : { maximumSignificantDigits: 3 });

export const parseProductId = (text: string): number | null => (/^[1-9]\d*$/.test(text.trim()) ? Number(text) : null);
