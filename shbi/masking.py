"""PII masking: personal data never leaves the laptop.

Three layers of protection:
1. Detect PII columns by name (customer_email, client_name, ...) AND by content
   (values that look like emails, phone numbers, or person names), so a renamed
   column is still caught.
2. Replace PII with consistent placeholders (<EMAIL_1>, <NAME_3>, ...). The mapping
   ("vault") stays local and is never sent.
3. A privacy gate scans every outbound LLM payload and blocks the call if anything
   that looks like PII is still in it. Masking can have bugs; the gate is the safety net.
"""
import re

import pandas as pd

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# Needs separators or parentheses, so prices like 736266.7899 are not mistaken for phones.
# Plain 10-digit phones are still caught: their values are registered from PII columns.
PHONE_RE = re.compile(
    r"(?<![\d.])(?:\+\d{1,3}[\s.-]?|00\d{1,2}[\s.-])?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}"
    r"(?:\s?(?:x|ext\.?)\s?\d+)?(?!\d)"
)
PERSON_NAME_RE = re.compile(r"^(?:[A-Z][a-z]+\.? )?[A-Z][a-z'\-]+(?: [A-Z][a-z'\-]+){1,2}(?: [A-Z]{2,3}| Jr\.| Sr\.)?$")

PII_NAME_HINTS = {
    "email": ("email", "mail"),
    "phone": ("phone", "tel", "mobile"),
    "name": ("name",),
}
NON_PII_NAME_COLUMNS = {"product", "product_name", "category", "city", "category_name"}


class PIILeakError(RuntimeError):
    """Raised when an outbound payload still contains personal data."""


class Masker:
    def __init__(self):
        self.vault: dict[str, str] = {}      # placeholder -> original (stays local)
        self._reverse: dict[str, str] = {}   # original -> placeholder
        self._counters: dict[str, int] = {}

    # ---- detection ------------------------------------------------------
    @staticmethod
    def detect_pii_columns(df: pd.DataFrame) -> dict[str, str]:
        """Return {column: kind} for columns that contain PII."""
        found = {}
        for col in df.columns:
            low = str(col).lower()
            if low in NON_PII_NAME_COLUMNS:
                continue
            kind = next((k for k, hints in PII_NAME_HINTS.items() if any(h in low for h in hints)), None)
            if kind is None:
                sample = df[col].dropna().astype(str).head(50)
                if len(sample):
                    if sample.str.fullmatch(EMAIL_RE).mean() > 0.6:
                        kind = "email"
                    elif sample.str.fullmatch(PHONE_RE).mean() > 0.6:
                        kind = "phone"
                    elif sample.str.match(PERSON_NAME_RE).mean() > 0.6:
                        kind = "name"
            if kind:
                found[col] = kind
        return found

    # ---- masking --------------------------------------------------------
    def _token(self, original: str, kind: str) -> str:
        if original in self._reverse:
            return self._reverse[original]
        self._counters[kind] = self._counters.get(kind, 0) + 1
        token = f"<{kind.upper()}_{self._counters[kind]}>"
        self.vault[token] = original
        self._reverse[original] = token
        return token

    def register(self, original: str, kind: str) -> str:
        return self._token(str(original), kind)

    def mask_text(self, text: str) -> str:
        """Mask PII inside free text (error messages, data values)."""
        if not isinstance(text, str):
            return text
        for original, token in sorted(self._reverse.items(), key=lambda kv: -len(kv[0])):
            if original and original in text:
                text = text.replace(original, token)
        text = EMAIL_RE.sub(lambda m: self._token(m.group(), "email"), text)
        text = PHONE_RE.sub(lambda m: self._token(m.group(), "phone"), text)
        return text

    def register_dataframe(self, df: pd.DataFrame) -> dict[str, str]:
        """Register every PII value in the batch so the gate can catch any leak."""
        pii_cols = self.detect_pii_columns(df)
        for col, kind in pii_cols.items():
            for v in df[col].dropna().astype(str).unique():
                self._token(v, kind)
        return pii_cols

    def column_profile(self, df: pd.DataFrame, n_samples: int = 3) -> list[dict]:
        """Masked column profile for the LLM: name, dtype, a few sample values."""
        pii_cols = self.register_dataframe(df)
        profile = []
        for col in df.columns:
            values = df[col].dropna().astype(str).drop_duplicates().head(n_samples).tolist()
            if col in pii_cols:
                values = [self._token(v, pii_cols[col]) for v in values]
            else:
                values = [self.mask_text(v) for v in values]
            profile.append({
                "name": col,
                "dtype": str(df[col].dtype),
                "pii": pii_cols.get(col),
                "samples": values,
            })
        return profile

    def unmask(self, text: str) -> str:
        for token, original in self.vault.items():
            text = text.replace(token, original)
        return text

    # ---- privacy gate ---------------------------------------------------
    def find_leaks(self, payload: str) -> list[str]:
        leaks = [m.group() for m in EMAIL_RE.finditer(payload)]
        leaks += [m.group() for m in PHONE_RE.finditer(payload)]
        leaks += [orig for orig in self._reverse if len(orig) > 3 and orig in payload]
        return sorted(set(leaks))

    def assert_no_pii(self, payload: str):
        leaks = self.find_leaks(payload)
        if leaks:
            raise PIILeakError(f"Blocked LLM call: {len(leaks)} PII value(s) found in payload")
