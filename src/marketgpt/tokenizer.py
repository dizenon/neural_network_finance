"""Tokenizer v1: fixed, analytic, shared by all models (design §7).

A bar becomes two tokens:
  * a return token (129 values): the log return divided by the instrument's own causal EWMA
    volatility, bucketed into equal-probability bins of a standardized Student-t, plus ZERO;
  * a volume token (17 values): log volume relative to its EWMA mean, 16 bins plus NA.
The mapping is exactly invertible for generation: `advance` updates state with the same
formulas `encode_series` uses.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats

from .constants import MarketGPTError


@dataclass(frozen=True)
class TokenizerSpec:
    version: str = "v1"
    K: int = 64
    nu: float = 5.0
    z_clip: float = 8.0
    zero_z: float = 1e-6
    vol_lambda: float = 0.94
    warmup: int = 64
    min_nonzero_warmup: int = 10
    warmup_nonzero_eps: float = 1e-12
    sigma_floor: float = 1e-6
    Q: int = 16
    u_scale: float = 0.6
    u_clip: float = 5.0
    volume_lambda: float = 0.95
    table_size: int = 256

    @property
    def n_ret(self) -> int:
        return 2 * self.K + 1

    @property
    def zero_token(self) -> int:
        return self.K

    @property
    def n_vol_in(self) -> int:
        return self.Q + 1

    @property
    def na_token(self) -> int:
        return self.Q

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TokenizerSpec":
        return cls(**d)


@dataclass
class Encoded:
    bar_index: np.ndarray  # int64 index into the input arrays
    ts: np.ndarray  # int64
    ret_tok: np.ndarray  # uint8
    vol_tok: np.ndarray  # uint8
    z: np.ndarray  # float64
    u: np.ndarray  # float64, NaN if NA
    close: np.ndarray  # float64
    sigma: np.ndarray  # float64, post-update
    m: np.ndarray  # float64, post-update, NaN if undefined

    def __len__(self) -> int:
        return len(self.ret_tok)


def _build_tables(lo: np.ndarray, hi: np.ndarray, cdf, ppf, size: int) -> np.ndarray:
    p_lo, p_hi = cdf(lo), cdf(hi)
    frac = np.arange(size + 1) / size
    tab = ppf(p_lo[:, None] + frac[None, :] * (p_hi - p_lo)[:, None])
    tab[:, 0] = lo
    tab[:, -1] = hi
    return tab


def _interp_tables(tab: np.ndarray, rows: np.ndarray, uu: np.ndarray) -> np.ndarray:
    size = tab.shape[1] - 1
    uu = np.clip(np.asarray(uu, dtype=np.float64), 1e-6, 1 - 1e-6)
    x = uu * size
    i = np.minimum(np.floor(x).astype(np.int64), size - 1)
    f = x - i
    lo = tab[rows, i]
    return lo + f * (tab[rows, i + 1] - lo)


class Tokenizer:
    def __init__(self, spec: TokenizerSpec | None = None):
        self.spec = spec or TokenizerSpec()
        s = self.spec
        scale = np.sqrt((s.nu - 2) / s.nu)
        self._cdf = lambda x: stats.t.cdf(np.asarray(x) / scale, s.nu)
        self._ppf = lambda p: scale * stats.t.ppf(p, s.nu)

        # return bins (§7.3)
        self.ret_edges = self._ppf(0.5 + 0.5 * np.arange(1, s.K) / s.K)
        self.ret_lo = np.concatenate([[s.zero_z], self.ret_edges])
        self.ret_hi = np.concatenate([self.ret_edges, [s.z_clip]])
        # volume bins (§7.4)
        self.vol_edges = s.u_scale * self._ppf(np.arange(1, s.Q) / s.Q)
        self.vol_lo = np.concatenate([[-s.u_clip], self.vol_edges])
        self.vol_hi = np.concatenate([self.vol_edges, [s.u_clip]])
        # decode tables (§7.5)
        self.tab_ret = _build_tables(self.ret_lo, self.ret_hi, self._cdf, self._ppf, s.table_size)
        u_cdf = lambda x: self._cdf(np.asarray(x) / s.u_scale)  # noqa: E731
        u_ppf = lambda p: s.u_scale * self._ppf(p)  # noqa: E731
        self.tab_vol = _build_tables(self.vol_lo, self.vol_hi, u_cdf, u_ppf, s.table_size)

    # ---------------------------------------------------------------- token mapping
    def ret_token(self, z) -> np.ndarray:
        s = self.spec
        z = np.atleast_1d(np.asarray(z, dtype=np.float64))
        j = np.searchsorted(self.ret_edges, np.abs(z), side="right")
        tok = np.where(z > 0, s.K + 1 + j, s.K - 1 - j)
        tok = np.where(np.abs(z) < s.zero_z, s.K, tok)
        return tok.astype(np.int64)

    def vol_token(self, u) -> np.ndarray:
        u = np.atleast_1d(np.asarray(u, dtype=np.float64))
        return np.searchsorted(self.vol_edges, u, side="right").astype(np.int64)

    def decode_ret(self, tok, uu) -> np.ndarray:
        s = self.spec
        tok = np.atleast_1d(np.asarray(tok, dtype=np.int64))
        pos = tok > s.K
        j = np.where(pos, tok - (s.K + 1), (s.K - 1) - tok)
        j = np.clip(j, 0, s.K - 1)
        mag = _interp_tables(self.tab_ret, j, np.broadcast_to(uu, tok.shape))
        z = np.where(pos, mag, -mag)
        return np.where(tok == s.K, 0.0, z)

    def decode_vol(self, tok, uu) -> np.ndarray:
        tok = np.atleast_1d(np.asarray(tok, dtype=np.int64))
        rows = np.clip(tok, 0, self.spec.Q - 1)
        return _interp_tables(self.tab_vol, rows, np.broadcast_to(uu, tok.shape))

    def decode_ret_mid(self, tok) -> np.ndarray:
        return self.decode_ret(tok, 0.5)

    def decode_vol_mid(self, tok) -> np.ndarray:
        return self.decode_vol(tok, 0.5)

    # ---------------------------------------------------------------- encoding (§7.6)
    def encode_series(self, ts, close, volume=None, has_volume: bool = True) -> Encoded:
        s = self.spec
        close = np.asarray(close, dtype=np.float64)
        n = len(close)
        ts = np.asarray(ts, dtype=np.int64) if ts is not None else np.arange(n, dtype=np.int64)
        if volume is None:
            volume = np.full(n, np.nan)
            has_volume = False
        volume = np.asarray(volume, dtype=np.float64)
        lam, lam_m, C, U = s.vol_lambda, s.volume_lambda, s.z_clip, s.u_clip
        ZERO, NA = s.K, s.Q
        edges_r, edges_v = self.ret_edges, self.vol_edges

        rec_t, rec_rt, rec_vt, rec_z, rec_u, rec_sig, rec_m = [], [], [], [], [], [], []
        if n == 0:
            return self._pack(ts, close, rec_t, rec_rt, rec_vt, rec_z, rec_u, rec_sig, rec_m)
        n_seen = 0
        nz: list[float] = []
        sigma = None
        m = None
        if has_volume and np.isfinite(volume[0]) and volume[0] > 0:
            m = float(np.log(volume[0]))
        logp = np.log(close)
        for t in range(1, n):
            r = float(logp[t] - logp[t - 1])
            if sigma is None:
                n_seen += 1
                if abs(r) > s.warmup_nonzero_eps:
                    nz.append(r)
                if n_seen >= s.warmup and len(nz) >= s.min_nonzero_warmup:
                    sigma = max(float(np.sqrt(np.mean(np.square(nz)))), s.sigma_floor)
                emit = False
                z = 0.0
                rt = ZERO
            else:
                z_raw = r / sigma
                if abs(z_raw) < s.zero_z:
                    rt, z = ZERO, 0.0
                else:
                    z = min(max(z_raw, -C), C)
                    j = int(np.searchsorted(edges_r, abs(z), side="right"))
                    rt = s.K + 1 + j if z > 0 else s.K - 1 - j
                    sigma = max(sigma * float(np.sqrt(lam + (1 - lam) * z * z)), s.sigma_floor)
                emit = True
            v = volume[t]
            if (not has_volume) or not (np.isfinite(v) and v > 0):
                vt, u = NA, np.nan
            elif m is None:
                m = float(np.log(v))
                vt, u = NA, np.nan
            else:
                u = min(max(float(np.log(v)) - m, -U), U)
                vt = int(np.searchsorted(edges_v, u, side="right"))
                m = m + (1 - lam_m) * u
            if emit:
                rec_t.append(t)
                rec_rt.append(rt)
                rec_vt.append(vt)
                rec_z.append(z)
                rec_u.append(u)
                rec_sig.append(sigma)
                rec_m.append(np.nan if m is None else m)
        return self._pack(ts, close, rec_t, rec_rt, rec_vt, rec_z, rec_u, rec_sig, rec_m)

    @staticmethod
    def _pack(ts, close, rec_t, rec_rt, rec_vt, rec_z, rec_u, rec_sig, rec_m) -> Encoded:
        idx = np.asarray(rec_t, dtype=np.int64)
        return Encoded(
            bar_index=idx,
            ts=ts[idx] if len(idx) else np.zeros(0, dtype=np.int64),
            ret_tok=np.asarray(rec_rt, dtype=np.uint8),
            vol_tok=np.asarray(rec_vt, dtype=np.uint8),
            z=np.asarray(rec_z, dtype=np.float64),
            u=np.asarray(rec_u, dtype=np.float64),
            close=close[idx] if len(idx) else np.zeros(0),
            sigma=np.asarray(rec_sig, dtype=np.float64),
            m=np.asarray(rec_m, dtype=np.float64),
        )

    # ---------------------------------------------------------------- generation update (§7.7)
    def advance(self, price, sigma, m, vol_active, rt, vt, uu_r, uu_v):
        """Vectorized inverse of one encoding step.

        Returns (price_new, sigma_new, m_new, volume, vt_out, z, u).
        """
        s = self.spec
        rt = np.asarray(rt, dtype=np.int64)
        vt = np.asarray(vt, dtype=np.int64)
        vol_active = np.asarray(vol_active, dtype=bool)
        z = self.decode_ret(rt, uu_r)
        price_new = price * np.exp(z * sigma)
        grown = np.maximum(sigma * np.sqrt(s.vol_lambda + (1 - s.vol_lambda) * z * z), s.sigma_floor)
        sigma_new = np.where(rt == s.K, sigma, grown)
        u = np.where(vol_active, self.decode_vol(vt, uu_v), np.nan)
        m_safe = np.where(vol_active, m, 0.0)
        volume = np.where(vol_active, np.exp(m_safe + np.nan_to_num(u)), np.nan)
        m_new = np.where(vol_active, m_safe + (1 - s.volume_lambda) * np.nan_to_num(u), m)
        vt_out = np.where(vol_active, vt, s.Q)
        return price_new, sigma_new, m_new, volume, vt_out, z, u


def check_same_spec(a: dict, b: dict, what: str) -> None:
    if a != b:
        raise MarketGPTError(f"tokenizer spec mismatch ({what}); rebuild datasets with the same version")
