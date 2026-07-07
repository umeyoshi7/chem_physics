"""pH ごとのイオン化状態と化学種（電荷状態）分布の計算。

Henderson-Hasselbalch 則に基づき、各解離基の pKa から
「どの部位が・どの pH 域で・どのイオン形になるか」（イオン化率曲線）と、
分子全体の正味電荷ごとの存在割合（化学種分布）を与える。
全解離基を独立とみなす近似で、部位間の相互作用は含まない。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

from .pka import ACID, IonizableSite, PKaResult


def make_ph_axis(ph_min: float = 0.0, ph_max: float = 14.0, n_points: int = 141) -> List[float]:
    """pH の等間隔グリッドを返す。"""
    return [ph_min + (ph_max - ph_min) * i / (n_points - 1) for i in range(n_points)]


def ionized_fraction(site: IonizableSite, ph: float) -> float:
    """その部位がイオン化している割合（0..1）。

    酸: 解離して A⁻ になっている割合 = 1 / (1 + 10^(pKa − pH))
    塩基: プロトン化して BH⁺ になっている割合 = 1 / (1 + 10^(pH − pKa))
    """
    if site.kind == ACID:
        return 1.0 / (1.0 + 10.0 ** (site.pka - ph))
    return 1.0 / (1.0 + 10.0 ** (ph - site.pka))


def net_charge_at(pka_result: PKaResult, ph: float) -> float:
    """その pH での平均正味電荷（+: 陽イオン性 / −: 陰イオン性）。"""
    charge = 0.0
    for s in pka_result.sites:
        f = ionized_fraction(s, ph)
        charge += f if s.kind != ACID else -f
    return charge


@dataclass
class SiteIonizationCurve:
    """1 解離部位のイオン化率 vs pH 曲線。"""

    site: IonizableSite
    label: str
    fraction: List[float]  # 0..1


def site_ionization_curves(
    pka_result: PKaResult,
    ph_min: float = 0.0,
    ph_max: float = 14.0,
    n_points: int = 141,
) -> tuple[List[float], List[SiteIonizationCurve]]:
    """全解離部位について「イオン化率 vs pH」曲線を返す。

    どの官能基が・どの pH 域で・どのイオン形（A⁻ / BH⁺）になるかを
    部位ごとに示すためのデータ。
    """
    ph_axis = make_ph_axis(ph_min, ph_max, n_points)
    curves: List[SiteIonizationCurve] = []
    for s in pka_result.sites:
        form = "A⁻(解離)" if s.kind == ACID else "BH⁺(プロトン化)"
        label = f"{s.group} pKa {s.pka:.1f} → {form}"
        curves.append(
            SiteIonizationCurve(
                site=s,
                label=label,
                fraction=[ionized_fraction(s, p) for p in ph_axis],
            )
        )
    return ph_axis, curves


@dataclass
class SpeciesCurve:
    label: str
    fraction: List[float]  # 0..1
    charge: int = 0        # その化学種の正味電荷（並び順・塩形の判定に使う）
    zwitter: bool = False  # 正味電荷 0 だが酸・塩基がイオン化している両性イオンか


def _count_distribution(fractions: Sequence[float]) -> List[float]:
    """独立な各部位のイオン化確率から「イオン化している部位数」の分布を返す。

    dist[k] = ちょうど k 個の部位がイオン化している確率（ベルヌーイ変数の畳み込み）。
    """
    dist = [1.0]
    for f in fractions:
        nxt = [0.0] * (len(dist) + 1)
        for k, p in enumerate(dist):
            nxt[k] += p * (1.0 - f)
            nxt[k + 1] += p * f
        dist = nxt
    return dist


def species_distribution(
    pka_result: PKaResult,
    ph_min: float = 0.0,
    ph_max: float = 14.0,
    n_points: int = 141,
    min_fraction: float = 0.01,
) -> tuple[List[float], List[SpeciesCurve]]:
    """pH に対する化学種（電荷状態）の存在割合を返す。

    全解離基を独立とみなし、各 pH で
    「塩基 nb 個がプロトン化 × 酸 na 個が解離」した状態の確率を畳み込みで求め、
    正味電荷 z = nb − na ごとに集計する（z = 0 は中性種と両性イオンに分けて表示）。
    これにより +2 → +1 → 0 → −1 … の多段プロトン化が正しく表現され、
    「pH 4 以下では 2 価陽イオン（＝2塩酸塩に相当）が優勢」のような判断ができる。
    最大存在割合が min_fraction 未満の曲線は省く。
    """
    acids = pka_result.acids
    bases = pka_result.bases
    ph_axis = make_ph_axis(ph_min, ph_max, n_points)

    # {(nb, na): [pH ごとの存在割合]}
    states: dict[tuple[int, int], List[float]] = {}
    for i, p in enumerate(ph_axis):
        dist_b = _count_distribution([ionized_fraction(s, p) for s in bases])
        dist_a = _count_distribution([ionized_fraction(s, p) for s in acids])
        for nb, pb in enumerate(dist_b):
            for na, pa in enumerate(dist_a):
                key = (nb, na)
                if key not in states:
                    states[key] = [0.0] * len(ph_axis)
                states[key][i] = pb * pa

    # 正味電荷ごとに集計（z=0 は「完全中性」と「両性イオン」を区別）。
    merged: dict[tuple[int, bool], List[float]] = {}
    for (nb, na), frac in states.items():
        z = nb - na
        zwitter = z == 0 and nb > 0
        key = (z, zwitter)
        if key not in merged:
            merged[key] = [0.0] * len(ph_axis)
        merged[key] = [a + b for a, b in zip(merged[key], frac)]

    curves: List[SpeciesCurve] = []
    for (z, zwitter), frac in sorted(merged.items(), key=lambda kv: -kv[0][0]):
        if max(frac) < min_fraction:
            continue
        curves.append(
            SpeciesCurve(_charge_label(z, zwitter), frac, charge=z, zwitter=zwitter)
        )
    return ph_axis, curves


def _charge_label(z: int, zwitter: bool) -> str:
    if z > 0:
        return f"陽イオン {z:+d}（塩基 {z} 個がプロトン化）"
    if z < 0:
        return f"陰イオン {z:+d}（酸 {-z} 個が解離）"
    if zwitter:
        return "両性イオン ±0（酸・塩基が同数イオン化）"
    return "中性種（イオン化なし）"


@dataclass
class DominantRegion:
    """ある pH 範囲で最も優勢な化学種。塩形の目安の表示に使う。"""

    ph_lo: float
    ph_hi: float
    label: str
    charge: int
    zwitter: bool = False

    @property
    def salt_hint(self) -> str:
        """対イオンを HCl / Na と仮定した場合の塩形の目安。"""
        if self.charge > 0:
            return f"{self.charge}塩酸塩に相当（HCl 塩の場合）"
        if self.charge < 0:
            return f"{-self.charge}Na 塩に相当（Na 塩の場合）"
        if self.zwitter:
            return "両性イオン（塩形は結晶化条件に依存）"
        return "フリー体（中性）"


def dominant_species_regions(
    ph_axis: Sequence[float], curves: Sequence[SpeciesCurve]
) -> List[DominantRegion]:
    """pH 軸上で優勢な化学種が切り替わる区間を列挙する。"""
    if not curves:
        return []
    regions: List[DominantRegion] = []
    start = ph_axis[0]
    prev = max(curves, key=lambda c: c.fraction[0])
    for i, p in enumerate(ph_axis[1:], start=1):
        cur = max(curves, key=lambda c: c.fraction[i])
        if cur is not prev:
            # 切り替わり点は前後の中点で近似。
            mid = (ph_axis[i - 1] + p) / 2.0
            regions.append(
                DominantRegion(start, mid, prev.label, prev.charge, prev.zwitter)
            )
            start, prev = mid, cur
    regions.append(
        DominantRegion(start, ph_axis[-1], prev.label, prev.charge, prev.zwitter)
    )
    return regions
