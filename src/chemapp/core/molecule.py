"""SMILES のパースと分子オブジェクトの取り扱い。

RDKit の `Mol` を直接あちこちで扱うと UI 層まで RDKit 依存が滲むため、
ここで薄いラッパー `Molecule` に閉じ込める。パース失敗は例外ではなく
`Molecule.parse` の戻り値（`ok` フラグ）で表現し、UI 側で扱いやすくする。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from rdkit import Chem
from rdkit.Chem import AllChem


@dataclass
class Molecule:
    """パース済み分子。`ok=False` の場合 `mol` は None で `error` に理由が入る。"""

    smiles: str
    mol: Optional[Chem.Mol]
    ok: bool
    error: str = ""

    @property
    def canonical_smiles(self) -> str:
        if self.mol is None:
            return ""
        return Chem.MolToSmiles(self.mol)

    @classmethod
    def parse(cls, smiles: str) -> "Molecule":
        """SMILES 文字列から Molecule を生成する。

        サニタイズ（価数チェックや芳香族化）まで行い、失敗理由を保持する。
        """
        raw = (smiles or "").strip()
        if not raw:
            return cls(smiles=raw, mol=None, ok=False, error="SMILES が空です。")

        mol = Chem.MolFromSmiles(raw, sanitize=False)
        if mol is None:
            return cls(smiles=raw, mol=None, ok=False, error="SMILES を解釈できませんでした（構文エラー）。")

        try:
            Chem.SanitizeMol(mol)
        except Exception as exc:  # RDKit は多様な例外を投げるため広く捕捉する
            return cls(smiles=raw, mol=None, ok=False, error=f"構造の検証に失敗しました: {exc}")

        return cls(smiles=raw, mol=mol, ok=True)

    def with_2d_coords(self) -> Chem.Mol:
        """描画用に 2D 座標を付与した Mol のコピーを返す。"""
        if self.mol is None:
            raise ValueError("無効な分子には座標を付与できません。")
        m = Chem.Mol(self.mol)
        AllChem.Compute2DCoords(m)
        return m
