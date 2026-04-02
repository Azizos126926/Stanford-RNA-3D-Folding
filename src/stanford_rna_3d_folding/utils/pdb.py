from __future__ import annotations

from pathlib import Path

import pandas as pd
from Bio.PDB import PDBParser


def parse_output_to_df(output, seq: str, target_id: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for i, res in enumerate(seq):
        row: dict[str, object] = {"ID": target_id, "resname": res, "resid": i + 1}
        for n in range(len(output)):
            row[f"x_{n + 1}"] = round(output[n, i, 0].item(), 3)
            row[f"y_{n + 1}"] = round(output[n, i, 1].item(), 3)
            row[f"z_{n + 1}"] = round(output[n, i, 2].item(), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def parse_pdb_to_df(pdb_file: str | Path, target_id: str) -> list[pd.DataFrame]:
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("rna", str(pdb_file))
    dfs: list[pd.DataFrame] = []
    for model in structure:
        for chain in model:
            chain_data: list[dict[str, object]] = []
            for residue in chain:
                if residue.get_resname() not in ["A", "U", "G", "C"]:
                    continue
                if "C1'" not in residue:
                    continue
                atom = residue["C1'"]
                xyz = atom.get_coord()
                resid = residue.get_id()[1]
                chain_data.append(
                    {
                        "ID": f"{target_id}_{resid}",
                        "resname": residue.get_resname(),
                        "resid": resid,
                        "x_1": xyz[0],
                        "y_1": xyz[1],
                        "z_1": xyz[2],
                    }
                )
            if chain_data:
                dfs.append(pd.DataFrame(chain_data))
    return dfs


def write_target_line(
    atom_name: str,
    atom_serial: int,
    residue_name: str,
    chain_id: str,
    residue_num: int,
    x_coord: float,
    y_coord: float,
    z_coord: float,
    occupancy: float = 1.0,
    b_factor: float = 0.0,
    atom_type: str = "P",
) -> str:
    return (
        f"ATOM  {atom_serial:>5d}  {atom_name:<5s} {residue_name:<3s} {chain_id:1s}{residue_num:>4d}    "
        f"{x_coord:>8.3f}{y_coord:>8.3f}{z_coord:>8.3f}{occupancy:>6.2f}{b_factor:>6.2f}           {atom_type}\n"
    )


def write_xyz_to_pdb(df: pd.DataFrame, pdb_file: str | Path, xyz_id: int = 1) -> int:
    resolved_cnt = 0
    with Path(pdb_file).open("w", encoding="utf-8") as target_file:
        for _, row in df.iterrows():
            x_coord = row[f"x_{xyz_id}"]
            y_coord = row[f"y_{xyz_id}"]
            z_coord = row[f"z_{xyz_id}"]
            if x_coord > -1e17 and y_coord > -1e17 and z_coord > -1e17:
                resolved_cnt += 1
                target_file.write(
                    write_target_line(
                        atom_name="C1'",
                        atom_serial=int(row["resid"]),
                        residue_name=str(row["resname"]),
                        chain_id="A",
                        residue_num=int(row["resid"]),
                        x_coord=float(x_coord),
                        y_coord=float(y_coord),
                        z_coord=float(z_coord),
                        atom_type="C",
                    )
                )
    return resolved_cnt
