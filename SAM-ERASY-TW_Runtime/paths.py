"""三步结果目录：每步只写自己的产物。

REUSLT_01  抽路（01_SAM_ROAD / run.py 推理）
RESULT_02  分区（02_SEG）
RESULT_03  剔除明暗条纹（03_ERASE_TW）
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULT_01 = HERE / "REUSLT_01"
RESULT_02 = HERE / "RESULT_02"
RESULT_03 = HERE / "RESULT_03"
