import os
import numpy as np
import pandas as pd

DATA_DIR = r"C:/kiranmayee/MTech/TachyCardia/mitbih_database"
RECORDS = ['100','101','102','103','104','105','106','107','108','109',
           '111','112','113','114','115','116','117','118','119','121',
           '122','123','124','200','201','202','203','205','207','208',
           '209','210','212','213','214','215','217','219','220','221',
           '222','223','228','230','231','232','233','234']

def load_annotations_txt(record_id):
    path = os.path.join(DATA_DIR, f"{record_id}annotations.txt")
    r_peaks, symbols = [], []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("Time"):  # skip header
                continue
            parts = line.split()
            try:
                # second column is sample index
                sample = int(parts[1])
                # third column is like "(N", "(V", "(SBR"
                symbol = parts[2].strip("()")  # remove parentheses
                r_peaks.append(sample)
                symbols.append(symbol)
            except Exception as e:
                # skip malformed lines
                continue
    return np.array(r_peaks, dtype=int), np.array(symbols, dtype=str)

r_peaks, symbols = load_annotations_txt("234")
print(r_peaks[:10], symbols[:10])
