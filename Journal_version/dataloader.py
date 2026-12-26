import numpy as np
import os
import pandas as pd
import torch
from torch.utils.data import Dataset


def label_separate(training_list):
    """Separate the two classes before splitting off validation cases."""
    list_0 = []
    list_1 = []
    for tl in training_list:
        tl_label = tl.split(',')[1].replace("]", '')
        if int(tl_label) == 0:
            list_0.append(tl)
        else:
            list_1.append(tl)
    return list_0, list_1


def read_bag(train_list, data_path):
    """Map each fold entry to its feature path and label."""
    patient_list = []
    label_list = []
    for t in train_list:
        patient = (t.split(',')[0].replace("[\'", '')).replace("\'", '')
        patient_path = os.path.join(data_path, 'pt_files', patient + '.pt')
        label = t.split(',')[1].replace("]", '')
        patient_list.append(patient_path)
        label_list.append(label)
    return patient_list, label_list


def load_clinical_features(clinical_csv_path):
    """Read the six encoded variables in model input order."""
    clinical_df = pd.read_csv(clinical_csv_path, dtype={'id': str})

    clinical_map = {}
    for _, row in clinical_df.iterrows():
        pid = row['id']
        clinical_feat = torch.tensor([
            row['budding'],
            row['lauren'],
            row['depth'],
            row['mm_status'],
            row['tsr'],
            row['tils']
        ], dtype=torch.float32)
        clinical_map[pid] = clinical_feat

    print(f"Loaded {len(clinical_map)} clinical records")
    return clinical_map


class m3MILClinicalDataset(Dataset):
    """Return three feature bags, a label and the pathological variables."""

    def __init__(self, df, clinical_map, default_clinical):
        self.df = df
        self.clinical_map = clinical_map
        self.default_clinical = default_clinical

        self.missing_count = sum(
            os.path.splitext(os.path.basename(path))[0] not in self.clinical_map
            for path in df['bag_a']
        )
        self.total_count = len(df)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        bag_path_a = row['bag_a']
        pid = os.path.splitext(os.path.basename(bag_path_a))[0]

        if pid in self.clinical_map:
            clinical_features = self.clinical_map[pid]
        else:
            clinical_features = torch.tensor([
                self.default_clinical['budding'],
                self.default_clinical['lauren'],
                self.default_clinical['depth'],
                self.default_clinical['mm_status'],
                self.default_clinical['tsr'],
                self.default_clinical['tils']
            ], dtype=torch.float32)

        features_a = torch.load(row['bag_a'])
        features_b = torch.load(row['bag_b'])
        features_c = torch.load(row['bag_c'])

        label = row['label']
        label = np.array(int(label))
        label = torch.from_numpy(label)
        label = label.long()

        return (
            features_a,
            features_b,
            features_c,
            label,
            clinical_features
        )

    def report_missing(self):
        """Report unmatched IDs before loading the feature bags."""
        if self.missing_count > 0:
            print(f"Warning: {self.missing_count}/{self.total_count} WSIs missing clinical features, using defaults")
        return self.missing_count
