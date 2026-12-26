"""Evaluate CSF-MIL and save patient probabilities and fold metrics."""

import csv
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    average_precision_score,
    precision_score,
    recall_score,
    roc_curve,
)
import torch
from torch.utils.data import DataLoader, Dataset

from dataloader import read_bag, load_clinical_features, m3MILClinicalDataset
from model import Siamese_Net, Attention_fea_2, Attention_fea, ClinicalModulateAllFeatures, Classifier_head
from utils_ import calculate_fbeta_score


class IndexedM3MILClinicalDataset(Dataset):
    """Append the source-row index so shuffle=True cannot detach predictions from IDs."""

    def __init__(self, base_dataset):
        self.base_dataset = base_dataset

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, index):
        bag_a, bag_b, bag_c, label, clinical_features = self.base_dataset[index]
        return bag_a, bag_b, bag_c, label, clinical_features, index


def parse_patient_ids(fold_items):
    """Extract IDs from fold-file values such as "['9', 0]"."""
    patient_ids = []
    for item in fold_items:
        match = re.search(r"'([^']+)'", item)
        if match:
            patient_ids.append(match.group(1))
    return patient_ids


def save_fold_predictions(patient_ids, labels, probabilities, predictions, fold_index,
                          output_dir='./evaluation'):
    """Write patient-level predictions."""
    if not (len(patient_ids) == len(labels) == len(probabilities) == len(predictions)):
        raise ValueError('Patient IDs, labels, probabilities, and predictions must have equal length.')

    prediction_table = pd.DataFrame({
        'patient_id': patient_ids,
        'true_label': labels,
        'predicted_probability': probabilities,
        'predicted_label': predictions,
        'fold': fold_index,
    })
    prediction_table.to_csv(
        os.path.join(output_dir, f'csf_mil_full_fold{fold_index}_predictions.csv'),
        index=False,
        encoding='utf-8-sig',
    )
    return prediction_table


if __name__ == '__main__':

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # Use one held-out fold per model or the same external cohort for all models.
    external = False
    if external:
        feature_path_a = 'features/external/5x'
        feature_path_b = 'features/external/10x'
        feature_path_c = 'features/external/20x'
        fold_path = 'label/5-fold_external.csv'
        clinical_csv_path = 'label/clinical_features_external.csv'
    else:
        feature_path_a = 'features/internal/5x'
        feature_path_b = 'features/internal/10x'
        feature_path_c = 'features/internal/20x'
        fold_path = 'label/5-fold_internal.csv'
        clinical_csv_path = 'label/clinical_features_internal.csv'

    output_dir = './evaluation/external' if external else './evaluation/internal'
    os.makedirs(output_dir, exist_ok=True)
    nw = 0 if os.name == 'nt' else 32

    # Default pathological-variable values, matching training
    DEFAULT_CLINICAL = {
        'budding': 0.0,
        'lauren': 0.0,
        'depth': 0.22,
        'mm_status': 1.0,
        'tsr': 0.3,
        'tils': 0.2,
    }

    clinical_map = load_clinical_features(clinical_csv_path)
    clinical_dim = 6

    csvfile = open(fold_path, encoding='UTF-8-sig')
    set_csv = csv.reader(csvfile)
    set_list = []

    # Lists for fold-level results
    acc_l = []
    auc_l = []
    precision_l = []
    recall_l = []
    specificity_l = []
    f1_l = []
    balanced_acc_l = []
    mcc_l = []
    pr_auc_l = []
    f2_l = []
    threshold_l = []
    fold_metric_rows = []
    all_fold_prediction_tables = []

    for i, rows in enumerate(set_csv):
        set_list.append(rows)
    csvfile.close()

    if external:
        test_list = set_list[0]
        set_list = [0, 1, 2, 3, 4]

    for fold_idx, s in enumerate(set_list):
        if not external:
            test_list = s

        test_patient_ids = parse_patient_ids(test_list)

        # Load test data
        test_patient_list_a, test_label_list_a = read_bag(test_list, feature_path_a)
        test_patient_list_b, test_label_list_b = read_bag(test_list, feature_path_b)
        test_patient_list_c, test_label_list_c = read_bag(test_list, feature_path_c)

        # Avoid producing a patient-level table if IDs and multiscale bags do not align.
        bag_lengths = [len(test_patient_list_a), len(test_patient_list_b), len(test_patient_list_c)]
        if len(test_patient_ids) != bag_lengths[0] or len(set(bag_lengths)) != 1:
            raise ValueError(
                f'Fold {fold_idx}: IDs in fold CSV={len(test_patient_ids)}; '
                f'5x/10x/20x bags={bag_lengths}.'
            )

        test_df = pd.DataFrame({
            'bag_a': test_patient_list_a,
            'bag_b': test_patient_list_b,
            'bag_c': test_patient_list_c,
            'label': test_label_list_a,
        })

        base_test_dataset = m3MILClinicalDataset(test_df, clinical_map, DEFAULT_CLINICAL)
        base_test_dataset.report_missing()
        test_dataset = IndexedM3MILClinicalDataset(base_test_dataset)
        test_num = len(test_dataset)

        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True, num_workers=nw)
        print('Fold:{}, test_patient:{}'.format(fold_idx, test_num))

        net_a = Attention_fea().to(device)
        net_b = Attention_fea().to(device)
        net_c = Attention_fea().to(device)
        net_sn = Siamese_Net().to(device)
        net_cs = Attention_fea_2().to(device)

        clinical_fusion = ClinicalModulateAllFeatures(
            clinical_dim=clinical_dim,
            feat_dim=64,
            cross_scale_dim=64,
            dropout=0.3,
        ).to(device)

        classifier_input_dim = clinical_fusion.get_fusion_dim()
        net_d = Classifier_head(input_dim=classifier_input_dim).to(device)

        if external and fold_idx in [0, 1, 2, 3, 4]:
            weights_path = './evaluation/weight_los_fold' + str(fold_idx) + '.pth'

        model = torch.load(weights_path, map_location=device)
        net_a.load_state_dict(model['net_a'])
        net_b.load_state_dict(model['net_b'])
        net_c.load_state_dict(model['net_c'])
        net_sn.load_state_dict(model['net_sn'])
        net_cs.load_state_dict(model['net_cs'])
        clinical_fusion.load_state_dict(model['clinical_fusion'])
        net_d.load_state_dict(model['net_d'])

        net_a.eval()
        net_b.eval()
        net_c.eval()
        net_sn.eval()
        net_cs.eval()
        clinical_fusion.eval()
        net_d.eval()

        result = {'patient': [], 'predict': [], 'label': [], 'bag_score': []}

        with torch.no_grad():
            for test_data in test_loader:
                test_bags_a, test_bags_b, test_bags_c, test_labels, clinical_feat, source_indices = test_data
                source_index = int(source_indices.item())
                patient_id = test_patient_ids[source_index]

                test_bags_a = test_bags_a.to(device)
                test_bags_b = test_bags_b.to(device)
                test_bags_c = test_bags_c.to(device)
                clinical_feat = clinical_feat.to(device)

                # Extract scale-specific features
                fea_a = net_a(test_bags_a)
                fea_b = net_b(test_bags_b)
                fea_c = net_c(test_bags_c)

                # Compute cross-scale feature
                fea_cs_a = net_sn(fea_a)
                fea_cs_b = net_sn(fea_b)
                fea_cs_c = net_sn(fea_c)
                cs_bag = torch.cat([1 * fea_cs_a, 1 * fea_cs_b, 1 * fea_cs_c], 0).unsqueeze(0)
                shared_feature = net_cs(cs_bag)

                # Fuse pathological variables with all image features
                fused_features = clinical_fusion(
                    clinical_feat,
                    fea_cs_a,
                    fea_cs_b,
                    fea_cs_c,
                    shared_feature,
                )
                bag_prob, predict_t = net_d(fused_features)

                result['patient'].append(patient_id)
                result['predict'].append(int(predict_t))
                result['label'].append(int(test_labels))
                result['bag_score'].append(float(bag_prob[0][0].cpu().numpy().tolist()))

        fpr, tpr, thresholds = roc_curve(result['label'], result['bag_score'], pos_label=1)
        cm = confusion_matrix(result['label'], result['predict'])
        tn, fp, fn, tp = cm.ravel()

        acc = accuracy_score(result['label'], result['predict'])
        acc_l.append(acc)
        precision = precision_score(result['label'], result['predict'])
        precision_l.append(precision)
        recall = recall_score(result['label'], result['predict'])
        recall_l.append(recall)
        f1 = f1_score(result['label'], result['predict'])
        f1_l.append(f1)
        specificity = tn / (fp + tn) if (fp + tn) > 0 else 0
        specificity_l.append(specificity)
        balanced_acc = balanced_accuracy_score(result['label'], result['predict'])
        balanced_acc_l.append(balanced_acc)
        mcc = matthews_corrcoef(result['label'], result['predict'])
        mcc_l.append(mcc)
        pr_auc = average_precision_score(result['label'], result['bag_score'])
        pr_auc_l.append(pr_auc)
        f2 = calculate_fbeta_score(tp, fp, fn, beta=2)
        f2_l.append(f2)

        rauc = auc(fpr, tpr)
        auc_l.append(rauc)

        # Save fold-level patient probabilities and metrics
        fold_predictions = save_fold_predictions(
            result['patient'], result['label'], result['bag_score'], result['predict'],
            fold_idx, output_dir,
        )
        all_fold_prediction_tables.append(fold_predictions)
        fold_metric_rows.append({
            'fold': fold_idx,
            'n_patients': len(result['label']),
            'n_positive': int(sum(result['label'])),
            'n_negative': int(len(result['label']) - sum(result['label'])),
            'auc': rauc,
            'acc': acc,
            'precision': precision,
            'recall': recall,
            'specificity': specificity,
            'f1': f1,
            'balanced_acc': balanced_acc,
            'mcc': mcc,
            'pr_auc': pr_auc,
            'f2': f2,
        })

        print(
            'Fold:{}, acc:{:.3f}, auc:{:.3f}, pre:{:.3f}, recall:{:.3f}, spec:{:.3f}, '
            'f1:{:.3f}, bal_acc:{:.3f}, mcc:{:.3f}, pr_auc:{:.3f}, f2:{:.3f}, threshold:{:.6f}'.format(
                fold_idx, acc, rauc, precision, recall, specificity, f1,
                balanced_acc, mcc, pr_auc, f2
            )
        )

    # Summarize the five fold-specific metrics.
    metric_values = {
        'auc': auc_l,
        'acc': acc_l,
        'precision': precision_l,
        'recall': recall_l,
        'specificity': specificity_l,
        'f1': f1_l,
        'balanced_acc': balanced_acc_l,
        'mcc': mcc_l,
        'pr_auc': pr_auc_l,
        'f2': f2_l,
    }
    summary_rows = []
    for metric_name, values in metric_values.items():
        summary_rows.append({
            'metric': metric_name,
            'mean': np.mean(values),
            'std': np.std(values),
            'n_folds': len(values),
        })
    summary_table = pd.DataFrame(summary_rows)

    pd.DataFrame(fold_metric_rows).to_csv(
        os.path.join(output_dir, 'csf_mil_full_fold_metrics.csv'), index=False, encoding='utf-8-sig'
    )
    summary_table.to_csv(
        os.path.join(output_dir, 'csf_mil_full_5fold_summary_metrics.csv'), index=False, encoding='utf-8-sig'
    )
    filename = 'csf_mil_full_external_predictions.csv' if external else 'csf_mil_full_oof_predictions.csv'
    pd.concat(all_fold_prediction_tables, ignore_index=True).to_csv(
        os.path.join(output_dir, filename), index=False, encoding='utf-8-sig'
    )
    print(summary_table.to_string(index=False))
