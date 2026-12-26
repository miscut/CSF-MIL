"""Train CSF-MIL on five predefined patient folds."""

import csv
import os
from itertools import chain
import pandas as pd
import random
from sklearn.metrics import auc, roc_curve
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import torch
from torch.autograd import Variable
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from dataloader import label_separate, read_bag, load_clinical_features, m3MILClinicalDataset
from model import Siamese_Net, Attention_fea_2, Attention_fea, ClinicalModulateAllFeatures, Classifier_head


if __name__ == "__main__":

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Each feature directory contains a pt_files subdirectory.
    feature_path_a = 'features/internal/5x'
    feature_path_b = 'features/internal/10x'
    feature_path_c = 'features/internal/20x'
    fold_path = 'label/5-fold.csv'
    clinical_csv_path = 'label/clinical_features.csv'
    os.makedirs('./evaluation', exist_ok=True)

    batch_size = 1
    epochs = 200
    patience = 20
    lr = 1e-3
    wd = 1e-5
    nw = 0 if os.name == 'nt' else 4
    rs = 2

    print("using {} device.".format(device))

    # Weights for the three binary cross-entropy losses.
    alpha_shared = 1
    alpha_clinical = 1
    alpha_main = 1

    # Fallback for cases without a matching clinical record.
    DEFAULT_CLINICAL = {
        'budding': 0.0,
        'lauren': 0.0,
        'depth': 0.22,
        'mm_status': 1.0,
        'tsr': 0.3,
        'tils': 0.2
    }

    clinical_map = load_clinical_features(clinical_csv_path)
    clinical_dim = 6

    csvfile = open(fold_path, encoding='UTF-8-sig')
    set_csv = csv.reader(csvfile)
    set_list = []
    for i, rows in enumerate(set_csv):
        set_list.append(rows)
    csvfile.close()

    # Hold out one row of the fold CSV for testing.
    for fold_idx, s in enumerate(set_list):
        test_list = s
        training_list = [i for i in list(chain.from_iterable(set_list)) if i not in test_list]

        print(f"\n========== Fold {fold_idx} ==========")

        list_0, list_1 = label_separate(training_list)

        # Reserve 10% of each class for validation.
        train_list_0, valid_list_0 = train_test_split(list_0, test_size=0.1, random_state=rs)
        train_list_1, valid_list_1 = train_test_split(list_1, test_size=0.1, random_state=rs)

        train_list = train_list_0 + train_list_1
        valid_list = valid_list_0 + valid_list_1

        random.shuffle(train_list)
        random.shuffle(valid_list)
        weight_0 = len(train_list_1) / len(train_list)
        weight_1 = len(train_list_0) / len(train_list)

        train_patient_list_a, train_label_list_a = read_bag(train_list, feature_path_a)
        valid_patient_list_a, valid_label_list_a = read_bag(valid_list, feature_path_a)
        train_patient_list_b, train_label_list_b = read_bag(train_list, feature_path_b)
        valid_patient_list_b, valid_label_list_b = read_bag(valid_list, feature_path_b)
        train_patient_list_c, train_label_list_c = read_bag(train_list, feature_path_c)
        valid_patient_list_c, valid_label_list_c = read_bag(valid_list, feature_path_c)

        train_df = pd.DataFrame({
            'bag_a': train_patient_list_a,
            'bag_b': train_patient_list_b,
            'bag_c': train_patient_list_c,
            'label': train_label_list_a
        })
        valid_df = pd.DataFrame({
            'bag_a': valid_patient_list_a,
            'bag_b': valid_patient_list_b,
            'bag_c': valid_patient_list_c,
            'label': valid_label_list_a
        })

        train_dataset = m3MILClinicalDataset(train_df, clinical_map, DEFAULT_CLINICAL)
        valid_dataset = m3MILClinicalDataset(valid_df, clinical_map, DEFAULT_CLINICAL)

        train_dataset.report_missing()
        valid_dataset.report_missing()

        train_num = len(train_dataset)
        val_num = len(valid_dataset)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=nw)
        valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=True, num_workers=nw)

        print("using {} bags for training, {} bags for validation.".format(train_num, val_num))

        # Independent attention pooling at 5x, 10x and 20x.
        net_a = Attention_fea().to(device)
        net_b = Attention_fea().to(device)
        net_c = Attention_fea().to(device)
        net_sn = Siamese_Net().to(device)
        net_cs = Attention_fea_2().to(device)

        clinical_fusion = ClinicalModulateAllFeatures(
            clinical_dim=clinical_dim,
            feat_dim=64,
            cross_scale_dim=64,
            dropout=0.3
        ).to(device)

        classifier_input_dim = clinical_fusion.get_fusion_dim()
        net_d = Classifier_head(input_dim=classifier_input_dim).to(device)

        shared_head = Classifier_head(input_dim=64, hidden_dims=[32, 16], dropout=0.3).to(device)
        clinical_head = Classifier_head(input_dim=6, hidden_dims=[32, 16], dropout=0.3).to(device)

        optimizer = optim.Adam([
            {"params": net_a.parameters()},
            {"params": net_b.parameters()},
            {"params": net_c.parameters()},
            {"params": net_sn.parameters()},
            {"params": net_cs.parameters()},
            {"params": clinical_fusion.parameters()},
            {"params": net_d.parameters()},
            {"params": shared_head.parameters()},
            {"params": clinical_head.parameters()}
        ], lr=lr, weight_decay=wd)

        lr_scheduler = ReduceLROnPlateau(optimizer=optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-8)

        best_acc = 0.0
        best_loss = 100
        best_auc = 0.0

        for epoch in range(epochs):
            print('lr = ', optimizer.state_dict()['param_groups'][0]['lr'])

            net_a.train()
            net_b.train()
            net_c.train()
            net_sn.train()
            net_cs.train()
            clinical_fusion.train()
            net_d.train()

            acc_t = 0.0
            running_loss = 0.0
            train_bar = tqdm(train_loader)

            for step, data in enumerate(train_bar):
                bags_a, bags_b, bags_c, labels, clinical_feat = data

                bags_a = Variable(bags_a).to(device)
                bags_b = Variable(bags_b).to(device)
                bags_c = Variable(bags_c).to(device)
                labels = Variable(labels).to(device)
                clinical_feat = Variable(clinical_feat).to(device)

                optimizer.zero_grad()

                fea_a = net_a(bags_a)
                fea_b = net_b(bags_b)
                fea_c = net_c(bags_c)

                # Share projection weights across magnifications.
                fea_cs_a = net_sn(fea_a)
                fea_cs_b = net_sn(fea_b)
                fea_cs_c = net_sn(fea_c)

                # Pool the three embeddings into a cross-scale feature.
                cs_bag = torch.cat([1 * fea_cs_a, 1 * fea_cs_b, 1 * fea_cs_c], 0).unsqueeze(0)
                shared_feature = net_cs(cs_bag)

                fused_features = clinical_fusion(
                    clinical_feat,
                    fea_cs_a,
                    fea_cs_b,
                    fea_cs_c,
                    shared_feature
                )

                bag_prob, predict_t = net_d(fused_features)

                weight = torch.ones_like(labels).float().to(device)
                weight[labels == 0] = weight_0
                weight[labels == 1] = weight_1

                # Auxiliary predictions use the cross-scale feature and the six variables.
                shared_prob, _ = shared_head(shared_feature)
                loss_shared = nn.BCELoss(weight=weight)(shared_prob[0], labels.float())

                clinical_prob, _ = clinical_head(clinical_feat)
                loss_clinical = nn.BCELoss(weight=weight)(clinical_prob[0], labels.float())

                loss_main = nn.BCELoss(weight=weight)(bag_prob[0], labels.float())

                loss = alpha_main * loss_main + alpha_shared * loss_shared + alpha_clinical * loss_clinical

                running_loss += loss.item()
                acc_t += torch.eq(predict_t, labels).sum().item()

                loss.backward()
                optimizer.step()

            train_loss = running_loss / len(train_loader)
            train_accurate = acc_t / len(train_loader.dataset)

            # Validate the main prediction and the joint loss.
            net_a.eval()
            net_b.eval()
            net_c.eval()
            net_sn.eval()
            net_cs.eval()
            clinical_fusion.eval()
            net_d.eval()

            acc_val = 0.0
            running_valid_loss = 0
            result = {'label': [], 'bag_score': []}

            with torch.no_grad():
                val_bar = tqdm(valid_loader)
                for val_data in val_bar:
                    bags_a, bags_b, bags_c, labels, clinical_feat = val_data

                    bags_a = bags_a.to(device)
                    bags_b = bags_b.to(device)
                    bags_c = bags_c.to(device)
                    labels = labels.to(device)
                    clinical_feat = clinical_feat.to(device)

                    fea_a = net_a(bags_a)
                    fea_b = net_b(bags_b)
                    fea_c = net_c(bags_c)

                    fea_cs_a = net_sn(fea_a)
                    fea_cs_b = net_sn(fea_b)
                    fea_cs_c = net_sn(fea_c)

                    cs_bag = torch.cat([1 * fea_cs_a, 1 * fea_cs_b, 1 * fea_cs_c], 0).unsqueeze(0)
                    shared_feature = net_cs(cs_bag)

                    fused_features = clinical_fusion(
                        clinical_feat, fea_cs_a, fea_cs_b, fea_cs_c, shared_feature
                    )

                    val_prob, predict_v = net_d(fused_features)

                    weight = torch.ones_like(labels).float().to(device)
                    weight[labels == 0] = weight_0
                    weight[labels == 1] = weight_1

                    shared_prob, _ = shared_head(shared_feature)
                    loss_shared = nn.BCELoss(weight=weight)(shared_prob[0], labels.float())

                    clinical_prob, _ = clinical_head(clinical_feat)
                    loss_clinical = nn.BCELoss(weight=weight)(clinical_prob[0], labels.float())

                    loss_main = nn.BCELoss(weight=weight)(val_prob[0], labels.float())

                    loss_v = alpha_main * loss_main + alpha_shared * loss_shared + alpha_clinical * loss_clinical

                    running_valid_loss += loss_v.item()
                    acc_val += torch.eq(predict_v, labels).sum().item()

                    result['label'].append(labels.item())
                    result['bag_score'].append(val_prob.squeeze().cpu().item())

            fpr, tpr, _ = roc_curve(result['label'], result['bag_score'], pos_label=1)
            auc_val = auc(fpr, tpr)

            print('val auc:', auc_val)

            val_loss = running_valid_loss / len(valid_loader)
            val_accurate = acc_val / len(valid_loader.dataset)

            lr_scheduler.step(val_loss)

            print('[epoch %d] train_loss: %.3f  val_loss: %.3f train_accuracy: %.3f val_accuracy: %.3f' %
                  (epoch + 1, train_loss, val_loss, train_accurate, val_accurate))

            # Save the seven modules used at inference.
            state = {
                'net_a': net_a.state_dict(),
                'net_b': net_b.state_dict(),
                'net_c': net_c.state_dict(),
                'net_sn': net_sn.state_dict(),
                'net_cs': net_cs.state_dict(),
                'clinical_fusion': clinical_fusion.state_dict(),
                'net_d': net_d.state_dict()
            }


            if val_loss < best_loss:
                best_loss = val_loss
                es = 0
                torch.save(state, f'./evaluation/weight_los_fold{fold_idx}.pth')
            else:
                es += 1
                print("Counter {} of {}".format(es, patience))
                if es > patience:
                    print(f"Early stopping with best_acc: {best_acc}, best_auc: {best_auc}")
                    break

    print('\n========== Finished Training ==========')
