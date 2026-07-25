#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jan 20 15:08:37 2024

@author: longlee
"""

import torch.nn as nn
import torch
import pandas as pd
import numpy as np
import networkx as nx
import os
import argparse
import torch.nn.functional as F
import matplotlib.pyplot as plt
import yaml
import random
import dgl
import statistics
import csv
import time

from logzero import logger
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, confusion_matrix
from sklearn.metrics import cohen_kappa_score, accuracy_score, roc_auc_score, precision_score, recall_score
from sklearn.metrics import balanced_accuracy_score, r2_score, mean_squared_error, mean_absolute_error
from sklearn.metrics import precision_recall_curve, auc

from sklearn import metrics
from model.ka_gnn import KA_GNN,KA_GNN_two
from model.mlp_sage import MLPGNN,MLPGNN_two
from model.kan_sage import KANGNN, KANGNN_two
from torch.optim.lr_scheduler import StepLR
from ruamel.yaml import YAML
from utils_kan.splitters import ScaffoldSplitter
from utils_kan.graph_path import path_complex_mol
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from rdkit import Chem
from rdkit.Chem import AllChem
try:
    import wandb
    _WANDB_AVAILABLE = True
except Exception:
    _WANDB_AVAILABLE = False

# DFT: 7 energy targets + 3 auxiliary heads (ST Gap, MST Gap, S1 fosc)
DFT_LABEL_COLUMNS = ['S1', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6']
DFT_ST_GAP_COL = 'ST Gap'
DFT_MST_GAP_COL = 'MST Gap'
DFT_FOSC_COL = 'S1_fosc'
DFT_NUM_EXTRA_HEADS = 3  # label_dim+0 ST, +1 MST, +2 fosc


def dft_head_st(label_dim):
    return label_dim


def dft_head_mst(label_dim):
    return label_dim + 1


def dft_head_fosc(label_dim):
    return label_dim + 2


def dft_label_dim():
    return len(DFT_LABEL_COLUMNS)


def dft_extra_heads():
    return DFT_NUM_EXTRA_HEADS


def dft_target_dim(label_dim):
    return label_dim + dft_extra_heads()


def predicted_st_gap(pred_core):
    return pred_core[:, 0] - pred_core[:, 1]


def predicted_mst_gap(pred_core):
    """min(S1 - Ti) over T1..T6 using predicted energies."""
    diffs = pred_core[:, 0:1] - pred_core[:, 1:7]
    return diffs.min(dim=1).values


def unpack_aux_batch(gaps):
    """Return (st_gap, mst_gap, s1_fosc); supports legacy 1D/2D gap tensors."""
    if gaps is None:
        return None, None, None
    if gaps.dim() == 1:
        return gaps.float(), None, None
    n = gaps.size(-1)
    if n == 1:
        return gaps.squeeze(-1).float(), None, None
    if n == 2:
        return gaps[:, 0].float(), gaps[:, 1].float(), None
    return gaps[:, 0].float(), gaps[:, 1].float(), gaps[:, 2].float()


def unpack_gap_batch(gaps):
    """Backward-compatible wrapper."""
    st, mst, _ = unpack_aux_batch(gaps)
    return st, mst


def gap_vector_from_state(state, split_prefix):
    """Build per-sample [st_gap, mst_gap, s1_fosc] from a processed .pth state dict."""
    gaps_key = f'{split_prefix}_gaps'
    fosc_key = f'{split_prefix}_fosc'
    if gaps_key in state:
        gaps = state[gaps_key]
        if gaps and len(gaps[0]) >= 3:
            return gaps
        if fosc_key in state:
            return [
                [row[0], row[1], fosc]
                if len(row) >= 2
                else [row[0], float('nan'), fosc]
                for row, fosc in zip(gaps, state[fosc_key])
            ]
        return gaps
    st_key = f'{split_prefix}_gap'
    mst_key = f'{split_prefix}_mst_gap'
    if st_key in state and mst_key in state:
        rows = list(zip(state[st_key], state[mst_key]))
        if fosc_key in state:
            return [[st, mst, f] for (st, mst), f in zip(rows, state[fosc_key])]
        return [[st, mst, float('nan')] for st, mst in rows]
    if st_key in state:
        return [[g, float('nan'), float('nan')] for g in state[st_key]]
    return None


def dft_aux_losses_split(
    output, pred_core, label_dim, mst_gap_weight,
    true_mst=None, mst_gap_sup_weight=1.0,
    true_fosc=None, fosc_sup_weight=1.0,
):
    """ST/MST consistency + MST/fosc head supervision against CSV truth."""
    pred_st_head = output[:, dft_head_st(label_dim)]
    pred_mst_head = output[:, dft_head_mst(label_dim)]
    pred_fosc_head = output[:, dft_head_fosc(label_dim)]
    st_consistency = loss_fn(predicted_st_gap(pred_core), pred_st_head)
    mst_consistency = mst_gap_weight * loss_fn(predicted_mst_gap(pred_core), pred_mst_head)
    mst_supervision = torch.tensor(0.0, device=pred_mst_head.device, dtype=pred_mst_head.dtype)
    if true_mst is not None:
        mst_supervision = mst_gap_sup_weight * loss_fn(pred_mst_head, true_mst)
    fosc_supervision = torch.tensor(0.0, device=pred_fosc_head.device, dtype=pred_fosc_head.dtype)
    if true_fosc is not None:
        fosc_supervision = fosc_sup_weight * loss_fn(pred_fosc_head, true_fosc)
    return st_consistency, mst_consistency, mst_supervision, fosc_supervision


def dft_aux_losses(
    output, pred_core, label_dim, mst_gap_weight,
    true_mst=None, mst_gap_sup_weight=1.0, true_fosc=None, fosc_sup_weight=1.0,
):
    parts = dft_aux_losses_split(
        output, pred_core, label_dim, mst_gap_weight,
        true_mst, mst_gap_sup_weight, true_fosc, fosc_sup_weight,
    )
    return sum(parts)


def empty_loss_parts():
    return {'main': None, 'st': None, 'mst': None, 'mst_sup': None, 'fosc': None, 'total': None}


def add_energy_mae_logs(log_dict, split_prefix, overall_mae, per_mae):
    """Add overall + per-column MAE keys for wandb (e.g. train_mae_s1)."""
    if overall_mae is not None:
        log_dict[f'{split_prefix}_mae'] = float(overall_mae)
    if isinstance(per_mae, (list, tuple)):
        for col_idx, col_name in enumerate(DFT_LABEL_COLUMNS):
            if col_idx < len(per_mae):
                log_dict[f'{split_prefix}_mae_{col_name.lower()}'] = float(per_mae[col_idx])


def dft_best_selection_metric(test_gap_metrics, test_mae_fallback):
    """Criterion for saving best checkpoint: mean of available ST/MST gap-head MAEs on test."""
    scores = []
    for kind in ('st', 'mst'):
        sub = test_gap_metrics.get(kind, {})
        if sub.get('pred_vs_true') is not None:
            scores.append(float(sub['pred_vs_true']))
        elif sub.get('diff_vs_true') is not None:
            scores.append(float(sub['diff_vs_true']))
    if scores:
        return sum(scores) / len(scores)
    return test_mae_fallback


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)


class CustomDataset(Dataset):
    def __init__(self, label_list, graph_list, gap_list=None):
        self.labels = label_list
        self.graphs = graph_list
        # optional: per-sample [st_gap, mst_gap, s1_fosc] — scalar, list, or tensor
        self.gaps = gap_list
        self.device = torch.device('cpu')

    def __len__(self):
        return len(self.labels)

    def _gap_tensor(self, index):
        gap_val = self.gaps[index]
        if torch.is_tensor(gap_val):
            t = gap_val.to(dtype=torch.float32, device=self.device)
            return t if t.numel() > 1 else t.reshape(1)
        if isinstance(gap_val, (list, tuple)):
            return torch.tensor(gap_val, dtype=torch.float32, device=self.device)
        return torch.tensor([gap_val, float('nan'), float('nan')], dtype=torch.float32, device=self.device)

    def __getitem__(self, index):
        label = self.labels[index].to(self.device)
        graph = self.graphs[index].to(self.device)
        if self.gaps is not None:
            return label, graph, self._gap_tensor(index)
        return label, graph


def collate_fn(batch):
    first = batch[0]
    if len(first) == 3:
        labels, graphs, gaps = zip(*batch)
        labels = torch.stack(labels)
        batched_graph = dgl.batch(graphs)
        gap_tensors = []
        for g in gaps:
            if torch.is_tensor(g):
                t = g.float()
                gap_tensors.append(t if t.numel() > 1 else t.reshape(1))
            elif isinstance(g, (list, tuple)):
                gap_tensors.append(torch.tensor(g, dtype=torch.float32))
            else:
                gap_tensors.append(torch.tensor([g, float('nan'), float('nan')], dtype=torch.float32))
        gaps = torch.stack(gap_tensors)
        return labels, batched_graph, gaps
    labels, graphs = zip(*batch)
    labels = torch.stack(labels)
    batched_graph = dgl.batch(graphs)
    return labels, batched_graph



def has_node_with_zero_in_degree(graph):
    if (graph.in_degrees() == 0).any():
                return True
    return False




def is_file_in_directory(directory, target_file):
    file_path = os.path.join(directory, target_file)
    return os.path.isfile(file_path)


#others
def get_label():
    """Get that default sider task names and return the side results for the drug"""
    
    return ['label']


#tox21,12     
def get_tox():
    """Get that default sider task names and return the side results for the drug"""
    
    return ['NR-AR', 'NR-AR-LBD', 'NR-AhR', 'NR-Aromatase', 'NR-ER', 'NR-ER-LBD',
           'NR-PPAR-gamma', 'SR-ARE', 'SR-ATAD5', 'SR-HSE', 'SR-MMP', 'SR-p53']

#clintox,2
def get_clintox():
    
    return ['FDA_APPROVED', 'CT_TOX']

#sider,27
def get_sider():

    return ['Hepatobiliary disorders',
           'Metabolism and nutrition disorders', 'Product issues', 'Eye disorders',
           'Investigations', 'Musculoskeletal and connective tissue disorders',
           'Gastrointestinal disorders', 'Social circumstances',
           'Immune system disorders', 'Reproductive system and breast disorders',
           'Neoplasms benign, malignant and unspecified (incl cysts and polyps)',
           'General disorders and administration site conditions',
           'Endocrine disorders', 'Surgical and medical procedures',
           'Vascular disorders', 'Blood and lymphatic system disorders',
           'Skin and subcutaneous tissue disorders',
           'Congenital, familial and genetic disorders',
           'Infections and infestations',
           'Respiratory, thoracic and mediastinal disorders',
           'Psychiatric disorders', 'Renal and urinary disorders',
           'Pregnancy, puerperium and perinatal conditions',
           'Ear and labyrinth disorders', 'Cardiac disorders',
           'Nervous system disorders',
           'Injury, poisoning and procedural complications']

#muv
def get_muv():
    
    return ['MUV-466','MUV-548','MUV-600','MUV-644','MUV-652','MUV-689','MUV-692',
            'MUV-712','MUV-713','MUV-733','MUV-737','MUV-810','MUV-832','MUV-846',
            'MUV-852',	'MUV-858','MUV-859']




def creat_data(datafile, encoder_atom, encoder_bond, batch_size, train_ratio, vali_ratio, test_ratio, force_field: str = 'mmff'):
    

    datasets = datafile

    directory_path = 'data/processed/'
    target_file_name = datafile +'.pth'

    if is_file_in_directory(directory_path, target_file_name):

        return True
    
    else:

        df = pd.read_csv('data/' + datasets + '.csv')#
        if datasets == 'tox21':
            smiles_list, labels = df['smiles'], df[get_tox()] 
            #labels = labels.replace(0, -1)
            labels = labels.fillna(0)

        if datasets == 'muv':
            smiles_list, labels = df['smiles'], df[get_muv()]  
            labels = labels.fillna(0)

        if datasets == 'sider':
            smiles_list, labels = df['smiles'], df[get_sider()]  

        if datasets == 'clintox':
            smiles_list, labels = df['smiles'], df[get_clintox()] 
        
        if datasets == 'dft':
            smiles_col = 'smiles' if 'smiles' in df.columns else ('SMILES' if 'SMILES' in df.columns else None)
            if smiles_col is None:
                raise KeyError("dft.csv 必须包含 'SMILES' 或 'smiles' 列")
            smiles_list = df[smiles_col].tolist()
            missing_labels = [c for c in DFT_LABEL_COLUMNS if c not in df.columns]
            if missing_labels:
                raise KeyError(f"dft.csv 必须包含 {DFT_LABEL_COLUMNS}，缺少: {missing_labels}")
            labels = df[DFT_LABEL_COLUMNS]
            if DFT_ST_GAP_COL not in df.columns:
                raise KeyError(f"dft.csv 必须包含 '{DFT_ST_GAP_COL}' 列用于评估")
            if DFT_MST_GAP_COL not in df.columns:
                raise KeyError(f"dft.csv 必须包含 '{DFT_MST_GAP_COL}' 列用于评估")
            if DFT_FOSC_COL not in df.columns:
                raise KeyError(f"dft.csv 必须包含 '{DFT_FOSC_COL}' 列用于 S1 振子强度")
            st_gap_series = df[DFT_ST_GAP_COL].astype(float).tolist()
            mst_gap_series = df[DFT_MST_GAP_COL].astype(float).tolist()
            fosc_series = df[DFT_FOSC_COL].astype(float).tolist()
    

        if datasets in ['hiv','bbbp','bace']:
            smiles_list, labels = df['smiles'], df[get_label()] 
        
        print(f"Number of molecules: {len(smiles_list)}")
        print(f"number of labels for each molecule: {labels.shape[1]}")
            
        #labels = labels.replace(0, -1)
        #labels = labels.fillna(0)

        #smiles_list, labels = df['smiles'], df['label']        
        #labels = labels.replace(0, -1)
        
        #labels, min_val, max_val = min_max_normalize(labels)

        data_list = []
        feature_sets = ("atomic_number", "basic", "cfid", "cgcnn")
        for i in range(len(smiles_list)):
            if i % 10000 == 0:
                print(i)

            smiles = smiles_list[i]
            print(f"smiles: {smiles}")
            
            #if has_isolated_hydrogens(smiles) == False and conformers_is_zero(smiles) == True :

            Graph_list = path_complex_mol(smiles, encoder_atom, encoder_bond, force_field=force_field)
            if Graph_list == False:
                continue

            else:
                if has_node_with_zero_in_degree(Graph_list):
                    continue
                
                else:
                    if datasets == 'dft':
                        st_gap = float(st_gap_series[i])
                        mst_gap = float(mst_gap_series[i])
                        s1_fosc = float(fosc_series[i])
                        data_list.append(
                            [smiles, torch.tensor(labels.iloc[i]).float(), Graph_list, st_gap, mst_gap, s1_fosc]
                        )
                    else:
                        data_list.append([smiles, torch.tensor(labels.iloc[i]).float(), Graph_list])



        #data_list = [['occr',albel,[c_size, features, edge_indexs],[g,liearn_g]],[],...,[]]

        print('Graph list was done!')

        splitter = ScaffoldSplitter().split(data_list, frac_train=train_ratio, frac_valid=vali_ratio, frac_test=test_ratio)
        
        print('splitter was done!')
        

        
        train_label = []
        train_graph_list = []
        train_gaps = []
        for tmp_train_graph in splitter[0]:
            train_label.append(tmp_train_graph[1])
            train_graph_list.append(tmp_train_graph[2])
            if datasets == 'dft' and len(tmp_train_graph) > 5:
                train_gaps.append([tmp_train_graph[3], tmp_train_graph[4], tmp_train_graph[5]])

        valid_label = []
        valid_graph_list = []
        valid_gaps = []
        for tmp_valid_graph in splitter[1]:
            valid_label.append(tmp_valid_graph[1])
            valid_graph_list.append(tmp_valid_graph[2])
            if datasets == 'dft' and len(tmp_valid_graph) > 5:
                valid_gaps.append([tmp_valid_graph[3], tmp_valid_graph[4], tmp_valid_graph[5]])

        test_label = []
        test_graph_list = []
        test_gaps = []
        for tmp_test_graph in splitter[2]:
            test_label.append(tmp_test_graph[1])
            test_graph_list.append(tmp_test_graph[2])
            if datasets == 'dft' and len(tmp_test_graph) > 5:
                test_gaps.append([tmp_test_graph[3], tmp_test_graph[4], tmp_test_graph[5]])

        #batch_size = 256

        save_state = {
            'train_label': train_label,
            'train_graph_list': train_graph_list,
            'valid_label': valid_label,
            'valid_graph_list': valid_graph_list,
            'test_label': test_label,
            'test_graph_list': test_graph_list,
            'batch_size': batch_size,
            'shuffle': True,  
        }
        if datasets == 'dft':
            save_state['train_gaps'] = train_gaps
            save_state['valid_gaps'] = valid_gaps
            save_state['test_gaps'] = test_gaps
            save_state['dft_label_columns'] = DFT_LABEL_COLUMNS
        torch.save(save_state, 'data/processed/'+ datafile +'.pth')



def message_func(edges):
    return {'feat': edges.data['feat']}

def reduce_func(nodes):
    num_edges = nodes.mailbox['feat'].size(1)  
    agg_feats = torch.sum(nodes.mailbox['feat'], dim=1) / num_edges  
    return {'agg_feats': agg_feats}

def update_node_features(g):
    g.send_and_recv(g.edges(), message_func, reduce_func)

    g.ndata['feat'] = torch.cat((g.ndata['feat'], g.ndata['agg_feats']), dim=1)

    return g





def _resolve_true_mst(gaps, y, label_dim):
    """True MST Gap for supervision: from batch gaps[:,1] or min(S1-Ti) on labels."""
    _, true_mst, _ = unpack_aux_batch(gaps)
    if true_mst is not None:
        return true_mst
    if y is not None and y.size(1) >= label_dim and label_dim >= 7:
        return (y[:, 0:1] - y[:, 1:7]).min(dim=1).values.float()
    return None


def _resolve_true_fosc(gaps):
    """True S1 oscillator strength from batch gaps[:,2]."""
    _, _, true_fosc = unpack_aux_batch(gaps)
    return true_fosc


def _run_epoch_losses(
    model, device, data_loader, label_dim, is_dft,
    mst_gap_weight, mst_gap_sup_weight=1.0, fosc_sup_weight=1.0,
    backward=False, optimizer=None,
):
    """Accumulate mean main / ST / MST / MST sup / fosc / total loss over one pass."""
    parts_sum = {'main': 0.0, 'st': 0.0, 'mst': 0.0, 'mst_sup': 0.0, 'fosc': 0.0, 'total': 0.0}
    n_batches = 0
    for data in data_loader:
        gaps = None
        if len(data) == 3:
            y, graphs, gaps = data
        else:
            y, graphs = data
        y = y.float()
        graph_list = update_node_features(graphs).to(device)
        node_features = graph_list.ndata['feat'].to(device)
        output = model(graph_list, node_features).cpu()
        pred_core = output[:, :label_dim]
        main_loss = loss_fn(pred_core, y)
        st_loss = torch.tensor(0.0)
        mst_loss = torch.tensor(0.0)
        mst_sup_loss = torch.tensor(0.0)
        fosc_loss = torch.tensor(0.0)
        if is_dft:
            true_mst = _resolve_true_mst(gaps, y, label_dim)
            true_fosc = _resolve_true_fosc(gaps)
            st_loss, mst_loss, mst_sup_loss, fosc_loss = dft_aux_losses_split(
                output, pred_core, label_dim, mst_gap_weight,
                true_mst=true_mst, mst_gap_sup_weight=mst_gap_sup_weight,
                true_fosc=true_fosc, fosc_sup_weight=fosc_sup_weight,
            )
        total_loss = main_loss + st_loss + mst_loss + mst_sup_loss + fosc_loss
        if backward:
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
        parts_sum['main'] += float(main_loss.detach().cpu().item())
        parts_sum['st'] += float(st_loss.detach().cpu().item())
        parts_sum['mst'] += float(mst_loss.detach().cpu().item())
        parts_sum['mst_sup'] += float(mst_sup_loss.detach().cpu().item())
        parts_sum['fosc'] += float(fosc_loss.detach().cpu().item())
        parts_sum['total'] += float(total_loss.detach().cpu().item())
        n_batches += 1
    if n_batches == 0:
        return empty_loss_parts()
    return {k: v / n_batches for k, v in parts_sum.items()}


def train(
    model, device, train_loader, valid_loader, optimizer, epoch, label_dim, is_dft,
    mst_gap_weight=0.5, mst_gap_sup_weight=1.0, fosc_sup_weight=1.0,
):
    model.train()
    train_parts = _run_epoch_losses(
        model, device, train_loader, label_dim, is_dft,
        mst_gap_weight, mst_gap_sup_weight, fosc_sup_weight,
        backward=True, optimizer=optimizer,
    )

    model.eval()
    if valid_loader is not None and valid_loader != [] and len(valid_loader) > 0:
        valid_parts = _run_epoch_losses(
            model, device, valid_loader, label_dim, is_dft,
            mst_gap_weight, mst_gap_sup_weight, fosc_sup_weight, backward=False,
        )
    else:
        valid_parts = empty_loss_parts()

    total_train_loss = train_parts['total'] or 0.0
    total_loss_val = valid_parts['total'] or 0.0
    print(
        f"Epoch {epoch}|Train Loss: {total_train_loss:.4f}| Vali Loss:{total_loss_val:.4f} "
        f"| train main/st/mst/mst_sup/fosc: "
        f"{train_parts['main']:.4f}/{train_parts['st']:.4f}/"
        f"{train_parts['mst']:.4f}/{train_parts['mst_sup']:.4f}/{train_parts['fosc']:.4f}"
    )

    return total_train_loss, total_loss_val, train_parts, valid_parts


def predicting(model, device, data_loader, label_dim):
    model.eval()

    total_abs_err = 0.0
    total_count = 0

    with torch.no_grad():
        for batch_idx, data in enumerate(data_loader):
            if len(data) == 3:
                y, graphs, _ = data
            else:
                y, graphs = data
            y = y.float()
            graph_list = update_node_features(graphs).to(device)
            node_features = graph_list.ndata['feat'].to(device)
            output = model(graph_list, node_features).cpu()

            diff = torch.abs(output[:, :label_dim] - y)
            total_abs_err += float(diff.sum().detach().cpu().item())
            total_count += int(y.numel())

    mae = total_abs_err / max(1, total_count)
    return mae


def _gap_metrics_accumulate(pred_diff, pred_head, true_gap, totals):
    diff = torch.abs(pred_diff - true_gap)
    totals['diff_vs_true'] += float(diff.sum().item())
    totals['pred_vs_true'] += float(torch.abs(pred_head - true_gap).sum().item())
    totals['diff_vs_pred'] += float(torch.abs(pred_diff - pred_head).sum().item())
    totals['count'] += int(diff.numel())


def _empty_gap_metrics():
    return {'diff_vs_true': None, 'pred_vs_true': None, 'diff_vs_pred': None}


def predicting_gap_mae(model, device, data_loader, label_dim, is_dft):
    """ST / MST gap MAE metrics for DFT (evaluation only).

    Returns dict with 'st' and 'mst' sub-dicts, each containing
    diff_vs_true, pred_vs_true, diff_vs_pred; plus flat 'st_*' keys for backward compat.
    """
    if (not is_dft) or isinstance(data_loader, list) or data_loader is None or len(data_loader) == 0:
        empty = _empty_gap_metrics()
        return {'st': empty, 'mst': empty, **{f'st_{k}': v for k, v in empty.items()}}

    model.eval()
    st_totals = {'diff_vs_true': 0.0, 'pred_vs_true': 0.0, 'diff_vs_pred': 0.0, 'count': 0}
    mst_totals = {'diff_vs_true': 0.0, 'pred_vs_true': 0.0, 'diff_vs_pred': 0.0, 'count': 0}

    with torch.no_grad():
        for batch in data_loader:
            if len(batch) == 3:
                y, graphs, gaps = batch
            else:
                y, graphs = batch
                gaps = None
            y = y.float()
            true_st, true_mst, true_fosc = unpack_aux_batch(gaps)
            if true_st is None:
                true_st = (y[:, 0] - y[:, 1]).float()
            if true_mst is None:
                diffs = y[:, 0:1] - y[:, 1:7]
                true_mst = diffs.min(dim=1).values.float()

            graphs = update_node_features(graphs).to(device)
            node_features = graphs.ndata['feat'].to(device)
            pred = model(graphs, node_features).cpu()
            pred_core = pred[:, :label_dim]

            st_diff = predicted_st_gap(pred_core).float()
            pred_st_head = pred[:, dft_head_st(label_dim)].float()
            _gap_metrics_accumulate(st_diff, pred_st_head, true_st, st_totals)

            mst_diff = predicted_mst_gap(pred_core).float()
            pred_mst_head = pred[:, dft_head_mst(label_dim)].float()
            _gap_metrics_accumulate(mst_diff, pred_mst_head, true_mst, mst_totals)

    def _finalize(totals):
        if totals['count'] == 0:
            return _empty_gap_metrics()
        n = totals['count']
        return {
            'diff_vs_true': totals['diff_vs_true'] / n,
            'pred_vs_true': totals['pred_vs_true'] / n,
            'diff_vs_pred': totals['diff_vs_pred'] / n,
        }

    st_metrics = _finalize(st_totals)
    mst_metrics = _finalize(mst_totals)
    return {
        'st': st_metrics,
        'mst': mst_metrics,
        'st_diff_vs_true': st_metrics['diff_vs_true'],
        'st_pred_vs_true': st_metrics['pred_vs_true'],
        'st_diff_vs_pred': st_metrics['diff_vs_pred'],
        'mst_diff_vs_true': mst_metrics['diff_vs_true'],
        'mst_pred_vs_true': mst_metrics['pred_vs_true'],
        'mst_diff_vs_pred': mst_metrics['diff_vs_pred'],
        # backward-compatible aliases (ST gap)
        'diff_vs_true': st_metrics['diff_vs_true'],
        'pred_vs_true': st_metrics['pred_vs_true'],
        'diff_vs_pred': st_metrics['diff_vs_pred'],
    }


def predicting_fosc_mae(model, device, data_loader, label_dim, is_dft):
    """MAE between S1_fosc prediction head and true S1_fosc from CSV."""
    if (not is_dft) or isinstance(data_loader, list) or data_loader is None or len(data_loader) == 0:
        return None
    model.eval()
    total_abs = 0.0
    count = 0
    with torch.no_grad():
        for batch in data_loader:
            if len(batch) == 3:
                y, graphs, gaps = batch
            else:
                y, graphs = batch
                gaps = None
            _, _, true_fosc = unpack_aux_batch(gaps)
            if true_fosc is None:
                continue
            graphs = update_node_features(graphs).to(device)
            node_features = graphs.ndata['feat'].to(device)
            pred = model(graphs, node_features).cpu()
            pred_fosc = pred[:, dft_head_fosc(label_dim)].float()
            total_abs += float(torch.abs(pred_fosc - true_fosc).sum().item())
            count += int(true_fosc.numel())
    if count == 0:
        return None
    return total_abs / count


def predicting_split(model, device, data_loader, label_dim):
    """Compute overall MAE and per-column MAE (e.g., S1/T1) for a loader.
    Returns (overall_mae: float, per_col_mae: List[float]).
    """
    model.eval()

    sum_abs_per_col = None
    n_samples = 0

    with torch.no_grad():
        for _, data in enumerate(data_loader):
            if len(data) == 3:
                y, graphs, _ = data
            else:
                y, graphs = data
            y = y.float()
            graph_list = update_node_features(graphs).to(device)
            node_features = graph_list.ndata['feat'].to(device)
            output = model(graph_list, node_features).cpu()

            diff = torch.abs(output[:, :label_dim] - y)
            if sum_abs_per_col is None:
                sum_abs_per_col = diff.sum(dim=0).detach().cpu().double()
            else:
                sum_abs_per_col += diff.sum(dim=0).detach().cpu().double()
            n_samples += diff.shape[0]

    if sum_abs_per_col is None:
        return 0.0, []

    per_col_mae = (sum_abs_per_col / max(1, n_samples)).tolist()
    overall_mae = float(sum_abs_per_col.sum().item() / max(1, n_samples * len(per_col_mae)))
    return overall_mae, per_col_mae



def parse_arguments():
    parser = argparse.ArgumentParser(description="help")


    parser.add_argument("--config", type=str, help="path")

    args = parser.parse_args()
    args.config = './config/c_path.yaml'
    if args.config:
        with open(args.config, "r") as config_file:
            config = yaml.safe_load(config_file)
        for key, value in config.items():
            setattr(args, key, value)

    return args


def _safe_float(x):
    try:
        return float(x.detach().cpu().item())
    except Exception:
        try:
            return float(x)
        except Exception:
            return None


def init_wandb(args, model=None, run_name_suffix: str = ""):
    """Initialize Weights & Biases run using fields from args.
    If wandb is not available, return None.
    """
    if not _WANDB_AVAILABLE:
        print("[wandb] not installed, skipping online logging. pip install wandb to enable.")
        return None

    project = getattr(args, 'wandb_project', 'DFT_pretictor')
    entity = getattr(args, 'wandb_entity', None)
    mode = getattr(args, 'wandb_mode', 'online')  # 'online' | 'offline' | 'disabled'
    run_name = getattr(args, 'wandb_run_name', None)
    if run_name_suffix:
        run_name = f"{run_name or 'run'}-{run_name_suffix}"

    run = wandb.init(project=project,
                     entity=entity,
                     name=run_name,
                     mode=mode,
                     config={k: v for k, v in vars(args).items() if k != 'config'})

    if model is not None:
        try:
            wandb.watch(model, log="gradients", log_freq=100)
        except Exception:
            pass
    return run


if __name__ == '__main__':
    
    #mp.set_start_method('spawn', force=True)
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print('The code uses GPU...')
    else:
        device = torch.device('cpu')
        print('The code uses CPU!!!')

    # 设置种子
    seed = 42
    set_seed(seed)

    args = parse_arguments()
    for key, value in vars(args).items():
        if key != 'config':
            print(f"{key}: {value}")
    datafile = args.select_dataset
    batch_size = args.batch_size
    train_ratio = args.train_ratio
    vali_ratio = args.vali_ratio
    test_ratio = args.test_ratio
    target_map = {
        'tox21': 12, 'muv': 17, 'sider': 27, 'clintox': 2,
        'bace': 1, 'bbbp': 1, 'hiv': 1, 'dft': dft_label_dim(),
    }
    label_dim = target_map[datafile]
    is_dft = (datafile == 'dft')
    target_dim = dft_target_dim(label_dim) if is_dft else label_dim
    mst_gap_weight = float(getattr(args, 'mst_gap_weight', 0.5))
    mst_gap_sup_weight = float(getattr(args, 'mst_gap_sup_weight', 1.0))
    fosc_sup_weight = float(getattr(args, 'fosc_sup_weight', 1.0))
    args.label_dim = label_dim
    args.target_dim = target_dim
    args.mst_gap_weight = mst_gap_weight
    args.mst_gap_sup_weight = mst_gap_sup_weight
    args.fosc_sup_weight = fosc_sup_weight
    if is_dft:
        args.dft_extra_heads = dft_extra_heads()
        args.dft_label_columns = DFT_LABEL_COLUMNS

    

    encoder_atom = args.encoder_atom
    encoder_bond = args.encoder_bond

    encode_dim = [0,0]
    encode_dim[0] = 92
    encode_dim[1] = 21
    

    
    # Prepare processed dataset if not cached
    creat_data(datafile, encoder_atom, encoder_bond, batch_size, train_ratio, vali_ratio, test_ratio, force_field=getattr(args, 'force_field', 'mmff'))
    #assert False,"check data"

    model_select = args.model_select
    loss_sclect = args.loss_sclect

    state = torch.load('data/processed/'+datafile+'.pth')

    train_gaps = gap_vector_from_state(state, 'train')
    valid_gaps = gap_vector_from_state(state, 'valid')
    test_gaps = gap_vector_from_state(state, 'test')
    loaded_train_dataset = CustomDataset(state['train_label'], state['train_graph_list'], train_gaps)
    loaded_valid_dataset = CustomDataset(state['valid_label'], state['valid_graph_list'], valid_gaps)
    loaded_test_dataset = CustomDataset(state['test_label'], state['test_graph_list'], test_gaps)
    
   

    loaded_train_loader = DataLoader(loaded_train_dataset, batch_size=batch_size, shuffle=state['shuffle'],num_workers=4, pin_memory=True, drop_last=True, collate_fn=collate_fn)
    if vali_ratio == 0.0:
        loaded_valid_loader = []
    else:
        loaded_valid_loader = DataLoader(loaded_valid_dataset, batch_size=batch_size, shuffle=state['shuffle'],num_workers=4, pin_memory=True, drop_last=False, collate_fn=collate_fn)

    loaded_test_loader = DataLoader(loaded_test_dataset, batch_size=batch_size, shuffle=state['shuffle'],num_workers=4, pin_memory=True, drop_last=False, collate_fn=collate_fn)

    #assert False,"check data"


    print('dataset was loaded!')

    print("length of training set:",len(loaded_train_dataset))
    print("length of validation set:",len(loaded_valid_dataset))
    print("length of testing set:",len(loaded_test_dataset))

    # Initialize wandb once per run
    wandb_run = init_wandb(args, model=None, run_name_suffix=f"{datafile}-{args.model_select}")
    if _WANDB_AVAILABLE and wandb_run is not None:
        # Log dataset meta
        wandb.config.update({
            'target_dim': target_dim,
            'label_dim': label_dim,
            'mst_gap_weight': mst_gap_weight,
            'mst_gap_sup_weight': mst_gap_sup_weight,
            'fosc_sup_weight': fosc_sup_weight,
            'train_size': len(loaded_train_dataset),
            'valid_size': len(loaded_valid_dataset),
            'test_size': len(loaded_test_dataset),
            'device': str(device),
            'wandb_save_checkpoint': getattr(args, 'wandb_save_checkpoint', False),
        }, allow_val_change=True)
    
    iter = args.iter
    LR = args.LR
    NUM_EPOCHS = args.NUM_EPOCHS
    grid_feat = args.grid_feat
    num_layers = args.num_layers
    pooling = args.pooling

    All_AUC = []

    # Build output directory named by hyperparams for easy lookup
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(
        "runs",
        str(datafile),
        f"model-{args.model_select}_pool-{pooling}_grid-{grid_feat}_layers-{num_layers}_bs-{batch_size}_lr-{LR}_seed-{seed}",
        timestamp,
    )
    os.makedirs(run_dir, exist_ok=True)
    print(f"Checkpoints will be saved to: {run_dir}")

    start_time = time.time()

    for i in range(iter):
        # Create subdir per iter
        iter_dir = os.path.join(run_dir, f"iter-{i+1}")
        os.makedirs(iter_dir, exist_ok=True)
        
        AUC_list = []
        if model_select == 'ka_gnn':
            model = KA_GNN(in_feat=encode_dim[0]+encode_dim[1], hidden_feat=64, out_feat=32, out=target_dim, 
                           grid_feat=grid_feat, num_layers=num_layers, pooling = pooling, use_bias=True)

        elif model_select == 'ka_gnn_two':
            model = KA_GNN_two(in_feat=encode_dim[0]+encode_dim[1], hidden_feat=64, out_feat=32, out=target_dim, 
                               grid_feat=grid_feat, num_layers=num_layers, pooling = pooling, use_bias=True)
        
        elif model_select == 'mlp_sage':
            model = MLPGNN(in_feat=encode_dim[0]+encode_dim[1], hidden_feat=64, out_feat=32, out=target_dim, 
                           grid_feat=grid_feat, num_layers=num_layers, pooling = pooling, use_bias=True)

        elif model_select == 'mlp_sage_two':
            model = MLPGNN_two(in_feat=encode_dim[0]+encode_dim[1], hidden_feat=64, out_feat=32, out=target_dim, 
                               grid_feat=grid_feat, num_layers=num_layers, pooling = pooling, use_bias=True)

        elif model_select == 'kan_sage':
            model = KANGNN(in_feat=encode_dim[0]+encode_dim[1], hidden_feat=64, out_feat=32, out=target_dim, 
                           grid_feat=grid_feat, num_layers=num_layers, pooling = pooling, use_bias=True)

        elif model_select == 'kan_sage_two':
            model = KANGNN_two(in_feat=encode_dim[0]+encode_dim[1], hidden_feat=64, out_feat=32, out=target_dim, 
                           grid_feat=grid_feat, num_layers=num_layers, pooling = pooling, use_bias=True)

        total_params = sum(p.numel() for p in model.parameters())
        print(f"Total parameters: {total_params}")
        if _WANDB_AVAILABLE and wandb_run is not None:
            wandb.log({
                'total_params': total_params,
                'iter': i + 1,
            })

        train_loss_dic = {}
        vali_loss_dic = {}

        model = model.to(device)
        if _WANDB_AVAILABLE and wandb_run is not None:
            try:
                wandb.watch(model, log="gradients", log_freq=100)
            except Exception:
                pass
        # Choose regression loss
        if loss_sclect == 'l1':
            loss_layer = nn.L1Loss(reduction='mean')
        elif loss_sclect == 'l2':
            loss_layer = nn.MSELoss(reduction='mean')
        elif loss_sclect == 'sml1':
            loss_layer = nn.SmoothL1Loss(reduction='mean')
        elif loss_sclect == 'bce':
            loss_layer = nn.BCELoss(reduction='mean')
        else:
            raise ValueError('No Found the Loss function!')
        # Bind to global name expected by train()/predicting()
        global loss_fn
        loss_fn = loss_layer
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        scheduler = StepLR(optimizer, step_size=50, gamma=0.9)
        best_metric = float('inf')  # lower is better for MAE
        for epoch in range(NUM_EPOCHS):
            train_loss, vali_loss, train_loss_parts, valid_loss_parts = train(
                model, device, loaded_train_loader, loaded_valid_loader, optimizer,
                epoch + 1, label_dim, is_dft,
                mst_gap_weight=mst_gap_weight, mst_gap_sup_weight=mst_gap_sup_weight,
                fosc_sup_weight=fosc_sup_weight,
            )

            train_mae, train_per_mae = predicting_split(
                model, device, loaded_train_loader, label_dim
            )
            valid_mae, valid_per_mae = (
                predicting_split(model, device, loaded_valid_loader, label_dim)
                if vali_ratio > 0
                else (None, [])
            )
            test_mae, test_per_mae = predicting_split(
                model, device, loaded_test_loader, label_dim
            )
            train_gap_metrics = predicting_gap_mae(model, device, loaded_train_loader, label_dim, is_dft)
            valid_gap_metrics = (
                predicting_gap_mae(model, device, loaded_valid_loader, label_dim, is_dft)
                if vali_ratio > 0
                else predicting_gap_mae(model, device, [], label_dim, is_dft)
            )
            test_gap_metrics = predicting_gap_mae(model, device, loaded_test_loader, label_dim, is_dft)
            train_fosc_mae = predicting_fosc_mae(model, device, loaded_train_loader, label_dim, is_dft)
            valid_fosc_mae = (
                predicting_fosc_mae(model, device, loaded_valid_loader, label_dim, is_dft)
                if vali_ratio > 0
                else None
            )
            test_fosc_mae = predicting_fosc_mae(model, device, loaded_test_loader, label_dim, is_dft)
            # Log metrics every epoch
            if _WANDB_AVAILABLE and wandb_run is not None:
                current_lr = optimizer.param_groups[0]['lr'] if optimizer.param_groups else None
                log_dict = {
                    'epoch': epoch + 1,
                    'iter': i + 1,
                    'train_loss': _safe_float(train_loss),
                    'valid_loss': _safe_float(vali_loss),
                    'lr': current_lr,
                }
                for split_prefix, parts in (
                    ('train', train_loss_parts),
                    ('valid', valid_loss_parts),
                ):
                    if parts.get('main') is not None:
                        log_dict[f'{split_prefix}_loss_main'] = float(parts['main'])
                        log_dict[f'{split_prefix}_loss_st'] = float(parts['st'])
                        log_dict[f'{split_prefix}_loss_mst'] = float(parts['mst'])
                        log_dict[f'{split_prefix}_loss_mst_sup'] = float(parts['mst_sup'])
                        log_dict[f'{split_prefix}_loss_fosc'] = float(parts['fosc'])
                add_energy_mae_logs(log_dict, 'train', train_mae, train_per_mae)
                add_energy_mae_logs(log_dict, 'valid', valid_mae, valid_per_mae)
                add_energy_mae_logs(log_dict, 'test', test_mae, test_per_mae)
                for split_name, gap_metrics in (
                    ('train', train_gap_metrics),
                    ('valid', valid_gap_metrics),
                    ('test', test_gap_metrics),
                ):
                    for gap_kind in ('st', 'mst'):
                        sub = gap_metrics.get(gap_kind, {})
                        if sub.get('pred_vs_true') is not None:
                            log_dict[f'{split_name}_{gap_kind}_gap_mae_direct'] = float(sub['pred_vs_true'])
                            log_dict[f'{split_name}_{gap_kind}_gap_mae_from_diff'] = float(sub['diff_vs_true'])
                            log_dict[f'{split_name}_{gap_kind}_gap_consistency'] = float(sub['diff_vs_pred'])
                for split_name, fosc_mae in (
                    ('train', train_fosc_mae),
                    ('valid', valid_fosc_mae),
                    ('test', test_fosc_mae),
                ):
                    if fosc_mae is not None:
                        log_dict[f'{split_name}_s1_fosc_mae'] = float(fosc_mae)
                wandb.log(log_dict)

            if is_dft and test_gap_metrics.get('st', {}).get('pred_vs_true') is not None:
                st_m = test_gap_metrics['st']
                mst_m = test_gap_metrics['mst']
                print(
                    f"ST Gap MAE (head vs true): {st_m['pred_vs_true']:.5f} | "
                    f"ST from S1-T1 vs true: {st_m['diff_vs_true']:.5f} | "
                    f"ST consistency: {st_m['diff_vs_pred']:.5f}"
                )
                if mst_m.get('pred_vs_true') is not None:
                    print(
                        f"MST Gap MAE (head vs true): {mst_m['pred_vs_true']:.5f} | "
                        f"MST from min(S1-Ti) vs true: {mst_m['diff_vs_true']:.5f} | "
                        f"MST consistency: {mst_m['diff_vs_pred']:.5f}"
                    )
                if test_fosc_mae is not None:
                    print(f"S1_fosc MAE (head vs true): {test_fosc_mae:.5f}")

            # Select best: mean(test ST gap-head MAE, test MST gap-head MAE) when both exist
            st_test = test_gap_metrics.get('st', {})
            mst_test = test_gap_metrics.get('mst', {})
            current_metric = dft_best_selection_metric(test_gap_metrics, test_mae)
            if current_metric < best_metric:
                best_metric = current_metric
                logger.info(f'Best selection MAE (ST+MST gap heads): {best_metric:.5f}')
                formatted_number = "{:.5f}".format(best_metric)
                best_metric = float(formatted_number)
                AUC_list.append(best_metric)

                print(f"Epoch [{epoch+1}], Learning Rate: {scheduler.get_last_lr()}")
                if _WANDB_AVAILABLE and wandb_run is not None:
                    best_log = {
                        'best_gap_mae': best_metric,
                        'best_epoch': epoch + 1,
                        'iter': i + 1,
                    }
                    if st_test.get('pred_vs_true') is not None:
                        best_log['best_st_gap_mae'] = float(st_test['pred_vs_true'])
                    if mst_test.get('pred_vs_true') is not None:
                        best_log['best_mst_gap_mae'] = float(mst_test['pred_vs_true'])
                    wandb.log(best_log)

                # Save best checkpoint (model + optimizer + scheduler + meta)
                best_ckpt = {
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
                    'epoch': epoch + 1,
                    'iter': i + 1,
                    'best_gap_mae': best_metric,
                    'best_st_gap_mae': st_test.get('pred_vs_true'),
                    'best_mst_gap_mae': mst_test.get('pred_vs_true'),
                    'args': vars(args),
                }
                best_named_path = os.path.join(iter_dir, f"best_epoch{epoch+1}_mae{best_metric:.5f}.pth")
                best_link_path = os.path.join(iter_dir, "best.pth")
                try:
                    torch.save(best_ckpt, best_named_path)
                    torch.save(best_ckpt, best_link_path)
                    print(f"[Checkpoint] Saved best to: {best_named_path}")
                    # Only register best.pth for wandb (overwritten each improvement).
                    # Do NOT wandb.save(best_epoch*.pth) — that queues every historical file.
                    if (
                        _WANDB_AVAILABLE
                        and wandb_run is not None
                        and getattr(args, 'wandb_save_checkpoint', False)
                    ):
                        try:
                            wandb.save(
                                best_link_path,
                                base_path=iter_dir,
                                policy='end',
                            )
                        except Exception:
                            pass
                except Exception as e:
                    print(f"[Checkpoint] Failed to save best checkpoint: {e}")
            
            #scheduler.step()
                

                
                
        
            if epoch % 10 == 0:
                #MAE_list.append(best_MAE)
                print("-------------------------------------------------------")
                print("epoch:",epoch)
                print('best_MAE:', best_metric)
            
            if epoch == NUM_EPOCHS-1:
                print(f"the best result up to {i+1}-loop is {best_metric:.4f}.")
                formatted_number = "{:.5f}".format(best_metric)
                All_AUC.append(best_metric)
                if _WANDB_AVAILABLE and wandb_run is not None:
                    # mark the best of this iter
                    wandb.log({
                        'iter_best_mae': best_metric,
                        'iter': i + 1,
                    })
                
    # Removed saving the last model; best checkpoints are already saved per iter

    #mean_value = statistics.mean(All_AUC)

    #std_dev = statistics.stdev(All_AUC)
    
    #print("mean:", mean_value)
    #print("std:", std_dev)
    if _WANDB_AVAILABLE and wandb_run is not None:
        
        wandb_run.finish()

