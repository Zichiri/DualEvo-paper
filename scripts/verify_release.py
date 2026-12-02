"""Check packaged hashes, cohort data, checkpoint loading and saved metrics.

Includes a small CPU model forward pass. On a cluster, run on an allocated
compute node.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score,roc_auc_score,precision_score,recall_score,f1_score

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from dualevo.io import read_ids,StructuralPrior
from dualevo.model import GTM


def fasta(path):
    result={};pid=None
    for line in path.read_text().splitlines():
        if line.startswith('>'):pid=line[1:].split()[0];result[pid]=''
        elif line.strip():result[pid]+=line.strip()
    return result


def main():
    torch.set_num_threads(2)
    count=0
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        expected,name=line.split('  ',1);path=ROOT/name
        assert path.is_file(),name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected,name
        count+=1
    for cohort in ['main','homology40']:
        folder=ROOT/'data'/cohort
        ids=read_ids(folder/'query_ids.txt');sequences=fasta(folder/'query_sequences.fasta')
        labels=json.loads((folder/'query_labels.json').read_text())
        assert set(ids)==set(sequences)==set(labels)
        for pid in ids:
            assert len(sequences[pid])==len(labels[pid])
            assert set(labels[pid])<=set([0,1])
    folder=ROOT/'data/main';ids=read_ids(folder/'query_ids.txt')
    reference_ids=read_ids(folder/'reference_ids.txt')
    reference_labels=json.loads((folder/'reference_labels.json').read_text())
    sequences=fasta(folder/'reference_sequences.fasta')
    assert not set(ids)&set(reference_ids)
    assert set(reference_ids)==set(reference_labels)==set(sequences)
    for pid in reference_ids:assert len(sequences[pid])==len(reference_labels[pid])
    config=json.loads((ROOT/'configs/main_table.json').read_text())
    prior=StructuralPrior(folder/'structure/tm_results.npz',folder/'structure/mappings',
                          folder/'reference_labels.json',config['tau'])
    assert prior.train_ids==reference_ids
    truth=json.loads((folder/'query_labels.json').read_text());ys=[];ps=[]
    saved=ROOT/'results/main_table_predictions'
    metadata=json.loads((saved/'run.json').read_text())
    assert metadata['configuration']==config
    with (saved/'sites.csv').open() as handle:site_rows=list(csv.DictReader(handle))
    assert [row['Protein_ID'] for row in site_rows]==ids
    for row in site_rows:
        pid=row['Protein_ID'];target=np.asarray(truth[pid]);ys.append(target)
        with np.load(saved/'predictions'/f'{pid}.npz') as value:
            probability=value['final'];ps.append(probability)
            assert probability.shape==target.shape and np.isfinite(probability).all()
            assert ((probability>=0)&(probability<=1)).all()
            structural=prior.probability(pid,len(target))
            assert np.array_equal(structural,value['struct']),pid
            assert np.array_equal(config['alpha_model']*value['model']+(1-config['alpha_model'])*structural,probability),pid
            assert json.loads(row['Predicted_Sites'])==(np.flatnonzero(probability>=config['classification_threshold'])+1).tolist()
    y=np.concatenate(ys);p=np.concatenate(ps);binary=p>=config['classification_threshold']
    actual=dict(AUPR=average_precision_score(y,p),AUC=roc_auc_score(y,p),
                Precision=precision_score(y,binary),Recall=recall_score(y,binary),F1=f1_score(y,binary))
    expected=json.loads((ROOT/'results/main_table_metrics.json').read_text())
    for key,value in actual.items():assert abs(value-expected[key])<1e-12,(key,value,expected[key])
    for name in ['main_table','homology30','homology40']:
        config=json.loads((ROOT/'configs'/f'{name}.json').read_text())
        model=GTM(use_msa=config['use_msa']).eval()
        try:state=torch.load(ROOT/config['checkpoint'],map_location='cpu',weights_only=True)
        except TypeError:state=torch.load(ROOT/config['checkpoint'],map_location='cpu')
        model.load_state_dict(state,strict=True)
        with torch.inference_mode():
            logits=model(torch.zeros(1,5,3470 if config['use_msa'] else 1166),
                         torch.zeros(1,5,5),torch.ones(1,5))
        assert logits.shape==(1,5) and torch.isfinite(logits).all()
    print(json.dumps(dict(files_verified=count,proteins=len(ids),residues=len(y),
        positive_residues=int(y.sum()),metrics=actual,all_structural_priors_match=True,
        three_checkpoints_strict_load_and_finite_forward=True),indent=2))


if __name__=='__main__':main()
