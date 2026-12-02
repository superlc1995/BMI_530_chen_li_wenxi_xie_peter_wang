import numpy as np
import torch
from PIL import Image
from labels import BCSS_TO_GROUP, group_bcss_mask, IGNORE_INDEX
from prepare_bcss import split_patients, roi_to_patches, prepare_rows
from metrics import update_confusion, compute_metrics
from model import ResNet18UNet


# Confirm original BCSS integer codes map to the intended five tissue categories.
def test_bcss_mapping():
    src=np.array([[0,1,2,3,4,7,10,11,15,20,21]],dtype=np.uint8)
    expected=np.array([[255,0,1,2,3,255,2,2,255,0,4]],dtype=np.uint8)
    assert np.array_equal(group_bcss_mask(src),expected)
    assert len(BCSS_TO_GROUP)==22


# Confirm the patient split is disjoint and deterministic for the same seed.
def test_patient_split_disjoint_and_reproducible():
    pats=[f'p{i:02d}' for i in range(20)]
    a=split_patients(pats,42)
    b=split_patients(reversed(pats),42)
    assert a==b
    assert set(a.values())=={'train','val','test'}


# Confirm edge tiles keep their sizes and use ignore=255 for padded pixels.
def test_patches_preserve_ignore_and_dimensions():
    rgb=np.full((15, 13, 3), 120, np.uint8)
    y=np.zeros((15, 13),np.uint8)
    y[1:9,2:11]=3
    patches=list(roi_to_patches(rgb,y,patch_size=16,stride=16,min_valid_fraction=0.01))
    assert len(patches)==1
    _,_,x,m=patches[0]
    assert x.shape==(16,16,3) and m.shape==(16,16)
    assert m[15,15]==IGNORE_INDEX


# Confirm synthetic annotated regions become paired image/mask files.
def test_prepare_synthetic_rois(tmp_path):
    rows=[]
    for i in range(6):
        img=Image.fromarray(np.full((16,16,3),i*20+20,dtype=np.uint8),mode='RGB')
        mask=Image.fromarray(np.full((16,16),1+i%2,dtype=np.uint8),mode='L')
        rows.append({'image':img,'mask':mask,'image_id':f'fake{i}', 'patient_id':f'P{i}'})
    summary=prepare_rows(rows,tmp_path,patch_size=16,stride=16,seed=42)
    assert sum(summary['counts'].values())==6
    assert len(list(tmp_path.rglob('masks/*.png')))==6


# Verify that perfectly matching predictions receive perfect Dice and IoU.
def test_metrics_perfect_mask():
    y=torch.tensor([[[0,1,2,3,4,255]]],dtype=torch.long)
    confusion=torch.zeros((5,5),dtype=torch.long)
    update_confusion(confusion,y,y)
    scores=compute_metrics(confusion)
    assert scores['mean_dice']==1.0 and scores['mean_iou']==1.0


# Verify U-Net returns five output channels and preserves spatial resolution.
def test_unet_outputs_correct_shape():
    net=ResNet18UNet(num_classes=5)
    net.eval()
    with torch.no_grad():
        logits=net(torch.randn(1,3,64,64))
    assert logits.shape==(1,5,64,64)


# Check 20/100/20/50 demo subset sizes without mixing patients across splits.
def test_classroom_subset_counts_and_patient_separation(tmp_path):
    import csv
    rows = []
    for i in range(15):
        img = Image.fromarray(np.full((32,32,3),i+40,dtype=np.uint8), mode='RGB')
        mask = Image.fromarray(np.full((32,32),1 + i%4,dtype=np.uint8), mode='L')
        rows.append({'image':img,'mask':mask,'image_id':f'roi{i}','patient_id':f'patient{i}'})
    summary = prepare_rows(rows, tmp_path, patch_size=16, stride=16, seed=42,
                           max_train_patches=6, max_val_patches=3,
                           max_test_patches=4, init_patches=2)
    assert summary['counts'] == {'train':6,'val':3,'test':4}
    assert summary['initial_training_patches'] == 2
    assert {len(list((tmp_path/s/'images').glob('*.png'))) for s in ['init']} == {2}
    init_files = {p.name for p in (tmp_path/'init'/'images').glob('*.png')}
    train_files = {p.name for p in (tmp_path/'train'/'images').glob('*.png')}
    assert init_files <= train_files
    for name in init_files:
        assert (tmp_path/'init'/'masks'/name).read_bytes() == (tmp_path/'train'/'masks'/name).read_bytes()
    with (tmp_path/'manifest.csv').open() as f:
        records = list(csv.DictReader(f))
    patient_sets = {s:{r['patient_id'] for r in records if r['split']==s}
                    for s in ['train','val','test']}
    assert not(patient_sets['train'] & patient_sets['val'])
    assert not(patient_sets['train'] & patient_sets['test'])
    assert not(patient_sets['val'] & patient_sets['test'])
    with __import__('pytest').raises(FileExistsError):
        prepare_rows(rows, tmp_path, patch_size=16, stride=16, seed=42,
                     max_train_patches=6, max_val_patches=3,
                     max_test_patches=4, init_patches=2)


# Repeat preparation to check fixed-seed sample selection is reproducible.
def test_demo_selection_is_reproducible(tmp_path):
    rows=[]
    for i in range(12):
        x=Image.fromarray(np.full((32,32,3),i+2,dtype=np.uint8))
        y=Image.fromarray(np.full((32,32),1,dtype=np.uint8))
        rows.append({'image':x,'mask':y,'patient_id':str(i),'image_id':f'roi_{i}'})
    a,b=tmp_path/'first',tmp_path/'second'
    kwargs=dict(patch_size=16,stride=16,seed=42,max_train_patches=4,
                max_val_patches=2,max_test_patches=2,init_patches=2)
    prepare_rows(rows,a,**kwargs)
    prepare_rows(rows,b,**kwargs)
    assert (a/'manifest.csv').read_text() == (b/'manifest.csv').read_text()
    assert (a/'init_patch_ids.txt').read_text() == (b/'init_patch_ids.txt').read_text()


# Check that reported score changes mean after-minus-before.
def test_comparison_metric_deltas():
    from compare_checkpoints import compare
    a={'mean_dice':0.3,'mean_iou':0.2}
    b={'mean_dice':0.4,'mean_iou':0.15}
    for name in ['tumor','stroma','immune','necrosis','other']:
        a[name]={'dice':0.2,'iou':None}
        b[name]={'dice':0.3,'iou':None}
    d=compare(a,b)
    assert d['mean_dice'] == 0.1 and d['mean_iou']==-0.05
    assert d['tumor']['dice'] == 0.1 and d['tumor']['iou'] is None
