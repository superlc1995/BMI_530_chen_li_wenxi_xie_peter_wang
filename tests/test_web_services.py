"""Tests for safe upload, label formats, evaluation and exports."""
import io
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from upload_utils import ingest_paired_zip, load_image_zip, exact_image_overlap, normalize_mask
from labels import IGNORE_INDEX
from app_services import batch_segmentation_zip, evaluate_checkpoint, png_bytes
from model import ResNet18UNet


def to_png(array):
    buffer=io.BytesIO()
    Image.fromarray(array).save(buffer,format='PNG')
    return buffer.getvalue()


def make_zip(name='sample001', image=None, mask=None, bad_path=False, include_mask=True):
    if image is None: image=np.full((512,512,3),120,dtype=np.uint8)
    if mask is None: mask=np.full((512,512),1,dtype=np.uint8)
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('../escape.png' if bad_path else 'images/'+name+'.png',to_png(image))
        if include_mask:
            z.writestr('masks/'+name+'.png',to_png(mask))
    return b.getvalue()


# Check that uploaded image/mask pairs decode and group BCSS labels correctly.
def test_upload_and_mapping(tmp_path):
    m=np.zeros((512,512),dtype=np.uint8)
    m[:256]=1
    m[256:]=7
    n=ingest_paired_zip(make_zip(mask=m),tmp_path,'train',encoding='bcss')
    assert n==1
    new=np.array(Image.open(tmp_path/'train/masks/sample001.png'))
    assert int(new[1,1])==0 and int(new[-1,1])==IGNORE_INDEX
    assert list((tmp_path/'train/images').iterdir())


# Reject uploads when a training image has no corresponding ground-truth mask.
def test_upload_rejects_missing_mask(tmp_path):
    with pytest.raises(ValueError,match='do not match'):
        ingest_paired_zip(make_zip(include_mask=False),tmp_path,'train')
    assert not (tmp_path/'train').exists()


# Reject ZIP member paths that might escape the application directory.
def test_upload_rejects_traversal(tmp_path):
    with pytest.raises(ValueError,match='Unsafe ZIP'):
        ingest_paired_zip(make_zip(bad_path=True),tmp_path,'train')


# Reject RGB visual overlays as invalid single-channel training masks.
def test_upload_rejects_rgb_mask(tmp_path):
    bad=np.full((512,512,3),5,dtype=np.uint8)
    with pytest.raises(ValueError,match='single-channel'):
        ingest_paired_zip(make_zip(mask=bad),tmp_path,'train')


# Reject unexpected class IDs instead of silently training on wrong labels.
def test_upload_rejects_unsupported_mask_values(tmp_path):
    bad=np.full((512,512),100,dtype=np.uint8)
    with pytest.raises(ValueError,match='Grouped masks'):
        ingest_paired_zip(make_zip(mask=bad),tmp_path,'test',encoding='grouped')


# Detect exact duplicate input images across two dataset partitions.
def test_image_overlap_is_detected(tmp_path):
    a=tmp_path/'a';b=tmp_path/'b'
    ingest_paired_zip(make_zip(),a,'train')
    ingest_paired_zip(make_zip(),b,'test')
    assert exact_image_overlap(a/'train',b/'test')==1


# Confirm batch inference ZIP parsing and output packaging.
def test_image_zip_batch_and_export():
    raw=make_zip(include_mask=False)
    images=load_image_zip(raw)
    assert len(images)==1
    net=ResNet18UNet(num_classes=5).eval()
    buf=batch_segmentation_zip([(images[0][0],np.full((64,64,3),120,dtype=np.uint8))],net,torch.device('cpu'))
    with zipfile.ZipFile(io.BytesIO(buf)) as z:
        assert 'predicted_mask/sample001.png' in z.namelist()
        assert 'overlay/sample001.png' in z.namelist()
        p=np.array(Image.open(io.BytesIO(z.read('predicted_mask/sample001.png'))))
        assert p.shape==(64,64)


# Confirm the evaluation service works on a minimal labeled synthetic dataset.
def test_evaluation_on_synthetic(tmp_path):
    # Use 64x64 for fast CPU test; uploading requires 512x512 but services support generic fixed-size patches.
    target=tmp_path/'test'
    (target/'images').mkdir(parents=True)
    (target/'masks').mkdir()
    Image.fromarray(np.full((64,64,3),128,dtype=np.uint8)).save(target/'images/a.png')
    Image.fromarray(np.zeros((64,64),dtype=np.uint8)).save(target/'masks/a.png')
    model=ResNet18UNet(5).eval()
    score=evaluate_checkpoint(model,tmp_path,'test',torch.device('cpu'),batch_size=1)
    assert score['mean_dice'] is not None
    assert len(score)==7
